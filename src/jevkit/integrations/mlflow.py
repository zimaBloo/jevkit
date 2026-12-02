"""MLflow integration: log jevkit eval reports, and use Jev as an MLflow GenAI scorer.

:func:`log_eval_report` records an :class:`~jevkit.evals.EvalReport` as one
MLflow run: parameters (model, run mode, set name, question count), every
numeric headline metric (``accuracy``, ``wrong_but_sure``, ``cost_usd``, ...),
``accuracy.<level>`` per question level, and the full report as the artifact
``eval_report.json``. Compare runs (models, prompt wording, settings) in the
MLflow UI.

:func:`jev_mlflow_scorer` wraps :meth:`Judge.grade_answer` as a scorer for
``mlflow.genai.evaluate``, so Jev can grade another app's answers there::

    import mlflow
    from jevkit.integrations.mlflow import jev_mlflow_scorer

    data = [{"inputs": {"question": "Support spacing of F1?"},
             "outputs": "420 mm centre to centre",
             "expectations": {"expected_response": "c/c 420"}}]
    mlflow.genai.evaluate(data=data, scorers=[jev_mlflow_scorer()])

Where runs go: MLflow 3 (checked with 3.18) tracks into ``sqlite:///mlflow.db``
in the working directory unless ``MLFLOW_TRACKING_URI`` or ``tracking_uri``
says otherwise; the old ``./mlruns`` file store is refused unless
``MLFLOW_ALLOW_FILE_STORE=true``. Browse with
``mlflow ui --backend-store-uri sqlite:///mlflow.db``. Artifacts: MLflow itself
would put them in ``./mlruns`` of the working directory even when the database
is elsewhere, so :func:`log_eval_report` creates new experiments on a local
SQLite store with their artifacts in ``mlruns/<experiment>`` next to the
database file (pass ``artifact_location`` to choose).

Requires ``pip install 'jevkit[mlflow]'`` (MLflow 3).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import time
from collections.abc import Callable, Coroutine, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import unquote

from . import missing_extra

try:
    import mlflow
    from mlflow.entities import AssessmentSource, Feedback, Metric, Param, RunTag
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise missing_extra(exc, "mlflow", "mlflow") from exc

from .. import __version__
from ..client import JevClient
from ..config import Settings
from ..errors import JevkitError
from ..evals import EvalReport
from ..judge import Judge, Verdict

T = TypeVar("T")

#: Name of the report artifact inside each run.
REPORT_ARTIFACT = "eval_report.json"
_METRIC_KEY_UNSAFE = re.compile(r"[^\w\-. :/]")
_INPUT_KEYS = ("question", "query", "input", "request", "prompt")
_OUTPUT_KEYS = ("response", "answer", "output", "outputs", "content", "text")
_REFERENCE_KEYS = ("expected_response", "expected_answer", "reference", "answer", "target")


class MlflowLoggingError(JevkitError):
    """MLflow could not record the run (bad tracking URI, server down, deleted experiment)."""

    code = "mlflow"
    http_status = 502


# -- logging eval reports ------------------------------------------------------------

def _metric_key(name: str) -> str:
    """A metric name MLflow accepts.

    MLflow refuses the whole batch when one name has other characters, or reads
    as a non-normal path ("a//b", "x/", "x/.."), so a level like "x/" must not
    stop the other metrics from being logged.
    """
    cleaned = _METRIC_KEY_UNSAFE.sub("_", name)
    parts = [p for p in cleaned.split("/") if p not in ("", ".", "..")]
    return "/".join(parts)[:250].rstrip("/") or "_"


def report_metrics(report: EvalReport) -> dict[str, float]:
    """The numbers logged for ``report``: numeric headline metrics and ``accuracy.<level>``."""
    metrics: dict[str, float] = {}
    for name, value in report.metrics().items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue  # None (not applicable), and the by_level table handled below
        if math.isfinite(value):
            metrics[_metric_key(name)] = float(value)
    for level, stats in report.metrics().get("by_level", {}).items():
        metrics[_metric_key(f"accuracy.{level}")] = float(stats["accuracy"])
    metrics["wall_seconds"] = float(report.seconds)
    return metrics


def report_params(report: EvalReport) -> dict[str, str]:
    """The parameters logged for ``report``."""
    return {"model": report.model, "run_mode": report.run_mode, "eval_set": report.name,
            "questions": str(len(report.items)), "jevkit_version": __version__}


def _local_sqlite_dir(tracking_uri: str) -> Path | None:
    """Folder of a local SQLite tracking database, or None for any other store."""
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    raw = unquote(tracking_uri[len(prefix):].split("?", 1)[0])
    if not raw or raw == ":memory:":
        return None
    return Path(raw).expanduser().resolve().parent


def _experiment_id(client: MlflowClient, name: str, tracking_uri: str,
                   artifact_location: str | None) -> str:
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        if experiment.lifecycle_stage == "deleted":
            raise MlflowLoggingError(
                f"The MLflow experiment {name!r} was deleted. Restore it in MLflow, or log "
                "to another experiment name.")
        return experiment.experiment_id
    if artifact_location is None:
        folder = _local_sqlite_dir(tracking_uri)
        if folder is not None:
            safe = re.sub(r"[^\w.-]+", "_", name).strip("._") or "experiment"
            artifact_location = (folder / "mlruns" / safe).as_uri()
    try:
        return client.create_experiment(name, artifact_location=artifact_location)
    except MlflowException:
        # Another worker may have created it in the meantime (parallel eval runs).
        created = client.get_experiment_by_name(name)
        if created is None or created.lifecycle_stage == "deleted":
            raise
        return created.experiment_id


def log_eval_report(report: EvalReport, *, experiment: str = "jevkit",
                    run_name: str | None = None, tracking_uri: str | None = None,
                    artifact_location: str | None = None) -> str:
    """Log ``report`` as a finished MLflow run and return the run id.

    ``tracking_uri`` defaults to MLflow's own resolution (``MLFLOW_TRACKING_URI``
    or ``sqlite:///mlflow.db``). ``artifact_location`` is only used when the
    experiment is created. Raises :class:`MlflowLoggingError` when MLflow fails.
    """
    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        uri = tracking_uri or mlflow.get_tracking_uri()
        experiment_id = _experiment_id(client, experiment, uri, artifact_location)
        run = client.create_run(
            experiment_id, run_name=run_name or f"{report.name} ({report.run_mode})",
            tags={"jevkit.kind": "eval_report", "jevkit.model": report.model})
    except MlflowException as exc:
        raise MlflowLoggingError(f"MLflow could not start the run: {exc.message}") from exc
    run_id = run.info.run_id
    try:
        stamp = int(time.time() * 1000)
        client.log_batch(
            run_id,
            metrics=[Metric(key, value, stamp, 0) for key, value in report_metrics(report).items()],
            params=[Param(key, value) for key, value in report_params(report).items()],
            tags=[RunTag("mlflow.note.content", _note(report))])
        client.log_dict(run_id, {"metrics": report.metrics(), **report.model_dump(mode="json")},
                        REPORT_ARTIFACT)
    except (MlflowException, OSError) as exc:
        with contextlib.suppress(MlflowException):
            client.set_terminated(run_id, "FAILED")
        message = exc.message if isinstance(exc, MlflowException) else str(exc)
        raise MlflowLoggingError(f"MLflow could not log the report: {message}") from exc
    try:
        client.set_terminated(run_id, "FINISHED")
    except MlflowException as exc:
        raise MlflowLoggingError(
            f"MLflow logged the report but could not finish run {run_id}: {exc.message}") from exc
    return run_id


def _note(report: EvalReport) -> str:
    metrics = report.metrics()
    return (f"jevkit eval of {report.name!r} ({report.run_mode} mode, {report.model}): "
            f"{metrics['correct']}/{metrics['questions'] - metrics['errors']} correct, "
            f"{metrics['wrong_but_sure']} wrong but sure, ${metrics['cost_usd']:.5f}.")


# -- MLflow GenAI scorer --------------------------------------------------------------

def _run_blocking(make: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run a coroutine to completion from sync code, even if this thread has a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make())
    with ThreadPoolExecutor(max_workers=1) as pool:  # e.g. called from a notebook cell
        return pool.submit(lambda: asyncio.run(make())).result()


def _pick_text(value: Any, keys: tuple[str, ...]) -> str:
    """The text in an MLflow inputs/outputs value (a string or a dict with a known key)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in keys:
            if isinstance(value.get(key), str):
                return value[key]
        if len(value) == 1:
            return _pick_text(next(iter(value.values())), keys)
    return json.dumps(value, ensure_ascii=False, default=str)


def _reference(expectations: Mapping[str, Any]) -> str:
    for key in _REFERENCE_KEYS:
        value = expectations.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, int | float) and not isinstance(value, bool):
            return str(value)  # e.g. {"expected_response": 50}
    facts = expectations.get("expected_facts")
    if isinstance(facts, list) and facts:
        return "The answer states all of these facts: " + "; ".join(str(f) for f in facts)
    return ""


def _context(value: Any) -> str | list[str] | None:
    """Source material: one text, or a list of passages (e.g. retrieved chunks)."""
    if isinstance(value, str):
        return value
    if isinstance(value, list | tuple) and all(isinstance(v, str) for v in value):
        return list(value)
    return None


def feedback_from_verdict(verdict: Verdict, *, name: str, model: str) -> Feedback:
    """An MLflow :class:`Feedback` (value = passed) for one :class:`Verdict`."""
    return Feedback(
        name=name, value=verdict.passed, rationale=verdict.reason,
        source=AssessmentSource(source_type="LLM_JUDGE", source_id=f"openrouter:/{model}"),
        metadata={"verdict": verdict.verdict, "p_pass": f"{verdict.p_pass:.4f}",
                  "certainty": f"{verdict.certainty:.4f}",
                  "needs_review": str(verdict.needs_review).lower(),
                  "cost_usd": f"{verdict.usage.cost:.6f}"})


def jev_mlflow_scorer(*, name: str = "jev_correctness", settings: Settings | None = None) -> Any:
    """A ``mlflow.genai`` scorer that grades ``outputs`` with :meth:`Judge.grade_answer`.

    Reads the question from ``inputs`` (a string, or the ``question``/``query``/
    ``input``/``request``/``prompt`` key), the answer from ``outputs``, and the
    reference from ``expectations["expected_response"]`` (or ``expected_answer``,
    ``reference``, ``expected_facts``). Source material may be given as
    ``expectations["context"]`` or ``inputs["context"]``, as one text or a list
    of passages. Returns a Feedback
    whose value is True when Jev judges the answer correct; rows it cannot
    grade get a Feedback with an error instead of stopping the evaluation.
    """
    try:
        from mlflow.genai.scorers import scorer as genai_scorer
    except ImportError as exc:  # pragma: no cover - MLflow 2 has no genai scorers
        raise missing_extra(exc, "mlflow", "mlflow") from exc
    resolved = settings or Settings.from_env()

    def jev_correctness(inputs: Any = None, outputs: Any = None,
                        expectations: Mapping[str, Any] | None = None) -> Feedback:
        expectations = expectations or {}
        question = _pick_text(inputs, _INPUT_KEYS)
        answer = _pick_text(outputs, _OUTPUT_KEYS)
        reference = _reference(expectations)
        context = _context(expectations.get("context"))
        if context is None and isinstance(inputs, Mapping):
            context = _context(inputs.get("context"))

        async def grade() -> Verdict:
            async with JevClient(resolved) as client:
                return await Judge(client).grade_answer(question, answer,
                                                        reference=reference or None,
                                                        context=context)

        try:
            verdict = _run_blocking(grade)
        except JevkitError as exc:
            return Feedback(name=name, error=exc.message,
                            source=AssessmentSource(source_type="LLM_JUDGE",
                                                    source_id=f"openrouter:/{resolved.model}"))
        return feedback_from_verdict(verdict, name=name, model=resolved.model)

    return genai_scorer(jev_correctness, name=name,
                        description="Jev's judgement that the output matches the expected "
                                    "response (or is supported by the context).")


__all__ = [
    "REPORT_ARTIFACT",
    "MlflowLoggingError",
    "feedback_from_verdict",
    "jev_mlflow_scorer",
    "log_eval_report",
    "report_metrics",
    "report_params",
]
