"""Tests for jevkit.integrations (Inspect AI scorer, MLflow logging and scorer).

Jev is replaced by :class:`ScriptedJev` (a JevClient whose HTTP method answers
from a responder); MLflow logs into a SQLite database under a temporary folder.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from jevkit.client import Decision, JevClient, Usage
from jevkit.config import Settings
from jevkit.evals import EvalReport, ItemResult
from jevkit.integrations import MissingExtraError, missing_extra
from jevkit.judge import JudgeInputError

KEY = "sk-or-v1-test0000000000000000000000000000000000000000000000000000"
SECRET = "sk-or-v1-secret00000000000000000000000000000000000000000000000000"

Responder = Callable[[Any, Mapping[str, Any]], dict[str, Any]]


class ScriptedJev(JevClient):
    """A JevClient that answers from a responder instead of calling the API."""

    def __init__(self, responder: Responder, settings: Settings | None = None) -> None:
        super().__init__(settings or Settings(api_key=KEY))
        self.responder = responder
        self.requests: list[tuple[Any, dict[str, Any]]] = []

    async def decide(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> Decision:
        await asyncio.sleep(0)
        self.requests.append((state, dict(questions)))
        answers = {name: self.responder(state, q) for name, q in questions.items()}
        usage = Usage(requests=1, cost=0.0001)
        self.total_usage = self.total_usage + usage
        return Decision(model="fake", answers=answers, usage=usage)


class Clients:
    """Patches a module's JevClient with ScriptedJev and remembers every client made."""

    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.made: list[ScriptedJev] = []

    def __call__(self, settings: Settings | None = None) -> ScriptedJev:
        client = ScriptedJev(self.responder, settings)
        self.made.append(client)
        return client

    @property
    def states(self) -> list[Any]:
        return [state for client in self.made for state, _ in client.requests]


def by_answer(table: Mapping[str, float], default: float = 0.97) -> Responder:
    """Yes/no answers chosen by the agent answer (or output) in the state."""
    def respond(state: Any, q: Mapping[str, Any]) -> dict[str, Any]:
        text = state.get("agent_answer", state.get("output", "")) if isinstance(state, dict) else ""
        return {"noul": table.get(text, default)}
    return respond


# -- lazy imports ------------------------------------------------------------------------

def _python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=120, check=False)


def test_import_jevkit_needs_neither_inspect_nor_mlflow() -> None:
    result = _python(
        "import sys\n"
        "sys.modules['inspect_ai'] = None; sys.modules['mlflow'] = None\n"
        "import jevkit, jevkit.judge, jevkit.integrations\n"
        "from jevkit.integrations import MissingExtraError\n"
        "for name, extra in (('inspect_ai', 'inspect'), ('mlflow', 'mlflow')):\n"
        "    try:\n"
        "        __import__('jevkit.integrations.' + name)\n"
        "    except MissingExtraError as exc:\n"
        "        assert isinstance(exc, ImportError)\n"
        "        assert f\"pip install 'jevkit[{extra}]'\" in str(exc), str(exc)\n"
        "    else:\n"
        "        raise SystemExit(name + ' imported without its package')\n"
        "try:\n"
        "    from jevkit.integrations import jev_scorer\n"
        "except MissingExtraError:\n"
        "    pass\n"
        "print('ok')\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_plain_import_does_not_load_frameworks() -> None:
    result = _python("import sys, jevkit, jevkit.judge, jevkit.integrations\n"
                     "print('inspect_ai' in sys.modules, 'mlflow' in sys.modules)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False"


def test_missing_extra_messages() -> None:
    missing = missing_extra(ModuleNotFoundError("No module", name="mlflow.genai"), "mlflow",
                            "mlflow")
    assert isinstance(missing, MissingExtraError) and isinstance(missing, ImportError)
    assert "not installed" in missing.message and "jevkit[mlflow]" in missing.message
    broken = missing_extra(ImportError("cannot import name 'scorer'"), "inspect_ai", "inspect")
    assert "could not be loaded" in broken.message and "pip install -U" in broken.message


def test_lazy_attribute_access() -> None:
    import jevkit.integrations as integrations
    from jevkit.integrations.inspect_ai import jev_scorer
    from jevkit.integrations.mlflow import log_eval_report

    assert integrations.jev_scorer is jev_scorer
    assert integrations.log_eval_report is log_eval_report
    assert "jev_scorer" in dir(integrations)
    with pytest.raises(AttributeError):
        _ = integrations.nothing_here


# -- Inspect AI ------------------------------------------------------------------------------

inspect_ai = pytest.importorskip("inspect_ai")

from inspect_ai.model import ModelName, ModelOutput  # noqa: E402
from inspect_ai.scorer import CORRECT, INCORRECT, Target  # noqa: E402
from inspect_ai.solver import TaskState  # noqa: E402

import jevkit.integrations.inspect_ai as inspect_module  # noqa: E402
from jevkit.integrations.inspect_ai import jev_scorer  # noqa: E402


def task_state(question: str, output: str, metadata: dict[str, Any] | None = None) -> TaskState:
    return TaskState(model=ModelName("mockllm/model"), sample_id="s1", epoch=1, input=question,
                     messages=[], output=ModelOutput.from_content("mockllm/model", output),
                     metadata=metadata)


@pytest.fixture
def inspect_clients(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Responder], Clients]]:
    def install(responder: Responder) -> Clients:
        clients = Clients(responder)
        monkeypatch.setattr(inspect_module, "JevClient", clients)
        return clients
    yield install


async def test_inspect_reference_correct(inspect_clients: Callable[[Responder], Clients]) -> None:
    clients = inspect_clients(by_answer({"420 mm": 0.96}))
    score = await jev_scorer()(task_state("Support spacing?", "420 mm"), Target("c/c 420"))
    assert score.value == CORRECT
    assert score.answer == "420 mm"
    assert score.explanation == "Jev is 96% sure the answer matches the reference."
    assert score.metadata == {"verdict": "pass", "p_pass": 0.96, "certainty": 0.96,
                              "needs_review": False, "cost_usd": pytest.approx(0.0001)}
    assert clients.states == [{"question": "Support spacing?", "agent_answer": "420 mm",
                               "reference_answer": "c/c 420"}]


async def test_inspect_reference_incorrect_and_unsure(
        inspect_clients: Callable[[Responder], Clients]) -> None:
    inspect_clients(by_answer({"9 years": 0.02, "maybe 50": 0.7}))
    scorer = jev_scorer()
    wrong = await scorer(task_state("Service life?", "9 years"), Target("18 years"))
    assert wrong.value == INCORRECT and wrong.metadata["verdict"] == "fail"
    unsure = await scorer(task_state("Service life?", "maybe 50"), Target("18 years"))
    assert unsure.value == CORRECT  # best guess is kept ...
    assert unsure.metadata["verdict"] == "unsure" and unsure.metadata["needs_review"]  # ... flagged


async def test_inspect_multiple_targets_and_context(
        inspect_clients: Callable[[Responder], Clients]) -> None:
    def respond(state: Any, q: Mapping[str, Any]) -> dict[str, Any]:
        return {"noul": {"420 mm": 0.95, "c/c 420": 0.4}.get(state["reference_answer"], 0.1)
                if "reference_answer" in state else 0.97}

    clients = inspect_clients(respond)
    scorer = jev_scorer()
    score = await scorer(task_state("Q?", "a"), Target(["c/c 420", "420 mm", " ", "420 mm"]))
    # Each distinct alternative is graded on its own; the best match decides.
    assert sorted(s["reference_answer"] for s in clients.states) == ["420 mm", "c/c 420"]
    assert score.value == CORRECT and score.metadata["verdict"] == "pass"
    assert score.metadata["p_pass"] == 0.95
    assert score.metadata["cost_usd"] == pytest.approx(0.0002)  # both requests counted
    wrong = await scorer(task_state("Q?", "b"), Target(["x", "y"]))
    assert wrong.value == INCORRECT and wrong.metadata["verdict"] == "fail"
    await scorer(task_state("Q?", "a", {"context": "Studs c/c 420."}), Target(""))
    assert clients.states[-1] == {"question": "Q?", "agent_answer": "a",
                                  "source_material": "Studs c/c 420."}
    # Retrieved passages as a list (common in RAG datasets) are joined, not ignored.
    await scorer(task_state("Q?", "a", {"context": ["Studs c/c 420.", "Boards 13 mm."]}),
                 Target(""))
    assert clients.states[-1]["source_material"] == "Studs c/c 420.\n\nBoards 13 mm."


async def test_inspect_reference_needs_target_or_context(
        inspect_clients: Callable[[Responder], Clients]) -> None:
    clients = inspect_clients(by_answer({}))
    with pytest.raises(JudgeInputError, match="needs a target"):
        await jev_scorer()(task_state("Q?", "a"), Target(""))
    assert clients.made == []


async def test_inspect_rubric_mode(inspect_clients: Callable[[Responder], Clients]) -> None:
    def respond(state: Any, q: Mapping[str, Any]) -> dict[str, Any]:
        return {"noul": 0.02 if "English" in q["instructions"] else 0.97}

    clients = inspect_clients(respond)
    scorer = jev_scorer(mode="rubric", criteria={"cites": "Names the sheet."})
    passed = await scorer(task_state("Summarise.", "Sheet K1b: sensor calibration."), Target(""))
    assert passed.value == CORRECT
    assert passed.metadata["score"] == 1.0
    assert passed.metadata["criteria"]["cites"]["verdict"] == "pass"
    assert clients.states[-1] == {"task": "Summarise.", "output": "Sheet K1b: sensor calibration."}
    failed = await scorer(task_state("Summarise.", "Säteily.",
                                     {"criteria": {"english": "Is in English."}}), Target(""))
    assert failed.value == INCORRECT
    assert set(failed.metadata["criteria"]) == {"cites", "english"}
    assert failed.explanation == "1 of 2 criteria passed (failed: english)."


async def test_inspect_rubric_needs_criteria(
        inspect_clients: Callable[[Responder], Clients]) -> None:
    inspect_clients(by_answer({}))
    with pytest.raises(JudgeInputError, match="needs criteria"):
        await jev_scorer(mode="rubric")(task_state("Q?", "a"), Target(""))
    with pytest.raises(JudgeInputError, match="must map"):
        await jev_scorer(mode="rubric")(task_state("Q?", "a", {"criteria": ["x"]}), Target(""))
    with pytest.raises(JudgeInputError, match="no description"):  # not the criterion "None"
        await jev_scorer(mode="rubric")(task_state("Q?", "a", {"criteria": {"x": None}}),
                                        Target(""))


async def test_inspect_scorer_recreated_from_log_options(
        inspect_clients: Callable[[Responder], Clients]) -> None:
    """`inspect score` calls jev_scorer(**logged options); settings were logged as "Settings"."""
    clients = inspect_clients(by_answer({"420 mm": 0.96}))
    scorer = jev_scorer(mode="reference", criteria=None, settings="Settings")  # type: ignore[arg-type]
    score = await scorer(task_state("Support spacing?", "420 mm"), Target("c/c 420"))
    assert score.value == CORRECT
    assert isinstance(clients.made[0].settings, Settings)


def test_inspect_rejects_unknown_mode() -> None:
    with pytest.raises(JudgeInputError, match="'reference' or 'rubric'"):
        jev_scorer(mode="exact")  # type: ignore[arg-type]


def test_inspect_eval_end_to_end(tmp_path: Path,
                                 inspect_clients: Callable[[Responder], Clients]) -> None:
    from inspect_ai import Task, eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import get_model
    from inspect_ai.solver import generate

    replies = {"Q1": "420 mm", "Q2": "9 years", "Q3": "yes"}
    clients = inspect_clients(by_answer({"420 mm": 0.95, "9 years": 0.03, "yes": 0.98}))

    def agent(messages: list[Any], *_: Any) -> ModelOutput:
        question = next(m.text for m in reversed(messages) if m.role == "user")
        return ModelOutput.from_content("mockllm/model", replies[question])

    task = Task(dataset=[Sample(input="Q1", target="c/c 420"),
                         Sample(input="Q2", target="18 years"),
                         Sample(input="Q3", target="Yes")],
                solver=generate(),
                scorer=jev_scorer(settings=Settings(api_key=SECRET)),
                model=get_model("mockllm/model", custom_outputs=agent))
    (log,) = eval(task, log_dir=str(tmp_path), display="none")
    assert log.status == "success"
    metrics = log.results.scores[0].metrics
    assert metrics["accuracy"].value == pytest.approx(2 / 3)
    assert len(clients.made) == 3  # one client per scored sample
    log_bytes = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert log_bytes, "Inspect wrote no log"
    import zipfile

    eval_logs = list(tmp_path.rglob("*.eval"))
    assert eval_logs, "expected a .eval log (the key check below would pass vacuously)"
    for path in eval_logs:
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
            assert any(m.startswith("samples/") for m in members)
            for member in members:
                data = archive.read(member)
                assert SECRET.encode() not in data, member
                assert SECRET[-12:].encode() not in data, member  # not even a fragment


# -- MLflow ---------------------------------------------------------------------------------

pytest.importorskip("mlflow")

from mlflow.entities import Feedback  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

import jevkit.integrations.mlflow as mlflow_module  # noqa: E402
from jevkit.integrations.mlflow import (  # noqa: E402
    REPORT_ARTIFACT,
    MlflowLoggingError,
    jev_mlflow_scorer,
    log_eval_report,
    report_metrics,
)


def make_report(levels: tuple[str, ...] = ("lookup", "lookup", "cross page/odd?")) -> EvalReport:
    items = [
        ItemResult(id=f"q{i}", level=level, question=f"Question {i}?", expect="yes",
                   got="Yes" if i != 1 else "No", correct=i != 1, certainty=0.95 - 0.3 * (i == 2),
                   sure=i != 2, needs_review=i == 2, usage=Usage(requests=1, cost=0.0002),
                   seconds=0.5)
        for i, level in enumerate(levels)
    ]
    return EvalReport(name="unit-set", run_mode="oracle", model="typesafe/jev-test",
                      items=items, started=time.time(), seconds=1.25)


@pytest.fixture(scope="module")
def tracking(tmp_path_factory: pytest.TempPathFactory) -> str:
    """One SQLite tracking database for the module (creating one takes a few seconds)."""
    folder = tmp_path_factory.mktemp("mlflow")
    return f"sqlite:///{folder / 'mlflow.db'}"


def test_report_metrics() -> None:
    metrics = report_metrics(make_report())
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["accuracy.lookup"] == 0.5
    assert metrics["accuracy.cross page/odd_"] == 1.0
    assert metrics["cost_usd"] == pytest.approx(0.0006)
    assert metrics["wall_seconds"] == 1.25
    assert "page_hit_rate" not in metrics  # None: no page information
    assert all(isinstance(v, float) for v in metrics.values())


def test_log_eval_report(tracking: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # nothing may land in the working directory
    report = make_report()
    run_id = log_eval_report(report, experiment="unit", run_name="first", tracking_uri=tracking)
    client = MlflowClient(tracking_uri=tracking)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.info.run_name == "first"
    assert run.data.params == {"model": "typesafe/jev-test", "run_mode": "oracle",
                               "eval_set": "unit-set", "questions": "3",
                               "jevkit_version": run.data.params["jevkit_version"]}
    assert run.data.metrics["accuracy"] == pytest.approx(2 / 3)
    assert run.data.metrics["accuracy.lookup"] == 0.5
    assert run.data.metrics["wrong_but_sure"] == 1.0
    assert run.data.tags["jevkit.kind"] == "eval_report"
    assert "2/3 correct" in run.data.tags["mlflow.note.content"]
    local = Path(client.download_artifacts(run_id, REPORT_ARTIFACT, str(tmp_path / "dl")))
    saved = json.loads(local.read_text())
    assert saved["name"] == "unit-set" and len(saved["items"]) == 3
    assert saved["metrics"]["accuracy"] == pytest.approx(2 / 3)
    db_folder = Path(tracking.removeprefix("sqlite:///")).parent
    assert run.info.artifact_uri.startswith((db_folder / "mlruns" / "unit").as_uri())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dl"]

    again = log_eval_report(report, experiment="unit", tracking_uri=tracking)
    second = client.get_run(again)
    assert second.info.experiment_id == run.info.experiment_id
    assert second.info.run_name == "unit-set (oracle)"


@pytest.mark.parametrize(("name", "key"), [
    ("accuracy.x/", "accuracy.x"), ("accuracy.a//b", "accuracy.a/b"),
    ("accuracy.x/..", "accuracy.x"), ("accuracy.a/./b", "accuracy.a/b"),
    ("accuracy.ä?", "accuracy.ä_"), ("/", "_"),
])
def test_metric_keys_are_valid_mlflow_names(name: str, key: str) -> None:
    from mlflow.utils.validation import _validate_metric_name

    assert mlflow_module._metric_key(name) == key
    _validate_metric_name(key)  # raises MlflowException when MLflow would refuse it


def test_log_eval_report_odd_level_names(tracking: str) -> None:
    """One path-like level name must not make MLflow refuse every metric."""
    run_id = log_eval_report(make_report(("lookup", "x/", "a//b")), experiment="odd-levels",
                             tracking_uri=tracking)
    metrics = MlflowClient(tracking_uri=tracking).get_run(run_id).data.metrics
    assert metrics["accuracy.x"] == 0.0 and metrics["accuracy.a/b"] == 1.0
    assert "accuracy" in metrics


def test_log_eval_report_parallel_first_runs(tracking: str) -> None:
    """Several workers logging to a new experiment at once all succeed, into one experiment."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        run_ids = list(pool.map(
            lambda i: log_eval_report(make_report(), experiment="parallel", run_name=f"w{i}",
                                      tracking_uri=tracking), range(4)))
    client = MlflowClient(tracking_uri=tracking)
    assert len({client.get_run(r).info.experiment_id for r in run_ids}) == 1


def test_log_eval_report_deleted_experiment(tracking: str) -> None:
    client = MlflowClient(tracking_uri=tracking)
    client.delete_experiment(client.create_experiment("gone"))
    with pytest.raises(MlflowLoggingError, match="was deleted"):
        log_eval_report(make_report(), experiment="gone", tracking_uri=tracking)


def test_log_eval_report_bad_tracking_uri() -> None:
    with pytest.raises(MlflowLoggingError, match="MLflow could not"):
        log_eval_report(make_report(), tracking_uri="nosuchscheme://x")


@pytest.fixture
def mlflow_clients(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Responder], Clients]]:
    def install(responder: Responder) -> Clients:
        clients = Clients(responder)
        monkeypatch.setattr(mlflow_module, "JevClient", clients)
        return clients
    yield install


def test_mlflow_scorer_feedback(mlflow_clients: Callable[[Responder], Clients]) -> None:
    clients = mlflow_clients(by_answer({"420 mm apart": 0.96}))
    scorer = jev_mlflow_scorer(settings=Settings(api_key=KEY, model="typesafe/jev-test"))
    assert scorer.name == "jev_correctness"
    feedback = scorer(inputs={"question": "Support spacing?"}, outputs="420 mm apart",
                      expectations={"expected_response": "c/c 420"})
    assert isinstance(feedback, Feedback)
    assert feedback.value is True
    assert feedback.rationale == "Jev is 96% sure the answer matches the reference."
    assert feedback.metadata == {"verdict": "pass", "p_pass": "0.9600", "certainty": "0.9600",
                                 "needs_review": "false", "cost_usd": "0.000100"}
    assert feedback.source.source_type == "LLM_JUDGE"
    assert feedback.source.source_id == "openrouter:/typesafe/jev-test"
    assert clients.states == [{"question": "Support spacing?", "agent_answer": "420 mm apart",
                               "reference_answer": "c/c 420"}]


def test_mlflow_scorer_inputs_shapes(mlflow_clients: Callable[[Responder], Clients]) -> None:
    clients = mlflow_clients(by_answer({}, default=0.1))
    scorer = jev_mlflow_scorer(name="jev")
    feedback = scorer(inputs="Which facts?", outputs={"response": "Only one."},
                      expectations={"expected_facts": ["A is 1", "B is 2"]})
    assert feedback.value is False and feedback.name == "jev"
    assert clients.states[-1] == {
        "question": "Which facts?", "agent_answer": "Only one.",
        "reference_answer": "The answer states all of these facts: A is 1; B is 2"}
    scorer(inputs={"query": "Q?", "context": "Source text."}, outputs="a", expectations={})
    assert clients.states[-1] == {"question": "Q?", "agent_answer": "a",
                                  "source_material": "Source text."}
    scorer(inputs="Years?", outputs="50", expectations={"expected_response": 50})
    assert clients.states[-1]["reference_answer"] == "50"  # numbers are references too
    scorer(inputs="Q?", outputs="a", expectations={"context": ["Passage 1.", "Passage 2."]})
    assert clients.states[-1]["source_material"] == "Passage 1.\n\nPassage 2."


def test_mlflow_scorer_error_feedback(mlflow_clients: Callable[[Responder], Clients]) -> None:
    clients = mlflow_clients(by_answer({}))
    feedback = jev_mlflow_scorer()(inputs="Q?", outputs="a", expectations=None)
    assert feedback.value is None
    assert "reference answer or source material" in feedback.error.error_message
    assert clients.states == []  # no request was sent


async def test_mlflow_scorer_inside_running_loop(
        mlflow_clients: Callable[[Responder], Clients]) -> None:
    mlflow_clients(by_answer({}))
    feedback = jev_mlflow_scorer()(inputs="Q?", outputs="a",
                                   expectations={"expected_response": "a"})
    assert feedback.value is True
