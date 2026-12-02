"""Jev as a scorer for Inspect AI evals.

Inspect runs a model (or agent) on each sample; :func:`jev_scorer` then asks
Jev whether the output is right. Jev answers in about half a second for a few
hundredths of a cent, so it can grade every sample, and ``needs_review`` in the
score metadata marks the ones a person should look at.

Example (a complete runnable task is in ``examples/inspect_task.py``)::

    from inspect_ai import Task, task
    from inspect_ai.dataset import Sample
    from inspect_ai.solver import generate
    from jevkit.integrations.inspect_ai import jev_scorer

    @task
    def qa() -> Task:
        return Task(dataset=[Sample(input="Support spacing of F1?", target="c/c 420")],
                    solver=generate(), scorer=jev_scorer())

Modes:

* ``"reference"`` (default): grade ``state.output.completion`` against the
  sample target with :meth:`Judge.grade_answer`. Several targets count as
  alternatives: each is graded (one request each) and the best match counts.
  A sample may also carry source material in ``metadata["context"]`` (a text
  or a list of passages); with no target, the answer is checked against it.
* ``"rubric"``: check the output against ``criteria`` (name -> description)
  with :meth:`Judge.rubric`; a sample can add or override criteria in
  ``metadata["criteria"]``. The sample passes when every criterion passes.

Values are ``CORRECT``/``INCORRECT`` by Jev's best guess, so ``accuracy()``
works as usual; unsure verdicts keep that best guess and set
``metadata["needs_review"]``. Jev requests share one concurrency limit named
``jev`` (``Settings.concurrency``), shown in Inspect's status display.

Requires ``pip install 'jevkit[inspect]'``; runs on Inspect's default asyncio backend.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from . import missing_extra

try:
    from inspect_ai.scorer import (
        CORRECT,
        INCORRECT,
        Score,
        Scorer,
        Target,
        accuracy,
        scorer,
        stderr,
    )
    from inspect_ai.solver import TaskState
    from inspect_ai.util import concurrency
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise missing_extra(exc, "inspect_ai", "inspect") from exc

from ..client import JevClient, Usage
from ..config import Settings
from ..judge import Judge, JudgeInputError, RubricResult, Verdict

ScorerMode = Literal["reference", "rubric"]


def _input_text(state: TaskState) -> str:
    try:
        return state.input_text
    except ValueError:  # no user message in the input
        return ""


def _references(target: Target) -> list[str]:
    """The sample's target answers (several are alternatives), without blanks or repeats."""
    return list(dict.fromkeys(t.strip() for t in target if t and t.strip()))


async def _grade(judge: Judge, question: str, output: str, references: Sequence[str],
                 context: str | list[str] | None) -> Verdict:
    """Grade against each alternative target and keep the best match.

    Each alternative gets its own request: one combined reference ("any one of:
    a | b") left Jev unsure even for an exact match in live tests (certainty
    0.67), while grading the alternatives separately gave a sure pass (0.91).
    """
    if len(references) <= 1:
        return await judge.grade_answer(question, output,
                                        reference=references[0] if references else None,
                                        context=context)
    verdicts = await asyncio.gather(*(
        judge.grade_answer(question, output, reference=reference, context=context)
        for reference in references))
    best_index = max(range(len(verdicts)), key=lambda i: verdicts[i].p_pass)
    best = verdicts[best_index]
    usage = sum((v.usage for v in verdicts), Usage())
    details = {**best.details, "reference": references[best_index],
               "alternatives": len(references)}
    return best.model_copy(update={"usage": usage, "details": details})


def _context(metadata: Mapping[str, Any]) -> str | list[str] | None:
    """``metadata["context"]``: one text, or a list of passages (e.g. retrieved chunks)."""
    context = metadata.get("context")
    if isinstance(context, str):
        return context
    if isinstance(context, list | tuple) and all(isinstance(c, str) for c in context):
        return list(context)
    return None


def _criteria(defaults: Mapping[str, str], metadata: Mapping[str, Any]) -> dict[str, str]:
    extra = metadata.get("criteria") or {}
    if not isinstance(extra, Mapping):
        raise JudgeInputError("Sample metadata 'criteria' must map criterion names to "
                              "descriptions.")
    # A missing description stays empty (and is reported), rather than becoming "None".
    return {**dict(defaults),
            **{str(k): "" if v is None else str(v) for k, v in extra.items()}}


def verdict_score(verdict: Verdict, answer: str) -> Score:
    """An Inspect :class:`Score` for one :class:`Verdict`."""
    return Score(
        value=CORRECT if verdict.passed else INCORRECT,
        answer=answer,
        explanation=verdict.reason,
        metadata={
            "verdict": verdict.verdict,
            "p_pass": verdict.p_pass,
            "certainty": verdict.certainty,
            "needs_review": verdict.needs_review,
            "cost_usd": verdict.usage.cost,
        },
    )


def rubric_score(result: RubricResult, answer: str) -> Score:
    """An Inspect :class:`Score` for a :class:`RubricResult` (correct when all criteria pass)."""
    return Score(
        value=CORRECT if result.passed else INCORRECT,
        answer=answer,
        explanation=result.reason,
        metadata={
            "score": result.score,
            "needs_review": result.needs_review,
            "criteria": {
                name: {"verdict": v.verdict, "p_pass": v.p_pass, "certainty": v.certainty,
                       "reason": v.reason}
                for name, v in result.criteria.items()
            },
            "cost_usd": result.usage.cost,
        },
    )


@scorer(metrics=[accuracy(), stderr()])
def jev_scorer(mode: ScorerMode = "reference", criteria: Mapping[str, str] | None = None,
               settings: Settings | None = None) -> Scorer:
    """Score outputs with Jev (see the module docstring for the modes).

    ``settings`` defaults to :meth:`Settings.from_env`. Inspect records only
    the type name of ``settings`` in its logs, never the API key; so when
    ``inspect score`` re-creates this scorer from a log, ``settings`` arrives
    as the string ``"Settings"`` and the environment's settings are used.
    """
    if mode not in ("reference", "rubric"):
        raise JudgeInputError(f"jev_scorer mode must be 'reference' or 'rubric', not {mode!r}.")
    defaults = dict(criteria or {})
    resolved = settings if isinstance(settings, Settings) else Settings.from_env()

    async def score(state: TaskState, target: Target) -> Score:
        output = state.output.completion if state.output else ""
        question = _input_text(state)
        metadata = state.metadata or {}
        if mode == "reference":
            references = _references(target)
            context = _context(metadata)
            has_context = any(c.strip() for c in ([context] if isinstance(context, str)
                                                    else context or []))
            if not references and not has_context:
                raise JudgeInputError(
                    f"Sample {state.sample_id}: jev_scorer needs a target (or source material "
                    "in metadata['context']) to grade the output against.")
        else:
            rubric = _criteria(defaults, metadata)
            if not rubric:
                raise JudgeInputError(
                    f"Sample {state.sample_id}: jev_scorer(mode='rubric') needs criteria, "
                    "passed to the scorer or in metadata['criteria'].")
        # One client per call: Inspect may run scorers on more than one event loop.
        async with (
            concurrency("jev", max(1, resolved.concurrency)),
            JevClient(resolved) as client,
        ):
            judge = Judge(client)
            if mode == "reference":
                verdict = await _grade(judge, question, output, references, context)
                return verdict_score(verdict, output)
            result = await judge.rubric(output, rubric, task=question or None)
            return rubric_score(result, output)

    return score


__all__ = ["jev_scorer", "rubric_score", "verdict_score"]
