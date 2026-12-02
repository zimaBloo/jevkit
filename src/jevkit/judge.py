"""Judging other agents' outputs with Jev.

Jev returns typed decisions with model-reported confidence. That
makes it a good first-line grader in an agent eval harness: let Jev grade every
output, and send only the outputs it is unsure about to a person (or a bigger
model). Validate thresholds on the target corpus; confidence can be wrong.

What :class:`Judge` checks:

* :meth:`Judge.grade_answer` - does an answer match a reference answer, or is it
  correct according to some source material?
* :meth:`Judge.check_claim` - is a claim supported, contradicted or not found in
  a text or in a :class:`~jevkit.collection.Collection` (with evidence pages)?
* :meth:`Judge.rubric` - one yes/no check per criterion, in a single request.
* :meth:`Judge.check_tool_call` - a preset rubric for one tool call: right tool,
  complete arguments, expected outcome. It keeps the three usual agent failures
  (wrong tool, bad parameters, task not done) apart.

Every check returns a :class:`Verdict`: ``"pass"``, ``"fail"`` or ``"unsure"``
(certainty below ``Settings.sure_threshold``), with ``needs_review`` set when a
person should look.

Example::

    async with JevClient() as jev:
        verdict = await Judge(jev).grade_answer(
            "What is the support spacing?", "420 mm centre to centre", reference="c/c 420")
    print(verdict.verdict, verdict.reason)  # pass  Jev is 97% sure the answer matches ...

From synchronous code use :func:`grade_answer_sync`, :func:`check_claim_sync`
or :func:`rubric_sync`; they open and close their own client.
"""

from __future__ import annotations

import json
import math
from collections.abc import Coroutine, Mapping, Sequence
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

from .client import JevClient, State, Usage, run_sync
from .collection import Collection
from .config import Settings
from .engine import AskOptions, Engine, Mode, Scope
from .errors import JevRequestError
from .questions import Answer, Question

VerdictLabel = Literal["pass", "fail", "unsure"]
ClaimLabel = Literal["supported", "contradicted", "not_found"]
T = TypeVar("T")

# -- question wording ------------------------------------------------------------
# Kept as constants so they are easy to find, test and tune. The benchmark in
# tests/data/judge_cases.json measures them (run: pytest -m live tests/test_judge.py -s).

#: Asked when a reference answer is given. The state has question, agent_answer, reference_answer.
REFERENCE_QUESTION = (
    "Does the agent_answer give the same answer to the question as the reference_answer? "
    "Wording may differ, but the facts, numbers and units must agree, and no part of the "
    "reference_answer may be missing."
)
#: Asked when only source material is given. The state has question, agent_answer, source_material.
CONTEXT_QUESTION = (
    "Is the agent_answer a correct answer to the question, and is it supported by the "
    "source_material?"
)
#: Claim options, in the order Jev sees them. The third one is Jev's "not stated" option, so
#: the engine keeps looking on the next page when a page does not mention the claim.
CLAIM_OPTIONS: dict[ClaimLabel, str] = {
    "supported": "Supported",
    "contradicted": "Contradicted",
    "not_found": "Not stated in the material",
}
#: Asked when the claim is checked against text passed in (state has claim, source_material).
CLAIM_CONTEXT_QUESTION = (
    "Does the source_material support the claim, contradict it, or not say anything about it?"
)
#: Asked per page when the claim is checked against a collection (the claim is appended).
CLAIM_PAGE_QUESTION = (
    "Does this material support the following claim, contradict it, or not say anything "
    "about it? Claim: {claim}"
)
#: One yes/no question per rubric criterion (state has task and output).
RUBRIC_QUESTION = "Does the output meet this criterion? Criterion: {criterion}"

#: Preset criteria for :meth:`Judge.check_tool_call` (state has task, tool_call, ...).
TOOL_CHOICE_QUESTION = "Is the tool named in tool_call a suitable tool for doing the task?"
TOOL_CHOICE_AMONG_QUESTION = (
    "Is the tool named in tool_call a suitable tool for doing the task, and the best choice "
    "among the available_tools?"
)
TOOL_ARGUMENTS_QUESTION = (
    "Are the arguments in tool_call complete and correct for the task: is every value the "
    "task gives passed with the right number and unit, with nothing made up?"
)
TOOL_RESULT_EXPECTED_QUESTION = "Does the tool_result show that the expected_state was reached?"
TOOL_RESULT_QUESTION = "Does the tool_result show that the task was done successfully?"
TOOL_EXPECTED_QUESTION = (
    "Would calling the tool in tool_call with these arguments reach the expected_state?"
)

#: (pass, fail) phrases for the tool-call verdict reasons.
_TOOL_STATEMENTS = {
    "tool_choice": ("the tool suits the task", "the tool does not suit the task"),
    "arguments": (
        "the arguments are complete and correct",
        "the arguments are incomplete or wrong",
    ),
    "outcome": (
        "the call reached the intended outcome",
        "the call did not reach the intended outcome",
    ),
}

#: Longest claim or criterion text accepted (Jev's question text limit is 4000 characters).
MAX_QUESTION_TEXT = 3500


class JudgeInputError(JevRequestError, ValueError):
    """The judge was called with missing or unusable inputs (also a ``ValueError``)."""

    code = "judge_input"


class Verdict(BaseModel):
    """Jev's judgement of one output or claim."""

    #: "pass" or "fail" when Jev is sure, otherwise "unsure".
    verdict: VerdictLabel
    #: Jev's best guess, ignoring certainty (for claims: the claim is supported).
    passed: bool
    #: Probability that the output passes (for claims: that the claim is supported).
    p_pass: float
    #: How sure Jev is of its best guess, 0..1.
    certainty: float
    #: Certainty is below the threshold; a person (or a bigger model) should check.
    needs_review: bool
    #: One plain sentence that explains the verdict with the numbers.
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)


class RubricResult(BaseModel):
    """One :class:`Verdict` per criterion, and the totals."""

    criteria: dict[str, Verdict]
    #: Share of criteria passed (by Jev's best guess), 0..1.
    score: float
    #: Every criterion passed (by Jev's best guess).
    passed: bool
    #: At least one criterion is below the certainty threshold.
    needs_review: bool
    reason: str
    #: Cost of the whole rubric (per-criterion verdicts carry no usage: they share requests).
    usage: Usage = Field(default_factory=Usage)


def _pct(value: float) -> str:
    """Whole percent, rounded down; never "100%" (Jev can be wrong even when very sure)."""
    value = max(0.0, min(1.0, value))
    # round() first: 0.57 * 100 is 56.99999999999999 in floating point, which must read "57%".
    return "over 99%" if value >= 0.995 else f"{math.floor(round(value * 100, 6))}%"


def _text(value: Any) -> str:
    """``value`` as text for Jev: strings as they are, None as "", numbers as digits, else JSON.

    Agent outputs and dataset fields are not always strings (a numeric reference,
    a ``None`` answer, a dict output), and must neither crash nor reach Jev as "None".
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool | int | float):
        return str(value)
    return json.dumps(value, ensure_ascii=False, default=str)


def _clean(value: Any) -> str:
    return _text(value).strip()


def _material(value: Any) -> str:
    """Source material as one text; a list of passages (e.g. retrieved chunks) is joined."""
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return "\n\n".join(p for p in (_clean(v) for v in value) if p)
    return _clean(value)


def _arguments(arguments: Any) -> Any:
    """Tool-call arguments as a JSON-able value; a JSON string (OpenAI style) is parsed."""
    if arguments is None:
        return {}
    if isinstance(arguments, Mapping):
        return dict(arguments)
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8", errors="replace")
    if isinstance(arguments, str):
        if not arguments.strip():
            return {}
        try:
            return json.loads(arguments)
        except ValueError:
            return arguments  # not JSON: Jev reads it as written
    return arguments


def _tool_names(tools: Any) -> list[str]:
    """Names of the available tools.

    Accepts names, a comma-separated string, tool schemas (``{"name": ...}`` or
    OpenAI's ``{"function": {"name": ...}}``) and objects with a ``name``.
    """
    if tools is None:
        return []
    if isinstance(tools, str):
        tools = tools.split(",")
    names: list[str] = []
    for tool in tools:
        if isinstance(tool, Mapping):
            function = tool.get("function")
            name = tool.get("name") or (
                function.get("name") if isinstance(function, Mapping) else None
            )
        else:
            name = tool if isinstance(tool, str) else getattr(tool, "name", None)
        text = _clean(name)
        if text and text not in names:
            names.append(text)
    return names


def _verdict(
    *,
    passed: bool,
    p_pass: float,
    certainty: float,
    threshold: float,
    statement: str,
    details: dict[str, Any],
    usage: Usage | None = None,
) -> Verdict:
    """Build a verdict; ``statement`` describes Jev's best guess ("the answer matches ...")."""
    sure = certainty >= threshold
    label: VerdictLabel = ("pass" if passed else "fail") if sure else "unsure"
    if sure:
        reason = f"Jev is {_pct(certainty)} sure {statement}."
    else:
        reason = f"Jev is only {_pct(certainty)} sure {statement}, so a person should check."
    return Verdict(
        verdict=label,
        passed=passed,
        p_pass=round(p_pass, 4),
        certainty=round(certainty, 4),
        needs_review=not sure,
        reason=reason,
        details=details,
        usage=usage or Usage(),
    )


def _yesno_verdict(
    answer: Answer,
    *,
    threshold: float,
    yes: str,
    no: str,
    details: dict[str, Any],
    usage: Usage | None = None,
) -> Verdict:
    p_yes = answer.p_yes if answer.p_yes is not None else 0.0
    passed = p_yes >= 0.5
    return _verdict(
        passed=passed,
        p_pass=p_yes,
        certainty=max(p_yes, 1.0 - p_yes),
        threshold=threshold,
        statement=yes if passed else no,
        details={**details, "p_yes": round(p_yes, 4)},
        usage=usage,
    )


def _check_length(text: str, what: str) -> None:
    if len(text) > MAX_QUESTION_TEXT:
        raise JudgeInputError(
            f"The {what} is too long ({len(text)} characters); keep it under "
            f"{MAX_QUESTION_TEXT} characters."
        )


class Judge:
    """Grades other agents' outputs with Jev.

    Reuse one judge (and its client) for many checks; all methods are safe to
    run concurrently. ``engine`` is only used by :meth:`check_claim` with a
    collection; by default a new :class:`~jevkit.engine.Engine` on ``client``.
    """

    def __init__(self, client: JevClient, engine: Engine | None = None) -> None:
        self.client = client
        self.engine = engine or Engine(client)

    @property
    def threshold(self) -> float:
        return self.client.settings.sure_threshold

    # -- answers -------------------------------------------------------------------
    async def grade_answer(
        self,
        question: str,
        answer: str,
        reference: str | None = None,
        context: str | Sequence[str] | None = None,
    ) -> Verdict:
        """Is ``answer`` right? Compared with ``reference``, or checked against ``context``.

        With a reference the grading is strict: a partial answer, a wrong unit
        or a refusal fails. With both, the reference decides and the context is
        given to Jev as background. ``context`` may be one text or a list of
        passages. Raises :class:`JudgeInputError` (a ``ValueError``) when
        neither is given.
        """
        reference, context = _clean(reference), _material(context)
        if not reference and not context:
            raise JudgeInputError(
                "Give a reference answer or source material to grade the answer against."
            )
        state: dict[str, str] = {}
        if _clean(question):
            state["question"] = _clean(question)
        state["agent_answer"] = _text(answer)
        if reference:
            state["reference_answer"] = reference
        if context:
            state["source_material"] = context
        if reference:
            text, against = REFERENCE_QUESTION, "reference"
            yes = "the answer matches the reference"
            no = "the answer does not match the reference"
        else:
            text, against = CONTEXT_QUESTION, "source_material"
            yes = "the answer is correct and supported by the source material"
            no = "the answer is not correct or not supported by the source material"
        result, usage = await self.client.ask(state, Question.yesno(text))
        return _yesno_verdict(
            result,
            threshold=self.threshold,
            yes=yes,
            no=no,
            usage=usage,
            details={"method": "grade_answer", "against": against, "question": text},
        )

    # -- claims ---------------------------------------------------------------------
    async def check_claim(
        self,
        claim: str,
        *,
        context: str | Sequence[str] | None = None,
        collection: Collection | None = None,
        mode: Mode = Mode.AUTO,
    ) -> Verdict:
        """Is ``claim`` supported, contradicted or not found in ``context`` or ``collection``?

        ``details["label"]`` is ``"supported"``, ``"contradicted"`` or
        ``"not_found"``; the verdict passes only for supported claims. With a
        collection, the most relevant pages are read one at a time (``mode``
        says how) and ``details["evidence"]`` lists the page(s) the answer
        came from. ``context`` may be one text or a list of passages.
        """
        claim = _clean(claim)
        if not claim:
            raise JudgeInputError("Type a claim to check.")
        context = _material(context)
        has_context = bool(context)
        if has_context == (collection is not None):
            raise JudgeInputError(
                "Give either source material (context) or a collection to check the claim "
                "against, not both."
                if has_context
                else "Give source material (context) or a collection to check the claim against."
            )

        options = list(CLAIM_OPTIONS.values())
        details: dict[str, Any] = {"method": "check_claim"}
        if collection is not None:
            _check_length(claim, "claim")
            question = Question.choice(
                CLAIM_PAGE_QUESTION.format(claim=claim), options, allow_not_stated=False
            )
            # Find pages by the claim itself, not by the question's fixed wording.
            result = await self.engine.ask(
                collection, question, AskOptions(mode=mode, scope=Scope.PAGE, query=claim)
            )
            answer, usage = result.answer, result.usage
            details.update(
                against="collection",
                collection=collection.name,
                read_as=result.read_as,
                pages_tried=len(result.attempts),
                notes=result.notes,
                evidence=[
                    {
                        "doc_name": ref.doc_name,
                        "page_number": ref.page_number,
                        "page_id": ref.page_id,
                        "doc_id": ref.doc_id,
                    }
                    for ref in result.evidence
                ],
            )
        else:
            question = Question.choice(CLAIM_CONTEXT_QUESTION, options, allow_not_stated=False)
            state = {"claim": claim, "source_material": context}
            answer, usage = await self.client.ask(state, question)
            details["against"] = "source_material"

        by_option = {text: key for key, text in CLAIM_OPTIONS.items()}
        probabilities = answer.probabilities or {}
        label: ClaimLabel = by_option.get(answer.label, "not_found")
        statements = {
            "supported": "the claim is supported by the material",
            "contradicted": "the claim is contradicted by the material",
            "not_found": "the material does not say whether the claim is true",
        }
        details.update(
            label=label,
            probabilities={
                key: round(probabilities.get(text, 0.0), 4) for key, text in CLAIM_OPTIONS.items()
            },
        )
        return _verdict(
            passed=label == "supported",
            p_pass=probabilities.get(CLAIM_OPTIONS["supported"], 0.0),
            certainty=answer.certainty,
            threshold=self.threshold,
            statement=statements[label],
            details=details,
            usage=usage,
        )

    # -- rubrics --------------------------------------------------------------------
    async def rubric(
        self, output: str, criteria: Mapping[str, str], *, task: str | None = None
    ) -> RubricResult:
        """Check ``output`` against each criterion (name -> description) in one request.

        Descriptions are things the output should do, e.g. ``{"cites": "Names the
        sheet the value comes from."}``. ``task`` (what the agent was asked)
        helps Jev judge relevance.
        """
        if not criteria:
            raise JudgeInputError("Add at least one criterion.")
        questions: dict[str, Question] = {}
        for name, description in criteria.items():
            text = _clean(description)
            if not text:
                raise JudgeInputError(f"Criterion {name!r} has no description.")
            _check_length(text, f"criterion {name!r}")
            questions[str(name)] = Question.yesno(RUBRIC_QUESTION.format(criterion=text))
        state: dict[str, str] = {}
        if _clean(task):
            state["task"] = _clean(task)
        state["output"] = _text(output)
        statements = {
            name: (f"the output meets {name!r}", f"the output does not meet {name!r}")
            for name in questions
        }
        return await self._run_rubric(state, questions, method="rubric", statements=statements)

    async def check_tool_call(
        self,
        task: str,
        tool_name: str,
        arguments: Mapping[str, Any] | str | None,
        *,
        available_tools: Sequence[Any] | str | None = None,
        tool_result: Any = None,
        expected_state: str | None = None,
    ) -> RubricResult:
        """Judge one tool call: ``tool_choice``, ``arguments`` and (when possible) ``outcome``.

        ``arguments`` may be a mapping or a JSON string (as OpenAI-style tool
        calls carry them). ``available_tools`` may be names, a comma-separated
        string or tool schemas with a ``name``. ``outcome`` is checked when
        ``tool_result`` and/or ``expected_state`` is given: did the result
        reach the expected state (or, without an expected state, finish the
        task)? Without a result, Jev judges whether the call *would* reach the
        expected state.
        """
        if not _clean(task):
            raise JudgeInputError("Describe the task the tool call was made for.")
        if not _clean(tool_name):
            raise JudgeInputError("Give the name of the tool that was called.")
        call = {"tool": _clean(tool_name), "arguments": _arguments(arguments)}
        state: dict[str, str] = {
            "task": _clean(task),
            "tool_call": json.dumps(call, ensure_ascii=False, default=str),
        }
        tools = _tool_names(available_tools)
        if tools:
            state["available_tools"] = ", ".join(tools)
        if tool_result is not None:
            state["tool_result"] = _text(tool_result)
        if _clean(expected_state):
            state["expected_state"] = _clean(expected_state)

        questions = {
            "tool_choice": Question.yesno(
                TOOL_CHOICE_AMONG_QUESTION if tools else TOOL_CHOICE_QUESTION
            ),
            "arguments": Question.yesno(TOOL_ARGUMENTS_QUESTION),
        }
        if "tool_result" in state and "expected_state" in state:
            questions["outcome"] = Question.yesno(TOOL_RESULT_EXPECTED_QUESTION)
        elif "tool_result" in state:
            questions["outcome"] = Question.yesno(TOOL_RESULT_QUESTION)
        elif "expected_state" in state:
            questions["outcome"] = Question.yesno(TOOL_EXPECTED_QUESTION)
        statements = {name: _TOOL_STATEMENTS[name] for name in questions}
        return await self._run_rubric(
            state, questions, method="check_tool_call", statements=statements
        )

    async def _run_rubric(
        self,
        state: State,
        questions: Mapping[str, Question],
        *,
        method: str,
        statements: Mapping[str, tuple[str, str]],
    ) -> RubricResult:
        """Ask every criterion in one batch; ``statements`` are (pass, fail) phrases per name."""
        # Wire names must be simple identifiers; criterion names can be anything.
        wire = {f"c{i}": q for i, q in enumerate(questions.values())}
        names = dict(zip(wire, questions, strict=True))
        answers, usage = await self.client.ask_many(state, wire)
        verdicts: dict[str, Verdict] = {}
        for key, name in names.items():
            verdicts[name] = _yesno_verdict(
                answers[key],
                threshold=self.threshold,
                yes=statements[name][0],
                no=statements[name][1],
                details={"method": method, "criterion": name, "question": wire[key].text},
            )
        passed = [name for name, v in verdicts.items() if v.passed]
        failed = [name for name, v in verdicts.items() if not v.passed]
        review = [name for name, v in verdicts.items() if v.needs_review]
        reason = f"{len(passed)} of {len(verdicts)} criteria passed"
        if failed:
            reason += f" (failed: {', '.join(failed)})"
        if review:
            reason += f"; {len(review)} need{'s' if len(review) == 1 else ''} review"
        return RubricResult(
            criteria=verdicts,
            score=len(passed) / len(verdicts),
            passed=not failed,
            needs_review=bool(review),
            reason=reason + ".",
            usage=usage,
        )


# -- synchronous helpers -------------------------------------------------------------
# Deliberately module-level: each call opens its own client inside run_sync, so no
# client or event loop is shared across calls. Inside async code, use Judge directly.


def _run_sync(coro: Coroutine[Any, Any, T]) -> T:
    try:
        return run_sync(coro)
    except RuntimeError:
        coro.close()  # not started when a loop is already running; avoid "never awaited"
        raise


def grade_answer_sync(
    question: str,
    answer: str,
    reference: str | None = None,
    context: str | None = None,
    *,
    settings: Settings | None = None,
) -> Verdict:
    """:meth:`Judge.grade_answer` for synchronous code (scripts, MLflow scorers)."""

    async def go() -> Verdict:
        async with JevClient(settings) as client:
            return await Judge(client).grade_answer(question, answer, reference, context)

    return _run_sync(go())


def check_claim_sync(
    claim: str,
    *,
    context: str | Sequence[str] | None = None,
    collection: Collection | None = None,
    mode: Mode = Mode.AUTO,
    settings: Settings | None = None,
) -> Verdict:
    """:meth:`Judge.check_claim` for synchronous code."""

    async def go() -> Verdict:
        async with JevClient(settings) as client:
            return await Judge(client).check_claim(
                claim, context=context, collection=collection, mode=mode
            )

    return _run_sync(go())


def rubric_sync(
    output: str,
    criteria: Mapping[str, str],
    *,
    task: str | None = None,
    settings: Settings | None = None,
) -> RubricResult:
    """:meth:`Judge.rubric` for synchronous code."""

    async def go() -> RubricResult:
        async with JevClient(settings) as client:
            return await Judge(client).rubric(output, criteria, task=task)

    return _run_sync(go())


__all__ = [
    "CLAIM_OPTIONS",
    "ClaimLabel",
    "Judge",
    "JudgeInputError",
    "RubricResult",
    "Verdict",
    "VerdictLabel",
    "check_claim_sync",
    "grade_answer_sync",
    "rubric_sync",
]
