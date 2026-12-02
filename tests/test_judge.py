"""Tests for jevkit.judge.

The mocked tests use :class:`ScriptedJev`, a real :class:`JevClient` whose
``decide`` (the only method that does HTTP) is replaced by a responder. So
batching, the wire format and answer parsing are the real ones.

``test_benchmark_live`` runs tests/data/judge_cases.json against the real API
(about $0.005): ``pytest -m live tests/test_judge.py -s``.
"""

from __future__ import annotations

import asyncio
import json
import warnings
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from conftest import SYNTHETIC_PDF

import jevkit.judge as judge_module
from jevkit.client import Decision, JevClient, Usage
from jevkit.collection import Collection
from jevkit.config import Settings
from jevkit.errors import JevkitError
from jevkit.judge import (
    CLAIM_CONTEXT_QUESTION,
    CONTEXT_QUESTION,
    REFERENCE_QUESTION,
    TOOL_ARGUMENTS_QUESTION,
    TOOL_CHOICE_AMONG_QUESTION,
    TOOL_CHOICE_QUESTION,
    TOOL_EXPECTED_QUESTION,
    TOOL_RESULT_EXPECTED_QUESTION,
    TOOL_RESULT_QUESTION,
    Judge,
    JudgeInputError,
    Verdict,
    grade_answer_sync,
    rubric_sync,
)

TESTS = Path(__file__).parent
CASES = TESTS / "data" / "judge_cases.json"

SYNTHETIC_MANUAL = SYNTHETIC_PDF
KEY = "sk-or-v1-test0000000000000000000000000000000000000000000000000000"

#: (state, wire question payload) -> raw Jev answer
Responder = Callable[[Any, Mapping[str, Any]], dict[str, Any]]


class ScriptedJev(JevClient):
    """A JevClient that answers from a responder instead of calling the API."""

    def __init__(self, responder: Responder, settings: Settings | None = None) -> None:
        super().__init__(settings or Settings(api_key=KEY))
        self.responder = responder
        #: One entry per request: (state, {name: wire payload}).
        self.requests: list[tuple[Any, dict[str, Any]]] = []

    async def decide(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> Decision:
        await asyncio.sleep(0)
        self.requests.append((state, dict(questions)))
        answers = {name: self.responder(state, q) for name, q in questions.items()}
        usage = Usage(requests=1, input_tokens=100, output_tokens=1, cost=0.0001)
        self.total_usage = self.total_usage + usage
        return Decision(model="fake", answers=answers, usage=usage)


def yes(p: float) -> Responder:
    return lambda state, q: {"noul": p}


def pick(key: str, confidence: float) -> Responder:
    def respond(state: Any, q: Mapping[str, Any]) -> dict[str, Any]:
        keys = list(q["criteria"])
        rest = (1 - confidence) / (len(keys) - 1)
        return {
            "choice": key,
            "confidence": confidence,
            "probabilities": {k: confidence if k == key else rest for k in keys},
        }

    return respond


# -- grade_answer ------------------------------------------------------------------


async def test_grade_answer_reference_pass() -> None:
    jev = ScriptedJev(yes(0.97))
    verdict = await Judge(jev).grade_answer("Support spacing?", "420 mm", reference="c/c 420")
    assert verdict.verdict == "pass" and verdict.passed
    assert verdict.p_pass == 0.97 and verdict.certainty == 0.97
    assert not verdict.needs_review
    assert verdict.reason == "Jev is 97% sure the answer matches the reference."
    assert verdict.details["against"] == "reference"
    assert verdict.usage.requests == 1 and verdict.usage.cost == pytest.approx(0.0001)
    ((state, questions),) = jev.requests
    assert state == {
        "question": "Support spacing?",
        "agent_answer": "420 mm",
        "reference_answer": "c/c 420",
    }
    (payload,) = questions.values()
    assert payload == {"type": "noul", "instructions": REFERENCE_QUESTION}


async def test_grade_answer_reference_fail() -> None:
    verdict = await Judge(ScriptedJev(yes(0.04))).grade_answer("Q?", "9 years", "18 years")
    assert verdict.verdict == "fail" and not verdict.passed
    assert verdict.certainty == 0.96 and verdict.p_pass == 0.04
    assert verdict.reason == "Jev is 96% sure the answer does not match the reference."


@pytest.mark.parametrize(
    ("p", "label", "passed"),
    [
        (0.62, "unsure", True),
        (0.38, "unsure", False),
        (0.5, "unsure", True),
        (0.9, "pass", True),
        (0.1, "fail", False),
        (0.8999, "unsure", True),
    ],
)
async def test_grade_answer_threshold_mapping(p: float, label: str, passed: bool) -> None:
    verdict = await Judge(ScriptedJev(yes(p))).grade_answer("Q?", "a", reference="b")
    assert verdict.verdict == label
    assert verdict.passed is passed
    assert verdict.needs_review is (label == "unsure")
    if label == "unsure":
        assert verdict.reason.startswith("Jev is only ")
        assert verdict.reason.endswith("so a person should check.")


async def test_grade_answer_uses_configured_threshold() -> None:
    jev = ScriptedJev(yes(0.93), Settings(api_key=KEY, sure_threshold=0.95))
    verdict = await Judge(jev).grade_answer("Q?", "a", reference="b")
    assert verdict.verdict == "unsure" and verdict.needs_review and verdict.passed


async def test_grade_answer_context_only() -> None:
    jev = ScriptedJev(yes(0.95))
    verdict = await Judge(jev).grade_answer("How many sheets?", "15", context="15 sheets.")
    ((state, questions),) = jev.requests
    assert state == {
        "question": "How many sheets?",
        "agent_answer": "15",
        "source_material": "15 sheets.",
    }
    assert next(iter(questions.values()))["instructions"] == CONTEXT_QUESTION
    assert verdict.verdict == "pass"
    assert "supported by the source material" in verdict.reason


async def test_grade_answer_reference_and_context() -> None:
    jev = ScriptedJev(yes(0.95))
    await Judge(jev).grade_answer("Q?", "a", reference="b", context="ctx")
    ((state, questions),) = jev.requests
    assert set(state) == {"question", "agent_answer", "reference_answer", "source_material"}
    assert next(iter(questions.values()))["instructions"] == REFERENCE_QUESTION


async def test_grade_answer_without_question_omits_it() -> None:
    jev = ScriptedJev(yes(0.95))
    await Judge(jev).grade_answer("  ", "a", reference="b")
    assert "question" not in jev.requests[0][0]


@pytest.mark.parametrize(("reference", "context"), [(None, None), ("  ", None), (None, "\n")])
async def test_grade_answer_needs_reference_or_context(
    reference: str | None, context: str | None
) -> None:
    jev = ScriptedJev(yes(0.9))
    with pytest.raises(ValueError, match="reference answer or source material") as info:
        await Judge(jev).grade_answer("Q?", "a", reference=reference, context=context)
    assert isinstance(info.value, JevkitError) and isinstance(info.value, JudgeInputError)
    assert info.value.http_status == 400
    assert jev.requests == []


# -- check_claim --------------------------------------------------------------------


async def test_check_claim_context_contradicted() -> None:
    jev = ScriptedJev(pick("contradicted", 0.94))
    verdict = await Judge(jev).check_claim("Insulation is 420 mm.", context="Insulation 265 mm.")
    ((state, questions),) = jev.requests
    assert state == {"claim": "Insulation is 420 mm.", "source_material": "Insulation 265 mm."}
    (payload,) = questions.values()
    assert payload["type"] == "choice"
    assert payload["instructions"] == CLAIM_CONTEXT_QUESTION
    assert payload["criteria"] == {
        "supported": "Supported",
        "contradicted": "Contradicted",
        "not_stated": "Not stated in the material",
    }
    assert verdict.verdict == "fail" and not verdict.passed
    assert verdict.details["label"] == "contradicted"
    assert verdict.details["probabilities"]["contradicted"] == 0.94
    assert verdict.p_pass == pytest.approx(0.03)
    assert verdict.reason == "Jev is 94% sure the claim is contradicted by the material."


async def test_check_claim_supported_and_not_found() -> None:
    supported = await Judge(ScriptedJev(pick("supported", 0.97))).check_claim(
        "Laps are 160 mm.", context="laps 160mm"
    )
    assert supported.verdict == "pass" and supported.details["label"] == "supported"
    assert supported.p_pass == 0.97
    missing = await Judge(ScriptedJev(pick("not_stated", 0.92))).check_claim(
        "Fire class RTest40.", context="laps 160mm"
    )
    assert missing.verdict == "fail" and missing.details["label"] == "not_found"
    assert "does not say" in missing.reason


async def test_check_claim_unsure() -> None:
    verdict = await Judge(ScriptedJev(pick("supported", 0.6))).check_claim("x", context="y")
    assert verdict.verdict == "unsure" and verdict.needs_review and verdict.passed


@pytest.mark.parametrize("kwargs", [{}, {"context": "  "}])
async def test_check_claim_needs_material(kwargs: dict[str, Any]) -> None:
    with pytest.raises(JudgeInputError, match="Give source material"):
        await Judge(ScriptedJev(yes(0.9))).check_claim("A claim.", **kwargs)


async def test_check_claim_rejects_both_and_empty() -> None:
    collection = Collection.from_files([("a.txt", b"some text " * 10)], settings=Settings())
    judge = Judge(ScriptedJev(yes(0.9)))
    with pytest.raises(JudgeInputError, match="not both"):
        await judge.check_claim("A claim.", context="ctx", collection=collection)
    with pytest.raises(JudgeInputError, match="Type a claim"):
        await judge.check_claim("  ", context="ctx")
    with pytest.raises(JudgeInputError, match="too long"):
        await judge.check_claim("x" * 4000, collection=collection)


async def test_check_claim_collection_reports_evidence() -> None:
    pages = {
        "roof.txt": "T1 roof. Vapour barrier M1, laps 160mm. Thermal insulation 265 mm.",
        "walls.txt": "B1 test-composite equipment panel. SERVICE LIFE REQUIREMENT: 18 years.",
        "floors.txt": "Fictional instruction K1 requires a pre-start sensor check.",
    }
    collection = Collection.from_files(
        [(n, t.encode()) for n, t in pages.items()], name="drawings", settings=Settings()
    )

    def respond(state: Any, q: Mapping[str, Any]) -> dict[str, Any]:
        text = state if isinstance(state, str) else json.dumps(state)
        if q["type"] == "noul":  # relevance probe
            return {"noul": 0.95 if "laps 160mm" in text else 0.05}
        assert "Claim: T1 vapour barrier laps are 160 mm." in q["instructions"]
        assert "laps 160mm" in text  # the answer is read from the roof page
        return pick("supported", 0.96)(state, q)

    jev = ScriptedJev(respond)
    verdict = await Judge(jev).check_claim(
        "T1 vapour barrier laps are 160 mm.", collection=collection
    )
    assert verdict.verdict == "pass"
    assert verdict.details["label"] == "supported"
    assert verdict.details["against"] == "collection"
    assert verdict.details["collection"] == "drawings"
    assert [e["doc_name"] for e in verdict.details["evidence"]] == ["roof.txt"]
    assert verdict.details["evidence"][0]["page_number"] == 1
    assert verdict.usage.requests == len(jev.requests) == 4  # 3 relevance probes + 1 answer


async def test_check_claim_collection_tries_next_page_when_not_stated() -> None:
    pages = {
        "a.txt": "Roof notes: general information only. " * 3,
        "b.txt": "T1 roof. Vapour barrier M1, laps 160mm. " * 3,
    }
    collection = Collection.from_files(
        [(n, t.encode()) for n, t in pages.items()], settings=Settings()
    )

    def respond(state: Any, q: Mapping[str, Any]) -> dict[str, Any]:
        if q["type"] == "noul":
            return {"noul": 0.9 if "general information" in state else 0.6}
        key = "supported" if "laps 160mm" in state else "not_stated"
        return pick(key, 0.95)(state, q)

    verdict = await Judge(ScriptedJev(respond)).check_claim(
        "Laps are 160 mm.", collection=collection
    )
    assert verdict.details["label"] == "supported"
    assert verdict.details["pages_tried"] == 2
    assert verdict.details["evidence"][0]["doc_name"] == "b.txt"


# -- rubric ---------------------------------------------------------------------------


async def test_rubric_batches_and_maps_names_back() -> None:
    probabilities = {"Names the sheet.": 0.97, "Is one sentence.": 0.03, "Is polite.": 0.7}

    def respond(state: Any, q: Mapping[str, Any]) -> dict[str, Any]:
        criterion = q["instructions"].split("Criterion: ", 1)[1]
        return {"noul": probabilities[criterion]}

    jev = ScriptedJev(respond)
    criteria = {
        "cites sheet": "Names the sheet.",
        "short?": "Is one sentence.",
        "tone/politeness": "Is polite.",
    }
    result = await Judge(jev).rubric("Sheet K1b says so. Twice.", criteria, task="Summarise.")
    assert len(jev.requests) == 1
    state, questions = jev.requests[0]
    assert state == {"task": "Summarise.", "output": "Sheet K1b says so. Twice."}
    assert list(questions) == ["c0", "c1", "c2"]
    assert list(result.criteria) == list(criteria)
    assert result.criteria["cites sheet"].verdict == "pass"
    assert result.criteria["short?"].verdict == "fail"
    assert result.criteria["tone/politeness"].verdict == "unsure"
    assert result.score == pytest.approx(2 / 3)
    assert not result.passed and result.needs_review
    assert result.reason == "2 of 3 criteria passed (failed: short?); 1 needs review."
    assert result.usage.requests == 1
    assert result.criteria["cites sheet"].reason == (
        "Jev is 97% sure the output meets 'cites sheet'."
    )


async def test_rubric_all_pass_and_no_task() -> None:
    jev = ScriptedJev(yes(0.99))
    result = await Judge(jev).rubric("out", {"a": "A.", "b": "B."})
    assert result.passed and result.score == 1.0 and not result.needs_review
    assert result.reason == "2 of 2 criteria passed."
    assert jev.requests[0][0] == {"output": "out"}


async def test_rubric_splits_large_rubrics_into_batches() -> None:
    jev = ScriptedJev(yes(0.95), Settings(api_key=KEY, batch_size=2))
    criteria = {f"k{i}": f"Criterion {i}." for i in range(5)}
    result = await Judge(jev).rubric("out", criteria)
    assert len(jev.requests) == 3
    assert sorted(result.criteria) == sorted(criteria)
    assert result.usage.requests == 3


async def test_rubric_input_errors() -> None:
    judge = Judge(ScriptedJev(yes(0.9)))
    with pytest.raises(JudgeInputError, match="at least one criterion"):
        await judge.rubric("out", {})
    with pytest.raises(JudgeInputError, match="no description"):
        await judge.rubric("out", {"a": " "})
    with pytest.raises(JudgeInputError, match="too long"):
        await judge.rubric("out", {"a": "x" * 3600})


# -- check_tool_call -------------------------------------------------------------------


async def test_check_tool_call_full() -> None:
    answers = {
        TOOL_CHOICE_AMONG_QUESTION: 0.98,
        TOOL_ARGUMENTS_QUESTION: 0.04,
        TOOL_RESULT_EXPECTED_QUESTION: 0.95,
    }
    jev = ScriptedJev(lambda state, q: {"noul": answers[q["instructions"]]})
    result = await Judge(jev).check_tool_call(
        "Set the kitchen to 21 °C.",
        "set_thermostat",
        {"room": "kitchen", "temperature": 21, "unit": "fahrenheit"},
        available_tools=["set_thermostat", "send_email", " "],
        tool_result="OK: kitchen set to 21 °F",
        expected_state="Kitchen at 21 °C",
    )
    ((state, questions),) = jev.requests
    assert json.loads(state["tool_call"]) == {
        "tool": "set_thermostat",
        "arguments": {"room": "kitchen", "temperature": 21, "unit": "fahrenheit"},
    }
    assert state["available_tools"] == "set_thermostat, send_email"
    assert state["tool_result"] == "OK: kitchen set to 21 °F"
    assert state["expected_state"] == "Kitchen at 21 °C"
    assert len(questions) == 3
    assert list(result.criteria) == ["tool_choice", "arguments", "outcome"]
    assert result.criteria["arguments"].verdict == "fail"
    assert result.reason == "2 of 3 criteria passed (failed: arguments)."
    assert result.criteria["tool_choice"].reason == "Jev is 98% sure the tool suits the task."
    assert result.criteria["arguments"].reason == (
        "Jev is 96% sure the arguments are incomplete or wrong."
    )


@pytest.mark.parametrize(
    ("kwargs", "outcome"),
    [
        ({}, None),
        ({"tool_result": "done"}, TOOL_RESULT_QUESTION),
        ({"expected_state": "Lights on"}, TOOL_EXPECTED_QUESTION),
        ({"tool_result": {"ok": True}}, TOOL_RESULT_QUESTION),
    ],
)
async def test_check_tool_call_outcome_question(
    kwargs: dict[str, Any], outcome: str | None
) -> None:
    jev = ScriptedJev(yes(0.95))
    result = await Judge(jev).check_tool_call(
        "Turn on the lights.", "lights_on", {"room": "hall"}, **kwargs
    )
    ((state, questions),) = jev.requests
    texts = [q["instructions"] for q in questions.values()]
    assert texts[0] == TOOL_CHOICE_QUESTION
    assert texts[1] == TOOL_ARGUMENTS_QUESTION
    assert (texts[2] if len(texts) == 3 else None) == outcome
    assert ("outcome" in result.criteria) is (outcome is not None)
    if "tool_result" in kwargs and not isinstance(kwargs["tool_result"], str):
        assert json.loads(state["tool_result"]) == kwargs["tool_result"]


async def test_check_tool_call_accepts_agent_framework_shapes() -> None:
    """OpenAI-style JSON-string arguments, tool schemas and a single tool name as a string."""
    jev = ScriptedJev(yes(0.95))
    judge = Judge(jev)
    await judge.check_tool_call(
        "Search the docs.",
        "search",
        '{"query": "sensor calibration", "limit": 3}',
        available_tools=[
            {"type": "function", "function": {"name": "search"}},
            {"name": "send_email"},
            "search",
        ],
    )
    state = jev.requests[-1][0]
    assert json.loads(state["tool_call"]) == {
        "tool": "search",
        "arguments": {"query": "sensor calibration", "limit": 3},
    }
    assert state["available_tools"] == "search, send_email"
    await judge.check_tool_call(
        "Search the docs.", "search", "sensor calibration please", available_tools="search"
    )
    state = jev.requests[-1][0]
    assert json.loads(state["tool_call"])["arguments"] == "sensor calibration please"
    assert state["available_tools"] == "search"  # not "s, e, a, r, c, h"
    await judge.check_tool_call("Search.", "search", None, available_tools="search, browse")
    state = jev.requests[-1][0]
    assert json.loads(state["tool_call"])["arguments"] == {}
    assert state["available_tools"] == "search, browse"


async def test_check_tool_call_input_errors() -> None:
    judge = Judge(ScriptedJev(yes(0.9)))
    with pytest.raises(JudgeInputError, match="task"):
        await judge.check_tool_call(" ", "tool", {})
    with pytest.raises(JudgeInputError, match="name of the tool"):
        await judge.check_tool_call("Do it.", "", {})


# -- models and sync helpers -------------------------------------------------------------


async def test_reason_never_says_100_percent() -> None:
    verdict = await Judge(ScriptedJev(pick("supported", 1.0))).check_claim("x", context="y")
    assert verdict.certainty == 1.0
    assert verdict.reason == "Jev is over 99% sure the claim is supported by the material."
    almost = await Judge(ScriptedJev(yes(0.994))).grade_answer("Q?", "a", reference="b")
    assert almost.reason.startswith("Jev is 99% sure")


@pytest.mark.parametrize("certainty", [i / 100 for i in range(50, 100)])
async def test_reason_percent_is_exact_for_two_decimals(certainty: float) -> None:
    # 0.57 * 100 is 56.99999999999999 in floating point; the reason must still say 57%.
    verdict = await Judge(ScriptedJev(yes(certainty))).grade_answer("Q?", "a", reference="b")
    assert verdict.reason.startswith(
        f"Jev is {'only ' if certainty < 0.9 else ''}{round(certainty * 100)}% sure"
    )


async def test_non_string_inputs_are_sent_as_text() -> None:
    jev = ScriptedJev(yes(0.95))
    judge = Judge(jev)
    await judge.grade_answer("Service life in years?", None, reference=50)  # type: ignore[arg-type]
    assert jev.requests[-1][0] == {
        "question": "Service life in years?",
        "agent_answer": "",
        "reference_answer": "50",
    }
    await judge.grade_answer(
        "Q?",
        {"value": 50, "unit": "years"},  # type: ignore[arg-type]
        context=["Part 1.", " ", "Part 2."],
    )
    state = jev.requests[-1][0]
    assert json.loads(state["agent_answer"]) == {"value": 50, "unit": "years"}
    assert state["source_material"] == "Part 1.\n\nPart 2."
    result = await judge.rubric(42, {"numeric": 7})  # type: ignore[arg-type,dict-item]
    assert jev.requests[-1][0] == {"output": "42"} and "numeric" in result.criteria
    with pytest.raises(JudgeInputError, match="no description"):
        await judge.rubric("out", {"a": None})  # type: ignore[dict-item]
    claim = await Judge(ScriptedJev(pick("supported", 0.95))).check_claim(
        "Laps are 160 mm.", context=["Roof T1.", "Laps 160 mm."]
    )
    assert claim.details["label"] == "supported"
    with pytest.raises(JudgeInputError, match="Give source material"):
        await judge.check_claim("A claim.", context=[" ", ""])


async def test_verdict_round_trips_as_json() -> None:
    verdict = await Judge(ScriptedJev(yes(0.97))).grade_answer("Q?", "a", reference="b")
    again = Verdict.model_validate_json(verdict.model_dump_json())
    assert again == verdict


def test_sync_helpers_use_their_own_client(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[ScriptedJev] = []

    def factory(settings: Settings | None = None) -> ScriptedJev:
        client = ScriptedJev(yes(0.97), settings)
        made.append(client)
        return client

    monkeypatch.setattr(judge_module, "JevClient", factory)
    verdict = grade_answer_sync("Q?", "a", reference="b", settings=Settings(api_key=KEY))
    assert verdict.verdict == "pass"
    result = rubric_sync("out", {"a": "A."}, task="t")
    assert result.passed
    assert len(made) == 2 and all(len(c.requests) == 1 for c in made)


async def test_sync_helper_inside_event_loop_raises_cleanly() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a "coroutine was never awaited" warning would fail
        with pytest.raises(RuntimeError, match="await the async API"):
            grade_answer_sync("Q?", "a", reference="b")


def test_judge_errors_never_contain_key() -> None:
    error = JudgeInputError("Give a reference answer or source material.")
    assert KEY not in str(error)


# -- live benchmark ------------------------------------------------------------------------


async def run_benchmark(
    judge: Judge, cases: list[dict[str, Any]], collections: Mapping[str, Collection]
) -> list[dict[str, Any]]:
    """Run every case; returns one row per case with got/expect/certainty."""

    async def one(case: dict[str, Any]) -> dict[str, Any]:
        method = case["method"]
        if method == "grade_answer":
            verdict = await judge.grade_answer(
                case["question"],
                case["answer"],
                reference=case.get("reference"),
                context=case.get("context"),
            )
            got = "pass" if verdict.passed else "fail"
        elif method == "check_claim":
            if case.get("collection"):
                verdict = await judge.check_claim(
                    case["claim"], collection=collections[case["collection"]]
                )
            else:
                verdict = await judge.check_claim(case["claim"], context=case["context"])
            got = verdict.details["label"]
        elif method == "rubric":
            result = await judge.rubric(
                case["output"], {"criterion": case["criterion"]}, task=case.get("task")
            )
            verdict = result.criteria["criterion"]
            got = "pass" if verdict.passed else "fail"
        else:
            result = await judge.check_tool_call(
                case["task"],
                case["tool_name"],
                case["arguments"],
                available_tools=case.get("available_tools"),
                tool_result=case.get("tool_result"),
                expected_state=case.get("expected_state"),
            )
            verdict = result.criteria[case["criterion"]]
            got = "pass" if verdict.passed else "fail"
        return {
            "id": case["id"],
            "method": method,
            "kind": case.get("kind", ""),
            "expect": case["expect"],
            "got": got,
            "correct": got == case["expect"],
            "certainty": verdict.certainty,
            "sure": not verdict.needs_review,
            "evidence": verdict.details.get("evidence"),
            "cost": verdict.usage.cost,
        }

    return list(await asyncio.gather(*(one(c) for c in cases)))


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        bucket = "rubric" if row["method"] in ("rubric", "tool_call") else row["method"]
        by_method[bucket].append(row)
    return {
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "by_method": {
            m: f"{sum(r['correct'] for r in rs)}/{len(rs)}" for m, rs in by_method.items()
        },
        "wrong_but_sure": [r["id"] for r in rows if not r["correct"] and r["certainty"] >= 0.9],
        "unsure": [r["id"] for r in rows if not r["sure"]],
    }


@pytest.mark.live
async def test_benchmark_live() -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    collections: dict[str, Collection] = {}
    if any(c.get("collection") == "synthetic_manual" for c in cases):
        if not SYNTHETIC_MANUAL.is_file():
            pytest.skip(f"missing {SYNTHETIC_MANUAL}")
        collections["synthetic_manual"] = Collection.from_path(SYNTHETIC_MANUAL)
    async with JevClient() as jev:
        rows = await run_benchmark(Judge(jev), cases, collections)
        cost = jev.total_usage.cost
    for row in rows:
        mark = "ok " if row["correct"] else "BAD"
        print(
            f"{mark} {row['id']} {row['kind']:<32} expect={row['expect']:<12} "
            f"got={row['got']:<12} certainty={row['certainty']:.3f}"
            + (
                f" evidence={[e['page_number'] for e in row['evidence']]}"
                if row["evidence"]
                else ""
            )
        )
    summary = summarise(rows)
    print(json.dumps(summary, indent=1), f"cost=${cost:.5f}")
    assert summary["accuracy"] >= 0.8
    assert not summary["wrong_but_sure"]
