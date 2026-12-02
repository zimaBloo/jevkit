"""The Jev-vs-LLM benchmark: scoring, budget, judge test, LLM client and CLI (no network)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import FAKE_KEY, SYNTHETIC_PDF, FakeJev, choose, needs_pdf, yes

from jevkit.bench import (
    CHAT_URL,
    JEV,
    MODELS_URL,
    BenchReport,
    BenchRow,
    LLMClient,
    LLMPageReply,
    SystemAnswer,
    _confidence,
    calibration,
    key_answer,
    load_bench_report,
    parse_box,
    parse_json_reply,
    question_block,
    read_llm_answer,
    run_bench,
    sample_order,
    wrong_answer,
)
from jevkit.client import Usage
from jevkit.config import Settings
from jevkit.errors import ConfigError, JevAuthError
from jevkit.evals import EvalItem, EvalSet
from jevkit.questions import Question, QuestionKind

# -- a small set on the synthetic fixture -----------------------------------------------------

CLASSES = ["Matte green", "Brushed blue", "Gloss white"]


def make_set(name: str = "mini") -> EvalSet:
    items = [
        EvalItem(id="p4/class", question=Question.choice("Which finish is used on sample K3?",
                                                         CLASSES), expect="Brushed blue",
                 level="lookup", page=4),
        EvalItem(id="p4/marker", question=Question.yesno("Does sample K3 include a blue marker?"),
                 expect="yes", level="lookup", page=4),
        EvalItem(id="p2/orange", question=Question.yesno("Is an orange marker specified here?"),
                 expect="no", level="missing", page=2),
        EvalItem(id="nopage", question=Question.yesno("Anything?"), expect="yes"),
    ]
    return EvalSet(name=name, pdf=str(SYNTHETIC_PDF), items=items)


#: What the fake Jev believes; judge questions are answered from it too.
TRUTH = {"Which finish is used on sample K3?": "Brushed blue",
         "Does sample K3 include a blue marker?": "Yes",
         "Is an orange marker specified here?": "No"}


def jev_answer(text: str, question: Question) -> dict[str, Any]:
    if question.text.startswith("Question: "):
        asked = question.text.split("\n")[0].removeprefix("Question: ")
        proposed = question.text.split("\n")[1].removeprefix("Proposed answer: ")
        return yes(0.97 if TRUTH[asked] == proposed else 0.03)
    if question.kind is QuestionKind.YESNO:
        return yes(0.98 if TRUTH[question.text] == "Yes" else 0.02)
    return choose(question, TRUTH[question.text], 0.95)


class FakeLLM:
    """An LLM client stand-in; ``answers`` maps a question text to (raw answer, confidence)."""

    reasoning = "low"

    def __init__(self, answers: dict[str, tuple[str, float | None]], cost: float = 0.01,
                 estimate: float = 0.02) -> None:
        self.answers = answers
        self.cost = cost
        self._estimate = estimate
        self.calls: list[tuple[str, int, list[str]]] = []

    async def estimate(self, model: str, text_chars: int, questions: int,
                       image: bool = True) -> float:
        return self._estimate

    async def answer_page(self, model: str, text: str, image: bytes | None,
                          items: list[EvalItem]) -> LLMPageReply:
        self.calls.append((model, len(items), [i.id for i in items]))
        replies = {i.id: self.answers[i.question.text] for i in items
                   if i.question.text in self.answers}
        return LLMPageReply(replies=replies, usage=Usage(requests=1, cost=self.cost,
                                                         seconds=2.0))


GOOD_LLM = {"Which finish is used on sample K3?": ("B", 0.95),
            "Does sample K3 include a blue marker?": ("yes", 0.9),
            "Is an orange marker specified here?": ("yes", 0.97)}  # wrong and sure


@needs_pdf
async def test_run_bench_scores_both_systems_and_judges() -> None:
    jev = FakeJev(answer=jev_answer, cost=0.0001)
    llm = FakeLLM(GOOD_LLM)
    report = await run_bench([make_set()], llms=["m/one"], client=jev, llm_client=llm,
                             max_cost=1.0)
    rows = {r.id: r for r in report.rows}
    assert set(rows) == {"mini/p4/class", "mini/p4/marker", "mini/p2/orange"}
    assert any("without a single page" in n for n in report.notes)
    assert all(r.answers[JEV].correct for r in rows.values())
    assert rows["mini/p4/class"].answers["m/one"].got == "Brushed blue"
    assert rows["mini/p4/class"].answers["m/one"].correct
    orange = rows["mini/p2/orange"].answers["m/one"]
    assert orange.got == "Yes" and not orange.correct and orange.sure
    # cost is shared out over the page's questions
    assert rows["mini/p4/class"].answers["m/one"].cost == pytest.approx(0.005)
    assert rows["mini/p2/orange"].answers["m/one"].cost == pytest.approx(0.01)

    m = report.metrics()
    assert m["systems"][JEV]["accuracy"] == 1.0
    assert m["systems"]["m/one"]["accuracy"] == pytest.approx(2 / 3)
    assert m["systems"]["m/one"]["wrong_but_sure"] == 1
    h = m["head_to_head"]["m/one"]
    assert (h["both_right"], h["only_jev_right"], h["only_llm_right"]) == (2, 1, 0)
    assert h["cost_ratio"] == pytest.approx(0.02 / 0.0002)

    # judge: key passes, wrong fails, the wrong LLM answer is caught
    judge = m["judge"]
    assert judge["key"]["accuracy"] == 1.0 and judge["wrong"]["accuracy"] == 1.0
    assert judge["llm"]["wrong_answers"] == 1 and judge["llm"]["wrong_flagged"] == 1.0
    orange_checks = {c.source: c for c in rows["mini/p2/orange"].judged}
    assert orange_checks["m/one"].verdict == "fail" and not orange_checks["m/one"].truth
    # The LLM's "Yes" is the same text as the wrong answer: one Jev question for both.
    judge_questions = [c.question.text for c in jev.calls if c.question.text.startswith(
        "Question: Is an orange")]
    assert len(judge_questions) == len(set(judge_questions)) == 2
    assert m["suspect_keys"] == []


@needs_pdf
async def test_both_systems_get_the_same_page_material() -> None:
    jev = FakeJev(answer=jev_answer)
    seen: list[tuple[str, bool]] = []

    class Spy(FakeLLM):
        async def answer_page(self, model: str, text: str, image: bytes | None,
                              items: list[EvalItem]) -> LLMPageReply:
            seen.append((text, image is not None))
            return await super().answer_page(model, text, image, items)

    await run_bench([make_set()], llms=["m/one"], client=jev, llm_client=Spy(GOOD_LLM),
                    max_cost=1.0, judge=False)
    jev_states = {c.text for c in jev.calls}
    for text, has_image in seen:
        assert has_image
        assert f"{text}\n[image]" in jev_states  # same text, plus the same page image


@needs_pdf
async def test_spending_cap_stops_llm_pages_for_every_model_together() -> None:
    jev = FakeJev(answer=jev_answer, cost=0.0)
    llm = FakeLLM(GOOD_LLM, cost=0.01, estimate=0.05)
    # Two LLMs x 0.05 estimate = 0.10 per page; Jev keeps a small allowance.
    report = await run_bench([make_set()], llms=["m/one", "m/two"], client=jev,
                             llm_client=llm, max_cost=0.11, judge=False, concurrency=1)
    answered = {model: sum(model in r.answers for r in report.rows)
                for model in ("m/one", "m/two")}
    assert answered["m/one"] == answered["m/two"] > 0
    assert len({ids[0] for _, _, ids in llm.calls}) == 1  # exactly one page
    assert any("spending cap" in n for n in report.notes)
    assert all(JEV in r.answers for r in report.rows)  # Jev still answered everything
    assert report.options["llm_pages_answered"] == 1


@needs_pdf
@pytest.mark.parametrize("cap", [0.0, 0.0001])
async def test_cap_too_small_for_one_jev_request_makes_no_paid_calls(cap: float) -> None:
    jev = FakeJev(answer=jev_answer)
    llm = FakeLLM(GOOD_LLM)
    report = await run_bench([make_set()], llms=["m/one"], client=jev, llm_client=llm,
                             max_cost=cap, concurrency=4)
    assert jev.calls == []
    assert llm.calls == []
    assert report.options["spent"] == 0
    assert report.metrics()["cost_usd"] == 0


@needs_pdf
async def test_concurrent_jev_requests_reserve_their_estimates() -> None:
    jev = FakeJev(answer=jev_answer, cost=0.0002)
    report = await run_bench([many_pages()], client=jev, max_cost=0.0002, judge=False,
                             concurrency=4)
    assert jev.total_usage.requests == 1
    assert report.options["spent"] == pytest.approx(0.0002)


@needs_pdf
@pytest.mark.parametrize("system", [JEV, "m/one"])
async def test_billed_failures_keep_cost_in_rows_and_model_metrics(system: str) -> None:
    from jevkit.errors import JevServiceError

    class FailedJev(FakeJev):
        async def ask_many(self, *args: Any) -> Any:
            error = JevServiceError("An answered batch could not be decoded.")
            error.usage = Usage(requests=1, cost=0.03)
            raise error

    class FailedLLM(FakeLLM):
        async def answer_page(self, *args: Any) -> Any:
            error = JevServiceError("The answer timed out after being sent.")
            error.maybe_billed = 1
            raise error

    jev = FailedJev() if system == JEV else FakeJev(answer=jev_answer)
    llm = FailedLLM({}, estimate=0.03)
    report = await run_bench([make_set()], client=jev, llms=[] if system == JEV else [system],
                             llm_client=llm, judge=False, max_cost=1, concurrency=1)
    rows = [r for r in report.rows if system in r.answers]
    assert rows and all(r.answers[system].error for r in rows)
    assert sum(r.answers[system].cost for r in rows) == pytest.approx(0.06)
    assert report.usage[system].cost == pytest.approx(0.06)
    assert report.metrics()["systems"][system]["cost_usd"] == pytest.approx(0.06)


@needs_pdf
async def test_llm_pages_limits_and_orders_pages_by_seed() -> None:
    sets = [make_set("a"), make_set("b")]
    jev = FakeJev(answer=jev_answer)
    llm = FakeLLM(GOOD_LLM)
    report = await run_bench(sets, llms=["m/one"], client=jev, llm_client=llm, llm_pages=2,
                             max_cost=None, judge=False, concurrency=1)
    asked_sets = {r.set for r in report.rows if "m/one" in r.answers}
    assert asked_sets == {"a", "b"}  # one page from each set in turn
    assert report.options["llm_pages_answered"] == 2


def test_sample_order_interleaves_sets_and_is_reproducible() -> None:
    from jevkit.bench import _groups

    sets = [make_set("a"), make_set("b")]
    first = [(g.set_name, g.page_number) for g in sample_order(_groups(sets, []), seed=3)]
    again = [(g.set_name, g.page_number) for g in sample_order(_groups(sets, []), seed=3)]
    assert first == again
    assert [s for s, _ in first] == ["a", "b", "a", "b"]


@needs_pdf
async def test_llm_error_is_recorded_per_question_and_jev_keeps_going() -> None:
    class Broken(FakeLLM):
        async def answer_page(self, *args: Any) -> LLMPageReply:
            raise JevAuthError("OpenRouter rejected the API key.")

    report = await run_bench([make_set()], llms=["m/one"], client=FakeJev(answer=jev_answer),
                             llm_client=Broken({}), max_cost=1.0, concurrency=1)
    # A rejected key stops the run: the first page records the error, later pages are not
    # asked at all (left for --resume) and the report says so.
    asked = [r for r in report.rows if "m/one" in r.answers]
    assert asked and all(r.answers["m/one"].error == "OpenRouter rejected the API key."
                         for r in asked)
    assert all(r.answers[JEV].correct for r in asked)
    assert len(asked) < len(report.rows)
    assert any("stopped early" in n and "--resume" in n for n in report.notes)


@needs_pdf
async def test_missing_llm_answer_is_an_error_not_a_wrong_answer() -> None:
    llm = FakeLLM({"Which finish is used on sample K3?": ("B", 0.9)})
    report = await run_bench([make_set()], llms=["m/one"], client=FakeJev(answer=jev_answer),
                             llm_client=llm, max_cost=1.0, judge=False)
    marker = next(r for r in report.rows if r.id == "mini/p4/marker")
    assert marker.answers["m/one"].error and not marker.answers["m/one"].correct


@needs_pdf
async def test_report_round_trips_through_json(tmp_path: Path) -> None:
    report = await run_bench([make_set()], llms=["m/one"], client=FakeJev(answer=jev_answer),
                             llm_client=FakeLLM(GOOD_LLM), max_cost=1.0)
    path = tmp_path / "bench.json"
    report.to_json(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["metrics"]["systems"]["m/one"]["answered"] == 3
    again = load_bench_report(path)
    assert again.metrics() == report.metrics()


async def test_run_bench_needs_an_llm_client_for_llms() -> None:
    with pytest.raises(ValueError):
        await run_bench([make_set()], llms=["m/one"], client=FakeJev())


# -- reading LLM replies -------------------------------------------------------------------

def item(kind: QuestionKind, expect: str = "yes") -> EvalItem:
    if kind is QuestionKind.CHOICE:
        return EvalItem(id="x", question=Question.choice("Class?", CLASSES), expect=expect)
    if kind is QuestionKind.LOCATE:
        return EvalItem(id="x", question=Question.locate("Find sample K3"), expect="sample K3")
    return EvalItem(id="x", question=Question.yesno("Is it?"), expect=expect)


@pytest.mark.parametrize("raw, label", [
    ("B", "Brushed blue"), ("b", "Brushed blue"), ("(B)", "Brushed blue"),
    ("B) Brushed blue", "Brushed blue"), ("brushed blue", "Brushed blue"),
    ("Z", "Z"), ("something else", "something else"),
])
def test_read_choice_answers(raw: str, label: str) -> None:
    assert read_llm_answer(item(QuestionKind.CHOICE, "Brushed blue"), raw)[0] == label


@pytest.mark.parametrize("raw, label", [("yes", "Yes"), ("Yes.", "Yes"), ("NO", "No"),
                                        ('"no"', "No"), ("maybe", "maybe"), ("", "")])
def test_read_yesno_answers(raw: str, label: str) -> None:
    assert read_llm_answer(item(QuestionKind.YESNO), raw)[0] == label


def test_choice_offers_the_not_stated_option_when_jev_gets_it() -> None:
    question = Question.choice("Class?", ["Gloss white", "Matte green"], allow_not_stated=True)
    block, ids = question_block([EvalItem(id="x", question=question, expect="Gloss white")])
    assert "C) Not stated in the material" in block
    assert list(ids) == ["q1"]


@pytest.mark.parametrize("raw, size, box", [
    ("0.1,0.2,0.3,0.4", None, (0.1, 0.2, 0.3, 0.4)),
    ("[0.3, 0.4, 0.1, 0.2]", None, (0.1, 0.2, 0.3, 0.4)),  # corners in any order
    ("10, 20, 30, 40", None, (0.1, 0.2, 0.3, 0.4)),  # percentages
    ("100,50,300,100", (1000, 500), (0.1, 0.1, 0.3, 0.2)),  # pixels of the page image
    ("0.1,0.2,0.1,0.4", None, None), ("left top", None, None),
])
def test_parse_box(raw: str, size: tuple[int, int] | None,
                   box: tuple[float, ...] | None) -> None:
    got = parse_box(raw, size)
    if box is None:
        assert got is None
    else:
        assert got is not None
        assert (got.left, got.top, got.right, got.bottom) == pytest.approx(box)


@pytest.mark.parametrize("value, expected", [
    (0.9, 0.9), (1, 1.0), (95, 0.95), ("80%", 0.8), ("0.7", 0.7), (-1, 0.0),
    (True, None), (None, None), ("high", None), (float("nan"), None), ([0.5], None),
])
def test_confidence(value: Any, expected: float | None) -> None:
    assert _confidence(value) == (pytest.approx(expected) if expected is not None else None)


@pytest.mark.parametrize("text", [
    '{"answers": []}', '```json\n{"answers": []}\n```', 'Here you go: {"answers": []} done',
])
def test_parse_json_reply(text: str) -> None:
    assert parse_json_reply(text) == {"answers": []}


def test_wrong_and_key_answers() -> None:
    choice = item(QuestionKind.CHOICE, "Gloss white")
    assert key_answer(choice) == "Gloss white"
    wrong = wrong_answer(choice)
    assert wrong in CLASSES and wrong != "Gloss white"
    assert wrong_answer(choice) == wrong  # deterministic
    assert wrong_answer(item(QuestionKind.YESNO, "yes")) == "No"
    assert key_answer(item(QuestionKind.YESNO, "no")) == "No"
    assert wrong_answer(item(QuestionKind.LOCATE)) is None


def test_calibration_numbers() -> None:
    perfect = [(1.0, True)] * 4
    assert calibration(perfect)["ece"] == 0.0 and calibration(perfect)["brier"] == 0.0
    over = [(0.9, False), (0.9, True)]  # says 90%, is right half the time
    result = calibration(over)
    assert result["ece"] == pytest.approx(0.4)
    assert result["brier"] == pytest.approx((0.81 + 0.01) / 2)
    assert calibration([])["ece"] is None


def test_suspect_keys_need_two_systems_agreeing_against_the_key() -> None:
    def row(jev: str, llm: str) -> BenchRow:
        return BenchRow(id="s/q", set="s", doc="d.pdf", page=1, kind="yesno", level="l",
                        question="Q?", expect="yes",
                        answers={JEV: SystemAnswer(got=jev, correct=jev == "Yes"),
                                 "m": SystemAnswer(got=llm, correct=llm == "Yes")})

    def suspects(*rows: BenchRow) -> list[Any]:
        report = BenchReport(started=0, seconds=0, jev_model="j", llms=["m"], rows=list(rows))
        return report.metrics()["suspect_keys"]

    assert len(suspects(row("No", "No"))) == 1
    assert suspects(row("No", "maybe")) == []
    assert suspects(row("Yes", "No")) == []


# -- LLM client over HTTP --------------------------------------------------------------------

def mock_client(handler: Callable[[httpx.Request], httpx.Response]) -> LLMClient:
    settings = Settings(api_key=FAKE_KEY, max_retries=2)
    return LLMClient(settings, http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def chat_reply(content: str, cost: float = 0.004) -> httpx.Response:
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 1800, "completion_tokens": 40, "cost": cost}})


ITEMS = [EvalItem(id="a", question=Question.choice("Class?", CLASSES), expect="Gloss white"),
         EvalItem(id="b", question=Question.yesno("Is it?"), expect="yes")]


async def test_llm_client_sends_page_and_parses_answers() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == CHAT_URL
        assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
        bodies.append(json.loads(request.content))
        return chat_reply('{"answers": [{"id": "q1", "answer": "C", "confidence": 0.8},'
                          ' {"id": "Q2", "answer": "yes", "confidence": "90%"},'
                          ' {"id": "q9", "answer": "x", "confidence": 1}]}')

    async with mock_client(handler) as llm:
        reply = await llm.answer_page("m/one", "PAGE TEXT", b"\x89PNG fake", ITEMS)
    assert reply.replies == {"a": ("C", 0.8), "b": ("yes", 0.9)}
    assert reply.usage.cost == 0.004 and reply.usage.input_tokens == 1800
    body = bodies[0]
    assert body["model"] == "m/one" and body["reasoning"] == {"effort": "low"}
    assert body["response_format"]["type"] == "json_schema"
    content = body["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "PAGE TEXT"}
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "q1 [choice] Class?" in content[2]["text"] and "C) Gloss white" in content[2]["text"]


async def test_llm_client_retries_rate_limits() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return chat_reply('{"answers": []}')

    async with mock_client(handler) as llm:
        reply = await llm.answer_page("m/one", "T", None, ITEMS)
    assert len(calls) == 2 and reply.replies == {}


async def test_llm_client_drops_the_schema_when_a_model_refuses_it() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {
                "message": "response_format json_schema is not supported"}})
        return chat_reply('```json\n{"answers": [{"id": "q2", "answer": "no", '
                          '"confidence": 0.6}]}\n```')

    async with mock_client(handler) as llm:
        reply = await llm.answer_page("m/one", "T", None, ITEMS)
        await llm.answer_page("m/one", "T", None, ITEMS)
    assert reply.replies == {"b": ("no", 0.6)}
    assert ["response_format" in b for b in bodies] == [True, False, False]


async def test_llm_client_reports_a_rejected_key_without_retrying() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"error": {"message": f"bad key {FAKE_KEY}"}})

    async with mock_client(handler) as llm:
        with pytest.raises(JevAuthError):
            await llm.answer_page("m/one", "T", None, ITEMS)
    assert len(calls) == 1


async def test_llm_client_never_sends_the_key_elsewhere(monkeypatch: pytest.MonkeyPatch
                                                        ) -> None:
    import jevkit.bench as bench

    monkeypatch.setattr(bench, "CHAT_URL", "https://evil.example/v1/chat")
    async with mock_client(lambda r: chat_reply("{}")) as llm:
        with pytest.raises(ConfigError):
            await llm.answer_page("m/one", "T", None, ITEMS)


async def test_prices_and_estimates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == MODELS_URL
        return httpx.Response(200, json={"data": [
            {"id": "m/cheap", "pricing": {"prompt": "0.000001", "completion": "0.000004"}},
            {"id": "m/router", "pricing": {"prompt": "-1", "completion": "-1"}}]})

    async with mock_client(handler) as llm:
        prices = await llm.prices()
        assert prices == {"m/cheap": (1e-6, 4e-6)}
        cheap = await llm.estimate("m/cheap", 3000, 5)
        unknown = await llm.estimate("m/unknown", 3000, 5)
    assert 0 < cheap < unknown  # unknown models are assumed expensive


# -- CLI ---------------------------------------------------------------------------------------

@needs_pdf
def test_cli_bench_runs_with_fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    import jevkit.bench as bench
    import jevkit.cli as cli

    dataset = tmp_path / "mini.json"
    dataset.write_text(json.dumps({"pdf": str(SYNTHETIC_PDF), "questions": [
        {"id": "class", "kind": "choice", "text": "Which finish is used on sample K3?",
         "options": CLASSES, "expect": "Brushed blue", "page": 4},
        {"id": "marker", "kind": "yesno", "text": "Does sample K3 include a blue marker?",
         "expect": "yes", "page": 4}]}), encoding="utf-8")

    class CliJev(FakeJev):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings, answer=jev_answer)

        async def __aenter__(self) -> CliJev:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    class CliLLM(FakeLLM):
        def __init__(self, settings: Settings, reasoning: str | None) -> None:
            super().__init__(GOOD_LLM)

        async def __aenter__(self) -> CliLLM:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

    async def no_key_info(settings: Settings) -> dict[str, Any]:
        return {"remaining": 0.2}

    monkeypatch.setattr(cli, "JevClient", CliJev)
    monkeypatch.setattr(bench, "LLMClient", CliLLM)
    monkeypatch.setattr(cli, "_key_info", no_key_info)
    out_file = tmp_path / "report.json"
    code = cli.main(["bench", str(dataset), "--llm", "m/one", "--max-cost", "5",
                     "--out", str(out_file)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "capping spending at $0.19" in captured.err
    assert "Jev vs one on the same 2 questions" in captured.out
    assert json.loads(out_file.read_text(encoding="utf-8"))["options"]["max_cost"] == \
        pytest.approx(0.19)


def test_cli_bench_rejects_a_set_without_its_pdf(tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    from jevkit.cli import main

    dataset = tmp_path / "s.json"
    dataset.write_text(json.dumps({"pdf": "missing.pdf", "questions": []}), encoding="utf-8")
    assert main(["bench", str(dataset)]) == 1
    assert "does not exist" in capsys.readouterr().err


# -- HTML report --------------------------------------------------------------------------------

@needs_pdf
async def test_html_report_is_self_contained_and_escapes_questions() -> None:
    from jevkit.bench_report import render_html

    evil = EvalSet(name="evil", pdf=str(SYNTHETIC_PDF), items=[
        EvalItem(id="x", question=Question.yesno("Is <script>alert(1)</script> here?"),
                 expect="no", page=2)])

    def answer(text: str, question: Question) -> dict[str, Any]:
        return yes(0.02 if not question.text.startswith("Question: ") else 0.5)

    report = await run_bench([evil], llms=["m/one"], client=FakeJev(answer=answer),
                             llm_client=FakeLLM({evil.items[0].question.text: ("yes", 0.99)}),
                             max_cost=1.0)
    page = render_html(report)
    assert page.startswith("<!doctype html>") and "<title>Jev Drawing Benchmark</title>" in page
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "http://" not in page and "https://" not in page  # nothing loaded from anywhere
    assert 'prefers-color-scheme: dark' in page and ':root[data-theme="dark"]' in page
    assert "Jev vs" in page or "vs&nbsp;" in page
    fragment = render_html(report, fragment=True)
    assert fragment.startswith("<title>") and "<body" not in fragment and "<html" not in fragment


def test_html_report_for_a_jev_only_run() -> None:
    from jevkit.bench_report import render_html

    row = BenchRow(id="s/q", set="s", doc="d.pdf", page=1, kind="yesno", level="lookup",
                   question="Q?", expect="yes",
                   answers={JEV: SystemAnswer(got="Yes", correct=True, confidence=0.99,
                                              sure=True)})
    report = BenchReport(started=0, seconds=1, jev_model="j", llms=[], rows=[row])
    page = render_html(report)
    assert "Head to head" not in page and "100.0%" in page


# -- spending cap that waits, and continuing a run ----------------------------------------------

@needs_pdf
async def test_cap_waits_for_requests_in_flight_instead_of_stopping() -> None:
    llm = FakeLLM(GOOD_LLM, cost=0.01, estimate=0.05)
    # 0.10 reserved per page (two models); only one page fits at a time, but the actual
    # cost is 0.02 per page, so after the first settles a second one fits.
    report = await run_bench([make_set()], llms=["m/one", "m/two"],
                             client=FakeJev(answer=jev_answer, cost=0.0), llm_client=llm,
                             max_cost=0.13, judge=False, concurrency=2)
    assert report.options["llm_pages_answered"] == 2
    assert report.options["spent"] <= 0.13


@needs_pdf
async def test_resume_asks_only_what_is_missing() -> None:
    first_llm = FakeLLM(GOOD_LLM, cost=0.01, estimate=0.05)
    first = await run_bench([make_set()], llms=["m/one", "m/two"],
                            client=FakeJev(answer=jev_answer, cost=0.001), llm_client=first_llm,
                            max_cost=0.11, concurrency=1)
    assert first.options["llm_pages_answered"] == 1
    first_pages = {ids[0] for _, _, ids in first_llm.calls}

    jev = FakeJev(answer=jev_answer, cost=0.001)
    llm = FakeLLM(GOOD_LLM, cost=0.01, estimate=0.05)
    second = await run_bench([make_set()], llms=["m/one", "m/two"], client=jev,
                             llm_client=llm, max_cost=1.0, concurrency=1, previous=first)
    assert second.options["llm_pages_answered"] == 2
    assert not first_pages & {ids[0] for _, _, ids in llm.calls}  # no page asked twice
    assert not [c for c in jev.calls if not c.question.text.startswith("Question: ")]  # Jev kept
    for row in second.rows:
        sources = [c.source for c in row.judged]
        assert len(sources) == len(set(sources))  # nothing graded twice
        assert {"key", "wrong", "m/one", "m/two"} <= set(sources)
    total_llm = sum(c for c in (0.01 * len(first_llm.calls), 0.01 * len(llm.calls)))
    assert second.usage["m/one"].cost + second.usage["m/two"].cost == pytest.approx(total_llm)
    assert second.options["spent"] == pytest.approx(
        first.options["spent"] + 0.01 * len(llm.calls) + jev.total_usage.cost)
    assert second.started == first.started
    assert any("Continued from a run" in n for n in second.notes)


@needs_pdf
async def test_resume_drops_answers_when_the_key_changed() -> None:
    first = await run_bench([make_set()], client=FakeJev(answer=jev_answer), judge=False)
    changed = make_set()
    changed.items[1] = changed.items[1].model_copy(update={"expect": "no"})
    jev = FakeJev(answer=jev_answer)
    second = await run_bench([changed], client=jev, judge=False, previous=first)
    marker = next(r for r in second.rows if r.id == "mini/p4/marker")
    assert not marker.answers[JEV].correct  # re-asked and scored against the new key
    assert any(c.text for c in jev.calls)


@needs_pdf
@pytest.mark.parametrize("change", ["question", "options", "page", "append", "text_only",
                                    "document", "model"])
async def test_resume_checks_material_prompt_and_model_fingerprint(
        change: str, tmp_path: Path) -> None:
    source = tmp_path / "sample.pdf"
    source.write_bytes(SYNTHETIC_PDF.read_bytes())
    evalset = make_set().model_copy(update={"pdf": str(source)})
    first = await run_bench([evalset], client=FakeJev(answer=jev_answer), judge=False)
    original = evalset.items[0]
    changed = original.model_copy(deep=True)
    settings = Settings()
    if change == "question":
        changed.question = Question.choice("Which finish is used on the other sample?", CLASSES)
    elif change == "options":
        changed.question = Question.choice(original.question.text, list(reversed(CLASSES)))
    elif change == "page":
        changed.page = 3
    elif change == "append":
        changed.append = "Synthetic revision note: check the latest sample."
    elif change == "text_only":
        changed.text_only = True
    elif change == "document":
        source.write_bytes(source.read_bytes() + b"\n% synthetic revision\n")
    else:
        settings = Settings(model="typesafe/synthetic-other-version")
    evalset.items[0] = changed
    jev = FakeJev(settings, answer=lambda text, q: (
        yes(0.98) if q.kind is QuestionKind.YESNO else choose(q, q.options[0], 0.98)))
    second = await run_bench([evalset], client=jev, judge=False, previous=first)
    before = next(r for r in first.rows if r.id == "mini/p4/class")
    after = next(r for r in second.rows if r.id == before.id)
    assert before.input_fingerprint != after.input_fingerprint
    assert jev.calls
    assert any(c.question.text == changed.question.text for c in jev.calls)


@needs_pdf
async def test_resume_reasks_legacy_rows_without_input_fingerprints() -> None:
    first = await run_bench([make_set()], client=FakeJev(answer=jev_answer), judge=False)
    for row in first.rows:
        row.input_fingerprint = None
    jev = FakeJev(answer=jev_answer)
    await run_bench([make_set()], client=jev, judge=False, previous=first)
    assert jev.total_usage.requests == 2


def test_key_file_with_two_keys_uses_the_last(tmp_path: Path) -> None:
    from jevkit.config import _key_from_file

    old, new = "sk-or-v1-" + "a" * 40, "sk-or-v1-" + "b" * 40
    path = tmp_path / "k.txt"
    path.write_text(f"{old}\nnew one:\n{new}\n", encoding="utf-8")
    assert _key_from_file(path) == new


# -- regression tests for the code review ------------------------------------------------------

class PerModelLLM(FakeLLM):
    """Different estimates per model (as in real runs, from different prices)."""

    def __init__(self, estimates: dict[str, float], cost: float) -> None:
        super().__init__(GOOD_LLM, cost=cost)
        self.estimates = estimates

    async def estimate(self, model: str, text_chars: int, questions: int,
                       image: bool = True) -> float:
        return self.estimates[model]


def many_pages(n: int = 8) -> EvalSet:
    items = [EvalItem(id=f"p{page}/q", question=Question.yesno(
        "Does sample K3 include a blue marker?"),
                      expect="yes", page=page) for page in range(1, n + 1)]
    return EvalSet(name="many", pdf=str(SYNTHETIC_PDF), items=items)


@pytest.mark.parametrize("concurrency", [1, 4])
@needs_pdf
async def test_cap_never_hangs_with_unequal_estimates(concurrency: int) -> None:
    import asyncio

    llm = PerModelLLM({"m/a": 0.1, "m/b": 0.2}, cost=0.05)
    report = await asyncio.wait_for(run_bench(
        [many_pages()], llms=["m/a", "m/b"], client=FakeJev(answer=jev_answer, cost=0.0),
        llm_client=llm, max_cost=0.5, judge=False, concurrency=concurrency), timeout=10)
    assert any("spending cap stopped" in n for n in report.notes)
    assert 0 < report.options["llm_pages_answered"] < 8


@needs_pdf
async def test_jev_stops_when_an_llm_has_exhausted_the_cap() -> None:
    llm = FakeLLM(GOOD_LLM, cost=0.06, estimate=0.02)  # three times the estimate
    report = await run_bench([many_pages()], llms=["m/a", "m/b"],
                             client=FakeJev(answer=jev_answer, cost=0.0001), llm_client=llm,
                             max_cost=0.10, concurrency=1)
    # Actual cost can exceed an estimate, but it never permits another paid request.
    assert any(r.answers[JEV].error for r in report.rows)
    assert report.usage["m/a"].requests == report.usage["m/b"].requests == 1
    assert report.usage[JEV].requests == 1


@needs_pdf
async def test_a_broken_reply_from_one_model_keeps_the_others() -> None:
    class Quotes(FakeLLM):
        async def answer_page(self, model: str, text: str, image: bytes | None,
                              items: list[EvalItem]) -> LLMPageReply:
            reply = await super().answer_page(model, text, image, items)
            if model == "m/a":
                reply.replies = {i.id: ('"', 0.5) for i in items}
            return reply

    report = await run_bench([make_set()], llms=["m/a", "m/b"],
                             client=FakeJev(answer=jev_answer), llm_client=Quotes(GOOD_LLM),
                             max_cost=1.0)
    assert report.usage["m/b"].cost == pytest.approx(0.01 * 2)  # both pages paid and kept
    assert all("m/b" in r.answers and r.answers["m/b"].error is None for r in report.rows)
    assert not any("failed" in n for n in report.notes)


def test_quote_only_yesno_answer_does_not_crash() -> None:
    for raw in ('"', "''", '" "', "**Yes**"):
        read_llm_answer(item(QuestionKind.YESNO), raw)  # must not raise
    assert read_llm_answer(item(QuestionKind.YESNO), "**Yes**")[0] == "Yes"
    assert read_llm_answer(item(QuestionKind.YESNO), '"')[0] == '"'


@pytest.mark.parametrize("raw, label", [
    ("**B**", "Brushed blue"), ("Answer: B", "Brushed blue"),
    ("Option Gloss white", "Gloss white"), ("`Gloss white`", "Gloss white"),
])
def test_choice_answers_with_markdown_and_prefixes(raw: str, label: str) -> None:
    assert read_llm_answer(item(QuestionKind.CHOICE, label), raw)[0] == label


def test_parse_box_units() -> None:
    def tup(b: Any) -> tuple[float, ...]:
        return (b.left, b.top, b.right, b.bottom)

    assert tup(parse_box("10%, 20%, 30%, 40%", (1000, 500))) == pytest.approx(
        (0.1, 0.2, 0.3, 0.4))
    assert tup(parse_box("0.1, 0.2, 1.02, 0.4")) == pytest.approx((0.1, 0.2, 1.0, 0.4))
    assert parse_box("100, 50, 3000, 100", (1000, 500)) is None  # pixels outside the image


def test_json_reply_after_a_non_json_fence() -> None:
    text = '```\nnot json\n```\nThen: ```json\n{"answers": [{"id": "q1"}]}\n```'
    assert parse_json_reply(text) == {"answers": [{"id": "q1"}]}


def test_wilson_interval() -> None:
    from jevkit.bench import wilson

    low, high = wilson(90, 100) or (0, 0)
    assert low == pytest.approx(0.826, abs=0.002) and high == pytest.approx(0.945, abs=0.002)
    assert wilson(0, 0) is None


def test_locate_misses_are_not_suspect_keys_or_agreement() -> None:
    def ans(box: dict[str, float]) -> SystemAnswer:
        return SystemAnswer(got="Found", correct=False, detail={"box": box})

    row = BenchRow(id="s/q", set="s", doc="d.pdf", page=1, kind="locate", level="l",
                   question="Find X", expect="X",
                   answers={JEV: ans({"left": .1, "top": .1, "right": .2, "bottom": .15}),
                            "m": ans({"left": .7, "top": .8, "right": .9, "bottom": .85})})
    report = BenchReport(started=0, seconds=0, jev_model="j", llms=["m"], rows=[row])
    m = report.metrics()
    assert m["suspect_keys"] == [] and m["head_to_head"]["m"]["agreement"] == 0.0


def test_judge_disagreements_and_stability() -> None:
    from jevkit.bench import JudgeCheck

    row = BenchRow(id="s/q", set="s", doc="d.pdf", page=1, kind="yesno", level="l",
                   question="Q?", expect="yes", judged=[
                       JudgeCheck(source="key", answer="Yes", truth=True, p_pass=0.03,
                                  verdict="fail"),
                       JudgeCheck(source="m", answer="Yes", truth=True, p_pass=0.95,
                                  verdict="pass")])
    m = BenchReport(started=0, seconds=0, jev_model="j", llms=["m"], rows=[row]).metrics()
    assert [d["source"] for d in m["judge_disagreements"]] == ["key"]
    assert m["judge_stability"]["pairs"] == 1 and m["judge_stability"]["consistent"] == 0.0


@needs_pdf
async def test_repeats_are_separate_systems_and_resume_numbers_on() -> None:
    llm = FakeLLM(GOOD_LLM)
    first = await run_bench([make_set()], llms=["m/x"], client=FakeJev(answer=jev_answer),
                            llm_client=llm, repeats=2, judge=False)
    assert first.llms == ["m/x", "m/x#2"]
    assert {model for model, _, _ in llm.calls} == {"m/x"}  # the API id has no suffix
    assert first.metrics()["repeats"]["m/x"]["runs"] == 2
    again = await run_bench([make_set()], llms=["m/x"], client=FakeJev(answer=jev_answer),
                            llm_client=FakeLLM(GOOD_LLM), repeats=2, judge=False,
                            previous=first)
    assert again.llms == ["m/x", "m/x#2", "m/x#3", "m/x#4"]


async def test_duplicate_set_names_are_refused() -> None:
    with pytest.raises(ValueError, match="same name"):
        await run_bench([make_set("a"), make_set("a")], client=FakeJev())


async def test_timeout_is_not_retried_and_counts_as_maybe_billed() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    async with mock_client(handler) as llm:
        with pytest.raises(Exception) as caught:
            await llm.answer_page("m/one", "T", None, ITEMS)
    assert len(calls) == 1 and getattr(caught.value, "maybe_billed", 0) == 1


async def test_connection_failure_is_retried() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("down", request=request)
        return chat_reply('{"answers": []}')

    async with mock_client(handler) as llm:
        await llm.answer_page("m/one", "T", None, ITEMS)
    assert len(calls) == 2


async def test_missing_cost_is_worked_out_from_tokens() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == MODELS_URL:
            return httpx.Response(200, json={"data": [
                {"id": "m/one", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}],
                                         "usage": {"prompt_tokens": 1000,
                                                   "completion_tokens": 100}})

    async with mock_client(handler) as llm:
        reply = await llm.answer_page("m/one", "T", None, ITEMS)
    assert reply.estimated_cost and reply.usage.cost == pytest.approx(0.0012)


async def test_truncated_reply_keeps_the_complete_answers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "length",
            "message": {"content": '{"answers": [{"id": "q1", "answer": "C", "confidence": 0.8},'
                                   ' {"id": "q2", "ans'}}], "usage": {"cost": 0.001}})

    async with mock_client(handler) as llm:
        reply = await llm.answer_page("m/one", "T", None, ITEMS)
    assert reply.truncated and reply.replies == {"a": ("C", 0.8)}


async def test_failed_price_lookup_is_not_cached() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(500)
        return httpx.Response(200, json={"data": [
            {"id": "m/one", "pricing": {"prompt": "0.000001", "completion": None}},
            {"id": "m/two", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]})

    async with mock_client(handler) as llm:
        assert await llm.prices() == {}
        prices = await llm.prices()
        assert prices == {"m/two": (1e-6, 2e-6)}  # m/one has no completion price: unknown
        assert await llm.price("m/two:free") == (1e-6, 2e-6)


async def test_any_400_with_a_schema_retries_once_without_it() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "Provider returned error"}})
        return chat_reply('{"answers": []}')

    async with mock_client(handler) as llm:
        await llm.answer_page("m/one", "T", None, ITEMS)
    assert ["response_format" in b for b in bodies] == [True, False]


def test_403_is_not_reported_as_a_bad_key() -> None:
    from jevkit.bench import _chat_error

    error = _chat_error(httpx.Response(403, json={"error": {"message": "region blocked"}}))
    assert "region blocked" in error.message and not isinstance(error, JevAuthError)


def test_unexpected_errors_never_carry_the_key() -> None:
    from jevkit.bench import safe_error

    assert FAKE_KEY not in safe_error(RuntimeError(f"boom {FAKE_KEY}"))


async def test_rate_limits_are_retried_patiently(monkeypatch: pytest.MonkeyPatch) -> None:
    import jevkit.bench as bench

    sleeps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(bench.asyncio, "sleep", no_sleep)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) <= 5:  # more 429s than max_retries allows for other failures
            return httpx.Response(429, headers={"retry-after": "2"},
                                  json={"error": {"message": "slow down"}})
        return chat_reply('{"answers": []}')

    async with mock_client(handler) as llm:
        await llm.answer_page("m/one", "T", None, ITEMS)
    assert len(calls) == 6 and sleeps == [2.0] * 5


def test_judge_eval_metrics_and_judge_first_page() -> None:
    from jevkit.bench import JudgeCheck, auroc
    from jevkit.bench_report import render_html

    def check(source: str, truth: bool, p: float) -> JudgeCheck:
        verdict = "pass" if p >= 0.9 else "fail" if p <= 0.1 else "unsure"
        return JudgeCheck(source=source, answer="x", truth=truth, p_pass=p, verdict=verdict)

    rows = [BenchRow(id=f"s/q{i}", set="s", doc="d.pdf", page=1, kind="yesno", level="l",
                     question="Q?", expect="yes", judged=[check("m/a", truth, p),
                                                          check("m/a#2", truth, p)])
            for i, (truth, p) in enumerate([(True, 0.95), (True, 0.97), (False, 0.05),
                                            (True, 0.6), (False, 0.4)])]
    report = BenchReport(started=0, seconds=0, jev_model="j", llms=["m/a", "m/a#2"], rows=rows)
    ev = report.metrics()["judge_eval"]
    model = ev["models"]["m/a"]  # both runs grouped under the model
    assert model["n"] == 10 and model["true_accuracy"] == 0.6
    assert model["estimated_accuracy"] == 0.6 and model["auroc"] == 1.0
    assert ev["filter"] == {"n": 10, "wrong": 4, "accepted": 4, "accepted_wrong": 0,
                            "review": 4, "review_wrong": 2, "rejected": 2, "rejected_right": 0}
    assert auroc([0.9, 0.1], [True, False]) == 1.0 and auroc([0.5], [True]) is None
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    page = render_html(report, judge_first=True, title="Judge", heading="Judge")
    assert page.index("yes/no probability as an evaluator") < page.index("Secondary")
