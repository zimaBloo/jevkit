"""JevClient (HTTP mocked with respx) and settings / API-key resolution."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from conftest import FAKE_KEY

import jevkit.client as client_module
import jevkit.config as config_module
from jevkit import (
    JevAuthError,
    JevClient,
    JevQuotaError,
    JevRateLimitError,
    JevRequestError,
    JevServiceError,
    Question,
    Settings,
    Usage,
    image_part,
    run_sync,
    text_part,
)
from jevkit.config import (
    DEFAULT_DECISIONS_URL,
    DEFAULT_KEY_INFO_URL,
    DEFAULT_MODEL,
    find_api_key,
    is_openrouter_url,
    resolve_api_key,
)
from jevkit.errors import ConfigError

URL = "https://openrouter.ai/api/alpha/decisions"
KEY_URL = "https://openrouter.ai/api/v1/key"
OTHER_KEY = "sk-or-v1-other111111111111111111111111111111111111111111111111111"


def ok(answers: dict[str, Any], *, cost: float = 0.00002, model: str = "typesafe/jev-test",
       request_id: str = "gen-1") -> httpx.Response:
    return httpx.Response(200, json={
        "id": request_id, "model": model, "answers": answers,
        "usage": {"input_tokens": 120, "output_tokens": 3, "cost": cost}})


def zod_error(path: list[str], message: str = "Invalid input") -> httpx.Response:
    issues = json.dumps([{"path": path, "message": message}])
    return httpx.Response(400, json={"error": {"message": issues, "code": 400}})


def body_of(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content)


@pytest.fixture
def settings() -> Settings:
    return Settings(max_retries=3)


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Make retry back-off instant; returns the delays the client asked for."""
    delays: list[float] = []

    async def fake_sleep(seconds: float, *args: Any, **kwargs: Any) -> None:
        delays.append(seconds)

    monkeypatch.setattr(client_module.asyncio, "sleep", fake_sleep)
    return delays


YESNO = Question.yesno("Is the door open?")


# -- success --------------------------------------------------------------------

@respx.mock
async def test_decide_parses_answers_usage_and_model(settings: Settings) -> None:
    route = respx.post(URL).mock(return_value=ok({"q": {"noul": 0.97}}))
    async with JevClient(settings) as jev:
        decision = await jev.decide("The door is open.", {"q": YESNO.to_payload()})
    assert decision.model == "typesafe/jev-test"
    assert decision.request_id == "gen-1"
    assert decision.answers == {"q": {"noul": 0.97}}
    assert decision.usage.requests == 1
    assert decision.usage.input_tokens == 120
    assert decision.usage.output_tokens == 3
    assert decision.usage.cost == pytest.approx(0.00002)
    assert decision.usage.seconds >= 0
    sent = body_of(route.calls.last.request)
    assert sent == {"model": DEFAULT_MODEL, "state": "The door is open.",
                    "questions": {"q": {"type": "noul", "instructions": "Is the door open?"}}}


@respx.mock
async def test_ask_returns_typed_answer_and_accumulates_total_usage(settings: Settings) -> None:
    respx.post(URL).mock(return_value=ok({"q": {"noul": 0.97}}, cost=0.001))
    async with JevClient(settings) as jev:
        answer, usage = await jev.ask("The door is open.", YESNO)
        await jev.ask("The door is open.", YESNO)
        assert answer.label == "Yes"
        assert answer.p_yes == pytest.approx(0.97)
        assert answer.sure is True
        assert usage.requests == 1
        assert jev.total_usage.requests == 2
        assert jev.total_usage.cost == pytest.approx(0.002)


@respx.mock
async def test_missing_model_and_usage_fall_back_to_defaults(settings: Settings) -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={"answers": {"q": {"noul": 1}}}))
    async with JevClient(settings) as jev:
        decision = await jev.decide("x", {"q": YESNO.to_payload()})
    assert decision.model == settings.model
    assert decision.usage == Usage(requests=1, seconds=decision.usage.seconds)
    assert decision.request_id is None


@respx.mock
async def test_malformed_usage_fields_do_not_crash(settings: Settings) -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={
        "answers": {"q": {"noul": 0.1}},
        "usage": {"input_tokens": "many", "output_tokens": None, "cost": "NaN"}}))
    async with JevClient(settings) as jev:
        decision = await jev.decide("x", {"q": YESNO.to_payload()})
    assert decision.usage.input_tokens == 0
    assert decision.usage.output_tokens == 0
    assert decision.usage.cost == 0.0
    assert not math.isnan(jev.total_usage.cost)


@respx.mock
async def test_mixed_state_with_image_is_sent_as_content_parts(settings: Settings) -> None:
    route = respx.post(URL).mock(return_value=ok({"q": {"noul": 0.2}}))
    state = [text_part("Page 1"), image_part(b"\x89PNG fake", "image/png")]
    async with JevClient(settings) as jev:
        await jev.ask(state, YESNO)
    sent = body_of(route.calls.last.request)["state"]
    assert sent[0] == {"type": "text", "text": "Page 1"}
    url = sent[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == b"\x89PNG fake"


# -- retries --------------------------------------------------------------------

@respx.mock
@pytest.mark.parametrize("status", [429, 503, 502, 500])
async def test_retries_transient_errors_then_succeeds(settings: Settings, no_sleep: list[float],
                                                      status: int) -> None:
    route = respx.post(URL).mock(side_effect=[
        httpx.Response(status, json={"error": {"message": "busy"}}),
        httpx.Response(status, json={"error": {"message": "busy"}}),
        ok({"q": {"noul": 0.9}}),
    ])
    async with JevClient(settings) as jev:
        answer, usage = await jev.ask("x", YESNO)
    assert answer.label == "Yes"
    assert route.call_count == 3
    assert usage.requests == jev.total_usage.requests == 3
    assert len(no_sleep) == 2
    # exponential back-off with +-20 % jitter: ~0.5 s, then ~1 s
    assert 0.4 <= no_sleep[0] <= 0.6
    assert 0.8 <= no_sleep[1] <= 1.2


@respx.mock
async def test_network_error_is_retried(settings: Settings, no_sleep: list[float]) -> None:
    route = respx.post(URL).mock(side_effect=[httpx.ConnectError("boom"),
                                              httpx.ReadTimeout("slow"),
                                              ok({"q": {"noul": 0.1}})])
    async with JevClient(settings) as jev:
        answer, usage = await jev.ask("x", YESNO)
    assert answer.label == "No"
    assert route.call_count == 3
    assert usage.requests == jev.total_usage.requests == 3


@respx.mock
async def test_retry_aggregates_reported_cost_and_tokens_before_success(
        no_sleep: list[float]) -> None:
    route = respx.post(URL).mock(side_effect=[
        httpx.Response(500, json={"error": {"message": "Synthetic upstream failure"},
                                  "usage": {"input_tokens": 40, "output_tokens": 2,
                                            "cost": 0.004}}),
        ok({"q": {"noul": 0.99}}, cost=0.006),
    ])
    async with JevClient(Settings(max_retries=1)) as jev:
        answer, usage = await jev.ask("Synthetic sample", YESNO)
    assert answer.label == "Yes"
    assert route.call_count == usage.requests == 2
    assert usage.input_tokens == 160
    assert usage.output_tokens == 5
    assert usage.cost == pytest.approx(0.01)
    assert jev.total_usage == usage
    assert len(no_sleep) == 1


@respx.mock
@pytest.mark.parametrize("terminal_status", [400, 500])
async def test_terminal_retry_error_keeps_usage_from_all_attempts(
        terminal_status: int, no_sleep: list[float]) -> None:
    route = respx.post(URL).mock(side_effect=[
        httpx.Response(500, json={"error": {"message": "First synthetic failure"},
                                  "usage": {"input_tokens": 40, "output_tokens": 2,
                                            "cost": 0.004}}),
        httpx.Response(terminal_status, json={"error": {"message": "Final synthetic failure"},
                                              "usage": {"input_tokens": 60,
                                                        "output_tokens": 3, "cost": 0.006}}),
    ])
    expected_error = JevRequestError if terminal_status == 400 else JevServiceError
    async with JevClient(Settings(max_retries=1)) as jev:
        with pytest.raises(expected_error) as info:
            await jev.ask("Synthetic sample", YESNO)
    assert route.call_count == info.value.usage.requests == 2
    assert info.value.status == terminal_status
    assert info.value.usage.input_tokens == 100
    assert info.value.usage.output_tokens == 5
    assert info.value.usage.cost == pytest.approx(0.01)
    assert jev.total_usage == info.value.usage
    assert len(no_sleep) == 1


@respx.mock
async def test_invalid_answer_payload_keeps_its_reported_billed_usage() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={
        "answers": None,
        "usage": {"input_tokens": 40, "output_tokens": 2, "cost": 0.004},
    }))
    async with JevClient(Settings(max_retries=0)) as jev:
        with pytest.raises(JevServiceError) as info:
            await jev.ask("Synthetic sample", YESNO)
    assert info.value.usage.requests == 1
    assert info.value.usage.input_tokens == 40
    assert info.value.usage.cost == pytest.approx(0.004)
    assert jev.total_usage == info.value.usage


@respx.mock
async def test_rate_limit_that_never_ends_raises_rate_limit_error(
        settings: Settings, no_sleep: list[float]) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(429, json={"error": {}}))
    async with JevClient(settings) as jev:
        with pytest.raises(JevRateLimitError) as info:
            await jev.ask("x", YESNO)
    assert route.call_count == settings.max_retries + 1
    assert len(no_sleep) == settings.max_retries
    assert info.value.status == 429
    assert all(d <= 8.0 * 1.2 for d in no_sleep)


@respx.mock
async def test_server_error_after_retries_is_service_error(no_sleep: list[float]) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(
        503, json={"error": {"message": "upstream overloaded"}}))
    async with JevClient(Settings(max_retries=1)) as jev:
        with pytest.raises(JevServiceError) as info:
            await jev.ask("x", YESNO)
    assert route.call_count == 2
    assert info.value.status == 503
    assert "503" in info.value.message
    assert "upstream overloaded" in info.value.message


@respx.mock
async def test_unreachable_after_retries_is_service_error(no_sleep: list[float]) -> None:
    respx.post(URL).mock(side_effect=httpx.ConnectError("no route"))
    async with JevClient(Settings(max_retries=2)) as jev:
        with pytest.raises(JevServiceError, match="Could not reach Jev"):
            await jev.ask("x", YESNO)


@respx.mock
async def test_zero_retries_means_one_try(no_sleep: list[float]) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(503))
    async with JevClient(Settings(max_retries=0)) as jev:
        with pytest.raises(JevServiceError):
            await jev.ask("x", YESNO)
    assert route.call_count == 1
    assert no_sleep == []


# -- error mapping --------------------------------------------------------------

@respx.mock
@pytest.mark.parametrize(("status", "error_type"), [
    (400, JevRequestError), (401, JevAuthError), (403, JevAuthError),
    (402, JevQuotaError), (404, JevRequestError), (422, JevRequestError),
])
async def test_client_errors_are_mapped_and_not_retried(
        settings: Settings, no_sleep: list[float], status: int, error_type: type) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(
        status, json={"error": {"message": "nope"}}))
    async with JevClient(settings) as jev:
        with pytest.raises(error_type) as info:
            await jev.ask("x", YESNO)
    assert route.call_count == 1
    assert no_sleep == []
    assert info.value.status == status
    assert info.value.message  # always something readable


@respx.mock
async def test_auth_error_tells_where_the_key_goes(settings: Settings) -> None:
    respx.post(URL).mock(return_value=httpx.Response(401, json={"error": {"message": "bad"}}))
    async with JevClient(settings) as jev:
        with pytest.raises(JevAuthError, match=r"k\.txt"):
            await jev.ask("x", YESNO)


@respx.mock
async def test_quota_error_message(settings: Settings) -> None:
    respx.post(URL).mock(return_value=httpx.Response(402, json={"error": {"message": "pay"}}))
    async with JevClient(settings) as jev:
        with pytest.raises(JevQuotaError, match="credit"):
            await jev.ask("x", YESNO)


@respx.mock
async def test_zod_validation_error_is_made_readable(settings: Settings) -> None:
    respx.post(URL).mock(return_value=zod_error(["questions", "q", "criteria"]))
    async with JevClient(settings) as jev:
        with pytest.raises(JevRequestError) as info:
            await jev.ask("x", Question.choice("Which?", ["A", "B"]))
    assert info.value.message == "Jev rejected the request: questions.q.criteria: Invalid input"


@respx.mock
async def test_http_prefixed_detail_error_is_made_readable(settings: Settings) -> None:
    respx.post(URL).mock(return_value=httpx.Response(400, json={"error": {
        "message": 'HTTP 400: {"detail":"Image is larger than 1568 px"}', "code": 400}}))
    async with JevClient(settings) as jev:
        with pytest.raises(JevRequestError) as info:
            await jev.ask("x", YESNO)
    assert info.value.message == "Jev rejected the request: Image is larger than 1568 px"


@pytest.mark.parametrize(("response", "expected"), [
    (zod_error(["state"], "Required"), "state: Required"),
    (httpx.Response(400, json={"error": {"message": json.dumps(
        [{"path": ["a"], "message": "x"}, {"path": [], "message": "y"},
         {"message": None}, "junk"])}}), "a: x; y"),
    (httpx.Response(400, json={"error": {"message":
        'HTTP 400: {"detail":{"message":"inner text"}}'}}), "inner text"),
    (httpx.Response(400, json={"detail": "Not Found"}), "Not Found"),
    (httpx.Response(400, json={"error": "plain string"}), "plain string"),
    (httpx.Response(400, json={"error": {"message": "just words"}}), "just words"),
    (httpx.Response(400, json={"error": {"message": {"nested": 1}}}), '{"nested": 1}'),
    (httpx.Response(400, json={"error": {"message": '{"other": 1}'}}), '{"other": 1}'),
    (httpx.Response(400, json={"error": {"message": "HTTP 500: 42"}}), "HTTP 500: 42"),
    (httpx.Response(502, text="<html>Bad gateway</html>"), "<html>Bad gateway</html>"),
    (httpx.Response(400, text=""), "Bad Request"),
])
def test_error_message_shapes(response: httpx.Response, expected: str) -> None:
    assert client_module._error_message(response) == expected


@respx.mock
@pytest.mark.parametrize("message", [
    'HTTP 400: {"detail":{"message":null}}',
    'HTTP 400: {"detail":{"message":5}}',
    json.dumps([{"path": 5, "message": "Invalid input"}]),
])
async def test_odd_error_bodies_still_give_a_request_error(settings: Settings,
                                                           message: str) -> None:
    respx.post(URL).mock(return_value=httpx.Response(400, json={"error": {"message": message}}))
    async with JevClient(settings) as jev:
        with pytest.raises(JevRequestError):
            await jev.ask("x", YESNO)


def test_error_message_without_message_falls_back_to_body() -> None:
    response = httpx.Response(400, json={"error": {"code": 400}})
    assert client_module._error_message(response) == response.text
    assert client_module._error_message(response) != "null"


def test_error_message_never_contains_a_key() -> None:
    response = httpx.Response(400, json={"error": {"message": f"Invalid key {FAKE_KEY} used"}})
    message = client_module._error_message(response)
    assert FAKE_KEY not in message
    assert "Invalid key" in message


@respx.mock
async def test_success_status_with_error_body_is_service_error(settings: Settings) -> None:
    respx.post(URL).mock(return_value=httpx.Response(
        200, json={"error": {"message": "model overloaded"}}))
    async with JevClient(settings) as jev:
        with pytest.raises(JevServiceError, match="model overloaded"):
            await jev.ask("x", YESNO)


@respx.mock
@pytest.mark.parametrize("response", [
    httpx.Response(200, text="not json"),
    httpx.Response(200, json=["a", "list"]),
    httpx.Response(200, json={"answers": None}),
    httpx.Response(200, json={"answers": ["q"]}),
])
async def test_malformed_success_bodies_are_service_errors(
        settings: Settings, response: httpx.Response) -> None:
    respx.post(URL).mock(return_value=response)
    async with JevClient(settings) as jev:
        with pytest.raises(JevServiceError):
            await jev.ask("x", YESNO)


# -- API key handling -----------------------------------------------------------

@respx.mock
async def test_authorization_header_sent_and_key_never_in_errors(
        settings: Settings, no_sleep: list[float]) -> None:
    route = respx.post(URL).mock(side_effect=[
        httpx.Response(401, json={"error": {"message": f"No auth credentials {FAKE_KEY}"}}),
        httpx.Response(400, json={"error": {"message": f"bad key {FAKE_KEY}"}}),
        httpx.Response(402, json={"error": {"message": FAKE_KEY}}),
        httpx.Response(500, json={"error": {"message": f"oops {FAKE_KEY}"}}),
        httpx.ConnectError(f"cannot connect with {FAKE_KEY}"),
    ])
    errors: list[Exception] = []
    async with JevClient(Settings(max_retries=0)) as jev:
        for _ in range(5):
            try:
                await jev.ask("x", YESNO)
            except Exception as exc:
                errors.append(exc)
    assert len(errors) == 5
    for call in route.calls:
        assert call.request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    for exc in errors:
        assert FAKE_KEY not in str(exc)
        assert FAKE_KEY not in repr(exc)
        assert FAKE_KEY not in getattr(exc, "message", "")


@respx.mock
async def test_key_is_reread_for_every_request(monkeypatch: pytest.MonkeyPatch) -> None:
    route = respx.post(URL).mock(return_value=ok({"q": {"noul": 0.5}}))
    async with JevClient(Settings()) as jev:
        await jev.ask("x", YESNO)
        monkeypatch.setenv("OPENROUTER_API_KEY", OTHER_KEY)
        await jev.ask("x", YESNO)
    headers = [c.request.headers["Authorization"] for c in route.calls]
    assert headers == [f"Bearer {FAKE_KEY}", f"Bearer {OTHER_KEY}"]


@respx.mock
async def test_key_file_is_reread_when_replaced(monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    key_file = tmp_path / "k.txt"
    key_file.write_text(f"my key: {FAKE_KEY}\n")
    route = respx.post(URL).mock(return_value=ok({"q": {"noul": 0.5}}))
    async with JevClient(Settings(key_file=key_file)) as jev:
        await jev.ask("x", YESNO)
        key_file.write_text(OTHER_KEY)
        await jev.ask("x", YESNO)
    headers = [c.request.headers["Authorization"] for c in route.calls]
    assert headers == [f"Bearer {FAKE_KEY}", f"Bearer {OTHER_KEY}"]


@respx.mock
async def test_missing_key_raises_auth_error_before_any_request(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(config_module, "_candidate_key_files", lambda settings: [])
    route = respx.post(URL).mock(return_value=ok({"q": {"noul": 0.5}}))
    async with JevClient(Settings()) as jev:
        with pytest.raises(JevAuthError, match="No OpenRouter API key"):
            await jev.ask("x", YESNO)
    assert route.call_count == 0


# -- batching and missing answers ----------------------------------------------

def _answer_every_question(request: httpx.Request) -> httpx.Response:
    questions = body_of(request)["questions"]
    return ok({name: {"noul": 0.95} for name in questions})


@respx.mock
@pytest.mark.parametrize(("count", "batch_size"), [(7, 3), (6, 3), (1, 20), (20, 20), (21, 20)])
async def test_ask_many_batches_questions(count: int, batch_size: int) -> None:
    route = respx.post(URL).mock(side_effect=_answer_every_question)
    questions = {f"q{i}": Question.yesno(f"Question {i}?") for i in range(count)}
    async with JevClient(Settings(batch_size=batch_size)) as jev:
        answers, usage = await jev.ask_many("state", questions)
    assert route.call_count == math.ceil(count / batch_size)
    sizes = [len(body_of(c.request)["questions"]) for c in route.calls]
    assert sorted(sizes, reverse=True)[0] <= batch_size
    assert sum(sizes) == count
    assert set(answers) == set(questions)
    assert all(a.label == "Yes" for a in answers.values())
    assert usage.requests == route.call_count


@respx.mock
async def test_ask_many_with_no_questions_makes_no_request() -> None:
    route = respx.post(URL).mock(side_effect=_answer_every_question)
    async with JevClient(Settings()) as jev:
        answers, usage = await jev.ask_many("state", {})
    assert answers == {}
    assert usage.requests == 0
    assert route.call_count == 0


@respx.mock
async def test_missing_answer_is_service_error(settings: Settings) -> None:
    respx.post(URL).mock(return_value=ok({"a": {"noul": 0.9}}))
    questions = {"a": Question.yesno("A?"), "b": Question.yesno("B?")}
    async with JevClient(settings) as jev:
        with pytest.raises(JevServiceError, match="did not answer: b"):
            await jev.ask_many("x", questions)


@respx.mock
async def test_non_object_answer_counts_as_missing(settings: Settings) -> None:
    respx.post(URL).mock(return_value=ok({"q": None}))
    async with JevClient(settings) as jev:
        with pytest.raises(JevServiceError, match="did not answer: q"):
            await jev.ask("x", YESNO)


@respx.mock
async def test_missing_answer_error_carries_the_paid_usage(settings: Settings) -> None:
    respx.post(URL).mock(return_value=ok({"a": {"noul": 0.9}, "b": None}, cost=0.0003))
    questions = {"a": Question.yesno("A?"), "b": Question.yesno("B?")}
    async with JevClient(settings) as jev:
        with pytest.raises(JevServiceError, match="did not answer: b") as info:
            await jev.ask_many("x", questions)
    assert info.value.usage is not None
    assert info.value.usage.requests == 1
    assert info.value.usage.cost == pytest.approx(0.0003)
    assert jev.total_usage.cost == pytest.approx(0.0003)


@respx.mock
async def test_failed_batch_error_carries_the_usage_of_the_other_batches() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        questions = body_of(request)["questions"]
        if "q20" in questions:  # the second batch is rejected
            return zod_error(["questions", "q20"])
        return ok({name: {"noul": 0.9} for name in questions}, cost=0.0003)

    route = respx.post(URL).mock(side_effect=answer)
    questions = {f"q{i}": Question.yesno(f"Question {i}?") for i in range(25)}
    async with JevClient(Settings(batch_size=20)) as jev:
        with pytest.raises(JevRequestError) as info:
            await jev.ask_many("x", questions)
    assert route.call_count == 2
    assert info.value.usage.requests == 2
    assert info.value.usage.cost == pytest.approx(jev.total_usage.cost) == pytest.approx(0.0003)


@respx.mock
async def test_failed_batches_aggregate_their_own_and_successful_batch_usage() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        name = next(iter(body_of(request)["questions"]))
        if name == "a":
            return ok({name: {"noul": 0.99}}, cost=0.001)
        cost, status = (0.002, 400) if name == "b" else (0.003, 500)
        return httpx.Response(status, json={"error": {"message": "Synthetic billed failure"},
                                            "usage": {"cost": cost, "input_tokens": 10,
                                                      "output_tokens": 1}})

    route = respx.post(URL).mock(side_effect=answer)
    questions = {name: Question.yesno(f"Is sample {name} blue?") for name in ("a", "b", "c")}
    async with JevClient(Settings(batch_size=1, max_retries=0)) as jev:
        with pytest.raises(JevRequestError) as info:
            await jev.ask_many("Synthetic samples", questions)
    assert route.call_count == info.value.usage.requests == 3
    assert info.value.usage.cost == pytest.approx(0.006)
    assert info.value.usage.input_tokens == 140
    assert info.value.usage.output_tokens == 5
    assert jev.total_usage == info.value.usage


@respx.mock
async def test_extra_answers_are_ignored(settings: Settings) -> None:
    respx.post(URL).mock(return_value=ok({"q": {"noul": 0.9}, "surprise": {"noul": 0.1}}))
    async with JevClient(settings) as jev:
        answers, _ = await jev.ask_many("x", {"q": YESNO})
    assert set(answers) == {"q"}


async def test_decide_without_questions_is_request_error(settings: Settings) -> None:
    async with JevClient(settings) as jev:
        with pytest.raises(JevRequestError):
            await jev.decide("x", {})


# -- concurrency ----------------------------------------------------------------

@respx.mock
async def test_concurrency_limit_is_respected() -> None:
    in_flight = 0
    peak = 0

    async def slow(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return ok({"q": {"noul": 0.9}})

    route = respx.post(URL).mock(side_effect=slow)
    async with JevClient(Settings(concurrency=2)) as jev:
        results = await asyncio.gather(*(jev.ask(f"state {i}", YESNO) for i in range(8)))
    assert len(results) == 8
    assert route.call_count == 8
    assert peak == 2


# -- key_info -------------------------------------------------------------------

@respx.mock
async def test_key_info_success() -> None:
    route = respx.get(KEY_URL).mock(return_value=httpx.Response(200, json={
        "data": {"limit": 10.0, "limit_remaining": 7.5, "usage": 2.5}}))
    async with JevClient(Settings()) as jev:
        info = await jev.key_info()
    assert info["found"] is True
    assert info["valid"] is True
    assert (info["limit"], info["remaining"], info["used"]) == (10.0, 7.5, 2.5)
    assert info["source"] == "environment variable OPENROUTER_API_KEY"
    assert FAKE_KEY not in json.dumps(info)
    assert info["hint"] == "…" + FAKE_KEY[-4:]
    assert route.calls.last.request.headers["Authorization"] == f"Bearer {FAKE_KEY}"


@respx.mock
@pytest.mark.parametrize(("status", "error"), [(401, "The key was rejected."),
                                               (403, "The key was rejected."),
                                               (500, "OpenRouter answered 500.")])
async def test_key_info_rejected_does_not_raise(status: int, error: str) -> None:
    respx.get(KEY_URL).mock(return_value=httpx.Response(status, json={}))
    async with JevClient(Settings()) as jev:
        info = await jev.key_info()
    assert info["error"] == error
    assert info["valid"] is False


@respx.mock
async def test_key_info_network_error_does_not_raise() -> None:
    respx.get(KEY_URL).mock(side_effect=httpx.ConnectTimeout("slow"))
    async with JevClient(Settings()) as jev:
        info = await jev.key_info()
    assert "Could not reach OpenRouter" in info["error"]
    assert "valid" not in info


@respx.mock
@pytest.mark.parametrize("response", [httpx.Response(200, text="<html>portal</html>"),
                                      httpx.Response(200, json=[1, 2]),
                                      httpx.Response(200, json={"data": None})])
async def test_key_info_unexpected_body_does_not_raise(response: httpx.Response) -> None:
    respx.get(KEY_URL).mock(return_value=response)
    async with JevClient(Settings()) as jev:
        info = await jev.key_info()
    assert info["found"] is True
    assert "error" in info


async def test_key_info_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(config_module, "_candidate_key_files", lambda settings: [])
    async with JevClient(Settings()) as jev:
        info = await jev.key_info()
    assert info == {"found": False, "source": "not found", "hint": ""}


# -- test isolation (conftest) ----------------------------------------------------

def _blocked(exc: BaseException) -> bool:
    """True if ``exc`` (or one exception inside an exception group) is the conftest guard."""
    if isinstance(exc, BaseExceptionGroup):
        return any(_blocked(inner) for inner in exc.exceptions)
    return isinstance(exc, RuntimeError) and "blocked in tests" in str(exc)


async def test_unmocked_jev_request_is_blocked_not_retried(no_sleep: list[float]) -> None:
    # The guard raises RuntimeError, which the client does not treat as a network error:
    # a test that forgets to mock HTTP fails at once instead of retrying or spending money.
    settings = Settings(decisions_url="https://jev.invalid/decisions", max_retries=3,
                        allow_custom_url=True)
    async with JevClient(settings) as jev:
        with pytest.raises(RuntimeError, match="blocked in tests"):
            await jev.ask("x", YESNO)
    assert no_sleep == []


async def test_unmocked_connect_by_ip_is_blocked() -> None:
    async with httpx.AsyncClient(timeout=2.0) as http:
        try:
            await http.get("http://192.0.2.1/")  # TEST-NET-1: never routable
        except Exception as exc:  # anyio may wrap the guard's error in an exception group
            assert _blocked(exc), exc
        else:
            pytest.fail("the request was not blocked")


def test_unmocked_sync_request_is_blocked() -> None:
    with pytest.raises(RuntimeError, match="blocked in tests"):
        httpx.get("https://jev.invalid/", timeout=2.0)


def test_real_key_is_replaced_by_the_fake_one() -> None:
    key, source = find_api_key(Settings())
    assert key == FAKE_KEY
    assert source.source == "environment variable OPENROUTER_API_KEY"
    assert not any(name.startswith("JEVKIT_") for name in os.environ)


# -- client lifecycle and helpers -----------------------------------------------

async def test_external_http_client_is_not_closed() -> None:
    http = httpx.AsyncClient()
    jev = JevClient(Settings(), http=http)
    await jev.aclose()
    assert not http.is_closed
    await http.aclose()


async def test_own_http_client_is_closed() -> None:
    jev = JevClient(Settings())
    http = jev._client()
    await jev.aclose()
    assert http.is_closed


class _LocalJev:
    """A tiny Jev stand-in on 127.0.0.1 (real sockets, so connection pooling is exercised)."""

    def __enter__(self) -> str:
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                out = json.dumps({"answers": {k: {"noul": 0.9} for k in body["questions"]},
                                  "usage": {"cost": 0.00001}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}/decisions"

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_one_client_works_across_event_loops() -> None:
    # Each run_sync call has its own event loop; pooled connections and a contended
    # semaphore from the first loop must not break the second call.
    with _LocalJev() as url:
        jev = JevClient(Settings(decisions_url=url, allow_custom_url=True, max_retries=0,
                                 concurrency=1))

        async def three() -> list[Any]:
            return await asyncio.gather(*(jev.ask("The door is open.", YESNO)
                                          for _ in range(3)))

        for _ in range(3):
            results = run_sync(three())
            assert [answer.label for answer, _ in results] == ["Yes"] * 3
        assert jev.total_usage.requests == 9
        run_sync(jev.aclose())
        assert jev._http is None


def test_external_http_client_is_kept_across_event_loops() -> None:
    http = httpx.AsyncClient()
    jev = JevClient(Settings(), http=http)

    async def client() -> httpx.AsyncClient:
        return jev._client()

    assert run_sync(client()) is http
    assert run_sync(client()) is http


# -- where the key may go ---------------------------------------------------------

@pytest.mark.parametrize(("url", "allowed"), [
    (URL, True),
    ("https://openrouter.ai/api/v2/decisions", True),
    ("https://OpenRouter.ai:443/api/alpha/decisions", True),
    ("http://openrouter.ai/api/alpha/decisions", False),
    ("https://openrouter.ai.evil.example/api", False),
    ("https://evil.example/openrouter.ai/api", False),
    ("https://user:pw@openrouter.ai/api", False),
    ("https://openrouter.ai:8443/api", False),
    ("https://openrouter.ai:notaport/api", False),
    ("http://127.0.0.1:8000/decisions", False),
    ("", False),
])
def test_is_openrouter_url(url: str, allowed: bool) -> None:
    assert is_openrouter_url(url) is allowed


@respx.mock
async def test_key_is_not_sent_to_a_custom_url_without_opt_in() -> None:
    route = respx.post("https://jev.example/decisions").mock(return_value=ok({"q": {"noul": 1}}))
    async with JevClient(Settings(decisions_url="https://jev.example/decisions")) as jev:
        with pytest.raises(ConfigError, match="JEVKIT_ALLOW_CUSTOM_URL=1") as info:
            await jev.ask("x", YESNO)
    assert route.call_count == 0
    assert FAKE_KEY not in info.value.message


@respx.mock
async def test_custom_url_from_the_environment_needs_the_opt_in(
        monkeypatch: pytest.MonkeyPatch) -> None:
    route = respx.post("https://jev.example/decisions").mock(return_value=ok({"q": {"noul": 1}}))
    monkeypatch.setenv("JEVKIT_DECISIONS_URL", "https://jev.example/decisions")
    with pytest.raises(ConfigError):
        async with JevClient(Settings.from_env()) as jev:
            await jev.ask("x", YESNO)
    monkeypatch.setenv("JEVKIT_ALLOW_CUSTOM_URL", "1")
    settings = Settings.from_env()
    assert settings.allow_custom_url is True
    async with JevClient(settings) as jev:
        answer, _ = await jev.ask("x", YESNO)
    assert answer.label == "Yes"
    assert route.call_count == 1


@respx.mock
async def test_custom_url_opt_in_is_read_at_request_time(monkeypatch: pytest.MonkeyPatch) -> None:
    route = respx.post("https://jev.example/decisions").mock(return_value=ok({"q": {"noul": 1}}))
    monkeypatch.setenv("JEVKIT_ALLOW_CUSTOM_URL", "1")
    async with JevClient(Settings(decisions_url="https://jev.example/decisions")) as jev:
        await jev.ask("x", YESNO)
    assert route.call_count == 1


@respx.mock
async def test_key_info_does_not_send_the_key_to_a_custom_url() -> None:
    route = respx.get("https://jev.example/key").mock(return_value=httpx.Response(200))
    async with JevClient(Settings(key_info_url="https://jev.example/key")) as jev:
        info = await jev.key_info()
    assert route.call_count == 0
    assert "JEVKIT_ALLOW_CUSTOM_URL" in info["error"]


def test_usage_adds_up() -> None:
    total = Usage(requests=1, input_tokens=10, output_tokens=1, cost=0.1, seconds=1.0) + Usage(
        requests=2, input_tokens=5, output_tokens=2, cost=0.2, seconds=0.5)
    assert (total.requests, total.input_tokens, total.output_tokens, total.seconds) == (
        3, 15, 3, 1.5)
    assert total.cost == pytest.approx(0.3)
    assert sum([Usage(requests=1), Usage(requests=1)], Usage()).requests == 2


def test_run_sync_runs_a_coroutine() -> None:
    async def double(x: int) -> int:
        await asyncio.sleep(0)
        return 2 * x

    assert run_sync(double(21)) == 42


async def test_run_sync_inside_a_running_loop_raises() -> None:
    async def nothing() -> None:
        return None

    coro = nothing()
    with pytest.raises(RuntimeError, match="already running"):
        run_sync(coro)
    assert coro.cr_frame is None  # closed, so no "never awaited" warning


# -- settings and key lookup ----------------------------------------------------

def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.model == DEFAULT_MODEL
    assert settings.decisions_url == DEFAULT_DECISIONS_URL == URL
    assert settings.key_info_url == DEFAULT_KEY_INFO_URL == KEY_URL
    assert 0 < settings.sure_threshold < 1
    assert "api_key" not in repr(Settings(api_key=FAKE_KEY))
    assert FAKE_KEY not in repr(Settings(api_key=FAKE_KEY))


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("JEVKIT_MODEL", "~typesafe/jev-latest")
    monkeypatch.setenv("JEVKIT_TIMEOUT", "12.5")
    monkeypatch.setenv("JEVKIT_MAX_RETRIES", "5")
    monkeypatch.setenv("JEVKIT_CONCURRENCY", "3")
    monkeypatch.setenv("JEVKIT_SURE_THRESHOLD", "0.8")
    monkeypatch.setenv("JEVKIT_TEXT_ENGINE", "pdfium")
    monkeypatch.setenv("JEVKIT_KEY_FILE", str(tmp_path / "key.txt"))
    monkeypatch.setenv("JEVKIT_MAX_CANDIDATES", "")  # empty means "not set"
    settings = Settings.from_env(concurrency=4)
    assert settings.model == "~typesafe/jev-latest"
    assert settings.timeout_s == 12.5
    assert settings.max_retries == 5
    assert settings.concurrency == 4  # overrides win over the environment
    assert settings.sure_threshold == 0.8
    assert settings.text_engine == "pdfium"
    assert settings.key_file == tmp_path / "key.txt"
    assert settings.max_candidates == Settings().max_candidates


def test_settings_from_env_rejects_bad_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JEVKIT_MAX_RETRIES", "lots")
    with pytest.raises(ValueError, match="JEVKIT_MAX_RETRIES"):
        Settings.from_env()


@pytest.mark.parametrize(("raw", "expected"), [
    ("auto", "auto"), ("poppler", "poppler"), (" pdfium ", "pdfium")])
def test_settings_text_engine_from_env(monkeypatch: pytest.MonkeyPatch, raw: str,
                                       expected: str) -> None:
    monkeypatch.setenv("JEVKIT_TEXT_ENGINE", raw)
    assert Settings.from_env().text_engine == expected


@pytest.mark.parametrize("raw", ["tesseract", "Poppler", "PDFIUM"])
def test_settings_reject_an_unknown_text_engine(monkeypatch: pytest.MonkeyPatch,
                                                raw: str) -> None:
    # Before, an unknown value silently fell back to pdfium.
    monkeypatch.setenv("JEVKIT_TEXT_ENGINE", raw)
    with pytest.raises(ConfigError, match=f"JEVKIT_TEXT_ENGINE='{raw}'"):
        Settings.from_env()
    with pytest.raises(ConfigError, match="text_engine"):
        Settings(text_engine=raw)


def test_settings_max_image_candidates_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().max_image_candidates == 60
    monkeypatch.setenv("JEVKIT_MAX_IMAGE_CANDIDATES", "200")
    assert Settings.from_env().max_image_candidates == 200
    monkeypatch.setenv("JEVKIT_MAX_IMAGE_CANDIDATES", "many")
    with pytest.raises(ConfigError, match="JEVKIT_MAX_IMAGE_CANDIDATES"):
        Settings.from_env()


def test_settings_with_returns_a_copy() -> None:
    base = Settings()
    changed = base.with_(max_attempts=1)
    assert changed.max_attempts == 1
    assert base.max_attempts == Settings().max_attempts


def test_key_lookup_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    key_file = tmp_path / "k.txt"
    key_file.write_text(f"OpenRouter key below\n{OTHER_KEY}\nthanks")
    # 1. explicit setting
    key, source = find_api_key(Settings(api_key="sk-or-explicit", key_file=key_file))
    assert (key, source.source) == ("sk-or-explicit", "settings")
    # 2. OPENROUTER_API_KEY (set by the test fixture)
    key, source = find_api_key(Settings(key_file=key_file))
    assert (key, source.source) == (FAKE_KEY, "environment variable OPENROUTER_API_KEY")
    # 3. JEVKIT_API_KEY
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("JEVKIT_API_KEY", "  sk-or-from-jevkit-env  ")
    key, source = find_api_key(Settings(key_file=key_file))
    assert (key, source.source) == ("sk-or-from-jevkit-env", "environment variable JEVKIT_API_KEY")
    # 4. key file: the first sk-or- token, surrounding text ignored
    monkeypatch.delenv("JEVKIT_API_KEY")
    key, source = find_api_key(Settings(key_file=key_file))
    assert key == OTHER_KEY
    assert source.source == f"file {key_file}"
    assert source.found is True
    assert OTHER_KEY not in source.hint


def test_key_file_from_environment_variable(monkeypatch: pytest.MonkeyPatch,
                                            tmp_path: Path) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    key_file = tmp_path / "secret.txt"
    key_file.write_text(OTHER_KEY)
    monkeypatch.setenv("JEVKIT_KEY_FILE", str(key_file))
    assert resolve_api_key(Settings()) == OTHER_KEY


def test_key_file_without_a_key_is_skipped(monkeypatch: pytest.MonkeyPatch,
                                           tmp_path: Path) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    empty = tmp_path / "k.txt"
    empty.write_text("no key here")
    monkeypatch.setattr(config_module, "_candidate_key_files", lambda settings: [empty])
    key, source = find_api_key(Settings())
    assert key is None
    assert source.found is False
    with pytest.raises(JevAuthError):
        resolve_api_key(Settings())


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root can read a chmod 000 file")
def test_unreadable_key_file_is_skipped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    locked = tmp_path / "k.txt"
    locked.write_text(OTHER_KEY)
    locked.chmod(0)
    readable = tmp_path / "second.txt"
    readable.write_text(FAKE_KEY)
    monkeypatch.setattr(config_module, "_candidate_key_files",
                        lambda settings: [locked, tmp_path / "missing.txt", readable])
    try:
        key, source = find_api_key(Settings())
    finally:
        locked.chmod(0o600)
    assert key == FAKE_KEY
    assert source.source == f"file {readable}"


def test_candidate_key_files_include_cwd_and_project(monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    explicit = tmp_path / "explicit.txt"
    files = config_module._candidate_key_files(Settings(key_file=explicit))
    assert files[0] == explicit
    assert tmp_path / "k.txt" in files
    assert tmp_path / ".openrouter_key" in files
    project = Path(config_module.__file__).resolve().parents[2]
    assert project / "k.txt" in files
    assert len(files) == len(set(files))
