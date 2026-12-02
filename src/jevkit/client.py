"""Async client for Jev's decisions endpoint on OpenRouter.

Jev is not a chat model: a request carries a *state* (what Jev reads) and named
*questions*, and returns one typed answer per question. A state is one of

* a string (plain text),
* a dict (a JSON record, e.g. ``{"question": ..., "agent_answer": ...}``),
* a list of content parts: :func:`text_part` and :func:`image_part` may be mixed.

Example::

    async with JevClient() as jev:
        answer, usage = await jev.ask("The door is open.", Question.yesno("Is the door open?"))
        print(answer.label, answer.certainty)  # Yes 0.98
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias

import httpx
from pydantic import BaseModel

from .config import KEY_PATTERN, Settings, check_key_destination, find_api_key, resolve_api_key
from .errors import (
    JevAuthError,
    JevkitError,
    JevQuotaError,
    JevRateLimitError,
    JevRequestError,
    JevServiceError,
)
from .questions import Answer, Question, parse_answer

State: TypeAlias = str | Mapping[str, Any] | Sequence[Mapping[str, Any]]

_RETRY_STATUSES = {408, 425, 429, 500, 502, 503, 504, 520, 522, 524}


class Usage(BaseModel):
    """Requests, tokens, cost (USD) and wall time; adds up with ``+``."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    seconds: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            requests=self.requests + other.requests,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost=self.cost + other.cost,
            seconds=self.seconds + other.seconds,
        )


class Decision(BaseModel):
    """Raw result of one request: answers keyed by question name."""

    model: str
    answers: dict[str, dict[str, Any]]
    usage: Usage
    request_id: str | None = None


def text_part(text: str) -> dict[str, Any]:
    """A text content part for a mixed state."""
    return {"type": "text", "text": text}


def image_part(data: bytes, mime: str = "image/png") -> dict[str, Any]:
    """An image content part (PNG or JPEG bytes). Longest side must be <= 1568 px."""
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"},
    }


def _usage_number(value: Any) -> float:
    """A usage field as a finite number; 0 when missing or malformed."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _response_usage(response: httpx.Response, seconds: float) -> Usage:
    """Usage reported even by an unsuccessful response; count every HTTP attempt."""
    try:
        body = response.json()
    except ValueError:
        body = None
    raw = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(raw, dict):
        raw = {}
    return Usage(
        requests=1,
        input_tokens=int(_usage_number(raw.get("input_tokens"))),
        output_tokens=int(_usage_number(raw.get("output_tokens"))),
        cost=_usage_number(raw.get("cost")),
        seconds=seconds,
    )


def _error_message(response: httpx.Response) -> str:
    """Readable message from an OpenRouter/Jev error body (any API key in it is hidden)."""
    return KEY_PATTERN.sub("sk-or-…", str(_raw_error_message(response)))


def _raw_error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300] or response.reason_phrase
    error = body.get("error", body) if isinstance(body, dict) else body
    message = error.get("message") if isinstance(error, dict) else str(error)
    if message is None and isinstance(error, dict):
        message = error.get("detail")  # e.g. {"detail": "Not Found"}
    if message is None:
        return response.text[:300] or response.reason_phrase
    if not isinstance(message, str):
        return json.dumps(message)[:300]
    # Validation errors arrive as a JSON list of issues, sometimes behind an "HTTP 400: " prefix.
    text = message.split(": ", 1)[1] if message.startswith("HTTP ") and ": " in message else message
    try:
        detail = json.loads(text)
    except ValueError:
        return message[:500]
    if isinstance(detail, dict) and "detail" in detail:
        inner = detail["detail"]
        if isinstance(inner, dict):
            inner_message = inner.get("message")
            return inner_message if isinstance(inner_message, str) else json.dumps(inner)[:500]
        return str(inner)
    if isinstance(detail, list):
        parts = []
        for issue in detail[:5]:
            if isinstance(issue, dict):
                raw_path = issue.get("path")
                path = (".".join(str(p) for p in raw_path) if isinstance(raw_path, list)
                        else str(raw_path or ""))
                raw_text = issue.get("message")
                issue_text = raw_text if isinstance(raw_text, str) else ""
                parts.append(f"{path}: {issue_text}" if path else issue_text)
        return "; ".join(p for p in parts if p) or message[:500]
    return message[:500]


class JevClient:
    """Thin async client with retries, a concurrency limit and usage accounting.

    Reuse one client for many requests. It is safe to call from many tasks at
    once; at most ``settings.concurrency`` requests are in flight. It may also be
    reused across event loops (e.g. several :func:`run_sync` calls): its own HTTP
    connections and concurrency limit are recreated for each new loop.
    """

    def __init__(self, settings: Settings | None = None, *,
                 http: httpx.AsyncClient | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self._http = http
        self._owns_http = http is None
        self._semaphore = asyncio.Semaphore(max(1, self.settings.concurrency))
        #: The event loop the owned HTTP client and the semaphore belong to.
        self._loop: asyncio.AbstractEventLoop | None = None
        #: Usage of every request made through this client.
        self.total_usage = Usage()

    async def __aenter__(self) -> JevClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self._bind_loop()  # a client left over from a closed loop is dropped, not closed here
        if self._http is not None and self._owns_http:
            await self._http.aclose()
            self._http = None

    def _bind_loop(self) -> None:
        """Start fresh when called from another event loop than last time.

        Pooled connections and a contended semaphore belong to the loop they were used
        in; reusing them from a new loop fails with "Event loop is closed".
        """
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._loop is loop:
            return
        if self._loop is not None:
            if self._owns_http:
                self._http = None  # its connections belong to the old loop; let it go
            self._semaphore = asyncio.Semaphore(max(1, self.settings.concurrency))
        self._loop = loop

    def _client(self) -> httpx.AsyncClient:
        self._bind_loop()
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=self.settings.timeout_s)
        return self._http

    # -- raw ---------------------------------------------------------------
    async def decide(self, state: State, questions: Mapping[str, Mapping[str, Any]]) -> Decision:
        """Send a logical request. ``questions`` are in Jev's wire format.

        Usage includes all attempts and any provider-reported tokens/costs, including
        failed responses. A lost response can still have been billed; its unknown
        charge cannot be recovered here and is not included in the reported cost.
        """
        if not questions:
            raise JevRequestError("Ask at least one question.")
        check_key_destination(self.settings, self.settings.decisions_url)
        body = {"model": self.settings.model, "state": state, "questions": dict(questions)}
        attempts = self.settings.max_retries + 1
        last_error: JevkitError | None = None
        usage = Usage()
        self._bind_loop()
        for attempt in range(attempts):
            try:
                key = resolve_api_key(self.settings)  # re-read each time: k.txt may change
            except JevkitError as exc:
                exc.usage = usage
                raise
            started = time.perf_counter()
            response: httpx.Response | None = None
            try:
                async with self._semaphore:
                    response = await self._client().post(
                        self.settings.decisions_url,
                        json=body,
                        headers={"Authorization": f"Bearer {key}"},
                    )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = JevServiceError(f"Could not reach Jev ({type(exc).__name__}).")
                attempt_usage = Usage(requests=1, seconds=time.perf_counter() - started)
            else:
                attempt_usage = _response_usage(response, time.perf_counter() - started)
            usage = usage + attempt_usage
            self.total_usage = self.total_usage + attempt_usage
            if response is not None:
                if response.status_code == 200:
                    try:
                        return self._decision(response, usage)
                    except JevkitError as exc:
                        exc.usage = usage
                        raise
                last_error = self._http_error(response)
                if response.status_code not in _RETRY_STATUSES:
                    last_error.usage = usage
                    raise last_error
            if attempt + 1 < attempts:
                await asyncio.sleep(min(8.0, 0.5 * 2**attempt) * (0.8 + 0.4 * random.random()))
        assert last_error is not None
        last_error.usage = usage
        raise last_error

    def _decision(self, response: httpx.Response, usage: Usage) -> Decision:
        try:
            body = response.json()
        except ValueError as exc:
            raise JevServiceError("Jev returned a response that is not JSON.") from exc
        if not isinstance(body, dict) or not isinstance(body.get("answers"), dict):
            raise JevServiceError(_error_message(response))
        # An answer that is not an object counts as missing (ask_many reports it).
        answers = {str(k): v for k, v in body["answers"].items() if isinstance(v, dict)}
        request_id = body.get("id")
        return Decision(model=str(body.get("model") or self.settings.model), answers=answers,
                        usage=usage, request_id=str(request_id) if request_id else None)

    @staticmethod
    def _http_error(response: httpx.Response) -> JevkitError:
        status = response.status_code
        message = _error_message(response)
        if status in (401, 403):
            return JevAuthError(
                "OpenRouter rejected the API key. Put a valid key in k.txt or set "
                "OPENROUTER_API_KEY.", status=status)
        if status == 402:
            return JevQuotaError("The OpenRouter key has run out of credit.", status=status)
        if status == 429:
            return JevRateLimitError("Jev is rate limiting requests. Try again shortly.",
                                     status=status)
        if 400 <= status < 500:
            return JevRequestError(f"Jev rejected the request: {message}", status=status)
        return JevServiceError(f"Jev had a server error ({status}): {message}", status=status)

    # -- typed -------------------------------------------------------------
    async def ask(self, state: State, question: Question) -> tuple[Answer, Usage]:
        """Ask one question about ``state``."""
        answers, usage = await self.ask_many(state, {"q": question})
        return answers["q"], usage

    async def ask_many(self, state: State,
                       questions: Mapping[str, Question]) -> tuple[dict[str, Answer], Usage]:
        """Ask several questions about the same state (batched into few requests)."""
        names = list(questions)
        size = max(1, self.settings.batch_size)
        batches = [names[i:i + size] for i in range(0, len(names), size)]
        results = await asyncio.gather(*(
            self.decide(state, {name: questions[name].to_payload() for name in batch})
            for batch in batches
        ), return_exceptions=True)
        answers: dict[str, Answer] = {}
        usage = Usage()
        failure: BaseException | None = None
        for result in results:
            if isinstance(result, BaseException):
                usage = usage + (getattr(result, "usage", None) or Usage())
                failure = failure or result
                continue
            usage = usage + result.usage
            for name, raw in result.answers.items():
                if name in questions:
                    answers[name] = parse_answer(questions[name], raw,
                                                 sure_threshold=self.settings.sure_threshold)
        if failure is not None:
            if isinstance(failure, JevkitError):
                failure.usage = usage  # every successful or failed batch may have been paid for
            raise failure
        missing = [name for name in names if name not in answers]
        if missing:
            error = JevServiceError(f"Jev did not answer: {', '.join(missing)}")
            error.usage = usage  # the requests were answered (and billed) all the same
            raise error
        return answers, usage

    # -- account -----------------------------------------------------------
    async def key_info(self) -> dict[str, Any]:
        """Credit left on the key (``limit``, ``limit_remaining``, ``usage`` in USD).

        Never raises: returns ``{"found": False}`` or ``{"error": ...}`` instead,
        so a status page can always render.
        """
        key, source = find_api_key(self.settings)
        info: dict[str, Any] = {"found": source.found, "source": source.source, "hint": source.hint}
        if not key:
            return info
        try:
            check_key_destination(self.settings, self.settings.key_info_url)
        except JevkitError as exc:
            info["error"] = exc.message
            return info
        try:
            response = await self._client().get(
                self.settings.key_info_url, headers={"Authorization": f"Bearer {key}"},
                timeout=10.0)
        except httpx.HTTPError as exc:
            info["error"] = f"Could not reach OpenRouter ({type(exc).__name__})."
            return info
        if response.status_code != 200:
            info["error"] = ("The key was rejected." if response.status_code in (401, 403)
                             else f"OpenRouter answered {response.status_code}.")
            info["valid"] = False
            return info
        try:
            body = response.json()
        except ValueError:
            body = None
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, dict):
            info["error"] = "OpenRouter sent an unexpected answer about the key."
            return info
        info.update(valid=True, limit=data.get("limit"), remaining=data.get("limit_remaining"),
                    used=data.get("usage"))
        return info


def run_sync(coro: Any) -> Any:
    """Run a coroutine from synchronous code (scripts, MLflow scorers, notebooks without a loop)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    if hasattr(coro, "close"):
        coro.close()  # avoid a "coroutine was never awaited" warning on top of the error
    raise RuntimeError("An event loop is already running here; await the async API instead.")
