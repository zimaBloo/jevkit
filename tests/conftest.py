"""Shared fixtures for the jevkit test suite.

Every test except those marked ``live`` runs with:

* a fake API key in ``OPENROUTER_API_KEY`` (so the real key in k.txt is never read),
* no ``JEVKIT_*`` environment variables (so local settings cannot change results),
* outbound network blocked (a test that forgets to mock HTTP fails loudly
  instead of spending money).

:class:`FakeJev` stands in for :class:`jevkit.JevClient` in engine and eval
tests: it answers from the state's contents, records every call and adds up
usage, without any HTTP.
"""

from __future__ import annotations

import asyncio
import atexit
import inspect
import json
import shutil
import socket
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from jevkit.client import Usage
from jevkit.collection import Collection
from jevkit.config import Settings
from jevkit.documents import Document, load_path
from jevkit.engine import _WHOLE_QUESTION
from jevkit.questions import Answer, Question, parse_answer
from jevkit.retrieval import relevance_question

# Every page, identifier and specification below is invented test data. Generate the
# PDF at runtime: no consortium file, excerpt, thumbnail or answer key is required.
_SYNTHETIC_ROOT = Path(tempfile.mkdtemp(prefix="jevkit-synthetic-"))
atexit.register(shutil.rmtree, _SYNTHETIC_ROOT, ignore_errors=True)
SYNTHETIC_PDF = _SYNTHETIC_ROOT / "synthetic_manual.pdf"
PROJECT_ROOT = Path(__file__).parent.parent
DATASETS = PROJECT_ROOT / "datasets"


def _synthetic_pdf() -> bytes:
    objects: list[bytes] = []

    def add(data: bytes) -> int:
        objects.append(data)
        return len(objects)

    add(b"<< /Type /Catalog /Pages 2 0 R >>")
    add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []
    for number in range(1, 16):
        lines = [
            "SyntheticFactory fictional training manual.",
            f"Training page {number} of 15. All specifications are invented.",
        ]
        if number == 2:
            lines += ["K1a example startup inspection.", "A sensor check is required."]
        if number == 4:
            lines += ["K3 example widget. Finish: Matte green.", "Inspection marker: yes."]
        if number == 11:
            lines += [
                "F1 equipment panel: non-load-bearing Test-frame assembly.",
                "Frame support spacing: c/c 420.",
            ]
        if number == 14:
            lines += [
                "F4 equipment panel against machine area.",
                "NOISE RATING: Requirement ? dB",
                "FIRE RESISTANCE: Test40.",
                "A separate noise marker for case-sensitive lookup.",
            ]
        content = b"BT /F1 12 Tf 40 800 Td "
        for i, line in enumerate(lines):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if i:
                content += b"0 -20 Td "
            content += b"(" + escaped.encode("ascii") + b") Tj "
        content += b"ET"
        stream = add(
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content
            + b"\nendstream"
        )
        page = add(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.56 842.16] "
                f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {stream} 0 R >>"
            ).encode()
        )
        page_ids.append(page)
    objects[1] = (
        "<< /Type /Pages /Count 15 /Kids [" + " ".join(f"{i} 0 R" for i in page_ids) + "] >>"
    ).encode()
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        ).encode()
    )
    return bytes(pdf)


SYNTHETIC_PDF.write_bytes(_synthetic_pdf())
HAVE_PDF = True
HAVE_DATASETS = False
needs_pdf = pytest.mark.skipif(False, reason="runtime synthetic PDF always available")
needs_data = pytest.mark.skipif(True, reason="no private evaluation sets are published")


#: Matches jevkit's key pattern, so redaction and lookup treat it like a real key.
FAKE_KEY = "sk-or-v1-test0000000000000000000000000000000000000000000000000000"


# -- isolation ------------------------------------------------------------------


def _is_local(host: Any) -> bool:
    return host in (None, "localhost", "127.0.0.1", "::1", "") or (
        isinstance(host, str) and host.startswith("/")
    )


@pytest.fixture(autouse=True)
def _isolate(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake key, clean environment and no network for every non-live test."""
    if request.node.get_closest_marker("live"):
        return
    import os

    for name in list(os.environ):
        if name.startswith("JEVKIT_"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("JEVKIT_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)

    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else address
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_local(host):
            raise RuntimeError(f"Network access to {host} is blocked in tests; mock HTTP.")
        return real_connect(self, address)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_local(host):
            raise RuntimeError(f"DNS lookup of {host} is blocked in tests; mock HTTP.")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


# -- documents ------------------------------------------------------------------


@pytest.fixture(scope="session")
def synthetic_manual_path() -> Path:
    return SYNTHETIC_PDF


@pytest.fixture(scope="session")
def synthetic_manual_docs(synthetic_manual_path: Path) -> list[Document]:
    """Fictional PDF generated at runtime, loaded once with layout text."""
    return load_path(synthetic_manual_path, Settings(text_engine="pdfium"))


@pytest.fixture
def synthetic_manual(
    synthetic_manual_docs: list[Document], synthetic_manual_path: Path
) -> Collection:
    """A fresh collection (own image cache) over the shared, already-loaded documents."""
    return Collection(
        synthetic_manual_docs,
        name="synthetic_manual",
        source=str(synthetic_manual_path),
        settings=Settings(),
    )


def text_collection(pages: Mapping[str, str], settings: Settings | None = None) -> Collection:
    """A collection with one text file per entry (each short enough to be one page)."""
    files = [(name, text.encode()) for name, text in pages.items()]
    return Collection.from_files(files, name="test", settings=settings or Settings())


def png_bytes(size: tuple[int, int] = (200, 120), color: str = "white", fmt: str = "PNG") -> bytes:
    """A small solid-colour image."""
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, fmt)
    return buffer.getvalue()


# -- fake Jev -------------------------------------------------------------------

_RELEVANCE_PREFIX = relevance_question("\x00").text.split("\x00")[0]


def state_text(state: Any) -> str:
    """Everything textual in a state, with ``[image]`` for each image part."""
    if isinstance(state, str):
        return state
    if isinstance(state, Mapping):
        return json.dumps(state, ensure_ascii=False)
    parts = []
    for part in state:
        if part.get("type") == "text":
            parts.append(part["text"])
        elif part.get("type") == "image_url":
            parts.append("[image]")
    return "\n".join(parts)


def call_kind(question: Question) -> str:
    """Which engine step a question belongs to: "scope", "relevance" or "answer"."""
    if question.text == _WHOLE_QUESTION.text:
        return "scope"
    if question.text.startswith(_RELEVANCE_PREFIX):
        return "relevance"
    return "answer"


@dataclass
class FakeCall:
    kind: str
    text: str
    question: Question
    has_image: bool
    state: Any


Responder = Callable[[str, Question], dict[str, Any]]


def yes(p: float) -> dict[str, Any]:
    """A raw yes/no answer."""
    return {"noul": p}


def choose(question: Question, label: str, confidence: float) -> dict[str, Any]:
    """A raw choice answer picking ``label``."""
    keys = {v: k for k, v in question.option_keys().items()}
    probabilities = {
        k: (confidence if k == keys[label] else (1 - confidence) / 4) for k in keys.values()
    }
    return {"choice": keys[label], "confidence": confidence, "probabilities": probabilities}


class FakeJev:
    """A JevClient stand-in that answers from the state's contents.

    * ``whole``: p(yes) for the engine's "question about the whole collection?" probe,
      or ``whole(question_text) -> p``.
    * ``relevance(text) -> p`` or ``relevance(text, question_text) -> p``: for "does
      this page contain the information" probes (``text`` is the page state).
    * ``answer(text, question) -> raw``: Jev's raw answer to the real question.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        whole: float | Callable[[str], float] = 0.0,
        relevance: Callable[..., float] | None = None,
        answer: Responder | None = None,
        cost: float = 0.001,
    ) -> None:
        self.settings = settings or Settings(api_key=FAKE_KEY)
        self.whole = whole
        self.relevance = relevance or (lambda text: 0.5)
        self._relevance_args = len(inspect.signature(self.relevance).parameters)
        self.answer = answer or (lambda text, question: yes(0.99))
        self.cost = cost
        self.calls: list[FakeCall] = []
        self.total_usage = Usage()

    def _whole(self, text: str) -> float:
        if callable(self.whole):
            return self.whole(text.removeprefix("Question: "))
        return self.whole

    def _relevance(self, text: str, probe: Question) -> float:
        if self._relevance_args >= 2:
            return self.relevance(text, probe.text.split("Question: ", 1)[1])
        return self.relevance(text)

    def calls_of(self, kind: str) -> list[FakeCall]:
        return [c for c in self.calls if c.kind == kind]

    async def ask(self, state: Any, question: Question) -> tuple[Answer, Usage]:
        answers, usage = await self.ask_many(state, {"q": question})
        return answers["q"], usage

    async def ask_many(
        self, state: Any, questions: Mapping[str, Question]
    ) -> tuple[dict[str, Answer], Usage]:
        await asyncio.sleep(0)  # behave like I/O: let other tasks run
        text = state_text(state)
        has_image = "[image]" in text
        answers: dict[str, Answer] = {}
        for name, question in questions.items():
            kind = call_kind(question)
            if kind == "scope":
                raw = yes(self._whole(text))
            elif kind == "relevance":
                raw = yes(self._relevance(text, question))
            else:
                raw = self.answer(text, question)
            self.calls.append(FakeCall(kind, text, question, has_image, state))
            answers[name] = parse_answer(question, raw, sure_threshold=self.settings.sure_threshold)
        usage = Usage(
            requests=1, input_tokens=max(1, len(text) // 4), output_tokens=1, cost=self.cost
        )
        self.total_usage = self.total_usage + usage
        return answers, usage


@pytest.fixture
def fake_jev() -> Iterator[Callable[..., FakeJev]]:
    """Factory for :class:`FakeJev` (keyword arguments as in its constructor)."""
    yield FakeJev
