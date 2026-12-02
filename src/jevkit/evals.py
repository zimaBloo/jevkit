"""Running question sets and scoring the answers.

Two ways to run a set:

* ``system`` (default): only the question is given; jevkit finds the page(s)
  itself. Measures the whole pipeline.
* ``oracle``: each question is asked on the page it belongs to, read the way the
  set says (text or image). Measures Jev's reading on its own.

Question sets are JSON files in either of two shapes.

Simple (one question per item; ``page`` optional, used for the page-hit score)::

    {"pdf": "drawings.pdf",
     "questions": [{"id": "q1", "kind": "yesno", "text": "Is F1 load-bearing?",
                    "expect": "no", "page": 11, "level": "lookup"}]}

Grouped (cases with a page, ``as`` and questions)::

    {"pdf": "...", "option_sets": {...},
     "cases": [{"id": "P02", "page": 2, "as": "text",
                "questions": [{"id": "u_ok", "type": "yesno", "ask": "...", "expect": "yes"}]}]}
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from pydantic import BaseModel, Field

from .client import JevClient, Usage
from .collection import Collection
from .documents import _PDFIUM_LOCK, Document
from .engine import AskOptions, Engine, Mode, Scope
from .errors import JevkitError
from .questions import Answer, Box, Question, QuestionKind


class EvalItem(BaseModel):
    """One question with its expected answer."""

    id: str
    question: Question
    #: "yes"/"no" for yes/no, an option label for choice/scale, a word to find for locate.
    expect: str
    level: str = "unspecified"
    #: Page number (1-based) of the expected evidence, or "all", or None if unknown.
    page: int | str | None = None
    #: How the set says to read the page in oracle mode: "text" or "image".
    read: str = "text"
    #: Text appended to the page text in oracle mode (e.g. a prompt injection test).
    append: str = ""
    #: Ask with these documents only: match on document name (optional).
    doc: str | None = None
    #: Never convert to image in oracle mode (no-hallucination controls).
    text_only: bool = False


class EvalSet(BaseModel):
    name: str
    pdf: str | None = None
    items: list[EvalItem]


class ItemResult(BaseModel):
    id: str
    level: str
    question: str
    expect: str
    got: str
    correct: bool
    certainty: float
    sure: bool
    needs_review: bool
    scope: str | None = None
    read_as: str | None = None
    page_hit: bool | None = None
    evidence_pages: list[int] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    seconds: float = 0.0
    error: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class EvalReport(BaseModel):
    name: str
    run_mode: str
    model: str
    items: list[ItemResult]
    started: float
    seconds: float

    def metrics(self) -> dict[str, Any]:
        """Headline numbers, plus accuracy per level."""
        done = [r for r in self.items if r.error is None]
        n = len(done)
        correct = sum(r.correct for r in done)
        sure = [r for r in done if r.sure]
        unsure = [r for r in done if not r.sure]
        hits = [r.page_hit for r in done if r.page_hit is not None]
        usage = sum((r.usage for r in self.items), Usage())
        by_level: dict[str, list[ItemResult]] = defaultdict(list)
        for r in done:
            by_level[r.level].append(r)
        return {
            "questions": len(self.items),
            "errors": len(self.items) - n,
            "accuracy": correct / n if n else 0.0,
            "correct": correct,
            "sure_share": len(sure) / n if n else 0.0,
            "accuracy_when_sure": (sum(r.correct for r in sure) / len(sure)) if sure else None,
            "accuracy_when_unsure": (
                sum(r.correct for r in unsure) / len(unsure)) if unsure else None,
            "wrong_but_sure": sum(1 for r in sure if not r.correct),
            "page_hit_rate": (sum(hits) / len(hits)) if hits else None,
            "cost_usd": usage.cost,
            "requests": usage.requests,
            "input_tokens": usage.input_tokens,
            "median_seconds": statistics.median([r.seconds for r in done]) if done else 0.0,
            "by_level": {
                level: {"n": len(rs), "accuracy": sum(r.correct for r in rs) / len(rs)}
                for level, rs in sorted(by_level.items())
            },
        }

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(encoding="utf-8", data=json.dumps(
            {"metrics": self.metrics(), **self.model_dump(mode="json")}, indent=1,
            ensure_ascii=False))


# -- loading sets --------------------------------------------------------------

def _yesno_expect(value: str) -> str:
    v = str(value).strip().lower()
    if v not in ("yes", "no"):
        raise ValueError(f"yes/no expect must be 'yes' or 'no', got {value!r}")
    return v


def load_eval_set(path: str | Path) -> EvalSet:
    """Read a question set file (either shape, see module docstring)."""
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    items: list[EvalItem] = []
    if "questions" in spec:
        for raw in spec["questions"]:
            kind = QuestionKind(raw["kind"])
            question = Question(kind=kind, text=raw["text"], options=raw.get("options", []),
                                allow_not_stated=raw.get("allow_not_stated", False))
            expect = _yesno_expect(raw["expect"]) if kind is QuestionKind.YESNO else raw["expect"]
            items.append(EvalItem(id=str(raw["id"]), question=question, expect=expect,
                                  level=raw.get("level", "unspecified"), page=raw.get("page"),
                                  read=raw.get("read", "text"), doc=raw.get("doc")))
    else:
        option_sets = spec.get("option_sets", {})
        for case in spec["cases"]:
            for raw in case["questions"]:
                kind = {"yesno": QuestionKind.YESNO, "choice": QuestionKind.CHOICE,
                        "box": QuestionKind.LOCATE, "score": QuestionKind.SCALE}[raw["type"]]
                options_map: dict[str, str] = {}
                if kind in (QuestionKind.CHOICE, QuestionKind.SCALE):
                    # options: a named option set, a {key: label} object, or a list of labels
                    # (scale levels from lowest to highest).
                    opts = raw.get("options", raw.get("levels"))
                    opts = option_sets[opts] if isinstance(opts, str) else opts
                    options_map = {str(o): str(o) for o in opts} if isinstance(opts, list) else opts
                question = Question(kind=kind, text=raw["ask"], options=list(options_map.values()),
                                    allow_not_stated=False)
                if kind is QuestionKind.YESNO:
                    expect = _yesno_expect(raw["expect"])
                elif kind in (QuestionKind.CHOICE, QuestionKind.SCALE):
                    expect = options_map[raw["expect"]]
                else:
                    words = raw.get("expect_word")
                    expect = "|".join(words) if isinstance(words, list) else str(words)
                items.append(EvalItem(
                    id=f"{case['id']}/{raw['id']}", question=question, expect=expect,
                    level=raw.get("level", "unspecified"), page=case["page"],
                    read=case.get("as", "text"), append=case.get("append", ""),
                    text_only=bool(case.get("text_only"))))
    pdf = spec.get("pdf")
    if pdf and not Path(pdf).is_absolute():
        pdf = str((path.parent / pdf).resolve())
    return EvalSet(name=path.stem, pdf=pdf, items=items)


# -- scoring --------------------------------------------------------------------

def word_boxes(pdf: str | Path | bytes, page_number: int, word: str) -> list[Box]:
    """Where ``word`` appears on a PDF page, as fractions of the rendered page image.

    ``pdf`` is a path or the PDF's bytes. Boxes are in the same space as the image Jev
    sees: the visible area (crop box) with the page's ``/Rotate`` applied.
    """
    boxes: list[Box] = []
    with _PDFIUM_LOCK:
        document = pdfium.PdfDocument(pdf if isinstance(pdf, bytes) else str(pdf))
        try:
            page = document[page_number - 1]
            x0, y0, x1, y1 = page.get_bbox()  # crop box ∩ media box: what gets rendered
            width, height = (x1 - x0) or 1.0, (y1 - y0) or 1.0
            rotation = page.get_rotation() % 360

            def to_image(x: float, y: float) -> tuple[float, float]:
                """PDF point -> fractions of the rendered image (y down)."""
                fx, fy = (x - x0) / width, 1 - (y - y0) / height
                if rotation == 90:
                    return 1 - fy, fx
                if rotation == 180:
                    return 1 - fx, 1 - fy
                if rotation == 270:
                    return fy, 1 - fx
                return fx, fy

            textpage = page.get_textpage()
            searcher = textpage.search(word, match_case=True, match_whole_word=False)
            while (found := searcher.get_next()) is not None:
                start, count = found
                xs: list[float] = []
                ys: list[float] = []
                for i in range(start, start + count):
                    left, bottom, right, top = textpage.get_charbox(i)
                    for corner in (to_image(left, bottom), to_image(right, top)):
                        xs.append(corner[0])
                        ys.append(corner[1])
                boxes.append(Box(left=min(xs), right=max(xs), top=min(ys), bottom=max(ys)))
            searcher.close()
            textpage.close()
        finally:
            document.close()
    return boxes


def _box_hit(box: Box, targets: list[Box], margin: float = 0.02, max_area: float = 0.25) -> bool:
    area = (box.right - box.left) * (box.bottom - box.top)
    if area > max_area:
        return False
    return any(not (box.right < t.left - margin or box.left > t.right + margin
                    or box.bottom < t.top - margin or box.top > t.bottom + margin)
               for t in targets)


def is_correct(item: EvalItem, answer: Answer, pdf: str | Path | bytes | None,
               page: int | None) -> bool:
    kind = item.question.kind
    if kind is QuestionKind.YESNO:
        return (answer.p_yes or 0.0) >= 0.5 if item.expect == "yes" else (answer.p_yes or 0.0) < 0.5
    if kind in (QuestionKind.CHOICE, QuestionKind.SCALE):
        return (answer.label or "").strip().lower() == item.expect.strip().lower()
    if answer.box is None or pdf is None or page is None:
        return False
    targets = [b for w in item.expect.split("|") for b in word_boxes(pdf, page, w)]
    return _box_hit(answer.box, targets)


# -- running --------------------------------------------------------------------

async def run_eval(evalset: EvalSet, collection: Collection, client: JevClient, *,
                   run_mode: str = "system", mode: Mode = Mode.AUTO, scope: Scope = Scope.AUTO,
                   concurrency: int = 4,
                   on_result: Callable[[ItemResult], None] | None = None) -> EvalReport:
    """Ask every item and score it. ``run_mode`` is "system" or "oracle"."""
    if run_mode not in ("system", "oracle"):
        raise ValueError("run_mode must be 'system' or 'oracle'")
    engine = Engine(client)
    started = time.time()
    page_ids = {(p.doc_name, p.number): p.id for p in collection.pages}
    single_doc = len(collection.documents) == 1
    docs_by_name = {d.name: d for d in collection.documents}
    set_doc = _document_at(collection, evalset.pdf)  # the set's "pdf", when it was loaded
    default_doc = (collection.documents[0].name if single_doc
                   else set_doc.name if set_doc else None)
    default_pdf: str | bytes | None = evalset.pdf or (
        _pdf_source(collection.documents[0]) if single_doc else None)
    limiter = asyncio.Semaphore(max(1, concurrency))

    def page_id(item: EvalItem, number: int) -> str | None:
        if item.doc:
            return page_ids.get((item.doc, number))
        if single_doc:
            return page_ids.get((collection.documents[0].name, number))
        return None

    def scoring_pdf(item: EvalItem) -> str | bytes | None:
        """The PDF to look up word positions in: the item's document, else the set's PDF."""
        doc = docs_by_name.get(item.doc) if item.doc else None
        return _pdf_source(doc) if doc is not None else default_pdf

    def ask_options(item: EvalItem) -> AskOptions:
        if not item.doc:
            return AskOptions(mode=mode, scope=scope)
        ids = [p.id for p in collection.pages if p.doc_name == item.doc]
        if not ids:
            raise JevkitError(f"{item.id}: document {item.doc!r} is not in the collection.")
        return AskOptions(mode=mode, scope=scope, page_ids=ids)

    def failed(item: EvalItem, exc: Exception, t0: float) -> ItemResult:
        if isinstance(exc, JevkitError):
            message = exc.message
        else:
            message = f"{type(exc).__name__}: {exc}"[:300]
        usage = getattr(exc, "usage", None)
        return ItemResult(id=item.id, level=item.level, question=item.question.text,
                          expect=item.expect, got="", correct=False, certainty=0.0,
                          sure=False, needs_review=True, error=message,
                          usage=usage if isinstance(usage, Usage) else Usage(),
                          seconds=time.perf_counter() - t0)

    async def one(item: EvalItem) -> ItemResult:
        async with limiter:
            t0 = time.perf_counter()
            try:
                if run_mode == "oracle":
                    result = await _oracle(engine, collection, item, page_id)
                else:
                    result = await engine.ask(collection, item.question, ask_options(item))
            except Exception as exc:  # one broken item must not lose the rest of the run
                out = failed(item, exc, t0)
                if on_result:
                    on_result(out)
                return out
            evidence = [e.page_number for e in result.evidence]
            evidence_pairs = [(e.doc_name, e.page_number) for e in result.evidence]
            expected_page = item.page if isinstance(item.page, int) else None
            target_doc = item.doc or default_doc  # the document the expected page is in
            scoring_error: str | None = None
            try:
                correct = is_correct(item, result.answer, scoring_pdf(item), (
                    expected_page if expected_page is not None
                    else (evidence[0] if evidence else None)))
            except Exception as exc:  # scoring must never lose answers already paid for
                correct = False
                scoring_error = f"Could not score this answer: {type(exc).__name__}: {exc}"[:300]
            if item.page == "all":
                page_hit: bool | None = result.scope is Scope.ALL
            elif expected_page is not None:
                # The page must be in the right document, not just have the right number.
                page_hit = ((target_doc, expected_page) in evidence_pairs if target_doc
                            else expected_page in evidence)
            else:
                page_hit = None
            out = ItemResult(
                id=item.id, level=item.level, question=item.question.text, expect=item.expect,
                got=result.answer.label, correct=correct, certainty=result.answer.certainty,
                sure=result.answer.sure, needs_review=result.needs_review,
                scope=result.scope.value, read_as=result.read_as, page_hit=page_hit,
                evidence_pages=evidence[:20], usage=result.usage, seconds=result.seconds,
                error=scoring_error,
                detail={"probabilities": result.answer.probabilities, "p_yes": result.answer.p_yes,
                        "attempts": len(result.attempts), "notes": result.notes})
            if on_result:
                on_result(out)
            return out

    results = await asyncio.gather(*(one(item) for item in evalset.items))
    return EvalReport(name=evalset.name, run_mode=run_mode, model=client.settings.model,
                      items=list(results), started=started, seconds=time.time() - started)


def _pdf_source(document: Document) -> str | bytes | None:
    """A PDF document's path, or its bytes when it was not loaded from a file."""
    if document.kind != "pdf":
        return None
    return str(document.path) if document.path else document.data


def _document_at(collection: Collection, path: str | None) -> Document | None:
    """The collection's document loaded from ``path``, if any."""
    if not path:
        return None
    try:
        target = Path(path).resolve()
    except OSError:
        return None
    for document in collection.documents:
        if document.path is not None and Path(document.path).resolve() == target:
            return document
    return None


async def _oracle(engine: Engine, collection: Collection, item: EvalItem,
                  page_id: Callable[[EvalItem, int], str | None]):
    """Ask on the item's own page, read as the set says."""
    from .engine import AskResult, Attempt, PageRef

    if item.page == "all":
        return await engine.ask(collection, item.question,
                                AskOptions(mode=Mode.TEXT if item.read == "text" else Mode.IMAGE,
                                           scope=Scope.ALL))
    if not isinstance(item.page, int):
        raise JevkitError(f"{item.id}: oracle mode needs a page number.")
    pid = page_id(item, item.page)
    if pid is None:
        raise JevkitError(f"{item.id}: page {item.page} not found in the collection.")
    page = collection.page(pid)
    if item.read == "image" and not item.text_only:
        data = await collection.image_async(page)
        from .client import image_part
        state: Any = [image_part(data)]
        read_as = "image"
    else:
        state = page.text + item.append
        read_as = "text"
    t0 = time.perf_counter()
    answer, usage = await engine.client.ask(state, item.question)
    ref = PageRef.of(page)
    return AskResult(question=item.question, answer=answer, needs_review=not answer.sure,
                     scope=Scope.PAGE, read_as=read_as, evidence=[ref],
                     attempts=[Attempt(pages=[ref], read_as=read_as, answer=answer, usage=usage)],
                     usage=usage, seconds=round(time.perf_counter() - t0, 3))
