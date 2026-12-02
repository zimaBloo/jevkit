"""Answering questions about a collection.

:class:`Engine` turns "a question about a folder" into Jev requests:

1. **Scope.** Should Jev read one page, or everything at once? With
   ``scope="auto"`` Jev itself decides whether the question needs combining
   facts from several pages (counting, comparing); if so and the collection is
   small enough, all page texts go in one request.
2. **Find.** Pages are ranked by keywords, then Jev checks the top candidates,
   plus pages without a text layer (up to ``max_image_candidates``), for
   relevance in parallel.
3. **Answer.** The best page is read as text, image or both (``mode``). If the
   answer is unsure or "not stated", the next relevant page is tried.
4. **Report.** :class:`AskResult` has the answer, the pages it came from, every
   attempt, the cost, and ``needs_review`` when Jev was not sure.

Example::

    collection = Collection.from_path("~/Downloads/drawings")
    async with JevClient() as jev:
        result = await Engine(jev).ask(collection, Question.yesno("Is sample F1 highlighted?"))
    print(result.answer.label, result.evidence[0].doc_name, result.evidence[0].page_number)
"""

from __future__ import annotations

import contextlib
import time
from collections import OrderedDict
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .client import JevClient, Usage, image_part, text_part
from .collection import Collection
from .documents import Page
from .errors import DocumentError, JevkitError, JevRequestError
from .questions import Answer, Question, QuestionKind
from .retrieval import Candidate, combined_ranking, judge_relevance

# Ask whether answering requires combining information across the collection.
_WHOLE_QUESTION = Question.yesno(
    "Is this a question about the collection as a whole: does it ask to count, list, rank or "
    "compare items across several pages, sheets or documents (for example 'how many "
    "sheets...', 'which sheet has the highest...')? Answer no if it asks about one specific "
    "item, even if that item first has to be found."
)


class Mode(StrEnum):
    """What Jev reads on each page."""

    AUTO = "auto"    #: text and the page image together when the page has one
    TEXT = "text"    #: the text layer only (cheapest)
    IMAGE = "image"  #: the rendered page only (for scans and drawings)


class Scope(StrEnum):
    """How much of the collection one answer may draw on."""

    AUTO = "auto"  #: let Jev decide per question
    PAGE = "page"  #: the most relevant page(s), one at a time
    ALL = "all"    #: every page in one request (cross-page questions)


class AskOptions(BaseModel):
    mode: Mode = Mode.AUTO
    scope: Scope = Scope.AUTO
    #: Text used to find pages, when it should differ from the question (e.g. a claim being
    #: checked). Defaults to the question text.
    query: str | None = None
    #: Only consider these pages (ids from the collection).
    page_ids: list[str] | None = None


class PageRef(BaseModel):
    page_id: str
    doc_id: str
    doc_name: str
    page_number: int
    page_count: int
    relevance: float | None = None
    keyword_score: float = 0.0
    identifier_match: float = 0.0

    @classmethod
    def of(cls, page: Page, candidate: Candidate | None = None) -> PageRef:
        return cls(page_id=page.id, doc_id=page.doc_id, doc_name=page.doc_name,
                   page_number=page.number, page_count=page.page_count,
                   relevance=candidate.relevance if candidate else None,
                   keyword_score=round(candidate.keyword_score, 3) if candidate else 0.0,
                   identifier_match=candidate.identifier_match if candidate else 0.0)


class Attempt(BaseModel):
    pages: list[PageRef]
    read_as: str  # "text" | "image" | "text+image" | "all pages (text)" ...
    answer: Answer
    usage: Usage


class AskResult(BaseModel):
    question: Question
    answer: Answer
    needs_review: bool
    scope: Scope
    read_as: str
    evidence: list[PageRef]
    candidates: list[PageRef] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    usage: Usage
    seconds: float
    notes: list[str] = Field(default_factory=list)


def _page_name(page: Page) -> str:
    return page.doc_name if page.page_count == 1 else f"{page.doc_name} p. {page.number}"


class _Meter:
    """Running usage of one ``Engine.ask`` call, kept even when the call fails."""

    def __init__(self) -> None:
        self.usage = Usage()

    def add(self, usage: Usage) -> None:
        self.usage = self.usage + usage


class Engine:
    """Answers :class:`Question` objects about a :class:`Collection`."""

    #: Most page images sent in one whole-collection request.
    MAX_ALL_IMAGES = 20
    #: Lowest relevance at which a second or third page is still tried.
    MIN_FOLLOWUP_RELEVANCE = 0.25
    #: Resolution for relevance checks and whole-collection image requests.
    LOW_DPI = 60

    def __init__(self, client: JevClient) -> None:
        self.client = client
        self.settings = client.settings
        self._whole_cache: OrderedDict[str, float] = OrderedDict()

    # -- public ----------------------------------------------------------------
    async def ask(self, collection: Collection, question: Question,
                  options: AskOptions | None = None) -> AskResult:
        """Answer ``question`` from ``collection``.

        On failure the raised :class:`JevkitError` carries ``usage``: what was already spent
        (scope probe, relevance checks, earlier attempts), so callers can still count it.
        Other exceptions get the same ``usage`` attribute when they can hold one.
        """
        options = options or AskOptions()
        meter = _Meter()
        try:
            return await self._ask(collection, question, options, meter)
        except JevkitError as exc:
            exc.usage = meter.usage + (exc.usage or Usage())
            raise
        except ValidationError as exc:  # e.g. a probe built from the question is invalid
            issues = exc.errors()
            detail = str(issues[0].get("msg", "")) if issues else str(exc)
            error = JevRequestError(f"The question could not be asked: {detail}")
            error.usage = meter.usage
            raise error from exc
        except Exception as exc:  # unexpected: keep what was spent for the caller's accounts
            if getattr(exc, "usage", None) is None:
                with contextlib.suppress(AttributeError, TypeError):
                    exc.usage = meter.usage  # type: ignore[attr-defined]
            raise

    async def _ask(self, collection: Collection, question: Question, options: AskOptions,
                   meter: _Meter) -> AskResult:
        started = time.perf_counter()
        pages = self._pages(collection, options.page_ids)
        notes: list[str] = []
        mode = options.mode
        query = (options.query or "").strip() or question.text

        if question.kind is QuestionKind.LOCATE:
            # A box only makes sense on a page image, so text files are left out entirely.
            pages = [p for p in pages if p.can_render]
            if not pages:
                raise JevRequestError("Locating needs PDF pages or images; this material is text.")
            mode = Mode.IMAGE

        scope = options.scope
        if scope is Scope.AUTO:
            scope = await self._choose_scope(pages, question, notes, meter)
        elif scope is Scope.ALL:
            if question.kind is QuestionKind.LOCATE:
                notes.append("Locating works on one page at a time; used the best page.")
                scope = Scope.PAGE
            elif sum(len(p.text) for p in pages) > self.settings.max_whole_chars:
                notes.append("The collection is too large to read in one request; "
                              "answered from the most relevant pages instead.")
                scope = Scope.PAGE

        if scope is Scope.ALL:
            result = await self._ask_all(collection, pages, question, mode, notes, meter)
        else:
            result = await self._ask_pages(collection, pages, question, query, mode, notes, meter)
        result.usage = meter.usage
        result.seconds = round(time.perf_counter() - started, 3)
        return result

    # -- scope -----------------------------------------------------------------
    def _pages(self, collection: Collection, page_ids: list[str] | None) -> list[Page]:
        if page_ids:
            return [collection.page(pid) for pid in dict.fromkeys(page_ids)]
        if not collection.pages:
            raise DocumentError("The collection has no pages.")
        return collection.pages

    async def _choose_scope(self, pages: list[Page], question: Question, notes: list[str],
                            meter: _Meter) -> Scope:
        if len(pages) == 1 or question.kind is QuestionKind.LOCATE:
            return Scope.PAGE
        p_whole = await self._needs_whole(question.text, meter)
        if p_whole < 0.5:
            return Scope.PAGE
        if sum(len(p.text) for p in pages) > self.settings.max_whole_chars:
            notes.append("This looks like a question about the whole collection, but it is too "
                         "large to read at once; answered from the most relevant pages.")
            return Scope.PAGE
        return Scope.ALL

    async def _needs_whole(self, text: str, meter: _Meter | None = None) -> float:
        key = " ".join(text.lower().split())
        if key in self._whole_cache:
            self._whole_cache.move_to_end(key)
            return self._whole_cache[key]
        answer, usage = await self.client.ask(f"Question: {text}", _WHOLE_QUESTION)
        if meter is not None:
            meter.add(usage)
        p = answer.p_yes or 0.0
        self._whole_cache[key] = p
        while len(self._whole_cache) > 512:
            self._whole_cache.popitem(last=False)
        return p

    # -- whole collection ------------------------------------------------------
    async def _ask_all(self, collection: Collection, pages: list[Page], question: Question,
                       mode: Mode, notes: list[str], meter: _Meter) -> AskResult:
        def block(page: Page) -> str:
            return f"=== {page.header} ===\n{page.text.strip()}"

        # In image mode pages that can be rendered are read as images only; text files
        # (which cannot be rendered) are still read as text.
        text_pages = [p for p in pages if not (mode is Mode.IMAGE and p.can_render)]
        text = "\n\n".join(block(p) for p in text_pages)
        image_pages = [p for p in pages if p.can_render and (mode is Mode.IMAGE or not p.has_text)]
        if mode is Mode.TEXT:
            image_pages = []
        truncated_images = len(image_pages) > self.MAX_ALL_IMAGES
        if truncated_images:
            notes.append(f"Only the first {self.MAX_ALL_IMAGES} of {len(image_pages)} page "
                         "images were included.")
            image_pages = image_pages[: self.MAX_ALL_IMAGES]
        if image_pages:
            parts: list[dict[str, Any]] = [text_part(text)] if text_pages else []
            for page in image_pages:
                data = await collection.image_async(page, dpi=self.LOW_DPI)
                parts += [text_part(f"=== {page.header} (image) ==="), image_part(data)]
            state: Any = parts
            read_as = ("all pages (images)" if mode is Mode.IMAGE and not text_pages
                       else "all pages (text + images)")
        else:
            state, read_as = text, "all pages (text)"
        # Evidence: only pages whose text or image was actually sent.
        imaged = {p.id for p in image_pages}
        text_ids = {p.id for p in text_pages if p.text.strip()}
        sent = [p for p in pages if p.id in imaged or p.id in text_ids]
        # Pages that could have been read but were not (an empty text file has nothing to read).
        left_out = [p for p in pages
                    if p.id not in imaged and p.id not in text_ids and p.can_render]
        if left_out:
            names = ", ".join(_page_name(p) for p in left_out[:5])
            more = f" and {len(left_out) - 5} more" if len(left_out) > 5 else ""
            fit = f"only {self.MAX_ALL_IMAGES} page images fit in one request"
            why = ("they have no text layer; read them with mode auto or image"
                   if mode is Mode.TEXT else fit if mode is Mode.IMAGE
                   else f"they have no text layer, and {fit}")
            notes.append(f"{len(left_out)} page(s) were not read ({why}): {names}{more}.")
        answer, usage = await self.client.ask(state, question)
        meter.add(usage)
        refs = [PageRef.of(p) for p in sent]
        attempt = Attempt(pages=refs, read_as=read_as, answer=answer, usage=usage)
        return AskResult(question=question, answer=answer,
                         needs_review=not answer.sure or bool(left_out) or truncated_images,
                         scope=Scope.ALL, read_as=read_as, evidence=refs, attempts=[attempt],
                         usage=meter.usage, seconds=0.0, notes=notes)

    # -- best pages --------------------------------------------------------------
    async def _candidates(self, collection: Collection, pages: list[Page], query: str,
                          notes: list[str], meter: _Meter) -> list[Candidate]:
        if len(pages) == 1:
            return [Candidate(page=pages[0])]
        scores = collection.index.scores(query)
        id_match = collection.index.identifier_matches(query)
        position = {p.id: i for i, p in enumerate(collection.pages)}
        ranked = sorted(pages, key=lambda p: (-id_match[position[p.id]],
                                              -scores[position[p.id]]))
        # Text candidates: pages with a text layer, and text-file chunks with any text at all
        # (a short file such as "Gate code: 4512" has nothing else to be found by).
        chosen = [p for p in ranked if p.has_text or (not p.can_render and p.text.strip())]
        chosen = chosen[: self.settings.max_candidates]
        # Pages without a text layer: keywords cannot rank them, so all are checked, up to a limit.
        image_only = [p for p in ranked if not p.has_text and p.can_render]
        limit = max(0, self.settings.max_image_candidates)
        chosen += image_only[:limit]
        if not chosen:  # only blank pages, or max_image_candidates=0 with scans only
            chosen = ranked[: self.settings.max_candidates]
        chosen_ids = {p.id for p in chosen}
        skipped = sum(1 for p in image_only if p.id not in chosen_ids)
        if skipped:
            notes.append(f"{skipped} of {len(image_only)} pages without a text layer were not "
                         f"checked (max_image_candidates is {limit}).")
        candidates = [Candidate(page=p, keyword_score=scores[position[p.id]],
                                identifier_match=id_match[position[p.id]]) for p in chosen]
        if len(candidates) == 1:
            return candidates
        states = [await self._relevance_state(collection, c.page) for c in candidates]
        try:
            meter.add(await judge_relevance(self.client, candidates, query, states))
        except JevkitError as exc:  # count the checks that did succeed before re-raising
            meter.add(exc.usage or Usage())
            exc.usage = None
            raise
        return combined_ranking(candidates)

    async def _relevance_state(self, collection: Collection, page: Page) -> Any:
        if page.has_text or not page.can_render:
            return page.text_with_header()
        data = await collection.image_async(page, dpi=self.LOW_DPI)
        return [text_part(page.header), image_part(data)]

    async def _state(self, collection: Collection, page: Page, mode: Mode) -> tuple[Any, str]:
        """What Jev reads for one page, and a label for it."""
        use_image = page.can_render and (mode in (Mode.IMAGE, Mode.AUTO) or not page.has_text)
        use_text = page.has_text and mode in (Mode.TEXT, Mode.AUTO)
        if not page.can_render:
            use_text = True  # text files: only text exists
        if use_image:
            data = await collection.image_async(page)
            if use_text:
                return [text_part(page.text_with_header()), image_part(data)], "text+image"
            return [text_part(page.header), image_part(data)], "image"
        return page.text_with_header(), "text"

    @staticmethod
    def _good(answer: Answer) -> bool:
        return answer.sure and not answer.not_stated

    async def _ask_pages(self, collection: Collection, pages: list[Page], question: Question,
                         query: str, mode: Mode, notes: list[str], meter: _Meter) -> AskResult:
        candidates = await self._candidates(collection, pages, query, notes, meter)
        attempts: list[Attempt] = []
        tries = 1 if question.kind is QuestionKind.LOCATE else max(1, self.settings.max_attempts)
        for candidate in candidates:
            if len(attempts) >= tries:
                break
            # After the first page, skip pages that neither look relevant nor carry the
            # question's identifier; a relevant page ranked after them is still tried.
            if (attempts and (candidate.relevance or 0.0) < self.MIN_FOLLOWUP_RELEVANCE
                    and not candidate.identifier_match):
                continue
            state, read_as = await self._state(collection, candidate.page, mode)
            answer, cost = await self.client.ask(state, question)
            meter.add(cost)
            attempts.append(Attempt(pages=[PageRef.of(candidate.page, candidate)],
                                    read_as=read_as, answer=answer, usage=cost))
            if self._good(answer):
                break

        best = self._pick(attempts)
        if len(attempts) > 1:
            notes.append(f"Tried {len(attempts)} pages; the answer comes from the clearest one.")
        top = candidates[0]
        if (top.relevance is not None and top.relevance < 0.1 and not top.identifier_match
                and top.keyword_score == 0):
            notes.append("No page looked clearly relevant; check the evidence.")
        return AskResult(
            question=question, answer=best.answer,
            needs_review=not self._good(best.answer) and not (
                best.answer.not_stated and best.answer.sure),
            scope=Scope.PAGE, read_as=best.read_as, evidence=best.pages,
            candidates=[PageRef.of(c.page, c) for c in candidates[:8]],
            attempts=attempts, usage=meter.usage, seconds=0.0, notes=notes)

    @classmethod
    def _pick(cls, attempts: list[Attempt]) -> Attempt:
        for attempt in attempts:  # attempts are in relevance order
            if cls._good(attempt.answer):
                return attempt
        answered = [a for a in attempts if not a.answer.not_stated]
        if answered:
            best = max(answered, key=lambda a: a.answer.certainty)
            if best.answer.certainty >= 0.5:
                return best
        return max(attempts, key=lambda a: a.answer.certainty)
