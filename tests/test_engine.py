"""Engine: scope choice, page finding, follow-up attempts, picking, review flags, usage.

All tests use :class:`conftest.FakeJev`, which answers from the state's text, so
no HTTP is involved and every Jev call can be inspected.
"""

from __future__ import annotations

from typing import Any

import pytest
from conftest import FakeJev, choose, png_bytes, text_collection, yes

from jevkit import (
    AskOptions,
    Collection,
    DocumentError,
    Engine,
    JevRequestError,
    Mode,
    NotFoundError,
    Question,
    Scope,
    Settings,
    Usage,
)
from jevkit.engine import Attempt, PageRef
from jevkit.questions import NOT_STATED_LABEL, Answer, parse_answer

COST = 0.001

SHEETS = {
    "k1.txt": "Sheet K1. Synthetic roof sample: foam board, paper. Fire resistance R45.",
    "k2.txt": "Sheet K2. Synthetic floor sample: cardboard base. Fire resistance R75.",
    "f4.txt": "Sheet F4. Synthetic wall sample beside test station. Sound insulation 57 dB.",
    "b1.txt": "Sheet B1. Synthetic panel sample: wood-foam-wood. U-value 0.23 W/m2K.",
    "z1.txt": "Sheet Z1. Synthetic ceiling sample with painted dots.",
}


def engine(jev: FakeJev) -> Engine:
    return Engine(jev)  # type: ignore[arg-type]  # FakeJev quacks like JevClient


def sheets(settings: Settings | None = None, **extra: str) -> Collection:
    return text_collection({**SHEETS, **extra}, settings)


def page_named(collection: Collection, name: str) -> Any:
    return next(p for p in collection.pages if p.doc_name == name)


def answer(question: Question, raw: dict[str, Any], threshold: float = 0.9) -> Answer:
    return parse_answer(question, raw, sure_threshold=threshold)


def attempt(question: Question, raw: dict[str, Any], name: str = "p") -> Attempt:
    ref = PageRef(page_id=name, doc_id="d", doc_name=name, page_number=1, page_count=1)
    return Attempt(pages=[ref], read_as="text", answer=answer(question, raw), usage=Usage())


# -- scope ----------------------------------------------------------------------

async def test_auto_scope_reads_everything_when_the_question_is_about_the_whole_set() -> None:
    question = Question.choice("How many sheets have fire resistance R45 or more?",
                               ["1", "2", "3"])
    jev = FakeJev(whole=0.95, cost=COST, answer=lambda text, q: choose(q, "2", 0.96))
    result = await engine(jev).ask(sheets(), question)

    assert result.scope is Scope.ALL
    assert result.read_as == "all pages (text)"
    assert result.answer.label == "2"
    assert result.needs_review is False
    assert [r.doc_name for r in result.evidence] == list(SHEETS)
    assert len(jev.calls_of("scope")) == 1
    assert jev.calls_of("relevance") == []
    (call,) = jev.calls_of("answer")
    for name, text in SHEETS.items():
        assert f"=== Document: {name}, page 1 of 1 ===\n{text}" in call.text
    assert result.usage.requests == 2
    assert result.usage.cost == pytest.approx(2 * COST)
    assert len(result.attempts) == 1


async def test_auto_scope_uses_pages_when_the_probe_says_no() -> None:
    jev = FakeJev(whole=0.1, relevance=lambda t: 0.9 if "F4" in t else 0.05)
    result = await engine(jev).ask(sheets(), Question.yesno("Is the F4 wall 57 dB?"))
    assert result.scope is Scope.PAGE
    assert result.notes == []
    assert len(jev.calls_of("scope")) == 1
    assert len(jev.calls_of("relevance")) == len(SHEETS)


async def test_auto_scope_falls_back_to_pages_when_the_set_is_too_large() -> None:
    settings = Settings(max_whole_chars=100)
    jev = FakeJev(settings, whole=0.95, relevance=lambda t: 0.9 if "R45" in t else 0.1)
    result = await engine(jev).ask(sheets(settings), Question.yesno("How many sheets say R45?"))
    assert result.scope is Scope.PAGE
    assert any("too large to read at once" in n for n in result.notes)
    assert len(jev.calls_of("relevance")) == len(SHEETS)
    # the probe still cost a request, and it is counted
    assert result.usage.requests == len(jev.calls)


async def test_scope_probe_is_cached_per_question_text() -> None:
    jev = FakeJev(whole=0.95)
    eng = engine(jev)
    collection = sheets()
    await eng.ask(collection, Question.yesno("How many sheets say R45?"))
    result = await eng.ask(collection, Question.yesno("  how many SHEETS   say R45?"))
    assert len(jev.calls_of("scope")) == 1
    assert result.scope is Scope.ALL
    assert result.usage.requests == 1  # the cached probe costs nothing


async def test_explicit_all_scope_skips_the_probe() -> None:
    jev = FakeJev(whole=0.0)
    result = await engine(jev).ask(sheets(), Question.yesno("Any R75?"),
                                   AskOptions(scope=Scope.ALL))
    assert result.scope is Scope.ALL
    assert jev.calls_of("scope") == []


async def test_explicit_all_scope_that_is_too_large_uses_pages() -> None:
    settings = Settings(max_whole_chars=100)
    jev = FakeJev(settings)
    result = await engine(jev).ask(sheets(settings), Question.yesno("Any R75?"),
                                   AskOptions(scope=Scope.ALL))
    assert result.scope is Scope.PAGE
    assert any("too large to read in one request" in n for n in result.notes)


async def test_explicit_page_scope_skips_the_probe() -> None:
    jev = FakeJev(whole=1.0)
    result = await engine(jev).ask(sheets(), Question.yesno("How many sheets say R45?"),
                                   AskOptions(scope=Scope.PAGE))
    assert result.scope is Scope.PAGE
    assert jev.calls_of("scope") == []


async def test_all_scope_with_page_images() -> None:
    collection = Collection.from_files(
        [("notes.txt", ("Notes about the plans. " * 4).encode()),
         ("plan.png", png_bytes())], settings=Settings())
    for mode, read_as, has_text in [
        (Mode.AUTO, "all pages (text + images)", True),
        (Mode.IMAGE, "all pages (text + images)", True),
        (Mode.TEXT, "all pages (text)", True),
    ]:
        jev = FakeJev()
        result = await engine(jev).ask(collection, Question.yesno("Anything?"),
                                       AskOptions(scope=Scope.ALL, mode=mode))
        assert result.read_as == read_as
        (call,) = jev.calls_of("answer")
        assert call.has_image is (mode is not Mode.TEXT)
        # A text file has no image, so it is read as text in every mode, image mode included.
        assert ("Notes about the plans" in call.text) is has_text
        sent = {"notes.txt"} | ({"plan.png"} if mode is not Mode.TEXT else set())
        assert {r.doc_name for r in result.evidence} == sent


async def test_all_scope_includes_at_most_20_page_images() -> None:
    collection = Collection.from_files([(f"scan{i:02}.png", png_bytes((40, 30)))
                                        for i in range(21)], settings=Settings())
    jev = FakeJev()
    result = await engine(jev).ask(collection, Question.yesno("Any red page?"),
                                   AskOptions(scope=Scope.ALL, mode=Mode.IMAGE))
    assert any("Only the first 20 of 21 page images" in n for n in result.notes)
    assert any("1 page(s) were not read (only 20 page images fit in one request)" in n
               and "scan20.png" in n for n in result.notes)
    (call,) = jev.calls_of("answer")
    assert sum(1 for p in call.state if p["type"] == "image_url") == 20
    assert result.read_as == "all pages (images)"
    # Evidence lists only the pages Jev was actually shown.
    assert [r.doc_name for r in result.evidence] == [f"scan{i:02}.png" for i in range(20)]
    assert result.attempts[0].pages == result.evidence
    assert result.answer.sure
    assert result.needs_review  # a sure model has still not seen the whole collection


async def test_all_scope_image_mode_keeps_text_files() -> None:
    collection = Collection.from_files(
        [("plan.png", png_bytes()),
         ("spec.txt", b"Room schedule. Room 101 office, Room 102 storage. Total rooms: 2.")],
        settings=Settings())
    jev = FakeJev()
    result = await engine(jev).ask(collection, Question.yesno("Are there two rooms?"),
                                   AskOptions(scope=Scope.ALL, mode=Mode.IMAGE))
    (call,) = jev.calls_of("answer")
    assert "Total rooms: 2." in call.text
    assert call.has_image
    assert [r.doc_name for r in result.evidence] == ["plan.png", "spec.txt"]
    assert result.notes == []


async def test_truncated_images_need_review_even_when_short_ocr_text_was_sent(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Engine, "MAX_ALL_IMAGES", 1)
    collection = Collection.from_files(
        [("first.png", png_bytes()), ("second.png", png_bytes())])
    for page in collection.pages:
        page.text = "Scan label"  # incomplete OCR, below the usable-text threshold
        assert not page.has_text
    result = await engine(FakeJev()).ask(collection, Question.yesno("Are all samples blue?"),
                                         AskOptions(scope=Scope.ALL, mode=Mode.AUTO))
    assert len(result.evidence) == 2  # both labels were sent, but only one full image
    assert result.answer.sure
    assert result.needs_review
    assert any("Only the first 1 of 2" in note for note in result.notes)


async def test_all_scope_text_mode_leaves_out_pages_without_text() -> None:
    collection = Collection.from_files(
        [("notes.txt", ("Notes about the plans. " * 4).encode()), ("plan.png", png_bytes())],
        settings=Settings())
    jev = FakeJev()
    result = await engine(jev).ask(collection, Question.yesno("Anything?"),
                                   AskOptions(scope=Scope.ALL, mode=Mode.TEXT))
    assert [r.doc_name for r in result.evidence] == ["notes.txt"]
    assert any("not read" in n and "plan.png" in n and "mode auto or image" in n
               for n in result.notes)
    assert result.answer.sure
    assert result.needs_review


async def test_all_scope_empty_text_file_is_neither_evidence_nor_a_note() -> None:
    collection = text_collection({"a.txt": "Wall A is red. " * 5, "empty.txt": "   \n  "})
    for mode in Mode:
        result = await engine(FakeJev()).ask(collection, Question.yesno("Is wall A red?"),
                                             AskOptions(scope=Scope.ALL, mode=mode))
        assert [r.doc_name for r in result.evidence] == ["a.txt"]
        assert result.notes == []


async def test_scope_cache_is_bounded() -> None:
    eng = engine(FakeJev(whole=0.2))
    for i in range(520):
        await eng._needs_whole(f"Question number {i}?")
    assert len(eng._whole_cache) == 512
    assert "question number 0?" not in eng._whole_cache
    assert "question number 519?" in eng._whole_cache


# -- locate ---------------------------------------------------------------------

def image_collection(*names: str) -> Collection:
    return Collection.from_files([(n, png_bytes()) for n in names], settings=Settings())


LOCATE = Question.locate("Locate the sound insulation requirement")
BOX = {"box": {"left": 0.1, "top": 0.9, "right": 0.3, "bottom": 0.95}, "confidence": 0.95}


async def test_locate_on_text_only_material_is_an_error() -> None:
    jev = FakeJev()
    with pytest.raises(JevRequestError, match="Locating needs PDF pages or images"):
        await engine(jev).ask(sheets(), LOCATE)
    assert jev.calls == []


async def test_locate_forces_image_mode_and_one_attempt() -> None:
    collection = image_collection("a.png", "b.png", "c.png")
    jev = FakeJev(relevance=lambda t: 0.9 if "b.png" in t else 0.2,
                  answer=lambda text, q: {"box": {"left": 0.1}, "confidence": 0.4})
    result = await engine(jev).ask(collection, LOCATE, AskOptions(mode=Mode.TEXT))
    assert result.read_as == "image"
    assert result.scope is Scope.PAGE
    assert jev.calls_of("scope") == []  # locating never reads the whole set
    assert len(result.attempts) == 1  # unsure, but boxes are not retried on other pages
    assert result.evidence[0].doc_name == "b.png"
    assert all(c.has_image for c in jev.calls)


async def test_locate_with_all_scope_falls_back_to_the_best_page() -> None:
    collection = image_collection("a.png", "b.png")
    jev = FakeJev(relevance=lambda t: 0.9 if "a.png" in t else 0.1,
                  answer=lambda text, q: BOX)
    result = await engine(jev).ask(collection, LOCATE, AskOptions(scope=Scope.ALL))
    assert result.scope is Scope.PAGE
    assert any("one page at a time" in n for n in result.notes)
    assert result.answer.label == "Found"
    assert result.evidence[0].doc_name == "a.png"


async def test_locate_ignores_text_files_in_a_mixed_collection() -> None:
    # The text file matches the question's words best, but a box needs a page image.
    collection = Collection.from_files(
        [("notes.txt", ("The sound insulation requirement is 57 dB. " * 3).encode()),
         ("plan.png", png_bytes())], settings=Settings())
    jev = FakeJev(relevance=lambda t: 0.95 if "sound" in t else 0.3,
                  answer=lambda text, q: BOX)
    result = await engine(jev).ask(collection, LOCATE)
    assert result.evidence[0].doc_name == "plan.png"
    assert result.read_as == "image"
    assert all(c.has_image for c in jev.calls_of("answer"))
    assert all("notes.txt" not in c.text for c in jev.calls)


# -- finding pages and follow-up attempts ---------------------------------------

async def test_best_page_is_found_and_read() -> None:
    question = Question.yesno("Is the sound insulation of the F4 partition wall 57 dB?")
    jev = FakeJev(relevance=lambda t: 0.95 if "F4" in t else 0.05,
                  answer=lambda text, q: yes(0.97 if "57 dB" in text else 0.5))
    result = await engine(jev).ask(sheets(), question, AskOptions(scope=Scope.PAGE))
    assert result.answer.label == "Yes"
    assert result.needs_review is False
    assert result.read_as == "text"
    assert [r.doc_name for r in result.evidence] == ["f4.txt"]
    assert result.evidence[0].relevance == pytest.approx(0.95)
    assert result.evidence[0].identifier_match == 1.0
    assert result.candidates[0].doc_name == "f4.txt"
    assert len(result.candidates) == len(SHEETS)
    assert len(result.attempts) == 1
    assert result.seconds >= 0


async def test_follow_up_attempts_stop_at_max_attempts() -> None:
    settings = Settings(max_attempts=3)
    jev = FakeJev(settings, relevance=lambda t: 0.9, answer=lambda text, q: yes(0.6))
    result = await engine(jev).ask(sheets(settings), Question.yesno("Is the wall steel?"),
                                   AskOptions(scope=Scope.PAGE))
    assert len(result.attempts) == 3
    assert len(jev.calls_of("answer")) == 3
    assert result.needs_review is True
    assert any("Tried 3 pages" in n for n in result.notes)
    tried = [a.pages[0].page_id for a in result.attempts]
    assert len(set(tried)) == 3


async def test_max_attempts_one_never_follows_up() -> None:
    settings = Settings(max_attempts=1)
    jev = FakeJev(settings, relevance=lambda t: 0.9, answer=lambda text, q: yes(0.6))
    result = await engine(jev).ask(sheets(settings), Question.yesno("Is the wall steel?"),
                                   AskOptions(scope=Scope.PAGE))
    assert len(result.attempts) == 1


async def test_follow_up_skips_pages_with_low_relevance() -> None:
    jev = FakeJev(relevance=lambda t: 0.95 if "F4" in t else 0.05,
                  answer=lambda text, q: yes(0.6))
    result = await engine(jev).ask(sheets(), Question.yesno("Is the F4 wall 57 dB?"),
                                   AskOptions(scope=Scope.PAGE))
    assert len(result.attempts) == 1
    assert result.needs_review is True


async def test_follow_up_still_tries_pages_naming_the_item() -> None:
    collection = sheets(**{"f7.txt": "Sheet F7. Synthetic wall sample. Blue labels on both sides.",
                           "f8.txt": "Sheet F8. Synthetic wall sample. Board with cotton wool."})
    question = Question.yesno("Are the F7 and F8 sample walls labelled?")
    jev = FakeJev(relevance=lambda t: 0.9 if "F7" in t else 0.05,
                  answer=lambda text, q: yes(0.6))
    result = await engine(jev).ask(collection, question, AskOptions(scope=Scope.PAGE))
    tried = [a.pages[0].doc_name for a in result.attempts]
    # F8 has low relevance but carries a code from the question; unrelated sheets are skipped
    assert tried == ["f7.txt", "f8.txt"]


async def test_follow_up_skips_a_low_relevance_page_and_tries_the_next_relevant_one() -> None:
    # b.txt repeats the question's words (best keywords) but is only a legend (relevance 0.05);
    # c.txt paraphrases (no keyword overlap) and holds the value (relevance 0.85). Combined
    # ranking puts b second and c third, all within max_attempts=3.
    texts = {
        "a.txt": "Partition wall acoustic rating. Partition wall acoustic rating details, one.",
        "b.txt": "Partition wall acoustic rating, acoustic rating partition wall, partition wall "
                 "acoustic rating: legend.",
        "c.txt": "Interior divider between shop and storage: sound reduction 44 decibels here.",
        "d.txt": "Roof structure: steel deck and mineral wool, nothing about interiors at all.",
    }
    relevance = {"a.txt": 0.9, "b.txt": 0.05, "c.txt": 0.85, "d.txt": 0.01}
    jev = FakeJev(
        relevance=lambda t: next(p for name, p in relevance.items() if name in t),
        answer=lambda text, q: yes(0.97 if "44 decibels" in text else 0.6))
    result = await engine(jev).ask(text_collection(texts),
                                   Question.yesno("Is the partition wall acoustic rating at "
                                                  "least 40 dB?"),
                                   AskOptions(scope=Scope.PAGE))
    assert [c.doc_name for c in result.candidates[:3]] == ["a.txt", "b.txt", "c.txt"]
    assert [a.pages[0].doc_name for a in result.attempts] == ["a.txt", "c.txt"]
    assert result.answer.label == "Yes"
    assert result.needs_review is False


async def test_not_stated_on_one_page_then_answered_on_the_next() -> None:
    question = Question.choice("What is the sound insulation requirement of the partition wall?",
                               ["41 dB", "57 dB"])
    texts = {"a.txt": "Partition wall type A. Sound insulation requirement: see other sheet.",
             "b.txt": "Partition wall type B. Sound insulation requirement 57 dB."}

    def respond(text: str, q: Question) -> dict[str, Any]:
        return choose(q, "57 dB" if "57 dB" in text else NOT_STATED_LABEL, 0.95)

    jev = FakeJev(relevance=lambda t: 0.9 if "type A" in t else 0.8, answer=respond)
    result = await engine(jev).ask(text_collection(texts), question, AskOptions(scope=Scope.PAGE))
    assert [a.pages[0].doc_name for a in result.attempts] == ["a.txt", "b.txt"]
    assert result.answer.label == "57 dB"
    assert result.evidence[0].doc_name == "b.txt"
    assert result.needs_review is False


async def test_max_candidates_limits_relevance_checks() -> None:
    settings = Settings(max_candidates=2)
    jev = FakeJev(settings)
    await engine(jev).ask(sheets(settings), Question.yesno("Is the F4 wall 57 dB?"),
                          AskOptions(scope=Scope.PAGE))
    assert len(jev.calls_of("relevance")) == 2


async def test_image_only_pages_are_always_candidates() -> None:
    collection = Collection.from_files(
        [*((n, t.encode()) for n, t in SHEETS.items()), ("scan.png", png_bytes())],
        settings=Settings(max_candidates=1))
    jev = FakeJev(collection.settings)
    await engine(jev).ask(collection, Question.yesno("Is the F4 wall 57 dB?"),
                          AskOptions(scope=Scope.PAGE))
    checked = jev.calls_of("relevance")
    assert len(checked) == 2  # the best text page plus the image-only page
    assert [c.has_image for c in checked] == [False, True]
    assert "scan.png" in checked[1].text


async def test_every_image_only_page_is_checked() -> None:
    # Keywords cannot rank scans and photos, so all of them are checked, not the first few.
    collection = Collection.from_files(
        [(f"photo_{i:02}.png", png_bytes((40, 30))) for i in range(1, 21)], settings=Settings())
    jev = FakeJev(relevance=lambda t: 0.95 if "photo_15" in t else 0.02,
                  answer=lambda text, q: yes(0.99 if "photo_15" in text else 0.5))
    result = await engine(jev).ask(collection, Question.yesno("Is there a fire door?"),
                                   AskOptions(scope=Scope.PAGE))
    assert len(jev.calls_of("relevance")) == 20
    assert result.evidence[0].doc_name == "photo_15.png"
    assert not any("not checked" in n for n in result.notes)


async def test_max_image_candidates_caps_image_checks_with_a_note() -> None:
    settings = Settings(max_image_candidates=5)
    collection = Collection.from_files(
        [(f"photo_{i:02}.png", png_bytes((40, 30))) for i in range(1, 9)], settings=settings)
    jev = FakeJev(settings)
    result = await engine(jev).ask(collection, Question.yesno("Is there a fire door?"),
                                   AskOptions(scope=Scope.PAGE))
    assert len(jev.calls_of("relevance")) == 5
    assert any("3 of 8 pages without a text layer were not checked" in n
               for n in result.notes)


async def test_image_candidates_note_counts_only_pages_not_checked() -> None:
    # With max_image_candidates=0 and scans only, the scans are still ranked and checked up
    # to max_candidates; the note must count only the ones left unchecked.
    settings = Settings(max_image_candidates=0, max_candidates=6)
    collection = Collection.from_files(
        [(f"photo_{i:02}.png", png_bytes((40, 30))) for i in range(1, 9)], settings=settings)
    jev = FakeJev(settings)
    result = await engine(jev).ask(collection, Question.yesno("Is there a fire door?"),
                                   AskOptions(scope=Scope.PAGE))
    assert len(jev.calls_of("relevance")) == 6
    assert any("2 of 8 pages without a text layer were not checked" in n
               for n in result.notes)


async def test_short_text_files_are_candidates() -> None:
    # A text file under the "has text" threshold is still found next to longer pages.
    collection = text_collection({
        "notes.txt": "General notes about the site. Deliveries go to the loading dock "
                     "behind the shop. Opening hours are posted at the entrance door.",
        "gate.txt": "Gate code: 4512",
    })
    gate = page_named(collection, "gate.txt")
    assert not gate.has_text and not gate.can_render
    jev = FakeJev(relevance=lambda t: 0.95 if "4512" in t else 0.05,
                  answer=lambda text, q: yes(0.99 if "4512" in text else 0.5))
    result = await engine(jev).ask(collection, Question.yesno("Is the gate code 4512?"),
                                   AskOptions(scope=Scope.PAGE))
    assert any("gate.txt" in c.text for c in jev.calls_of("relevance"))
    assert result.evidence[0].doc_name == "gate.txt"


async def test_blank_text_pages_are_not_candidates() -> None:
    collection = text_collection({"a.txt": "Wall A is red. " * 5, "b.txt": "   \n  "})
    jev = FakeJev()
    await engine(jev).ask(collection, Question.yesno("Is wall A red?"),
                          AskOptions(scope=Scope.PAGE))
    assert not any("b.txt" in c.text for c in jev.calls)


async def test_pages_with_very_little_text_are_still_candidates() -> None:
    # Every page is below the "has text" threshold and has no image: rank them anyway.
    collection = text_collection({"a.txt": "Wall A: red.", "b.txt": "Wall B: blue.",
                                  "c.txt": "Wall C: green."})
    assert not any(p.has_text or p.can_render for p in collection.pages)
    jev = FakeJev(relevance=lambda t: 0.9 if "blue" in t else 0.1)
    result = await engine(jev).ask(collection, Question.yesno("Is wall B blue?"),
                                   AskOptions(scope=Scope.PAGE))
    assert len(jev.calls_of("relevance")) == 3
    assert result.evidence[0].doc_name == "b.txt"


async def test_one_candidate_left_skips_relevance() -> None:
    settings = Settings(max_candidates=1)
    jev = FakeJev(settings)
    result = await engine(jev).ask(sheets(settings), Question.yesno("Is the F4 wall 57 dB?"),
                                   AskOptions(scope=Scope.PAGE))
    assert jev.calls_of("relevance") == []
    assert result.evidence[0].doc_name == "f4.txt"  # chosen by keywords and identifier


async def test_no_relevant_page_adds_a_note() -> None:
    jev = FakeJev(relevance=lambda t: 0.01)
    result = await engine(jev).ask(sheets(), Question.yesno("Is there a helipad?"),
                                   AskOptions(scope=Scope.PAGE))
    assert any("No page looked clearly relevant" in n for n in result.notes)


async def test_drawing_set_question_finds_page_14(synthetic_manual: Collection) -> None:
    question = Question.choice("What is the sound insulation requirement of the F4 wall?",
                               ["41 dB", "57 dB", "63 dB"])

    def respond(text: str, q: Question) -> dict[str, Any]:
        stated = "NOISE RATING: Requirement ? dB" not in text
        return choose(q, "57 dB" if stated else NOT_STATED_LABEL, 0.93)

    jev = FakeJev(whole=0.05, relevance=lambda t: 0.9 if "F4" in t else 0.1, answer=respond)
    result = await engine(jev).ask(synthetic_manual, question, AskOptions(mode=Mode.TEXT))
    assert result.evidence[0].page_number == 14
    assert result.answer.not_stated is True
    assert result.answer.label == NOT_STATED_LABEL
    assert result.needs_review is False  # a sure "not stated" is a fine answer
    assert len(jev.calls_of("relevance")) == 15


# -- page selection -------------------------------------------------------------

async def test_page_ids_restrict_the_search() -> None:
    collection = sheets()
    chosen = [page_named(collection, "k1.txt").id, page_named(collection, "b1.txt").id]
    jev = FakeJev(relevance=lambda t: 0.5)
    result = await engine(jev).ask(
        collection, Question.yesno("Is the F4 wall 57 dB?"),
        AskOptions(page_ids=[*chosen, chosen[0]], scope=Scope.PAGE))
    assert len(jev.calls_of("relevance")) == 2  # duplicates removed
    assert {c.page_id for c in result.candidates} == set(chosen)
    assert all("F4" not in c.text for c in jev.calls)


async def test_page_ids_with_all_scope_read_only_those_pages() -> None:
    collection = sheets()
    chosen = [page_named(collection, "k1.txt").id, page_named(collection, "k2.txt").id]
    jev = FakeJev()
    result = await engine(jev).ask(collection, Question.yesno("Any R75?"),
                                   AskOptions(page_ids=chosen, scope=Scope.ALL))
    (call,) = jev.calls_of("answer")
    assert "K1" in call.text and "K2" in call.text and "F4" not in call.text
    assert [r.page_id for r in result.evidence] == chosen


async def test_unknown_page_id_is_not_found() -> None:
    with pytest.raises(NotFoundError):
        await engine(FakeJev()).ask(sheets(), Question.yesno("x?"),
                                    AskOptions(page_ids=["nope-1"]))


async def test_single_page_skips_relevance_and_scope_probe() -> None:
    jev = FakeJev(whole=1.0, cost=COST)
    collection = text_collection({"one.txt": SHEETS["f4.txt"]})
    result = await engine(jev).ask(collection, Question.yesno("Is it 57 dB?"))
    assert [c.kind for c in jev.calls] == ["answer"]
    assert result.scope is Scope.PAGE
    assert result.candidates[0].relevance is None
    assert result.usage.requests == 1


async def test_single_selected_page_skips_relevance() -> None:
    collection = sheets()
    jev = FakeJev(whole=1.0)
    await engine(jev).ask(collection, Question.yesno("Is it 57 dB?"),
                          AskOptions(page_ids=[page_named(collection, "f4.txt").id]))
    assert [c.kind for c in jev.calls] == ["answer"]


async def test_empty_collection_is_an_error() -> None:
    empty = Collection([], name="empty", source="test", settings=Settings())
    with pytest.raises(DocumentError, match="no pages"):
        await engine(FakeJev()).ask(empty, Question.yesno("x?"))


# -- reading modes --------------------------------------------------------------

@pytest.mark.parametrize(("mode", "read_as", "has_image", "has_body"), [
    (Mode.AUTO, "text+image", True, True),
    (Mode.TEXT, "text", False, True),
    (Mode.IMAGE, "image", True, False),
])
async def test_reading_modes_on_a_pdf_page(synthetic_manual: Collection, mode: Mode, read_as: str,
                                           has_image: bool, has_body: bool) -> None:
    jev = FakeJev()
    page = synthetic_manual.pages[13]
    result = await engine(jev).ask(synthetic_manual, Question.yesno("Is F4 load-bearing?"),
                                   AskOptions(page_ids=[page.id], mode=mode))
    assert result.read_as == read_as
    (call,) = jev.calls
    assert call.has_image is has_image
    assert call.text.startswith(page.header)
    assert ("NOISE RATING: Requirement ? dB" in call.text) is has_body


async def test_image_only_page_is_read_as_image_even_in_text_mode() -> None:
    collection = image_collection("scan.png")
    jev = FakeJev()
    result = await engine(jev).ask(collection, Question.yesno("Is it red?"),
                                   AskOptions(mode=Mode.TEXT))
    assert result.read_as == "image"
    assert jev.calls[0].has_image


# -- picking among attempts -----------------------------------------------------

YESNO = Question.yesno("Is it?")
CHOICE = Question.choice("Which?", ["Red", "Blue"])


def test_pick_takes_the_first_sure_answer() -> None:
    first = attempt(YESNO, yes(0.95), "first")
    second = attempt(YESNO, yes(0.99), "second")
    assert Engine._pick([first, second]) is first


def test_pick_prefers_an_answer_over_not_stated() -> None:
    not_stated = attempt(CHOICE, choose(CHOICE, NOT_STATED_LABEL, 0.97), "ns")
    unsure = attempt(CHOICE, choose(CHOICE, "Red", 0.7), "red")
    assert Engine._pick([not_stated, unsure]) is unsure


def test_pick_most_certain_unsure_answer() -> None:
    a = attempt(YESNO, yes(0.7), "a")
    b = attempt(YESNO, yes(0.2), "b")  # certainty 0.8
    assert Engine._pick([a, b]) is b


def test_pick_not_stated_only_when_nothing_better() -> None:
    not_stated = attempt(CHOICE, choose(CHOICE, NOT_STATED_LABEL, 0.8), "ns")
    weak = attempt(CHOICE, choose(CHOICE, "Blue", 0.4), "weak")
    assert Engine._pick([weak, not_stated]) is not_stated
    low_ns = attempt(CHOICE, choose(CHOICE, NOT_STATED_LABEL, 0.6), "low")
    high_ns = attempt(CHOICE, choose(CHOICE, NOT_STATED_LABEL, 0.9), "high")
    assert Engine._pick([low_ns, high_ns]) is high_ns


@pytest.mark.parametrize(("raw_of", "needs_review"), [
    (lambda q: yes(0.97), False),
    (lambda q: yes(0.03), False),
    (lambda q: yes(0.7), True),
])
async def test_needs_review_for_yes_no(raw_of: Any, needs_review: bool) -> None:
    jev = FakeJev(answer=lambda text, q: raw_of(q))
    result = await engine(jev).ask(text_collection({"a.txt": SHEETS["f4.txt"]}), YESNO)
    assert result.needs_review is needs_review


@pytest.mark.parametrize(("label", "confidence", "needs_review"), [
    ("Red", 0.95, False),
    ("Red", 0.6, True),
    (NOT_STATED_LABEL, 0.95, False),  # sure that the material does not say
    (NOT_STATED_LABEL, 0.6, True),
])
async def test_needs_review_for_choice(label: str, confidence: float,
                                       needs_review: bool) -> None:
    jev = FakeJev(answer=lambda text, q: choose(q, label, confidence))
    result = await engine(jev).ask(text_collection({"a.txt": SHEETS["f4.txt"]}), CHOICE)
    assert result.needs_review is needs_review
    assert result.answer.not_stated is (label == NOT_STATED_LABEL)


async def test_needs_review_follows_the_sure_threshold() -> None:
    settings = Settings(sure_threshold=0.6)
    jev = FakeJev(settings, answer=lambda text, q: yes(0.7))
    result = await engine(jev).ask(text_collection({"a.txt": SHEETS["f4.txt"]}, settings),
                                   YESNO)
    assert result.needs_review is False


# -- usage ----------------------------------------------------------------------

# -- long questions and unexpected errors ------------------------------------------

async def test_long_question_does_not_break_the_relevance_probe() -> None:
    question = Question.yesno("Is the F4 wall 57 dB? " + "Please check carefully. " * 165)
    assert 3912 <= len(question.text) <= 4000
    jev = FakeJev(relevance=lambda t: 0.95 if "F4" in t else 0.05)
    result = await engine(jev).ask(sheets(), question, AskOptions(scope=Scope.PAGE))
    assert result.evidence[0].doc_name == "f4.txt"
    assert all(len(c.question.text) <= 4000 for c in jev.calls)


async def test_long_query_does_not_break_the_relevance_probe() -> None:
    jev = FakeJev(relevance=lambda t: 0.95 if "F4" in t else 0.05)
    result = await engine(jev).ask(sheets(), Question.yesno("Is it 57 dB?"),
                                   AskOptions(scope=Scope.PAGE, query="F4 wall " * 2000))
    assert result.evidence[0].doc_name == "f4.txt"


async def test_validation_error_becomes_a_request_error_with_usage(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import jevkit.engine as engine_module

    async def broken_relevance(*args: Any, **kwargs: Any) -> Usage:
        Question.yesno("x" * 5000)  # raises pydantic.ValidationError
        return Usage()

    monkeypatch.setattr(engine_module, "judge_relevance", broken_relevance)
    jev = FakeJev(whole=0.1, cost=COST)
    with pytest.raises(JevRequestError, match="could not be asked") as info:
        await engine(jev).ask(sheets(), Question.yesno("Is the F4 wall 57 dB?"))
    assert info.value.usage.requests == 1  # the scope probe was paid for
    assert info.value.usage.cost == pytest.approx(COST)


async def test_unexpected_error_carries_usage() -> None:
    def answer(text: str, q: Question) -> dict[str, Any]:
        raise KeyError("boom")

    jev = FakeJev(whole=0.1, cost=COST, answer=answer)
    with pytest.raises(KeyError) as info:
        await engine(jev).ask(sheets(), Question.yesno("Is the F4 wall 57 dB?"))
    usage = info.value.usage  # type: ignore[attr-defined]
    assert usage.requests == 1 + len(SHEETS)  # scope probe and relevance checks


async def test_usage_adds_up_probe_relevance_and_attempts() -> None:
    jev = FakeJev(whole=0.1, cost=COST, relevance=lambda t: 0.9,
                  answer=lambda text, q: yes(0.6))
    result = await engine(jev).ask(sheets(), Question.yesno("Is the wall steel?"))
    kinds = [c.kind for c in jev.calls]
    assert kinds.count("scope") == 1
    assert kinds.count("relevance") == len(SHEETS)
    assert kinds.count("answer") == len(result.attempts) == 3
    assert result.usage.requests == len(jev.calls) == 1 + len(SHEETS) + 3
    assert result.usage.cost == pytest.approx(len(jev.calls) * COST)
    assert result.usage.input_tokens == jev.total_usage.input_tokens
    assert sum(a.usage.requests for a in result.attempts) == 3
