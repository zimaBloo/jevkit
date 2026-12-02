"""Keyword ranking, identifier matching, combined ranking and Jev relevance checks."""

from __future__ import annotations

import pytest
from conftest import FakeJev

from jevkit import Collection, Question
from jevkit.questions import MAX_QUESTION_CHARS
from jevkit.retrieval import (
    Candidate,
    KeywordIndex,
    combined_ranking,
    identifiers,
    judge_relevance,
    relevance_question,
    tokenize,
)

# -- tokenize -------------------------------------------------------------------


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    assert tokenize("What is the U-value of THE wall?") == ["u", "value", "wall"]


def test_tokenize_keeps_numbers_with_separators() -> None:
    assert tokenize("0.17 W/m2K, 1,5 mm, 848/2017 and 7000") == [
        "0.17",
        "w",
        "m",
        "2",
        "k",
        "1,5",
        "mm",
        "848/2017",
        "7000",
    ]


def test_tokenize_handles_unicode_letters() -> None:
    assert tokenize("Kuvitteellinen Tehdas, Mallikatu 9") == [
        "kuvitteellinen",
        "tehdas",
        "mallikatu",
        "9",
    ]


def test_tokenize_drops_punctuation_and_underscores() -> None:
    assert tokenize("a_b -- (c) !!") == ["b", "c"]  # "a" is a stopword
    assert tokenize("") == []


# -- identifiers ----------------------------------------------------------------


def test_identifiers_are_codes_mixing_letters_and_digits() -> None:
    text = "Is the F1 wall load-bearing? See K3, B1, IE2000 and GEK13 (A2-s1,d0)."
    assert identifiers(text) == {"f1", "k3", "b1", "ie2000", "gek13", "a2-s1", "d0"}


@pytest.mark.parametrize(
    "text", ["load-bearing wall", "848/2017", "2025", "c/c 420", "the year 15.01.2025"]
)
def test_plain_words_and_numbers_are_not_identifiers(text: str) -> None:
    assert identifiers(text) == set()


def test_identifiers_have_a_length_limit() -> None:
    assert identifiers("ABCDEFGHIJKLMNOPQRSTU1") == set()
    assert identifiers("ABCDEFGHIJKLMNO1") == {"abcdefghijklmno1"}


# -- BM25 -----------------------------------------------------------------------

PAGES = [
    "Fire resistance requirement Test30 for the steel deck roof structure.",
    "Noise rating requirement for equipment panels. Noise noise noise.",
    "Plinths and foundations. Concrete Finish/Alpha.",
    "The roof structure is a steel deck with test padding insulation.",
]


def test_bm25_ranks_the_page_with_the_query_terms_first() -> None:
    index = KeywordIndex(PAGES)
    assert index.top("noise rating", 2)[0][0] == 1
    assert index.top("plinths foundations", 1)[0][0] == 2
    assert index.top("fire resistance", 1)[0][0] == 0


def test_bm25_scores_are_zero_without_overlap() -> None:
    index = KeywordIndex(PAGES)
    assert index.scores("helicopter landing pad") == [0.0, 0.0, 0.0, 0.0]


def test_bm25_rare_terms_weigh_more() -> None:
    index = KeywordIndex(PAGES)
    # "roof" is on two pages, "plinths" on one: the rare word scores higher
    assert index.idf["plinths"] > index.idf["roof"]


def test_bm25_repetition_saturates() -> None:
    index = KeywordIndex(
        ["sound " * 2 + "filler " * 20, "sound " * 40 + "filler " * 20, "nothing here"]
    )
    once, many, zero = index.scores("sound")
    assert many > once > zero == 0.0
    assert many < 3 * once  # term frequency saturates (k1)


def test_bm25_top_limit_and_order() -> None:
    index = KeywordIndex(PAGES)
    top = index.top("roof steel structure", 3)
    assert len(top) == 3
    assert [score for _, score in top] == sorted((s for _, s in top), reverse=True)
    assert {i for i, _ in top[:2]} == {0, 3}


def test_empty_index() -> None:
    index = KeywordIndex([])
    assert index.scores("anything") == []
    assert index.top("anything", 5) == []
    assert index.identifier_matches("F1") == []


# -- identifier matches ---------------------------------------------------------


def test_identifier_matches_rare_codes() -> None:
    texts = ["Wall F1 details", "Wall F2 details", "Roof K3", "Floor K4", "Cover sheet"]
    index = KeywordIndex(texts)
    assert index.identifier_matches("Is F1 load-bearing?") == [1.0, 0, 0, 0, 0]
    assert index.identifier_matches("Compare F1 and K3") == [0.5, 0, 0.5, 0, 0]
    assert index.identifier_matches("Is the wall load-bearing?") == [0.0] * 5
    assert index.identifier_matches("Is VS9 on any page?") == [0.0] * 5  # not in the collection


def test_common_identifiers_are_ignored() -> None:
    # 8 pages: an identifier counts as rare on at most round(0.25 * 8) = 2 pages
    texts = ["GEK13 board"] * 3 + ["Steel XC4"] * 2 + ["other"] * 3
    index = KeywordIndex(texts)
    assert index.identifier_matches("Where is GEK13 used?") == [0.0] * 8
    assert index.identifier_matches("Where is XC4 used?") == [0, 0, 0, 1.0, 1.0, 0, 0, 0]


def test_identifier_rarity_on_small_collections() -> None:
    # 2 pages: the limit is max(1, round(0.5)) = 1 page
    index = KeywordIndex(["code AB1", "code AB1 and CD2"])
    assert index.identifier_matches("AB1") == [0.0, 0.0]
    assert index.identifier_matches("CD2") == [0.0, 1.0]


def test_identifier_match_on_the_drawing_set(synthetic_manual: Collection) -> None:
    matches = synthetic_manual.index.identifier_matches(
        "What is the fire resistance requirement of F4?"
    )
    assert matches[13] == 1.0
    assert sum(matches) == 1.0


# -- combined ranking -----------------------------------------------------------


def candidates(
    synthetic_manual: Collection, *specs: tuple[float, float | None, float]
) -> list[Candidate]:
    return [
        Candidate(
            page=synthetic_manual.pages[i], keyword_score=kw, relevance=rel, identifier_match=idm
        )
        for i, (kw, rel, idm) in enumerate(specs)
    ]


def test_identifier_match_beats_topic_match(synthetic_manual: Collection) -> None:
    # topic: best keywords, second-best relevance; item: named by code, relevance high too
    topic, item, other = candidates(
        synthetic_manual, (9.0, 0.80, 0.0), (1.0, 0.82, 1.0), (3.0, 0.10, 0.0)
    )
    ranked = combined_ranking([topic, item, other])
    assert ranked[0] is item
    assert ranked[1] is topic
    assert item.score == pytest.approx(1.0 + 1 / 3 + 1.0)
    assert topic.score == pytest.approx(1.0 + 0.5)

    # the same pages without the identifier: the topic page wins
    topic, item, other = candidates(
        synthetic_manual, (9.0, 0.80, 0.0), (1.0, 0.82, 0.0), (3.0, 0.10, 0.0)
    )
    assert combined_ranking([topic, item, other])[0] is topic


def test_combined_ranking_uses_both_signals(synthetic_manual: Collection) -> None:
    a, b, c = candidates(synthetic_manual, (5.0, 0.2, 0.0), (1.0, 0.95, 0.0), (4.0, 0.9, 0.0))
    ranked = combined_ranking([a, b, c])
    # c is second on both lists, a and b are first on one and last on the other
    assert [x.score for x in (a, b, c)] == pytest.approx([1 + 1 / 3, 1 + 1 / 3, 0.5 + 0.5])
    assert ranked[0] is b  # tie on score: higher relevance first
    assert ranked[1] is a
    assert ranked[2] is c


def test_combined_ranking_without_relevance(synthetic_manual: Collection) -> None:
    a, b = candidates(synthetic_manual, (1.0, None, 0.0), (2.0, None, 0.0))
    assert combined_ranking([a, b])[0] is b


def test_ties_do_not_favour_the_first_candidate(synthetic_manual: Collection) -> None:
    # No keyword overlap at all (a paraphrased or translated question): relevance decides,
    # not the order the pages happen to be listed in.
    a, b, c = candidates(synthetic_manual, (0.0, 0.6, 0.0), (0.0, 0.5, 0.0), (0.0, 0.9, 0.0))
    ranked = combined_ranking([a, b, c])
    assert ranked == [c, a, b]
    assert a.score - b.score == pytest.approx(0.5 - 1 / 3)  # only relevance differs


def test_equal_values_share_a_rank(synthetic_manual: Collection) -> None:
    a, b, c, d = candidates(
        synthetic_manual, (5.0, 0.9, 0.0), (3.0, 0.9, 0.0), (3.0, 0.1, 0.0), (0.0, 0.0, 0.0)
    )
    combined_ranking([a, b, c, d])
    assert a.score == pytest.approx(1 + 1)
    assert b.score == pytest.approx(1 + 0.5)
    assert c.score == pytest.approx(1 / 3 + 0.5)
    assert d.score == pytest.approx(1 / 4 + 1 / 4)


def test_combined_ranking_empty() -> None:
    assert combined_ranking([]) == []


# -- Jev relevance --------------------------------------------------------------


def test_relevance_question_wraps_the_question() -> None:
    probe = relevance_question("What is the U-value?")
    assert probe.to_payload()["type"] == "noul"
    assert probe.text.endswith("Question: What is the U-value?")


async def test_judge_relevance_fills_every_candidate(synthetic_manual: Collection) -> None:
    jev = FakeJev(relevance=lambda text: 0.95 if "F4" in text else 0.05, cost=0.00003)
    pages = synthetic_manual.pages[10:15]
    cands = [Candidate(page=p) for p in pages]
    states = [p.text_with_header() for p in pages]
    usage = await judge_relevance(
        jev,
        cands,
        "What is the sound requirement of F4?",  # type: ignore[arg-type]
        states,
    )
    assert [c.relevance for c in cands] == pytest.approx([0.05, 0.05, 0.05, 0.95, 0.05])
    assert usage.requests == 5
    assert usage.cost == pytest.approx(5 * 0.00003)
    relevance_calls = jev.calls_of("relevance")
    assert len(relevance_calls) == 5
    assert all("What is the sound requirement of F4?" in c.question.text for c in relevance_calls)
    assert [c.text for c in relevance_calls] == states  # each state matched its candidate


@pytest.mark.parametrize("length", [3909, 3910, 3911, 3990, MAX_QUESTION_CHARS, 20_000])
def test_relevance_question_fits_a_long_question(length: int) -> None:
    # A valid question (or a long search query) must not make the probe too long for Jev.
    prefix = relevance_question("q").text[:-1]
    text = "Is " + "x" * (length - 4) + "?"
    probe = relevance_question(text)
    assert len(probe.text) <= MAX_QUESTION_CHARS
    assert probe.text.startswith(prefix)
    shortened = len(prefix) + length > MAX_QUESTION_CHARS
    assert probe.text.endswith("…") is shortened
    if not shortened:
        assert probe.text == prefix + text


def test_relevance_question_keeps_a_short_question_whole() -> None:
    probe = relevance_question("  Is the F4 wall 47 dB?  ")
    assert probe.text.endswith("Question: Is the F4 wall 47 dB?")
    assert "…" not in probe.text


async def test_judge_relevance_counts_usage_of_failed_checks(synthetic_manual: Collection) -> None:
    from jevkit import JevServiceError, Usage

    calls = 0

    class Flaky(FakeJev):
        async def ask(self, state, question):  # type: ignore[no-untyped-def]
            nonlocal calls
            calls += 1
            if calls == 2:  # billed, then failed (e.g. an answer was missing)
                error = JevServiceError("Jev did not answer: q")
                error.usage = Usage(requests=1, cost=0.5)
                raise error
            return await super().ask(state, question)

    jev = Flaky(cost=0.25)
    pages = synthetic_manual.pages[:3]
    with pytest.raises(JevServiceError) as info:
        await judge_relevance(
            jev,
            [Candidate(page=p) for p in pages],
            "Is it?",  # type: ignore[arg-type]
            [p.text_with_header() for p in pages],
        )
    assert info.value.usage.requests == 3
    assert info.value.usage.cost == pytest.approx(1.0)


async def test_judge_relevance_with_no_candidates() -> None:
    jev = FakeJev()
    usage = await judge_relevance(jev, [], "anything", [])  # type: ignore[arg-type]
    assert usage.requests == 0
    assert jev.calls == []


def test_question_text_used_by_keyword_search_matches_tokenizer() -> None:
    question = Question.yesno("Is the F1 wall load-bearing?")
    assert "f" in tokenize(question.text)
    assert "f1" in identifiers(question.text)
