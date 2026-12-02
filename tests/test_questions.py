"""Questions (validation, option keys, wire format) and parsing Jev's raw answers."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from jevkit.questions import (
    NOT_STATED_KEY,
    NOT_STATED_LABEL,
    Answer,
    Question,
    QuestionKind,
    parse_answer,
)

SURE = 0.9


def parse(question: Question, raw: Any, threshold: float = SURE) -> Answer:
    return parse_answer(question, raw, sure_threshold=threshold)


# -- validation -----------------------------------------------------------------


def test_text_is_stripped() -> None:
    assert Question.yesno("  Is it open?  \n").text == "Is it open?"


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_text_is_rejected(text: str) -> None:
    with pytest.raises(ValidationError):
        Question.yesno(text)


def test_whitespace_text_has_a_friendly_message() -> None:
    with pytest.raises(ValidationError, match="Type a question"):
        Question.yesno("   ")


def test_very_long_text_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Question.yesno("x" * 4001)
    assert len(Question.yesno("x" * 4000).text) == 4000


@pytest.mark.parametrize("options", [[], ["Only one"], ["Same", "same", " SAME "], ["A", "", "  "]])
def test_choice_needs_two_distinct_options(options: list[str]) -> None:
    with pytest.raises(ValidationError, match="at least two options"):
        Question.choice("Which?", options)


def test_scale_needs_two_levels() -> None:
    with pytest.raises(ValidationError, match="at least two scale levels"):
        Question.scale("How warm?", ["warm"])


def test_options_are_cleaned_and_deduplicated_case_insensitively() -> None:
    question = Question.choice("Which?", ["  Red ", "red", "Blue", "", "BLUE", "Green"])
    assert question.options == ["Red", "Blue", "Green"]


def test_too_many_options_are_rejected() -> None:
    with pytest.raises(ValidationError, match="at most 20"):
        Question.choice("Which?", [f"Option {i}" for i in range(21)])
    assert len(Question.choice("Which?", [f"Option {i}" for i in range(20)]).options) == 20


def test_yesno_and_locate_drop_options() -> None:
    assert Question(kind=QuestionKind.YESNO, text="Open?", options=["a", "b"]).options == []
    assert Question(kind=QuestionKind.LOCATE, text="Find it", options=["a", "b"]).options == []


def test_kind_accepts_plain_strings() -> None:
    question = Question.model_validate({"kind": "choice", "text": "Which?", "options": ["a", "b"]})
    assert question.kind is QuestionKind.CHOICE
    with pytest.raises(ValidationError):
        Question.model_validate({"kind": "essay", "text": "Write"})


# -- option keys ----------------------------------------------------------------


def test_option_keys_are_slugs() -> None:
    question = Question.choice(
        "Which?",
        ["Load-bearing", "Non load-bearing (partition)", "Finish/Beta"],
        allow_not_stated=False,
    )
    assert question.option_keys() == {
        "load_bearing": "Load-bearing",
        "non_load_bearing_partition": "Non load-bearing (partition)",
        "finish_beta": "Finish/Beta",
    }


def test_option_keys_starting_with_a_digit_get_a_prefix() -> None:
    keys = Question.choice(
        "Which ID?", ["9435", "20", "83742275"], allow_not_stated=False
    ).option_keys()
    assert list(keys) == ["o_9435", "o_20", "o_83742275"]
    assert all(not k[0].isdigit() for k in keys)


def test_colliding_slugs_are_deduplicated() -> None:
    keys = Question.choice("Which?", ["A/B", "A B", "a-b"], allow_not_stated=False).option_keys()
    assert keys == {"a_b": "A/B", "a_b_2": "A B", "a_b_3": "a-b"}


def test_options_without_letters_or_digits_get_positional_keys() -> None:
    keys = Question.choice("Which?", ["???", "!!!"], allow_not_stated=False).option_keys()
    assert keys == {"option_1": "???", "option_2": "!!!"}


def test_long_labels_give_short_keys() -> None:
    label = "A very long option label that goes on and on about details " * 3
    keys = Question.choice("Which?", [label, "Short"], allow_not_stated=False).option_keys()
    assert all(len(k) <= 40 for k in keys)
    assert keys[next(iter(keys))] == label.strip()


def test_option_keys_are_stable() -> None:
    a = Question.choice("Which?", ["Red", "Blue"])
    b = Question.choice("Something else?", ["Red", "Blue"])
    assert a.option_keys() == b.option_keys()


def test_allow_not_stated_adds_an_option() -> None:
    keys = Question.choice("Which?", ["Red", "Blue"]).option_keys()
    assert keys == {"red": "Red", "blue": "Blue", NOT_STATED_KEY: NOT_STATED_LABEL}
    keys = Question.choice("Which?", ["Red", "Blue"], allow_not_stated=False).option_keys()
    assert NOT_STATED_KEY not in keys


@pytest.mark.parametrize(
    "label",
    [
        "Not stated",
        "Not stated on the sheet",
        "NOT STATED.",
        "not-stated",
        "Not mentioned",
        "Not specified",
        "not given",
    ],
)
@pytest.mark.parametrize("allow", [True, False])
def test_users_not_stated_option_takes_the_not_stated_key(label: str, allow: bool) -> None:
    keys = Question.choice("Which?", ["Red", label, "Blue"], allow_not_stated=allow).option_keys()
    assert keys[NOT_STATED_KEY] == label.strip()
    assert list(keys.values()) == ["Red", label.strip(), "Blue"]  # no second "not stated"


def test_only_the_first_not_stated_option_takes_the_key() -> None:
    keys = Question.choice("Which?", ["Not stated", "Not mentioned", "Red"]).option_keys()
    assert keys[NOT_STATED_KEY] == "Not stated"
    assert keys["not_mentioned"] == "Not mentioned"
    keys = Question.choice("Which?", ["Not stated", "Not stated!", "Red"]).option_keys()
    assert keys == {NOT_STATED_KEY: "Not stated", "not_stated_2": "Not stated!", "red": "Red"}


def test_similar_but_different_labels_are_not_not_stated() -> None:
    keys = Question.choice(
        "Which?", ["Stated", "Not applicable", "Not stated yet maybe"], allow_not_stated=False
    ).option_keys()
    assert NOT_STATED_KEY not in keys


def test_scale_levels_never_become_not_stated() -> None:
    question = Question.scale("How sure?", ["Not stated", "Somewhat", "Fully"])
    assert question.to_payload()["criteria"] == ["Not stated", "Somewhat", "Fully"]


# -- wire format ----------------------------------------------------------------


def test_payloads() -> None:
    assert Question.yesno("Open?").to_payload() == {"type": "noul", "instructions": "Open?"}
    assert Question.locate("Find the title").to_payload() == {
        "type": "box",
        "instructions": "Find the title",
    }
    assert Question.scale("Warm?", ["cold", "mild", "warm"]).to_payload() == {
        "type": "score",
        "instructions": "Warm?",
        "criteria": ["cold", "mild", "warm"],
    }
    assert Question.choice("Colour?", ["Red", "Blue"]).to_payload() == {
        "type": "choice",
        "instructions": "Colour?",
        "criteria": {"red": "Red", "blue": "Blue", NOT_STATED_KEY: NOT_STATED_LABEL},
    }


# -- parse_answer: yes/no -------------------------------------------------------


@pytest.mark.parametrize(
    ("noul", "label", "certainty", "sure"),
    [
        (0.97, "Yes", 0.97, True),
        (0.03, "No", 0.97, True),
        (0.5, "Yes", 0.5, False),
        (0.7, "Yes", 0.7, False),
        (0.2, "No", 0.8, False),
        (1.0, "Yes", 1.0, True),
        ("0.95", "Yes", 0.95, True),  # numbers as strings are accepted
        (1.7, "Yes", 1.0, True),  # clipped into 0..1
        (-0.4, "No", 1.0, True),
    ],
)
def test_yesno(noul: Any, label: str, certainty: float, sure: bool) -> None:
    answer = parse(Question.yesno("Open?"), {"noul": noul})
    assert answer.kind is QuestionKind.YESNO
    assert answer.label == label
    assert answer.certainty == pytest.approx(certainty)
    assert answer.sure is sure
    assert answer.is_yes is (label == "Yes")
    assert answer.raw == {"noul": noul}


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"noul": None},
        {"noul": "maybe"},
        {"noul": [0.9]},
        {"noul": float("nan")},
        {"noul": float("inf")},
        None,
        "junk",
    ],
)
def test_yesno_without_a_usable_probability_is_unsure(raw: Any) -> None:
    answer = parse(Question.yesno("Open?"), raw)
    assert answer.sure is False
    assert answer.certainty == pytest.approx(0.5)
    assert answer.p_yes == pytest.approx(0.5)


def test_sure_threshold_is_inclusive_and_configurable() -> None:
    question = Question.yesno("Open?")
    assert parse(question, {"noul": 0.9}, threshold=0.9).sure is True
    assert parse(question, {"noul": 0.89}, threshold=0.9).sure is False
    assert parse(question, {"noul": 0.75}, threshold=0.7).sure is True
    assert parse(question, {"noul": 0.1}, threshold=0.9).sure is True  # certainty 0.9


def test_is_yes_is_none_for_other_kinds() -> None:
    answer = parse(Question.locate("Find it"), {"box": {"left": 0.1}, "confidence": 0.9})
    assert answer.is_yes is None


# -- parse_answer: choice -------------------------------------------------------

CHOICE = Question.choice("Which building permit ID?", ["9435", "20", "Not stated on the sheet"])


def test_choice_maps_keys_back_to_labels() -> None:
    raw = {
        "choice": "o_20",
        "confidence": 0.93,
        "probabilities": {"o_9435": 0.04, "o_20": 0.93, NOT_STATED_KEY: 0.03},
    }
    answer = parse(CHOICE, raw)
    assert answer.label == answer.choice == "20"
    assert answer.certainty == pytest.approx(0.93)
    assert answer.sure is True
    assert answer.not_stated is False
    assert answer.probabilities == {"9435": 0.04, "20": 0.93, "Not stated on the sheet": 0.03}


def test_choice_not_stated() -> None:
    raw = {
        "choice": NOT_STATED_KEY,
        "confidence": 0.96,
        "probabilities": {"o_9435": 0.02, "o_20": 0.02, NOT_STATED_KEY: 0.96},
    }
    answer = parse(CHOICE, raw)
    assert answer.not_stated is True
    assert answer.label == "Not stated on the sheet"
    assert answer.sure is True


def test_choice_added_not_stated_option_is_recognised() -> None:
    question = Question.choice("Colour?", ["Red", "Blue"])
    answer = parse(question, {"choice": NOT_STATED_KEY, "confidence": 0.8})
    assert answer.not_stated is True
    assert answer.label == NOT_STATED_LABEL


def test_choice_confidence_defaults_to_the_top_probability() -> None:
    raw = {"choice": "o_9435", "probabilities": {"o_9435": 0.7, "o_20": 0.2, NOT_STATED_KEY: 0.1}}
    answer = parse(CHOICE, raw)
    assert answer.certainty == pytest.approx(0.7)
    assert answer.sure is False


def test_choice_unknown_key_falls_back_to_most_probable_option() -> None:
    raw = {"choice": "o_99999", "probabilities": {"o_9435": 0.1, "o_20": 0.85}}
    answer = parse(CHOICE, raw)
    assert answer.label == "20"
    assert answer.certainty == pytest.approx(0.85)


def test_choice_fallback_to_not_stated_sets_the_flag() -> None:
    raw = {"probabilities": {"o_9435": 0.05, "o_20": 0.05, NOT_STATED_KEY: 0.9}}
    answer = parse(CHOICE, raw)
    assert answer.label == "Not stated on the sheet"
    assert answer.not_stated is True


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"choice": None},
        {"choice": 5, "probabilities": [0.5]},
        {"probabilities": "high"},
        {"confidence": "very"},
        None,
    ],
)
def test_choice_malformed_answers_do_not_crash_and_are_unsure(raw: Any) -> None:
    answer = parse(CHOICE, raw)
    assert answer.label in CHOICE.options
    assert answer.certainty == 0.0
    assert answer.sure is False


def test_choice_probabilities_are_clipped() -> None:
    raw = {"choice": "o_20", "confidence": 3, "probabilities": {"o_20": 2, "o_9435": -1}}
    answer = parse(CHOICE, raw)
    assert answer.certainty == 1.0
    assert answer.probabilities is not None
    assert answer.probabilities["20"] == 1.0
    assert answer.probabilities["9435"] == 0.0


# -- parse_answer: scale --------------------------------------------------------

SCALE = Question.scale("How warm is it?", ["cold", "cool", "mild", "warm"])


@pytest.mark.parametrize(
    ("score", "level"),
    [
        (0, "cold"),
        (1.4, "cool"),
        (1.6, "mild"),
        (3, "warm"),
        (7.5, "warm"),
        (-2, "cold"),
        ("2", "mild"),
    ],
)
def test_scale_score_to_level(score: Any, level: str) -> None:
    answer = parse(SCALE, {"score": score, "confidence": 0.95})
    assert answer.label == answer.level == level
    assert answer.score == pytest.approx(float(score))
    assert answer.sure is True


def test_scale_probabilities_by_level() -> None:
    raw = {"score": 2.1, "probabilities": {"0": 0.0, "1": 0.1, "2": 0.8, "3": 0.1}}
    answer = parse(SCALE, raw)
    assert answer.probabilities == {"cold": 0.0, "cool": 0.1, "mild": 0.8, "warm": 0.1}
    assert answer.certainty == pytest.approx(0.8)  # top probability when no confidence


@pytest.mark.parametrize("score", [None, "lots", float("nan"), float("inf"), float("-inf")])
def test_scale_bad_score_falls_back_to_most_probable_level(score: Any) -> None:
    raw = {"score": score, "probabilities": {"0": 0.05, "1": 0.05, "2": 0.1, "3": 0.8}}
    answer = parse(SCALE, raw)
    assert answer.label == "warm"
    assert answer.score is not None and math.isfinite(answer.score)


@pytest.mark.parametrize("raw", [{}, {"probabilities": [1, 2]}, None, {"confidence": None}])
def test_scale_malformed_answers_are_unsure(raw: Any) -> None:
    answer = parse(SCALE, raw)
    assert answer.label in SCALE.options
    assert answer.sure is False


# -- parse_answer: locate -------------------------------------------------------

LOCATE = Question.locate("Locate the noise rating requirement")


def test_locate_box() -> None:
    raw = {"box": {"left": 0.1, "top": 0.9, "right": 0.6, "bottom": 0.95}, "confidence": 0.92}
    answer = parse(LOCATE, raw)
    assert answer.label == "Found"
    assert answer.sure is True
    assert answer.box is not None
    assert (answer.box.left, answer.box.top, answer.box.right, answer.box.bottom) == (
        0.1,
        0.9,
        0.6,
        0.95,
    )


def test_locate_low_confidence() -> None:
    raw = {"box": {"left": 0.1, "top": 0.1, "right": 0.2, "bottom": 0.2}, "confidence": 0.2}
    answer = parse(LOCATE, raw)
    assert answer.label == "Not found clearly"
    assert answer.sure is False


def test_locate_coordinates_are_clipped() -> None:
    raw = {"box": {"left": -0.2, "top": 0.5, "right": 1.4, "bottom": 0.7}, "confidence": 0.5}
    box = parse(LOCATE, raw).box
    assert box is not None
    assert (box.left, box.top, box.right, box.bottom) == (0.0, 0.5, 1.0, 0.7)


@pytest.mark.parametrize(
    "box",
    [
        {"left": 0.1},
        {"left": 0.1, "top": 0.2, "right": 0.3},
        {"left": 0.1, "top": 0.2, "right": "far", "bottom": 0.4},
        {"left": -0.2, "top": "0.5", "right": 1.4, "bottom": None},
        {"left": float("nan"), "top": 0.2, "right": 0.3, "bottom": 0.4},
        {"left": 0.1, "top": 0.2, "right": float("inf"), "bottom": 0.4},
        {"left": 0.3, "top": 0.2, "right": 0.3, "bottom": 0.4},
        {"left": 0.1, "top": 0.5, "right": 0.3, "bottom": 0.4},
    ],
)
def test_locate_with_an_unusable_box_has_no_box(box: dict[str, Any]) -> None:
    # An unusable box is dropped (None, null in the web API), so no UI draws a phantom box.
    answer = parse(LOCATE, {"box": box, "confidence": 0.95})
    assert answer.box is None
    assert answer.certainty == 0.0
    assert answer.sure is False
    assert answer.label == "Not found clearly"


def test_locate_unsure_but_usable_box_is_kept() -> None:
    raw = {"box": {"left": 0.1, "top": 0.1, "right": 0.2, "bottom": 0.2}, "confidence": 0.2}
    answer = parse(LOCATE, raw)
    assert answer.box is not None
    assert answer.label == "Not found clearly"


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"confidence": 0.99},
        {"box": [0.1, 0.2, 0.3, 0.4], "confidence": 0.99},
        {"box": None, "confidence": 0.99},
        None,
    ],
)
def test_locate_without_a_box_is_not_found(raw: Any) -> None:
    answer = parse(LOCATE, raw)
    assert answer.box is None
    assert answer.model_dump(mode="json")["box"] is None
    assert answer.certainty == 0.0
    assert answer.label == "Not found clearly"
    assert answer.sure is False
