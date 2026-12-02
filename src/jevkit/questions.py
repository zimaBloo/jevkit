"""Typed questions and answers.

Jev has four question types; jevkit gives them plainer names:

========  ===========  ==========================================
jevkit    Jev type     What you get back
========  ===========  ==========================================
yesno     ``noul``     probability that the answer is yes
choice    ``choice``   one option, with a probability per option
scale     ``score``    a position on an ordered scale (0 = first level)
locate    ``box``      a box on the page image (fractions of width/height)
========  ===========  ==========================================

Every :class:`Answer` carries one ``certainty`` between 0 and 1 (for yes/no
this is ``max(p, 1 - p)``), and ``sure`` tells whether it reached the
configured threshold. This is a review policy, not proof of correctness.
Validate confidence thresholds on the target domain.
"""

from __future__ import annotations

import math
import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

NOT_STATED_KEY = "not_stated"
NOT_STATED_LABEL = "Not stated in the material"
#: Longest question text Jev accepts.
MAX_QUESTION_CHARS = 4000
_MAX_OPTIONS = 20
_NOT_STATED_FORMS = {
    "not stated",
    "not stated on the sheet",
    "not stated in the material",
    "not stated in the document",
    "not mentioned",
    "not given",
    "not specified",
}


def _means_not_stated(label: str) -> bool:
    return " ".join(re.sub(r"[^a-z]+", " ", label.lower()).split()) in _NOT_STATED_FORMS


class QuestionKind(StrEnum):
    YESNO = "yesno"
    CHOICE = "choice"
    SCALE = "scale"
    LOCATE = "locate"


class Question(BaseModel):
    """A question for Jev.

    ``options`` are the choices (for ``choice``) or the scale levels from lowest
    to highest (for ``scale``). For ``choice``, ``allow_not_stated`` adds a
    "Not stated in the material" option so Jev can say it does not know instead
    of guessing. Validate the abstention behavior on your own evaluation set.
    """

    kind: QuestionKind
    text: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    options: list[str] = Field(default_factory=list)
    allow_not_stated: bool = True

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Type a question.")
        return value

    @field_validator("options")
    @classmethod
    def _clean_options(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            option = str(raw).strip()
            if option and option.lower() not in seen:
                seen.add(option.lower())
                cleaned.append(option)
        if len(cleaned) > _MAX_OPTIONS:
            raise ValueError(f"Use at most {_MAX_OPTIONS} options.")
        return cleaned

    @model_validator(mode="after")
    def _check_kind(self) -> Question:
        if self.kind in (QuestionKind.CHOICE, QuestionKind.SCALE) and len(self.options) < 2:
            noun = "options" if self.kind is QuestionKind.CHOICE else "scale levels"
            raise ValueError(f"Add at least two {noun}.")
        if self.kind in (QuestionKind.YESNO, QuestionKind.LOCATE) and self.options:
            self.options = []
        return self

    # -- factories -------------------------------------------------------
    @classmethod
    def yesno(cls, text: str) -> Question:
        return cls(kind=QuestionKind.YESNO, text=text)

    @classmethod
    def choice(cls, text: str, options: list[str], *, allow_not_stated: bool = True) -> Question:
        return cls(
            kind=QuestionKind.CHOICE, text=text, options=options, allow_not_stated=allow_not_stated
        )

    @classmethod
    def scale(cls, text: str, levels: list[str]) -> Question:
        return cls(kind=QuestionKind.SCALE, text=text, options=levels)

    @classmethod
    def locate(cls, text: str) -> Question:
        return cls(kind=QuestionKind.LOCATE, text=text)

    # -- wire format -----------------------------------------------------
    def option_keys(self) -> dict[str, str]:
        """Stable API keys for the options, mapped to their labels.

        A user option that already means "not stated" takes the special
        ``not_stated`` key, so it is recognised in the answer.
        """
        keys: dict[str, str] = {}
        is_choice = self.kind is QuestionKind.CHOICE
        for index, label in enumerate(self.options):
            if is_choice and NOT_STATED_KEY not in keys and _means_not_stated(label):
                keys[NOT_STATED_KEY] = label
                continue
            key = re.sub(r"\W+", "_", label.lower()).strip("_")[:40] or f"option_{index + 1}"
            if key[0].isdigit():
                key = f"o_{key}"
            base, n = key, 2
            while key in keys or key == NOT_STATED_KEY:
                key = f"{base}_{n}"
                n += 1
            keys[key] = label
        if is_choice and self.allow_not_stated and NOT_STATED_KEY not in keys:
            keys[NOT_STATED_KEY] = NOT_STATED_LABEL
        return keys

    def to_payload(self) -> dict[str, Any]:
        """The question in Jev's request format."""
        if self.kind is QuestionKind.YESNO:
            return {"type": "noul", "instructions": self.text}
        if self.kind is QuestionKind.LOCATE:
            return {"type": "box", "instructions": self.text}
        if self.kind is QuestionKind.CHOICE:
            return {"type": "choice", "instructions": self.text, "criteria": self.option_keys()}
        return {"type": "score", "instructions": self.text, "criteria": list(self.options)}


class Box(BaseModel):
    """A region on a page image, as fractions (0 to 1) of its width and height."""

    left: float
    top: float
    right: float
    bottom: float


class Answer(BaseModel):
    """Jev's answer to one :class:`Question`, in a uniform shape."""

    kind: QuestionKind
    #: Short human-readable answer, e.g. "Yes", "Grade-B", "warm", "Found".
    label: str
    #: 0..1; how sure Jev is. For yes/no: max(p_yes, 1 - p_yes).
    certainty: float
    #: certainty >= the configured threshold.
    sure: bool
    p_yes: float | None = None
    choice: str | None = None
    probabilities: dict[str, float] | None = None
    score: float | None = None
    level: str | None = None
    box: Box | None = None
    #: The choice was "not stated in the material".
    not_stated: bool = False
    raw: dict[str, Any] = Field(default_factory=dict, repr=False)

    @property
    def is_yes(self) -> bool | None:
        return None if self.p_yes is None else self.p_yes >= 0.5


def _number(value: Any) -> float | None:
    """``value`` as a finite float, or None when it is missing or not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clip(value: Any, default: float = 0.0) -> float:
    """``value`` clipped to 0..1; ``default`` when it is missing, NaN or not a number."""
    number = _number(value)
    return default if number is None else max(0.0, min(1.0, number))


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def parse_answer(question: Question, raw: dict[str, Any], *, sure_threshold: float) -> Answer:
    """Turn Jev's raw answer for ``question`` into an :class:`Answer`.

    Malformed or missing values never raise and never produce a confident
    answer: they come out with low certainty, so they are flagged for review.
    """
    raw = _mapping(raw)
    kind = question.kind
    if kind is QuestionKind.YESNO:
        # No usable probability means "don't know" (0.5), never a confident "No".
        p_yes = _clip(raw.get("noul"), default=0.5)
        certainty = max(p_yes, 1.0 - p_yes)
        return Answer(
            kind=kind,
            label="Yes" if p_yes >= 0.5 else "No",
            certainty=certainty,
            sure=certainty >= sure_threshold,
            p_yes=p_yes,
            raw=raw,
        )

    if kind is QuestionKind.CHOICE:
        keys = question.option_keys()
        probs_by_key = _mapping(raw.get("probabilities"))
        probabilities = {label: _clip(probs_by_key.get(key)) for key, label in keys.items()}
        key = raw.get("choice")
        if not (isinstance(key, str) and key in keys):
            key = max(keys, key=lambda k: probabilities[keys[k]]) if keys else None
        label = keys.get(key) if key is not None else None
        certainty = _clip(raw.get("confidence"), default=max(probabilities.values(), default=0.0))
        return Answer(
            kind=kind,
            label=label or "?",
            certainty=certainty,
            sure=certainty >= sure_threshold,
            choice=label,
            probabilities=probabilities,
            not_stated=key == NOT_STATED_KEY,
            raw=raw,
        )

    if kind is QuestionKind.SCALE:
        levels = question.options
        legend = _mapping(raw.get("probabilities"))
        probabilities = {levels[i]: _clip(legend.get(str(i))) for i in range(len(levels))}
        score = _number(raw.get("score"))
        if score is None:  # fall back to the most likely level, not silently the first
            score = float(max(range(len(levels)), key=lambda i: probabilities[levels[i]]))
        index = min(max(round(score), 0), len(levels) - 1)
        certainty = _clip(raw.get("confidence"), default=max(probabilities.values(), default=0.0))
        return Answer(
            kind=kind,
            label=levels[index],
            certainty=certainty,
            sure=certainty >= sure_threshold,
            score=score,
            level=levels[index],
            probabilities=probabilities,
            raw=raw,
        )

    box_raw = _mapping(raw.get("box"))
    clipped = Box(
        left=_clip(box_raw.get("left")),
        top=_clip(box_raw.get("top")),
        right=_clip(box_raw.get("right")),
        bottom=_clip(box_raw.get("bottom")),
    )
    # Without a usable box there is nothing to show, whatever confidence came with it:
    # all four edges must be finite numbers and the box must have a positive area.
    # An unusable box is dropped (``box`` is None, null in the web API), so nothing is drawn.
    edges = [box_raw.get(k) for k in ("left", "top", "right", "bottom")]
    usable = (
        all(
            isinstance(v, int | float) and not isinstance(v, bool) and _number(v) is not None
            for v in edges
        )
        and clipped.right > clipped.left
        and clipped.bottom > clipped.top
    )
    certainty = _clip(raw.get("confidence")) if usable else 0.0
    return Answer(
        kind=kind,
        label="Found" if certainty >= 0.3 else "Not found clearly",
        certainty=certainty,
        sure=certainty >= sure_threshold,
        box=clipped if usable else None,
        raw=raw,
    )
