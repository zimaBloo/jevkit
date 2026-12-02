"""Live checks against the real Jev API (skipped by default).

Run with ``pytest -m live``. They use tiny text states: three requests in
total, well under one cent. The key comes from the usual lookup (k.txt or
``OPENROUTER_API_KEY``) and is never printed.
"""

from __future__ import annotations

import pytest

from jevkit import JevClient, Question, Settings

pytestmark = pytest.mark.live

#: Hard ceiling per test, in USD.
BUDGET = 0.003


async def test_live_yes_no() -> None:
    async with JevClient(Settings.from_env()) as jev:
        open_door, _ = await jev.ask("The front door is wide open.",
                                     Question.yesno("Is the front door open?"))
        assert jev.total_usage.requests == 1
        assert jev.total_usage.cost < BUDGET
    assert open_door.label == "Yes"
    assert open_door.p_yes is not None and open_door.p_yes > 0.5


async def test_live_choice_and_scale_in_one_request() -> None:
    state = {"note": "The equipment panel is painted blue. The room is very warm."}
    questions = {
        "colour": Question.choice("What colour is the wall?", ["Red", "Blue", "Green"]),
        "warmth": Question.scale("How warm is the room?", ["cold", "mild", "warm"]),
    }
    async with JevClient(Settings.from_env()) as jev:
        answers, usage = await jev.ask_many(state, questions)
        assert usage.requests == 1  # both questions share one request
        assert jev.total_usage.cost < BUDGET
    assert answers["colour"].label == "Blue"
    assert answers["colour"].not_stated is False
    assert answers["warmth"].label in ("mild", "warm")


async def test_live_not_stated_and_key_info() -> None:
    async with JevClient(Settings.from_env()) as jev:
        answer, _ = await jev.ask(
            "Sheet F4: equipment panel. Sound insulation requirement: ? dB.",
            Question.choice("What is the noise rating requirement?", ["38 dB", "47 dB"]))
        info = await jev.key_info()  # free: reads the key's credit
        assert jev.total_usage.cost < BUDGET
    assert answer.not_stated is True
    assert info["found"] is True
    assert info.get("valid") is True, info.get("error")
