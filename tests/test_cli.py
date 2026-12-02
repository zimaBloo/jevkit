"""Tests for the command line interface.

Every Jev request is answered by :class:`FakeJev` through respx, so no test
touches the network or the real API key (a fake ``OPENROUTER_API_KEY`` is set,
and it takes precedence over any ``k.txt``).
"""

from __future__ import annotations

import importlib.machinery
import io
import json
import os
import socket
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from conftest import needs_pdf
from pydantic import BaseModel

from jevkit import cli
from jevkit.client import Usage
from jevkit.config import DEFAULT_DECISIONS_URL, DEFAULT_KEY_INFO_URL, KeySource
from jevkit.errors import DocumentError
from jevkit.questions import QuestionKind

FAKE_KEY = "sk-or-test-" + "0123456789abcdefghij" + "WXYZ"


# -- fixtures ------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fake key, default URLs and no retries, whatever the developer's shell has set."""
    for var in list(os.environ):
        if var.startswith(("JEVKIT_", "MLFLOW_")) or var in ("NO_COLOR", "OPENROUTER_API_KEY"):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    monkeypatch.setenv("JEVKIT_MAX_RETRIES", "0")


class FakeJev:
    """Answers decisions requests the way Jev would, with configurable answers."""

    def __init__(self) -> None:
        #: Probability of "yes" for a yes/no question, from its instructions.
        self.p_yes: Callable[[str], float] = lambda text: 0.97
        #: Index of the option (choice) or level (scale) to pick.
        self.pick = 0
        self.confidence = 0.95
        self.cost = 0.0001
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        answers: dict[str, Any] = {}
        for name, question in body["questions"].items():
            kind = question["type"]
            if kind == "noul":
                answers[name] = {"noul": self.p_yes(question["instructions"])}
            elif kind in ("choice", "score"):
                keys = (
                    list(question["criteria"])
                    if kind == "choice"
                    else [str(i) for i in range(len(question["criteria"]))]
                )
                chosen = keys[self.pick % len(keys)]
                rest = (1 - self.confidence) / max(1, len(keys) - 1)
                probabilities = {k: self.confidence if k == chosen else rest for k in keys}
                answers[name] = {"confidence": self.confidence, "probabilities": probabilities}
                if kind == "choice":
                    answers[name]["choice"] = chosen
                else:
                    answers[name]["score"] = float(chosen)
            else:
                answers[name] = {
                    "box": {"left": 0.1, "top": 0.2, "right": 0.3, "bottom": 0.4},
                    "confidence": self.confidence,
                }
        return httpx.Response(
            200,
            json={
                "id": "gen-test",
                "model": body["model"],
                "answers": answers,
                "usage": {"input_tokens": 120, "output_tokens": 1, "cost": self.cost},
            },
        )


@pytest.fixture
def jev() -> Iterator[FakeJev]:
    fake = FakeJev()
    with respx.mock(assert_all_called=False) as router:
        router.post(DEFAULT_DECISIONS_URL).mock(side_effect=fake)
        yield fake


@pytest.fixture
def notes(tmp_path: Path) -> Path:
    path = tmp_path / "notes.txt"
    path.write_text(
        "Structure notes. The F1 wall is a non-load-bearing equipment panel. "
        "Concrete class Finish/Alpha is used for all slabs.\n",
        encoding="utf-8",
    )
    return path


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# -- formatting helpers ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Finish/Alpha | Finish/Beta |  | XC4", ["Finish/Alpha", "Finish/Beta", "XC4"]),
        ("A|B", ["A", "B"]),
        (r"a \| b | c", ["a | b", "c"]),
        ("only one", ["only one"]),
        (" | ", []),
    ],
)
def test_split_options(raw: str, expected: list[str]) -> None:
    assert cli.split_options(raw) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "$0"),
        (0.0001, "$0.0001"),
        (0.00041, "$0.00041"),
        (0.0123, "$0.012"),
        (0.25, "$0.25"),
        (7.5, "$7.50"),
        (None, "?"),
    ],
)
def test_money(value: float | None, expected: str) -> None:
    assert cli.money(value) == expected


def test_page_ranges() -> None:
    assert cli.page_ranges([5, 1, 2, 3, 3]) == "1-3, 5"
    assert cli.page_ranges([7]) == "7"


def test_printer_colors_only_on_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")

    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    assert "\x1b[" in cli.Printer(Tty()).paint("x", "red")
    assert cli.Printer(io.StringIO()).paint("x", "red") == "x"
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli.Printer(Tty()).paint("x", "red") == "x"


def test_printer_falls_back_to_ascii() -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="ascii")
    printer = cli.Printer(stream)
    printer("a … b █░ · Kuvitteellinen ö")
    stream.flush()
    assert raw.getvalue().decode("ascii") == "a ... b #. - Kuvitteellinen ?\n"


# -- question building ----------------------------------------------------------------------


def test_build_question_infers_kind() -> None:
    assert cli.build_question("Load-bearing?", None, None).kind is QuestionKind.YESNO
    choice = cli.build_question("Class?", None, ["Finish/Alpha | Finish/Beta"])
    assert choice.kind is QuestionKind.CHOICE
    assert choice.options == ["Finish/Alpha", "Finish/Beta"]
    scale = cli.build_question("Exposure?", "scale", ["low | mid", "high"])
    assert scale.options == ["low", "mid", "high"]
    assert not cli.build_question("X?", None, ["A|B"], allow_not_stated=False).allow_not_stated


@pytest.mark.parametrize(
    ("kind", "options", "allow", "message"),
    [
        ("choice", None, True, "at least two options"),
        ("scale", ["low"], True, "at least two scale levels"),
        ("yesno", ["A | B"], True, "--options only applies"),
        ("locate", ["A | B"], True, "--options only applies"),
        ("yesno", None, False, "--no-not-stated"),
        ("choice", ["A | a"], True, "Add at least two options"),
    ],
)
def test_build_question_usage_errors(
    kind: str, options: list[str] | None, allow: bool, message: str
) -> None:
    with pytest.raises(cli.UsageError, match=message):
        cli.build_question("Question?", kind, options, allow_not_stated=allow)


# -- global behaviour ----------------------------------------------------------------------


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "--version")
    assert code == 0
    assert out.strip().startswith("jevkit ")


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys)
    assert code == 2
    assert "COMMAND" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["frobnicate"],
        ["ask"],
        ["ask", "x.pdf", "q?", "--mode", "fast"],
        ["eval", "set.json", "--limit", "0"],
        ["serve", "--port", "70000"],
        ["judge", "--question", "q"],
    ],
)
def test_usage_errors_exit_2(capsys: pytest.CaptureFixture[str], argv: list[str]) -> None:
    code, _, err = run(capsys, *argv)
    assert code == 2
    assert "usage:" in err


def test_python_dash_m_runs_cli() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "jevkit", "--version"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("jevkit ")


# -- ask ------------------------------------------------------------------------------------


def test_ask_yesno(capsys: pytest.CaptureFixture[str], jev: FakeJev, notes: Path) -> None:
    code, out, err = run(capsys, "ask", str(notes), "Is the F1 wall load-bearing?")
    assert code == 0
    assert out.splitlines()[0] == "Yes · certainty 97% · sure"
    assert "notes.txt p. 1" in out
    assert "$0.0001 · 1 request" in out
    assert "\x1b[" not in out  # not a terminal: no colors
    assert "notes.txt: 1 document, 1 page" in err
    assert len(jev.bodies) == 1
    assert jev.bodies[0]["questions"]["q"]["type"] == "noul"
    assert "non-load-bearing" in jev.bodies[0]["state"]


def test_ask_unsure_is_marked(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, notes: Path
) -> None:
    jev.p_yes = lambda text: 0.35
    code, out, _ = run(capsys, "ask", str(notes), "Is there a basement?")
    assert code == 0
    assert out.splitlines()[0] == "No · certainty 65% · needs review"


def test_ask_choice_shows_bars(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, notes: Path
) -> None:
    jev.pick = 1
    code, out, _ = run(
        capsys, "ask", str(notes), "Which concrete class?", "--options", "Grade-C | Finish/Alpha"
    )
    assert code == 0
    lines = out.splitlines()
    assert lines[0].startswith("Finish/Alpha · certainty 95%")
    assert any(line.startswith("  › Finish/Alpha") and "█" in line for line in lines)
    assert any("Not stated in the material" in line for line in lines)
    criteria = jev.bodies[0]["questions"]["q"]["criteria"]
    assert list(criteria.values()) == ["Grade-C", "Finish/Alpha", "Not stated in the material"]


def test_ask_no_not_stated_and_repeated_options(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, notes: Path
) -> None:
    code, out, _ = run(
        capsys,
        "ask",
        str(notes),
        "Which class?",
        "--options",
        "A | B",
        "--options",
        "C/D",
        "--no-not-stated",
        "--json",
    )
    assert code == 0
    assert json.loads(out)["question"]["options"] == ["A", "B", "C/D"]
    assert "not_stated" not in jev.bodies[0]["questions"]["q"]["criteria"]


def test_ask_scale(capsys: pytest.CaptureFixture[str], jev: FakeJev, notes: Path) -> None:
    jev.pick = 2
    code, out, _ = run(
        capsys,
        "ask",
        str(notes),
        "How exposed is the slab?",
        "--kind",
        "scale",
        "--options",
        "low | medium | high",
    )
    assert code == 0
    assert out.startswith("high · certainty 95%")
    assert "score 2.00 on 0-2" in out
    assert jev.bodies[0]["questions"]["q"] == {
        "type": "score",
        "instructions": "How exposed is the slab?",
        "criteria": ["low", "medium", "high"],
    }


def test_ask_json_is_parseable(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, notes: Path
) -> None:
    code, out, err = run(capsys, "-q", "ask", str(notes), "Is Finish/Alpha used?", "--json")
    assert code == 0
    data = json.loads(out)
    assert data["answer"]["label"] == "Yes"
    assert data["needs_review"] is False
    assert data["evidence"][0]["doc_name"] == "notes.txt"
    assert data["usage"]["requests"] == 1
    assert err == ""  # --quiet


def test_ask_folder_lists_evidence(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, tmp_path: Path
) -> None:
    (tmp_path / "a.txt").write_text("Wall F1 is a equipment panel and carries no load at all.")
    (tmp_path / "b.txt").write_text("Slab TB2 is a hollow-core slab with a topping of 65 mm.")

    def p_yes(text: str) -> float:
        if "as a whole" in text:  # the scope check: a single-item question
            return 0.05
        if text.startswith("Does this page contain"):  # relevance check
            return 0.9 if "a.txt" in jev.bodies[-1]["state"] else 0.1
        return 0.03

    jev.p_yes = p_yes
    code, out, _ = run(capsys, "ask", str(tmp_path), "Is F1 load-bearing?")
    assert code == 0
    assert out.startswith("No · certainty 97% · sure")
    assert "a.txt p. 1" in out
    assert f"{len(jev.bodies)} requests" in out


def test_ask_missing_path_is_a_clean_error(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, tmp_path: Path
) -> None:
    code, _, err = run(capsys, "ask", str(tmp_path / "nope.pdf"), "Anything?")
    assert code == 1
    assert err.startswith("error: ")
    assert "does not exist" in err
    assert "Traceback" not in err
    assert jev.bodies == []


def test_ask_usage_error_before_any_request(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, notes: Path
) -> None:
    code, _, err = run(capsys, "ask", str(notes), "Which class?", "--kind", "choice")
    assert code == 2
    assert "usage: jevkit ask" in err
    assert "at least two options" in err
    assert jev.bodies == []


def test_ask_rejected_key(capsys: pytest.CaptureFixture[str], notes: Path) -> None:
    with respx.mock() as router:
        router.post(DEFAULT_DECISIONS_URL).respond(401, json={"error": {"message": "nope"}})
        code, out, err = run(capsys, "ask", str(notes), "Is it?")
    assert code == 1
    assert "error: OpenRouter rejected the API key" in err
    assert FAKE_KEY not in out + err


def test_debug_shows_the_exception(jev: FakeJev, tmp_path: Path) -> None:
    missing = str(tmp_path / "nope.pdf")
    with pytest.raises(DocumentError):
        cli.main(["--debug", "ask", missing, "Anything?"])
    with pytest.raises(DocumentError):  # the flag also works after the subcommand
        cli.main(["ask", missing, "Anything?", "--debug"])


def test_unexpected_error_has_no_traceback(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, jev: FakeJev, notes: Path
) -> None:
    async def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(cli.Engine, "ask", boom)
    code, _, err = run(capsys, "ask", str(notes), "Is it?")
    assert code == 1
    assert "unexpected RuntimeError: boom" in err
    assert "Traceback" not in err


def test_interrupt_exits_130(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, notes: Path
) -> None:
    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "load_collection", interrupt)
    code, _, err = run(capsys, "ask", str(notes), "Is it?")
    assert code == 130
    assert "interrupted" in err


# -- eval -------------------------------------------------------------------------------------


@pytest.fixture
def dataset(tmp_path: Path, notes: Path) -> Path:
    path = tmp_path / "set.json"
    path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": "q1",
                        "kind": "yesno",
                        "text": "Is the F1 wall load-bearing?",
                        "expect": "no",
                        "page": 1,
                        "level": "lookup",
                    },
                    {
                        "id": "q2",
                        "kind": "yesno",
                        "text": "Is concrete class Finish/Alpha used?",
                        "expect": "yes",
                        "page": 1,
                        "level": "lookup",
                    },
                    {
                        "id": "q3",
                        "kind": "yesno",
                        "text": "Is there a basement?",
                        "expect": "yes",
                        "level": "trap",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def _eval_answers(text: str) -> float:
    if "load-bearing" in text:
        return 0.04
    if "Finish/Alpha" in text:
        return 0.96
    return 0.2


def test_eval_prints_lines_and_summary(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, dataset: Path, notes: Path, tmp_path: Path
) -> None:
    jev.p_yes = _eval_answers
    report_path = tmp_path / "report.json"
    code, out, _ = run(
        capsys,
        "eval",
        str(dataset),
        "--docs",
        str(notes),
        "--out",
        str(report_path),
        "--concurrency",
        "1",
    )
    assert code == 0
    lines = out.splitlines()
    assert any(
        "PASS" in line and "q1" in line and 'expected "no", got "No"' in line for line in lines
    )
    assert any("PASS" in line and "q2" in line for line in lines)
    q3 = next(line for line in lines if "q3" in line)
    assert "MISS" in q3
    assert "review" in q3
    assert "66.7%  (2/3 correct)" in out
    assert "page hit rate" in out
    assert "lookup" in out
    assert "trap" in out
    report = json.loads(report_path.read_text())
    assert report["metrics"]["correct"] == 2
    assert len(report["items"]) == 3


def test_eval_limit_and_oracle(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, dataset: Path, notes: Path
) -> None:
    jev.p_yes = _eval_answers
    code, out, _ = run(
        capsys, "eval", str(dataset), "--docs", str(notes), "--limit", "1", "--oracle"
    )
    assert code == 0
    assert "[1/1] PASS" in out
    assert "oracle mode" in out
    assert len(jev.bodies) == 1


def test_eval_without_documents_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, dataset: Path
) -> None:
    code, _, err = run(capsys, "eval", str(dataset))
    assert code == 2
    assert "--docs" in err


def test_eval_bad_dataset(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    code, _, err = run(capsys, "eval", str(broken), "--docs", str(tmp_path))
    assert code == 1
    assert "not valid JSON" in err
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"something": []}))
    code, _, err = run(capsys, "eval", str(wrong))
    assert code == 1
    assert "not a valid question set" in err


def test_eval_all_errors_exit_1(
    capsys: pytest.CaptureFixture[str], dataset: Path, notes: Path
) -> None:
    with respx.mock() as router:
        router.post(DEFAULT_DECISIONS_URL).respond(401)
        code, out, _ = run(capsys, "eval", str(dataset), "--docs", str(notes))
    assert code == 1
    assert out.count("ERR") == 3
    assert "errors" in out


def _fake_mlflow_module(calls: list[dict[str, Any]]) -> types.ModuleType:
    module = types.ModuleType("jevkit.integrations.mlflow")

    def log_eval_report(
        report: Any,
        *,
        experiment: str = "jevkit",
        run_name: str | None = None,
        tracking_uri: str | None = None,
    ) -> str:
        calls.append({"report": report, "experiment": experiment, "run_name": run_name})
        return "run123"

    module.log_eval_report = log_eval_report  # type: ignore[attr-defined]
    return module


def test_eval_mlflow_logs_the_report(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    jev: FakeJev,
    dataset: Path,
    notes: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setitem(sys.modules, "jevkit.integrations.mlflow", _fake_mlflow_module(calls))
    fake_mlflow = types.ModuleType("mlflow")
    fake_mlflow.__spec__ = importlib.machinery.ModuleSpec("mlflow", None)
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    code, out, _ = run(
        capsys,
        "eval",
        str(dataset),
        "--docs",
        str(notes),
        "--mlflow",
        "--experiment",
        "cli-test",
        "--run-name",
        "r1",
    )
    assert code == 0
    assert "run run123" in out
    assert calls[0]["experiment"] == "cli-test"
    assert calls[0]["run_name"] == "r1"
    assert len(calls[0]["report"].items) == 3


def test_eval_mlflow_missing_fails_before_spending(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    jev: FakeJev,
    dataset: Path,
    notes: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "jevkit.integrations.mlflow", _fake_mlflow_module([]))
    monkeypatch.setitem(sys.modules, "mlflow", None)  # as if not installed
    code, _, err = run(capsys, "eval", str(dataset), "--docs", str(notes), "--mlflow")
    assert code == 1
    assert "uv pip install 'jevkit[mlflow]'" in err
    assert jev.bodies == []


def test_eval_mlflow_integration_missing(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    jev: FakeJev,
    dataset: Path,
    notes: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "jevkit.integrations.mlflow", None)
    code, _, err = run(capsys, "eval", str(dataset), "--docs", str(notes), "--mlflow")
    assert code == 1
    assert "jevkit.integrations.mlflow is missing" in err
    assert jev.bodies == []


# -- judge ------------------------------------------------------------------------------------


class FakeVerdict(BaseModel):
    verdict: str
    p_pass: float
    certainty: float
    needs_review: bool
    reason: str
    usage: Usage


@pytest.fixture
def judge_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace jevkit.judge with a fake that records its calls."""
    calls: list[dict[str, Any]] = []

    class FakeJudge:
        def __init__(self, client: Any) -> None:
            self.client = client

        async def grade_answer(
            self,
            question: str,
            answer: str,
            reference: str | None = None,
            context: str | None = None,
        ) -> FakeVerdict:
            calls.append(
                {"question": question, "answer": answer, "reference": reference, "context": context}
            )
            return FakeVerdict(
                verdict="pass",
                p_pass=0.93,
                certainty=0.93,
                needs_review=False,
                reason="Matches the reference.",
                usage=Usage(requests=1, cost=0.00004),
            )

    module = types.ModuleType("jevkit.judge")
    module.Judge = FakeJudge  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jevkit.judge", module)
    return calls


def test_judge_human(capsys: pytest.CaptureFixture[str], judge_calls: list[dict[str, Any]]) -> None:
    code, out, _ = run(
        capsys,
        "judge",
        "--question",
        "Capital of France?",
        "--answer",
        "Paris",
        "--reference",
        "Paris",
    )
    assert code == 0
    assert out.splitlines()[0] == "PASS · p(pass) 93% · certainty 93% · sure"
    assert "Matches the reference." in out
    assert "$0.00004 · 1 request" in out
    assert judge_calls == [
        {"question": "Capital of France?", "answer": "Paris", "reference": "Paris", "context": None}
    ]


def test_judge_json_and_context_file(
    capsys: pytest.CaptureFixture[str], judge_calls: list[dict[str, Any]], notes: Path
) -> None:
    code, out, _ = run(
        capsys,
        "judge",
        "--question",
        "Is F1 load-bearing?",
        "--answer",
        "No",
        "--context-file",
        str(notes),
        "--json",
    )
    assert code == 0
    assert json.loads(out)["verdict"] == "pass"
    assert "non-load-bearing" in judge_calls[0]["context"]


def test_judge_answer_from_stdin(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    judge_calls: list[dict[str, Any]],
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("Paris, obviously.\n"))
    code, _, _ = run(
        capsys, "judge", "--question", "Capital?", "--answer-file", "-", "--reference", "Paris"
    )
    assert code == 0
    assert judge_calls[0]["answer"] == "Paris, obviously."


def test_judge_reference_and_context_together(
    capsys: pytest.CaptureFixture[str], judge_calls: list[dict[str, Any]], notes: Path
) -> None:
    code, _, _ = run(
        capsys,
        "judge",
        "--question",
        "Q?",
        "--answer",
        "A",
        "--reference",
        "R",
        "--context-file",
        str(notes),
    )
    assert code == 0
    assert judge_calls[0]["reference"] == "R"
    assert "Finish/Alpha" in judge_calls[0]["context"]


def test_judge_needs_reference_or_context(
    capsys: pytest.CaptureFixture[str], judge_calls: list[dict[str, Any]]
) -> None:
    code, _, err = run(capsys, "judge", "--question", "Q?", "--answer", "A")
    assert code == 2
    assert "usage: jevkit judge" in err
    assert "--reference" in err
    assert judge_calls == []


def test_judge_missing_context_file(
    capsys: pytest.CaptureFixture[str], judge_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    code, _, err = run(
        capsys,
        "judge",
        "--question",
        "Q?",
        "--answer",
        "A",
        "--context-file",
        str(tmp_path / "missing.txt"),
    )
    assert code == 1
    assert "does not exist" in err
    assert judge_calls == []


def test_judge_with_the_real_judge_module(capsys: pytest.CaptureFixture[str], jev: FakeJev) -> None:
    pytest.importorskip("jevkit.judge")
    code, out, _ = run(
        capsys,
        "judge",
        "--question",
        "Capital of France?",
        "--answer",
        "Paris",
        "--reference",
        "Paris",
    )
    assert code == 0
    assert out.splitlines()[0] == "PASS · p(pass) 97% · certainty 97% · sure"
    assert "1 request" in out
    state = jev.bodies[0]["state"]
    assert state["agent_answer"] == "Paris"
    assert state["reference_answer"] == "Paris"


def test_judge_module_missing(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "jevkit.judge", None)
    code, _, err = run(capsys, "judge", "--question", "Q?", "--answer", "A", "--reference", "R")
    assert code == 1
    assert "Judging is not available" in err


# -- serve ------------------------------------------------------------------------------------


def test_serve_passes_options(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    module = types.ModuleType("jevkit.server")
    module.run = lambda **kwargs: calls.append(kwargs)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jevkit.server", module)
    monkeypatch.setattr(cli, "check_port", lambda host, port: None)
    code, _, _ = run(capsys, "serve", "--port", "9000", "--no-open")
    assert code == 0
    assert calls == [{"host": "127.0.0.1", "port": 9000, "open_browser": False}]


def test_serve_port_in_use(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    module = types.ModuleType("jevkit.server")
    module.run = lambda **kwargs: calls.append(kwargs)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jevkit.server", module)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        code, _, err = run(capsys, "serve", "--port", str(port), "--no-open")
    assert code == 1
    assert f"Port {port} on 127.0.0.1 is in use" in err
    assert calls == []


def test_serve_without_web_extra(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    module = types.ModuleType("jevkit.server")
    module.run = lambda **kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jevkit.server", module)
    monkeypatch.setitem(sys.modules, "fastapi", None)
    code, _, err = run(capsys, "serve")
    assert code == 1
    assert "uv pip install 'jevkit[web]'" in err


def test_serve_missing_module(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "jevkit.server", None)
    code, _, err = run(capsys, "serve")
    assert code == 1
    assert "The web app is not available" in err


def test_missing_web_extra_message() -> None:
    error = cli.missing_feature(
        ModuleNotFoundError("No module named 'fastapi'", name="fastapi"),
        feature="The web app",
        module="jevkit.server",
        extra="web",
        packages=("fastapi",),
    )
    assert "uv pip install 'jevkit[web]'" in error.message


# -- key --------------------------------------------------------------------------------------


def test_key_is_masked(capsys: pytest.CaptureFixture[str]) -> None:
    with respx.mock() as router:
        router.get(DEFAULT_KEY_INFO_URL).respond(
            200, json={"data": {"limit": 10, "limit_remaining": 7.5, "usage": 2.5}}
        )
        code, out, err = run(capsys, "key")
    assert code == 0
    assert "…WXYZ" in out
    assert "environment variable OPENROUTER_API_KEY" in out
    assert "$7.50 left of $10.00" in out
    assert "used $2.50" in out
    assert FAKE_KEY not in out + err
    assert "0123456789" not in out + err


def test_key_json_is_masked(capsys: pytest.CaptureFixture[str]) -> None:
    with respx.mock() as router:
        router.get(DEFAULT_KEY_INFO_URL).respond(
            200, json={"data": {"limit": None, "limit_remaining": None, "usage": 0.5}}
        )
        code, out, _ = run(capsys, "key", "--json")
    assert code == 0
    info = json.loads(out)
    assert info["hint"].endswith("WXYZ")
    assert info["valid"] is True
    assert FAKE_KEY not in out


def test_key_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    with respx.mock() as router:
        router.get(DEFAULT_KEY_INFO_URL).respond(401)
        code, out, err = run(capsys, "key")
    assert code == 1
    assert "…WXYZ" in out
    assert "error: The key was rejected." in err
    assert FAKE_KEY not in out + err


def test_key_not_found(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "find_api_key", lambda settings: (None, KeySource(False, "none")))
    code, _, err = run(capsys, "key")
    assert code == 1
    assert "No OpenRouter API key found" in err


# -- edge cases -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1e-8, "<$0.0000001"),
        (4e-8, "<$0.0000001"),
        (9.99e-8, "$0.0000001"),
        (0.0999999, "$0.10"),
        (0.05, "$0.05"),
    ],
)
def test_money_edges(value: float, expected: str) -> None:
    assert cli.money(value) == expected


def test_json_stays_lossless_on_an_ascii_stream() -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="ascii")
    cli.Printer(stream).emit_json(
        json.dumps({"text": "Kuvitteellinen … Finish/Alpha"}, ensure_ascii=False)
    )
    stream.flush()
    assert json.loads(raw.getvalue().decode("ascii")) == {"text": "Kuvitteellinen … Finish/Alpha"}


def test_status_fits_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    class Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setenv("COLUMNS", "20")
    stream = Tty()
    printer = cli.Printer(stream)
    printer.status("Reading a_very_long_folder_name_that_would_wrap_the_line…")
    assert len(stream.getvalue().lstrip("\r")) <= 19


def test_eval_bad_out_folder_fails_before_any_request(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, dataset: Path, notes: Path, tmp_path: Path
) -> None:
    code, _, err = run(
        capsys,
        "eval",
        str(dataset),
        "--docs",
        str(notes),
        "--out",
        str(tmp_path / "missing" / "report.json"),
    )
    assert code == 2
    assert "does not exist" in err
    assert jev.bodies == []


def test_eval_missing_set_document_suggests_docs(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, tmp_path: Path
) -> None:
    path = tmp_path / "set.json"
    path.write_text(
        json.dumps(
            {
                "pdf": str(tmp_path / "gone.pdf"),
                "questions": [{"id": "q1", "kind": "yesno", "text": "Is it?", "expect": "yes"}],
            }
        )
    )
    code, _, err = run(capsys, "eval", str(path))
    assert code == 1
    assert "gone.pdf" in err
    assert "--docs" in err
    assert jev.bodies == []


@needs_pdf
def test_eval_locate_scored_on_docs_when_set_pdf_is_missing(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, tmp_path: Path
) -> None:
    """A set copied from another machine: its "pdf" path is gone, --docs has the file."""
    from conftest import SYNTHETIC_PDF

    fixture = SYNTHETIC_PDF
    path = tmp_path / "set.json"
    path.write_text(
        json.dumps(
            {
                "pdf": "/nowhere/SYNTHETIC_MANUAL.pdf",
                "cases": [
                    {
                        "id": "I02",
                        "page": 2,
                        "as": "image",
                        "questions": [
                            {
                                "id": "code_box",
                                "level": "image",
                                "type": "box",
                                "ask": "Locate the drawing type code K1a",
                                "expect_word": "K1a",
                            }
                        ],
                    }
                ],
            }
        )
    )
    assert cli.scoring_pdf(cli.read_eval_set(str(path)), str(fixture)) == str(fixture.resolve())
    assert cli.scoring_pdf(cli.read_eval_set(str(path)), None) is None
    code, out, err = run(capsys, "eval", str(path), "--docs", str(fixture), "--oracle")
    assert code == 0, err
    assert "I02/code_box" in out
    assert "unexpected" not in err


def test_eval_mlflow_extra_missing_with_real_integration(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    jev: FakeJev,
    dataset: Path,
    notes: Path,
) -> None:
    monkeypatch.delitem(sys.modules, "jevkit.integrations.mlflow", raising=False)
    monkeypatch.setitem(sys.modules, "mlflow", None)  # as if not installed
    code, _, err = run(capsys, "eval", str(dataset), "--docs", str(notes), "--mlflow")
    assert code == 1
    assert "jevkit[mlflow]" in err
    assert "Traceback" not in err
    assert jev.bodies == []


def test_eval_logs_to_real_mlflow(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    jev: FakeJev,
    dataset: Path,
    notes: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)
    jev.p_yes = _eval_answers
    code, out, err = run(
        capsys,
        "-q",
        "eval",
        str(dataset),
        "--docs",
        str(notes),
        "--mlflow",
        "--experiment",
        "cli-real",
        "--run-name",
        "r1",
    )
    assert code == 0, err
    run_id = out.rsplit("run ", 1)[1].strip()
    from mlflow.tracking import MlflowClient

    logged = MlflowClient().get_run(run_id)
    assert logged.info.run_name == "r1"
    assert logged.data.metrics["correct"] == 2


def test_judge_context_folder_and_binary_file(
    capsys: pytest.CaptureFixture[str], judge_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    code, _, err = run(
        capsys, "judge", "--question", "Q?", "--answer", "A", "--context-file", str(tmp_path)
    )
    assert code == 1
    assert "is a folder" in err
    binary = tmp_path / "contract.docx"
    binary.write_bytes(b"PK\x03\x04\x00\x00\x00word/document.xml")
    code, _, err = run(
        capsys, "judge", "--question", "Q?", "--answer", "A", "--context-file", str(binary)
    )
    assert code == 1
    assert "not a text file" in err
    assert judge_calls == []


def test_judge_usage_error_does_not_wait_for_stdin(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    judge_calls: list[dict[str, Any]],
) -> None:
    class NoRead(io.StringIO):
        def read(self, *args: Any) -> str:
            raise AssertionError("stdin was read")

    monkeypatch.setattr(sys, "stdin", NoRead())
    code, _, err = run(capsys, "judge", "--question", "Q?", "--answer-file", "-")
    assert code == 2
    assert "--reference" in err


def test_serve_ctrl_c_is_a_clean_stop(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def stopped(**kwargs: Any) -> None:
        raise KeyboardInterrupt  # what uvicorn re-raises after a graceful shutdown

    module = types.ModuleType("jevkit.server")
    module.run = stopped  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jevkit.server", module)
    monkeypatch.setattr(cli, "check_port", lambda host, port: None)
    code, _, err = run(capsys, "serve", "--no-open")
    assert code == 0
    assert "stopped" in err


def test_eval_mlflow_failure_keeps_the_report_file(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    jev: FakeJev,
    dataset: Path,
    notes: Path,
    tmp_path: Path,
) -> None:
    from jevkit.errors import JevkitError

    module = types.ModuleType("jevkit.integrations.mlflow")

    def log_eval_report(report: Any, **kwargs: Any) -> str:
        raise JevkitError("MLflow could not start the run: server down")

    module.log_eval_report = log_eval_report  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jevkit.integrations.mlflow", module)
    fake_mlflow = types.ModuleType("mlflow")
    fake_mlflow.__spec__ = importlib.machinery.ModuleSpec("mlflow", None)
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    report_path = tmp_path / "report.json"
    code, out, err = run(
        capsys, "eval", str(dataset), "--docs", str(notes), "--mlflow", "--out", str(report_path)
    )
    assert code == 1
    assert "Report written to" in out
    assert json.loads(report_path.read_text(encoding="utf-8"))["metrics"]["questions"] == 3
    assert "error: MLflow could not start the run: server down" in err


def test_eval_empty_experiment_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], jev: FakeJev, dataset: Path, notes: Path
) -> None:
    code, _, err = run(
        capsys, "eval", str(dataset), "--docs", str(notes), "--mlflow", "--experiment", " "
    )
    assert code == 2
    assert "--experiment is empty" in err
    assert jev.bodies == []
