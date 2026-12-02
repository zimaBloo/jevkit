"""Check public synthetic examples, documented configuration and API contracts offline."""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import re
import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from jevkit import cli
from jevkit.config import DEFAULT_DECISIONS_URL, KEY_FILE_NAMES
from jevkit.engine import _WHOLE_QUESTION
from jevkit.errors import JevkitError

PROJECT = Path(__file__).resolve().parent.parent
README = PROJECT / "README.md"
PRODUCT = PROJECT / "PRODUCT.md"
DOCS = PROJECT / "docs"
HTTP_API = DOCS / "http-api.md"
ARCHITECTURE = DOCS / "architecture.md"
INTEGRATIONS = DOCS / "integrations.md"
DATASETS = PROJECT / "datasets"
REPORTS = PROJECT / "reports"
SHIPPED_PDF = PROJECT / "tests" / "fixtures" / "synthetic_manual.pdf"
SET_NAMES = ("basic", "hard", "independent")
DOC_FILES = (README, PRODUCT, HTTP_API, ARCHITECTURE, INTEGRATIONS)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _report(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(_read(REPORTS / f"{name}.json"))
    return data


def _code_blocks(path: Path, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", _read(path), flags=re.S)


# -- public examples ------------------------------------------------------------


def test_examples_are_explicitly_synthetic() -> None:
    cases = json.loads(_read(PROJECT / "tests" / "data" / "judge_cases.json"))
    assert "synthetic" in cases["about"].lower()
    assert len(cases["cases"]) == 24
    assert len({c["id"] for c in cases["cases"]}) == 24
    assert "synthetic" in _read(README).lower()
    assert not (DOCS / "screenshot.png").exists()


def test_docs_name_no_machine_specific_paths() -> None:
    for path in DOC_FILES:
        assert "/Users/" not in _read(path), path


# -- configuration ---------------------------------------------------------------------------


def _env_vars_read_by_jevkit() -> set[str]:
    names: set[str] = set()
    for path in (PROJECT / "src" / "jevkit").rglob("*.py"):
        names.update(re.findall(r"[\"'](JEVKIT_[A-Z_]+|OPENROUTER_API_KEY)[\"']", _read(path)))
    return names


def test_every_environment_variable_is_documented() -> None:
    names = _env_vars_read_by_jevkit()
    assert {"JEVKIT_DECISIONS_URL", "JEVKIT_TIMEOUT", "JEVKIT_MAX_RETRIES"} <= names
    readme = _read(README)
    missing = sorted(name for name in names if f"`{name}" not in readme)
    assert not missing, f"README.md does not document {missing}"


def test_key_file_names_are_documented() -> None:
    readme = _read(README)
    for name in KEY_FILE_NAMES:
        assert f"`{name}`" in readme


def test_documented_defaults_match_settings() -> None:
    from jevkit.config import Settings

    defaults = Settings()
    readme = _read(README)
    rows = dict(re.findall(r"^\| `(JEVKIT_[A-Z_]+)` \| `([^`]+)` \|", readme, flags=re.M))
    fields = {
        "JEVKIT_MODEL": "model",
        "JEVKIT_DECISIONS_URL": "decisions_url",
        "JEVKIT_TIMEOUT": "timeout_s",
        "JEVKIT_MAX_RETRIES": "max_retries",
        "JEVKIT_SURE_THRESHOLD": "sure_threshold",
        "JEVKIT_CONCURRENCY": "concurrency",
        "JEVKIT_IMAGE_DPI": "image_dpi",
        "JEVKIT_TEXT_ENGINE": "text_engine",
        "JEVKIT_MAX_CANDIDATES": "max_candidates",
        "JEVKIT_MAX_IMAGE_CANDIDATES": "max_image_candidates",
    }
    for var, field in fields.items():
        if not hasattr(defaults, field):
            continue
        assert var in rows, f"README.md has no default for {var}"
        value = getattr(defaults, field)
        documented = rows[var]
        if isinstance(value, float):
            assert float(documented) == value, var
        else:
            assert documented == str(value), var


# -- HTTP API --------------------------------------------------------------------------------


def _documented_error_codes() -> set[tuple[str, int]]:
    """``(code, status)`` rows of the error table in docs/http-api.md."""
    rows = re.findall(r"^\| `([a-z_]+)` \| (\d{3}) \|", _read(HTTP_API), flags=re.M)
    return {(code, int(status)) for code, status in rows}


def _subclasses(cls: type[JevkitError]) -> Iterator[type[JevkitError]]:
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


def _assert_documented(pairs: set[tuple[str, int]]) -> None:
    wrong = sorted(pairs - _documented_error_codes())
    assert not wrong, f"docs/http-api.md lacks or misstates the codes {wrong}"


def test_error_classes_are_documented() -> None:
    from jevkit import errors

    _assert_documented(
        {
            (cls.code, cls.http_status)
            for cls in _subclasses(JevkitError)
            if cls.__module__ == errors.__name__
        }
    )


def test_server_error_codes_are_documented() -> None:
    from jevkit.server import app as server_app

    source = _read(Path(server_app.__file__))
    used = {
        (code, int(status))
        for status, code in re.findall(r"_error\(\s*(\d{3})\s*,\s*[\"']([a-z_]+)[\"']", source)
    }
    used |= {
        (code, status) for status, code in getattr(server_app, "_HTTP_ERROR_CODES", {}).items()
    }
    _assert_documented(used)


def _client(**kwargs: Any) -> Any:
    from fastapi.testclient import TestClient

    from jevkit.server import create_app

    return TestClient(create_app(**kwargs), raise_server_exceptions=False)


def _envelope(response: Any) -> tuple[str, int]:
    body = response.json()
    assert set(body) == {"error"}, body
    assert set(body["error"]) == {"code", "message"}, body
    return body["error"]["code"], response.status_code


def test_http_errors_use_the_documented_envelope_and_codes() -> None:
    seen: set[tuple[str, int]] = set()
    with _client() as client:
        for response in (
            client.get("/api/no-such-route"),
            client.get("/api/ask"),
            client.get("/api/collections/nope"),
            client.post("/api/ask", json={"question": "not an object"}),
            client.post("/api/judge", json={"question": "q", "answer": "a"}),
            client.post(
                "/api/collections/path",
                json={"path": "."},
                headers={"Origin": "https://evil.example"},
            ),
        ):
            seen.add(_envelope(response))
    assert {
        ("not_found", 404),
        ("method_not_allowed", 405),
        ("forbidden", 403),
        ("bad_request", 400),
    } <= seen
    _assert_documented(seen)


def test_status_example_shows_no_key_path() -> None:
    text = _read(HTTP_API)
    example = re.search(r"`GET /api/status`\s*```json\n(.*?)```", text, flags=re.S)
    assert example is not None
    status = json.loads(example.group(1))
    assert "/" not in status["key"]["source"]


def test_security_notes_describe_the_server_defaults() -> None:
    readme = " ".join(_read(README).split())
    assert "`allow_local_paths=False`" in readme
    assert "DNS-rebinding" in readme
    assert "cross-origin `POST` and `DELETE`" in readme
    assert "never written to disk" not in readme
    assert "temporary copy" in readme
    from jevkit.server import app as server_app

    default = inspect.signature(server_app.create_app).parameters["allow_local_paths"].default
    assert default is False, "README.md says path loading is opt-in for create_app()"


# -- snippets --------------------------------------------------------------------------------


class _Jev:
    """Answers every decisions request with a plausible, confident answer."""

    def __init__(self) -> None:
        self.requests = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        body = json.loads(request.content)
        answers: dict[str, Any] = {}
        for name, question in body["questions"].items():
            kind = question["type"]
            if kind == "noul":
                # "No" to the whole-collection probe, so the snippets find pages too.
                whole = question.get("instructions") == _WHOLE_QUESTION.text
                answers[name] = {"noul": 0.03 if whole else 0.97}
            elif kind in ("choice", "score"):
                keys = (
                    list(question["criteria"])
                    if kind == "choice"
                    else [str(i) for i in range(len(question["criteria"]))]
                )
                rest = 0.05 / max(1, len(keys) - 1)
                answers[name] = {
                    "confidence": 0.95,
                    "probabilities": {k: 0.95 if i == 0 else rest for i, k in enumerate(keys)},
                }
                if kind == "choice":
                    answers[name]["choice"] = keys[0]
                else:
                    answers[name]["score"] = 0.0
            else:
                answers[name] = {
                    "box": {"left": 0.1, "top": 0.2, "right": 0.3, "bottom": 0.4},
                    "confidence": 0.95,
                }
        return httpx.Response(
            200,
            json={
                "id": "gen-test",
                "model": body["model"],
                "answers": answers,
                "usage": {"input_tokens": 120, "output_tokens": 1, "cost": 0.00004},
            },
        )


@pytest.fixture
def fake_jev(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Jev]:
    monkeypatch.chdir(PROJECT)  # the snippets use paths relative to the project folder
    monkeypatch.setenv("JEVKIT_MAX_RETRIES", "0")
    fake = _Jev()
    with respx.mock(assert_all_called=False) as router:
        router.post(DEFAULT_DECISIONS_URL).mock(side_effect=fake)
        yield fake


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: p.name)
def test_python_snippets_compile(path: Path) -> None:
    for block in _code_blocks(path, "python"):
        compile(block, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_readme_python_snippets_run(fake_jev: _Jev, capsys: pytest.CaptureFixture[str]) -> None:
    blocks = _code_blocks(README, "python")
    assert len(blocks) == 2
    for block in blocks:
        exec(compile(block, str(README), "exec"), {"__name__": "__main__"})
    out = capsys.readouterr().out.splitlines()
    assert out[0].split()[0] in ("Blue", "Green")  # the answer label comes first
    assert "sample.txt" in out[1]
    assert out[2].startswith(("pass", "fail", "unsure", "Verdict"))
    assert fake_jev.requests == 2


def test_integrations_judge_snippet_runs(
    fake_jev: _Jev, capsys: pytest.CaptureFixture[str]
) -> None:
    block = next(b for b in _code_blocks(INTEGRATIONS, "python") if "judge.rubric" in b)
    code = compile(block, str(INTEGRATIONS), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    namespace: dict[str, Any] = {
        "page_text": "F4 equipment panel. Fire resistance Test40.",
        "agent_output": "F4 is Test40 (drawing page 4).",
    }
    result = eval(code, namespace)  # top-level await: a coroutine to run
    if inspect.iscoroutine(result):
        asyncio.run(result)
    out = capsys.readouterr().out
    assert "pass" in out or "fail" in out or "unsure" in out
    assert fake_jev.requests >= 6


def _readme_cli_commands() -> list[list[str]]:
    block = next(b for b in _code_blocks(README, "bash") if "jevkit ask" in b)
    commands = []
    for line in block.replace("\\\n", " ").splitlines():
        argv = shlex.split(line, comments=True)
        if argv and argv[0].endswith("/jevkit"):
            commands.append(argv[1:])
    return commands


def test_readme_cli_commands_are_parseable(
    fake_jev: _Jev, capsys: pytest.CaptureFixture[str]
) -> None:
    commands = _readme_cli_commands()
    assert {argv[0] for argv in commands} >= {"ask", "eval", "judge"}
    # Paths in these examples are user-supplied; parsing verifies the CLI contract
    # without publishing or requiring a private corpus.
    parser = cli.build_parser()
    for argv in commands:
        parser.parse_args(argv)


def test_foreign_host_is_refused_when_path_loading_is_on() -> None:
    from fastapi.testclient import TestClient

    from jevkit.server import create_app

    app = create_app(allow_local_paths=True)
    with TestClient(app, base_url="http://rebind.attacker.example:8765") as client:
        response = client.get("/api/collections")
    assert response.status_code in (400, 403)
    if response.headers["content-type"].startswith("text/plain"):
        assert f"plain-text {response.status_code} `{response.text}`" in " ".join(
            _read(HTTP_API).split()
        )
    else:
        _assert_documented({_envelope(response)})
    with TestClient(app, base_url="http://localhost:8765") as client:
        assert client.get("/api/collections").status_code == 200
