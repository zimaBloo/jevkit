"""Checks on the browser UI (src/jevkit/server/static) that need no browser.

The UI repeats a few server rules so it can preview and pre-check without a round trip
(which option means "not stated", which files can be read, the upload limits). These tests
keep those copies in step with the Python originals. ``tests/ui/flows.cjs`` drives app.js
through its flows in a fake DOM with a fake server; it needs node and is skipped without it.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

import pytest

from jevkit import questions
from jevkit.documents import SUPPORTED_EXTENSIONS, Limits
from jevkit.questions import NOT_STATED_KEY, Question

STATIC = Path(questions.__file__).parent / "server" / "static"
APP_JS = (STATIC / "app.js").read_text(encoding="utf-8")
INDEX_HTML = (STATIC / "index.html").read_text(encoding="utf-8")
FLOWS = Path(__file__).parent / "ui" / "flows.cjs"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _const(name: str) -> str:
    """The right-hand side of a one-line ``const NAME = ...;`` in app.js."""
    match = re.search(rf"^\s*const {name} = (.+);$", APP_JS, re.MULTILINE)
    assert match, f"const {name} not found in app.js"
    return match.group(1)


def _number(name: str) -> int:
    expr = _const(name)
    assert re.fullmatch(r"\d+(?: \* \d+)*", expr), expr
    value = 1
    for factor in expr.split(" * "):
        value *= int(factor)
    return value


def _run_js(definitions: list[str], call: str, data: object) -> object:
    """Runs ``call`` (an expression over ``data``) after ``definitions``, in node."""
    script = "\n".join([
        *definitions,
        'const data = JSON.parse(require("fs").readFileSync(0, "utf8"));',
        f"process.stdout.write(JSON.stringify({call}));",
    ])
    assert NODE is not None
    out = subprocess.run([NODE, "-e", script], input=json.dumps(data), capture_output=True,
                         text=True, check=True, timeout=30)
    return json.loads(out.stdout)


class _Elements(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.elements: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.elements.append({"tag": tag, **dict(attrs)})


def _elements() -> list[dict[str, str | None]]:
    parser = _Elements()
    parser.feed(INDEX_HTML)
    return parser.elements


def _by_id(element_id: str) -> dict[str, str | None]:
    found = [e for e in _elements() if e.get("id") == element_id]
    assert len(found) == 1, element_id
    return found[0]


# -- the "not stated" rule ------------------------------------------------------

def test_not_stated_forms_match_the_server() -> None:
    match = re.fullmatch(r"new Set\((\[.*\])\)", _const("NOT_STATED_FORMS"))
    assert match
    assert set(json.loads(match.group(1))) == questions._NOT_STATED_FORMS


NOT_STATED_LABELS = [
    "Not stated", "not stated.", "Not  stated", "NOT STATED IN THE MATERIAL", "not_stated",
    "Not stated on the sheet", "Not stated (in the document)", "  not   mentioned  ", "Not given!",
    "Not specified", "Not stated on the drawing", "Not mentioned anywhere", "Not stated yet",
    "Nöt stated", "Stated", "Finish/Alpha", "N/A", "Unknown", "not-mentioned", "Not stated 2",
]


@needs_node
def test_ui_and_server_agree_on_which_option_means_not_stated() -> None:
    js = _run_js([f"const NOT_STATED_FORMS = {_const('NOT_STATED_FORMS')};",
                  f"const isNotStated = {_const('isNotStated')};"],
                 "data.map(isNotStated)", NOT_STATED_LABELS)
    assert js == [questions._means_not_stated(label) for label in NOT_STATED_LABELS]
    # And so the UI's preview matches what is sent: the dashed "Not stated" chip shows exactly
    # when the server adds its own option, i.e. when the user's option is not taken as it.
    for label, ui_says in zip(NOT_STATED_LABELS, js, strict=True):
        keys = Question.choice("Which?", ["Option A", label]).option_keys()
        assert (keys.get(NOT_STATED_KEY) == label.strip()) == ui_says, label


# -- uploads --------------------------------------------------------------------

def test_file_picker_accepts_exactly_the_supported_extensions() -> None:
    accept = _by_id("file-input")["accept"] or ""
    assert {ext.strip() for ext in accept.split(",")} == SUPPORTED_EXTENSIONS
    # app.js filters uploads with this same list.
    assert "el.fileInput.accept" in _const("SUPPORTED_EXTENSIONS")


def test_upload_limits_match_the_server() -> None:
    limits = Limits()
    assert _number("MAX_UPLOAD_FILES") == limits.max_files
    assert _number("MAX_UPLOAD_BYTES") == limits.max_total_bytes
    assert _number("MAX_FILE_BYTES") == limits.max_file_bytes
    assert _number("MAX_OPTIONS") == questions._MAX_OPTIONS


@needs_node
def test_extension_rule_matches_path_suffix() -> None:
    names = ["a.pdf", "A.PDF", "dir.v2/notes", "archive.tar.gz", "a.", "noext", "dir/x.TXT",
             "x.markdown", "a.b.c.png", "folder/sub/scan.TIFF", "weird name .jpeg"]
    js = _run_js([f"const extensionOf = {_const('extensionOf')};"], "data.map(extensionOf)", names)
    assert js == [PurePosixPath(name).suffix.lower() for name in names]


# -- live regions ---------------------------------------------------------------

def test_one_polite_status_region_and_no_live_answer_list() -> None:
    assert "aria-live" not in INDEX_HTML
    assert "aria-live" not in APP_JS
    status = [e for e in _elements() if e.get("role") == "status"]
    assert len(status) == 1
    assert status[0]["id"] == "announcer"
    assert "visually-hidden" in (status[0].get("class") or "")
    assert _by_id("answers").get("role") is None


# -- the UI's flows ---------------------------------------------------------------

def test_app_js_parses() -> None:
    if NODE is None:
        pytest.skip("node is not installed")
    subprocess.run([NODE, "--check", str(STATIC / "app.js")], check=True, timeout=30)


@needs_node
def test_ui_flows_in_a_fake_dom() -> None:
    assert NODE is not None
    out = subprocess.run([NODE, str(FLOWS), str(STATIC)], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "FAIL" not in out.stdout
    assert out.stdout.count("ok ") >= 15
