"""Command line interface: ``jevkit ask | eval | bench | grade | judge | serve | key``.

Examples::

    jevkit ask drawings/ "Is the F1 wall load-bearing?"
    jevkit ask plan.pdf "Which finish?" --options "Red | Blue | Green"
    jevkit ask plan.pdf "How exposed is the slab?" --kind scale --options "low | medium | high"
    jevkit eval datasets/synthetic_manual_independent.json --limit 5 --out report.json
    jevkit bench datasets/bench/*.json --llm openai/gpt-6.2-sol --max-cost 0.50
    jevkit judge --question "Capital of France?" --answer "Paris" --reference "Paris"
    jevkit serve
    jevkit key

Results go to stdout; progress, warnings and errors go to stderr, so ``--json``
output can be piped. Exit codes: 0 success, 1 a jevkit error (unreadable file,
rejected key, Jev failure), 2 a usage error, 130 interrupted. ``--debug`` shows
tracebacks instead of one-line errors.

This module only parses arguments and formats results; the work is done by the
library (:mod:`jevkit.engine`, :mod:`jevkit.evals`, :mod:`jevkit.judge`), so
everything here can also be done from Python. Optional parts (judge, web
server, MLflow) are imported only by the commands that need them.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import errno
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from pydantic import BaseModel, ValidationError

from . import __version__
from .bench import REASONING_EFFORTS
from .client import JevClient
from .collection import Collection
from .config import Settings, find_api_key, resolve_api_key
from .documents import IMAGE_EXTENSIONS, PDF_EXTENSIONS, load_path
from .engine import AskOptions, AskResult, Engine, Mode, PageRef, Scope
from .errors import DocumentError, JevAuthError, JevkitError
from .evals import EvalReport, EvalSet, ItemResult, load_eval_set, run_eval
from .questions import Answer, Question, QuestionKind

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

_WEB_PACKAGES = ("fastapi", "uvicorn", "starlette", "multipart", "python_multipart")


class UsageError(Exception):
    """Arguments that parse but do not fit together (exit code 2, with usage)."""


# -- output ------------------------------------------------------------------------

_COLORS = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "cyan": "36"}
_ASCII = str.maketrans(
    {"…": "...", "·": "-", "›": ">", "█": "#", "░": ".", "→": "->", "–": "-", "—": "-"}
)
_UNICODE_SAMPLE = "…·›█░→"


def _isatty(stream: TextIO) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError, OSError):  # closed or unusual streams
        return False


def color_enabled(stream: TextIO) -> bool:
    """Colors only on a terminal, and never when NO_COLOR is set or TERM is dumb."""
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    return _isatty(stream)


def _can_encode(text: str, encoding: str) -> bool:
    try:
        text.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return False
    return True


class Printer:
    """Writes lines to one stream: colors only on a TTY, ASCII fallbacks where needed."""

    def __init__(self, stream: TextIO, *, color: bool | None = None) -> None:
        self.stream = stream
        self.tty = _isatty(stream)
        self.color = color_enabled(stream) if color is None else color
        encoding = getattr(stream, "encoding", None) or "utf-8"
        self.encoding = encoding if _can_encode("", encoding) else "ascii"
        self.unicode = _can_encode(_UNICODE_SAMPLE, self.encoding)
        self._status_width = 0

    def paint(self, text: str, *styles: str) -> str:
        """``text`` wrapped in ANSI styles, or unchanged when colors are off."""
        if not self.color or not styles or not text:
            return text
        return f"\x1b[{';'.join(_COLORS[s] for s in styles)}m{text}\x1b[0m"

    def dim(self, text: str) -> str:
        return self.paint(text, "dim")

    def label(self, name: str, width: int = 10) -> str:
        """A dim, fixed-width row label (``evidence``, ``cost`` ...)."""
        return self.dim(name.ljust(width))

    def _safe(self, text: str) -> str:
        if self.unicode:
            return text
        return text.translate(_ASCII).encode(self.encoding, "replace").decode(self.encoding)

    def __call__(self, text: str = "") -> None:
        self.clear_status()
        print(self._safe(text), file=self.stream, flush=True)

    def emit_json(self, text: str) -> None:
        """Print JSON unchanged, or ASCII-escaped when the stream cannot encode it.

        ``_safe`` would replace characters it cannot show, which changes the data;
        ``\\u`` escapes keep the JSON lossless on any terminal encoding.
        """
        if not _can_encode(text, self.encoding):
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=True)
        self.clear_status()
        print(text, file=self.stream, flush=True)

    def status(self, text: str) -> None:
        """A transient one-line status (terminals only); the next line overwrites it."""
        if not self.tty:
            return
        # A status wider than the terminal wraps, and "\r" could then not erase it.
        text = self._safe(truncate(text, max(10, shutil.get_terminal_size().columns - 1)))
        self.stream.write(f"\r{text}")
        self.stream.flush()
        self._status_width = len(text)

    def clear_status(self) -> None:
        if self._status_width:
            self.stream.write("\r" + " " * self._status_width + "\r")
            self.stream.flush()
            self._status_width = 0


# -- small formatters ------------------------------------------------------------------


def money(value: float | None) -> str:
    """USD with enough decimals to show small API costs (``$0.00041``)."""
    if value is None:
        return "?"
    if value == 0:
        return "$0"
    decimals = min(7, max(3, 1 - math.floor(math.log10(abs(value)))))
    if abs(round(value, decimals)) >= 0.1:
        return f"${value:,.2f}"
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    if float(text) == 0:  # a real but tiny cost must not read as "$0" (or "$0.")
        return "<$0.0000001"
    return f"${text}"


def percent(value: float | None, digits: int = 0) -> str:
    """``0.97`` -> ``"97%"``. Whole percents round down, so 0.999 never reads as 100%."""
    if value is None:
        return "n/a"
    if digits == 0:
        return f"{math.floor(value * 100 + 1e-9)}%"
    return f"{value * 100:.{digits}f}%"


def duration(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 100 else f"{seconds / 60:.1f} min"


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def truncate(text: str, width: int) -> str:
    """One line of at most ``width`` characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: max(1, width - 1)] + "…"


def bar(fraction: float, width: int = 20) -> str:
    filled = round(max(0.0, min(1.0, fraction)) * width)
    return "█" * filled + "░" * (width - filled)


def page_ranges(numbers: Sequence[int]) -> str:
    """``[1, 2, 3, 5]`` -> ``"1-3, 5"``."""
    spans: list[list[int]] = []
    for n in sorted(set(numbers)):
        if spans and n == spans[-1][1] + 1:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def evidence_text(evidence: Sequence[PageRef], max_docs: int = 4) -> str:
    """Documents and page numbers, e.g. ``plan.pdf p. 11; notes.txt all 3 pages``."""
    if not evidence:
        return "none"
    pages: dict[str, list[int]] = {}
    counts: dict[str, int] = {}
    for ref in evidence:
        pages.setdefault(ref.doc_name, []).append(ref.page_number)
        counts[ref.doc_name] = ref.page_count
    parts = []
    for name, numbers in list(pages.items())[:max_docs]:
        total = counts[name]
        if total > 1 and set(numbers) >= set(range(1, total + 1)):
            parts.append(f"{name} all {total} pages")
        else:
            parts.append(f"{name} p. {page_ranges(numbers)}")
    if len(pages) > max_docs:
        parts.append(f"+{len(pages) - max_docs} more documents")
    return "; ".join(parts)


def split_options(raw: str) -> list[str]:
    """Split ``"A | B | C"`` on ``|``; ``\\|`` keeps a literal bar, ``/`` is left alone."""
    options = []
    for part in re.split(r"(?<!\\)\|", raw):
        option = part.replace("\\|", "|").strip()
        if option:
            options.append(option)
    return options


def validation_message(exc: ValidationError) -> str:
    """Pydantic errors as one readable sentence."""
    messages = []
    for error in exc.errors():
        message = str(error.get("msg", "")).removeprefix("Value error, ")
        if message and message not in messages:
            messages.append(message)
    return " ".join(messages) or "invalid value"


def to_json(obj: Any) -> str:
    """JSON for pydantic models, dataclasses and plain objects."""
    if isinstance(obj, BaseModel):
        return obj.model_dump_json(indent=2)

    def default(value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.asdict(value)
        return getattr(value, "value", str(value))

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        data: Any = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    elif isinstance(obj, dict):
        data = obj
    else:
        data = {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return json.dumps(data, indent=2, ensure_ascii=False, default=default)


# -- shared helpers ----------------------------------------------------------------------


def load_settings() -> Settings:
    try:
        return Settings.from_env()
    except ValueError as exc:
        raise JevkitError(f"Bad setting: {exc}") from None


def build_question(
    text: str, kind: str | None, raw_options: Sequence[str] | None, allow_not_stated: bool = True
) -> Question:
    """A :class:`Question` from CLI arguments; :class:`UsageError` when they do not fit.

    Without ``kind``, options make it a choice question, otherwise yes/no.
    """
    options = [option for raw in raw_options or [] for option in split_options(raw)]
    if kind is None:
        question_kind = QuestionKind.CHOICE if options else QuestionKind.YESNO
    else:
        question_kind = QuestionKind(kind)
    if question_kind in (QuestionKind.YESNO, QuestionKind.LOCATE) and options:
        raise UsageError(
            f"--options only applies to --kind choice or scale "
            f"(this is --kind {question_kind.value})."
        )
    if question_kind in (QuestionKind.CHOICE, QuestionKind.SCALE) and len(options) < 2:
        noun = "options" if question_kind is QuestionKind.CHOICE else "scale levels"
        raise UsageError(
            f"--kind {question_kind.value} needs at least two {noun} in --options, "
            'separated by "|", e.g. --options "Grade-C | Finish/Alpha".'
        )
    if not allow_not_stated and question_kind is not QuestionKind.CHOICE:
        raise UsageError("--no-not-stated only applies to choice questions.")
    try:
        return Question(
            kind=question_kind, text=text, options=options, allow_not_stated=allow_not_stated
        )
    except ValidationError as exc:
        raise UsageError(validation_message(exc)) from None


def load_collection(
    path: str | Path, settings: Settings, err: Printer, *, quiet: bool
) -> Collection:
    """Load a file or folder, reporting its size and any warnings on stderr."""
    target = Path(path).expanduser()
    if not target.exists():
        raise DocumentError(f"{target} does not exist.")
    if not quiet:
        err.status(f"Reading {target.name or target}…")
    try:
        collection = Collection.from_path(target, settings)
    except OSError as exc:
        raise DocumentError(
            f"Could not read {exc.filename or target}: {exc.strerror or exc}."
        ) from None
    finally:
        err.clear_status()
    if not quiet:
        err(
            err.dim(
                f"{collection.name}: {plural(len(collection.documents), 'document')}, "
                f"{plural(len(collection.pages), 'page')}"
            )
        )
        for document in collection.documents:
            for warning in document.warnings:
                err(err.paint(f"warning: {warning}", "yellow"))
    return collection


def missing_feature(
    exc: ImportError,
    *,
    feature: str,
    module: str,
    extra: str | None = None,
    packages: Sequence[str] = (),
) -> JevkitError:
    """A readable error for an optional part of jevkit that could not be imported."""
    name = exc.name or ""
    if isinstance(exc, ModuleNotFoundError):
        if packages and name.split(".")[0] in packages:
            return JevkitError(
                f"{feature} needs the optional '{extra}' dependencies. Install "
                f"them with: uv pip install 'jevkit[{extra}]'"
            )
        if name and (name == module or module.startswith(name + ".")):
            return JevkitError(
                f"{feature} is not available: {module} is missing from this jevkit install."
            )
    return JevkitError(f"{feature} could not be loaded ({exc}).")


def _check_output_file(path: str) -> Path:
    target = Path(path).expanduser()
    if target.is_dir():
        raise UsageError(f"--out {path} is a folder; give a file name.")
    if not target.parent.is_dir():
        raise UsageError(f"--out: folder {target.parent} does not exist.")
    return target


# -- ask ---------------------------------------------------------------------------------


def print_bars(out: Printer, answer: Answer) -> None:
    """One bar per option or scale level; the chosen one is marked."""
    probabilities = answer.probabilities or {}
    if not probabilities:
        return
    width = min(max(len(label) for label in probabilities), 32)
    for label, p in probabilities.items():
        chosen = label == answer.label
        line = (
            f"  {'›' if chosen else ' '} {truncate(label, width).ljust(width)}  "
            f"{bar(p)} {percent(p):>4}"
        )
        out(out.paint(line, "bold") if chosen else line)
    if answer.kind is QuestionKind.SCALE and answer.score is not None:
        out(out.dim(f"    score {answer.score:.2f} on 0-{len(probabilities) - 1}"))


def print_ask_result(out: Printer, result: AskResult) -> None:
    """A compact, human-readable :class:`AskResult`."""
    answer = result.answer
    tone = "yellow" if result.needs_review else "green"
    sep = out.dim(" · ")
    marker = "needs review" if result.needs_review else "sure"
    out(
        f"{out.paint(answer.label, 'bold', tone)}{sep}certainty {percent(answer.certainty)}"
        f"{sep}{out.paint(marker, tone)}"
    )
    if answer.kind in (QuestionKind.CHOICE, QuestionKind.SCALE):
        print_bars(out, answer)
    if answer.kind is QuestionKind.LOCATE and answer.box is not None:
        box = answer.box
        out(
            f"{out.label('box')}left {percent(box.left)}, top {percent(box.top)}, "
            f"right {percent(box.right)}, bottom {percent(box.bottom)} of the page"
        )
    out(
        f"{out.label('evidence')}{evidence_text(result.evidence)}  "
        f"{out.dim(f'(read as {result.read_as})')}"
    )
    for note in result.notes:
        out(f"{out.label('note')}{out.dim(note)}")
    usage = result.usage
    out(
        f"{out.label('cost')}{money(usage.cost)}{sep}{plural(usage.requests, 'request')}"
        f"{sep}{duration(result.seconds)}"
    )


async def _ask(
    settings: Settings, collection: Collection, question: Question, options: AskOptions
) -> AskResult:
    async with JevClient(settings) as jev:
        return await Engine(jev).ask(collection, question, options)


def cmd_ask(args: argparse.Namespace, out: Printer, err: Printer) -> int:
    question = build_question(args.question, args.kind, args.options, args.allow_not_stated)
    settings = load_settings()
    resolve_api_key(settings)  # fail before reading files when there is no key
    collection = load_collection(args.path, settings, err, quiet=args.quiet)
    options = AskOptions(mode=Mode(args.mode), scope=Scope(args.scope))
    if not args.quiet:
        err.status("Asking Jev…")
    try:
        result = asyncio.run(_ask(settings, collection, question, options))
    finally:
        err.clear_status()
    if args.json:
        out.emit_json(result.model_dump_json(indent=2))
    else:
        print_ask_result(out, result)
    return EXIT_OK


# -- eval --------------------------------------------------------------------------------


def read_eval_set(path: str) -> EvalSet:
    """Load a question set, turning format problems into one-line errors."""
    target = Path(path).expanduser()
    if not target.is_file():
        raise DocumentError(f"Question set {target} does not exist.")
    try:
        return load_eval_set(target)
    except json.JSONDecodeError as exc:
        raise DocumentError(
            f"{target.name} is not valid JSON (line {exc.lineno}: {exc.msg})."
        ) from None
    except ValidationError as exc:
        raise DocumentError(
            f"{target.name} is not a valid question set: {validation_message(exc)}"
        ) from None
    except KeyError as exc:
        raise DocumentError(
            f"{target.name} is not a valid question set: missing field {exc}."
        ) from None
    except (ValueError, TypeError, AttributeError) as exc:
        raise DocumentError(f"{target.name} is not a valid question set: {exc}") from None
    except OSError as exc:
        raise DocumentError(f"Could not read {target}: {exc.strerror or exc}.") from None


def scoring_pdf(evalset: EvalSet, docs: str | None) -> str | None:
    """The PDF that "locate" answers are scored on (word positions are read from it).

    ``--docs`` wins when it is one PDF file: it is the document the questions are
    asked about. The set's own ``pdf`` is kept only if it exists, otherwise
    :func:`run_eval` falls back to the collection's single document (a missing
    file would crash the whole run while scoring).
    """
    if docs:
        target = Path(docs).expanduser()
        if target.is_file() and target.suffix.lower() in PDF_EXTENSIONS:
            return str(target.resolve())
    if evalset.pdf and Path(evalset.pdf).is_file():
        return evalset.pdf
    return None


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # broken install, or a module without a spec
        return sys.modules.get(name) is not None


def mlflow_logger() -> Callable[..., str]:
    """``log_eval_report`` from the MLflow integration, checked before any money is spent."""
    feature = "MLflow logging"
    # MLflow 3 logs an "agent hint" on import; it is noise in a command line tool.
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        from .integrations.mlflow import log_eval_report
    except JevkitError:  # e.g. MissingExtraError: already says what to install
        raise
    except ImportError as exc:
        raise missing_feature(
            exc,
            feature=feature,
            module="jevkit.integrations.mlflow",
            extra="mlflow",
            packages=("mlflow",),
        ) from None
    if not _module_available("mlflow"):
        raise JevkitError(
            f"{feature} needs the optional 'mlflow' dependencies. Install them "
            "with: uv pip install 'jevkit[mlflow]'"
        )
    return log_eval_report


class EvalProgress:
    """Prints one aligned line per finished question (used as ``on_result``)."""

    def __init__(self, out: Printer, evalset: EvalSet) -> None:
        self.out = out
        self.total = len(evalset.items)
        self.done = 0
        self.id_width = min(max((len(i.id) for i in evalset.items), default=2), 24)
        self.level_width = min(max((len(i.level) for i in evalset.items), default=5), 12)

    def __call__(self, result: ItemResult) -> None:
        self.done += 1
        out = self.out
        width = len(str(self.total))
        counter = out.dim(f"[{self.done:>{width}}/{self.total}]")
        ident = truncate(result.id, self.id_width).ljust(self.id_width)
        level = out.dim(truncate(result.level, self.level_width).ljust(self.level_width))
        if result.error is not None:
            status = out.paint("ERR ", "red", "bold")
            error = truncate(result.error, 200)  # one line; the --out report has it in full
            out(f"{counter} {status}  {ident}  {level}  {out.paint(error, 'red')}")
            return
        status = out.paint("PASS", "green") if result.correct else out.paint("MISS", "red", "bold")
        certainty = f"{percent(result.certainty):>4}"
        if not result.sure:
            certainty = out.paint(certainty, "yellow")
        review = "  " + out.paint("needs review", "yellow") if result.needs_review else ""
        out(
            f"{counter} {status}  {ident}  {level}  {certainty}  expected "
            f'"{truncate(result.expect, 30)}", got "{truncate(result.got, 30)}"{review}'
        )


def print_eval_summary(out: Printer, report: EvalReport) -> None:
    """Headline metrics and accuracy per level."""
    m = report.metrics()
    done = [r for r in report.items if r.error is None]
    sure = sum(r.sure for r in done)
    sep = out.dim(" · ")
    out()
    out(out.paint(f"{report.name} · {report.run_mode} mode · {report.model}", "bold"))
    wrong_sure = m["wrong_but_sure"]
    rows = [
        ("accuracy", f"{percent(m['accuracy'], 1)}  ({m['correct']}/{len(done)} correct)"),
        (
            "when sure",
            f"{percent(m['accuracy_when_sure'], 1)}  ({sure} of {len(done)} answers sure)",
        ),
        ("wrong but sure", out.paint(str(wrong_sure), "red" if wrong_sure else "green")),
        ("page hit rate", percent(m["page_hit_rate"], 1)),
    ]
    if m["errors"]:
        rows.append(("errors", out.paint(str(m["errors"]), "red")))
    rows += [
        ("cost", f"{money(m['cost_usd'])}{sep}{plural(m['requests'], 'request')}"),
        (
            "time",
            f"median {duration(m['median_seconds'])} per question{sep}"
            f"{duration(report.seconds)} total",
        ),
    ]
    for name, value in rows:
        out(f"  {out.label(name, 16)}{value}")
    levels = m["by_level"]
    if levels:
        width = max(12, *(len(level) for level in levels))
        out()
        out(out.dim(f"  {'level'.ljust(width)}  {'n':>3}  {'accuracy':>8}"))
        for level, stats in levels.items():
            out(
                f"  {truncate(level, width).ljust(width)}  {stats['n']:>3}  "
                f"{percent(stats['accuracy'], 1):>8}  {bar(stats['accuracy'], 10)}"
            )


async def _eval(
    settings: Settings,
    evalset: EvalSet,
    collection: Collection,
    args: argparse.Namespace,
    on_result: Callable[[ItemResult], None],
) -> EvalReport:
    async with JevClient(settings) as jev:
        return await run_eval(
            evalset,
            collection,
            jev,
            run_mode="oracle" if args.oracle else "system",
            mode=Mode(args.mode),
            scope=Scope(args.scope),
            concurrency=args.concurrency,
            on_result=on_result,
        )


def cmd_eval(args: argparse.Namespace, out: Printer, err: Printer) -> int:
    evalset = read_eval_set(args.dataset)
    if args.limit:
        evalset = evalset.model_copy(update={"items": evalset.items[: args.limit]})
    if not evalset.items:
        raise DocumentError(f"{evalset.name} has no questions.")
    docs = args.docs or evalset.pdf
    if not docs:
        raise UsageError('the question set names no document (no "pdf" field); pass --docs PATH.')
    if not args.docs and not Path(docs).exists():
        raise DocumentError(
            f"The document named in {evalset.name} ({docs}) does not exist here; pass --docs PATH."
        )
    evalset = evalset.model_copy(update={"pdf": scoring_pdf(evalset, args.docs)})
    out_file = _check_output_file(args.out) if args.out else None
    if args.mlflow and not args.experiment.strip():
        raise UsageError("--experiment is empty; give an MLflow experiment name.")
    log_report = mlflow_logger() if args.mlflow else None
    settings = load_settings()
    resolve_api_key(settings)
    collection = load_collection(docs, settings, err, quiet=args.quiet)
    if not args.quiet:
        err(
            err.dim(
                f"{plural(len(evalset.items), 'question')} from {evalset.name}, "
                f"{'oracle' if args.oracle else 'system'} mode, "
                f"concurrency {args.concurrency}"
            )
        )
    report = asyncio.run(_eval(settings, evalset, collection, args, EvalProgress(out, evalset)))
    print_eval_summary(out, report)
    # The run is paid for: a failed report file must not also skip MLflow (or the reverse).
    problems: list[str] = []
    if out_file is not None:
        try:
            report.to_json(out_file)
        except (OSError, ValueError) as exc:  # ValueError: UnicodeEncodeError
            if args.debug:
                raise
            problems.append(f"Could not write {out_file}: {getattr(exc, 'strerror', None) or exc}.")
        else:
            out(f"\nReport written to {out_file}")
    if log_report is not None:
        try:
            run_id = log_report(report, experiment=args.experiment, run_name=args.run_name)
        except Exception as exc:
            if args.debug:
                raise
            problems.append(
                exc.message if isinstance(exc, JevkitError) else f"MLflow logging failed: {exc}"
            )
        else:
            out(f"Logged to MLflow experiment {args.experiment!r}, run {run_id}")
    if problems:
        raise JevkitError(" ".join(problems))
    all_failed = all(r.error is not None for r in report.items)
    return EXIT_ERROR if all_failed else EXIT_OK


# -- bench -------------------------------------------------------------------------------


def _short_model(name: str) -> str:
    return name.rsplit("/", 1)[-1]


class BenchProgress:
    """One line per finished page (used as ``on_page``)."""

    def __init__(self, out: Printer, pages: int, llms: Sequence[str]) -> None:
        self.out, self.pages, self.llms, self.done = out, pages, list(llms), 0

    def __call__(self, summary: dict[str, Any]) -> None:
        self.done += 1
        out = self.out
        width = len(str(self.pages))
        n = summary["questions"]
        parts = [
            out.dim(f"[{self.done:>{width}}/{self.pages}]"),
            truncate(f"{summary['set']} p{summary['page']}", 28).ljust(28),
        ]
        systems = [
            k for k in summary if k not in ("set", "page", "questions", "judged", "judge_error")
        ]
        for name in systems:  # Jev, then each LLM run (incl. repeats "model#2")
            if name in summary:
                score = f"{summary[name]}/{n}"
                tone = "green" if summary[name] == n else "yellow"
                parts.append(f"{_short_model(name)} {out.paint(score, tone)}")
        if "judged" in summary:
            parts.append(out.dim(f"judged {summary['judged']}"))
        if summary.get("judge_error"):
            parts.append(out.paint("judge failed", "red"))
        out("  ".join(parts))


def print_bench_summary(out: Printer, report: Any) -> None:
    m = report.metrics()
    out()
    out(
        out.paint(
            f"Benchmark · {m['questions']} questions · {report.options.get('pages')} pages", "bold"
        )
    )
    header = (
        f"  {'system'.ljust(22)} {'n':>4} {'accuracy':>9} {'when sure':>10} "
        f"{'wrong+sure':>10} {'ECE':>6} {'$/question':>11} {'median s':>9}"
    )
    out(out.dim(header))
    for name, s in m["systems"].items():
        if not s["asked"]:
            continue
        ece = s["calibration"]["ece"]
        wbs = s["wrong_but_sure"]
        median = s["median_request_seconds"]
        out(
            f"  {truncate(_short_model(name), 22).ljust(22)} {s['answered']:>4} "
            f"{percent(s['accuracy'], 1):>9} {percent(s['accuracy_when_sure'], 1):>10} "
            f"{out.paint(f'{wbs:>10}', 'red' if wbs else 'green')} "
            f"{(f'{ece:.3f}' if ece is not None else '–'):>6} "
            f"{money(s['cost_per_question']):>11} "
            f"{(f'{median:.1f}' if median is not None else '–'):>9}"
        )
    for model, h in m["head_to_head"].items():
        if not h["questions"]:
            continue
        ratio = h["cost_ratio"]
        out()
        out(
            out.paint(
                f"Jev vs {_short_model(model)} on the same {h['questions']} questions", "bold"
            )
        )
        out(
            f"  accuracy        Jev {percent(h['jev_accuracy'], 1)}  ·  "
            f"{_short_model(model)} {percent(h['llm_accuracy'], 1)}"
        )
        out(
            f"  outcomes        both right {h['both_right']}  ·  only Jev {h['only_jev_right']}"
            f"  ·  only {_short_model(model)} {h['only_llm_right']}  ·  both wrong "
            f"{h['both_wrong']}"
        )
        if ratio:
            from .bench_report import _times

            out(f"  cost            {_short_model(model)} costs {_times(ratio)} as much as Jev")
    judge = m["judge"]
    if judge.get("all"):
        out()
        out(out.paint("Jev as a judge (no answer key)", "bold"))
        for name, label in (
            ("key", "correct answers"),
            ("wrong", "wrong answers"),
            ("llm", "LLM answers"),
        ):
            g = judge.get(name)
            if not g:
                continue
            line = (
                f"  {label.ljust(16)}n {g['n']:>4}  ·  accuracy {percent(g['accuracy'], 1)}"
                f"  ·  sure {percent(g['sure_share'])}"
            )
            if g["wrong_answers"]:
                line += (
                    f"  ·  wrong ones flagged {percent(g['wrong_flagged'], 1)}"
                    f" ({g['wrong_passed_sure']} passed while sure)"
                )
            out(line)
    stability = m.get("judge_stability") or {}
    if stability.get("pairs"):
        out(
            f"  {'same answer'.ljust(16)}graded {stability['pairs']} times in separate requests:"
            f" pass/fail agreed {percent(stability['consistent'], 1)}"
        )
    for base, r in (m.get("repeats") or {}).items():
        runs = ", ".join(percent(a, 1) for a in r["accuracy_per_run"])
        out(
            f"  {truncate(_short_model(base), 16).ljust(16)}{r['runs']} runs: {runs}; same answer "
            f"every run {percent(r['same_answer_every_run'], 1)}"
        )
    if m["judge_disagreements"]:
        out(
            out.paint(
                f"  {len(m['judge_disagreements'])} sure verdicts contradict the key "
                "(listed in the HTML report)",
                "yellow",
            )
        )
    if m["suspect_keys"]:
        out()
        out(
            out.paint(
                f"{plural(len(m['suspect_keys']), 'question')} where every system "
                "agrees against the key (check the key):",
                "yellow",
            )
        )
        for s in m["suspect_keys"][:10]:
            out(
                f'  {s["id"]}: key "{truncate(s["expect"], 30)}", systems say '
                f'"{truncate(s["systems_say"], 30)}"'
            )
    for note in report.notes:
        out(out.dim(f"note: {note}"))
    out()
    out(f"  {out.label('spent', 16)}{money(m['cost_usd'])}  ·  {duration(report.seconds)}")


async def _bench(
    settings: Settings,
    sets: Sequence[EvalSet],
    args: argparse.Namespace,
    on_page: Callable[[dict[str, Any]], None],
    max_cost: float | None,
    previous: Any,
    descriptions: dict[str, str],
) -> Any:
    from .bench import LLMClient, run_bench

    async with JevClient(settings) as jev, LLMClient(settings, reasoning=args.reasoning) as llm:
        return await run_bench(
            sets,
            llms=args.llm,
            client=jev,
            llm_client=llm,
            llm_pages=args.llm_pages,
            max_cost=max_cost,
            judge=args.judge,
            seed=args.seed,
            concurrency=args.concurrency,
            previous=previous,
            repeats=args.repeat,
            descriptions=descriptions,
            on_page=on_page,
        )


def read_bench_report(path: str) -> Any:
    """A report to continue (``--resume``), with format problems as one-line errors."""
    from .bench import load_bench_report

    target = Path(path).expanduser()
    if not target.is_file():
        raise DocumentError(f"Report {target} does not exist.")
    try:
        return load_bench_report(target)
    except json.JSONDecodeError as exc:
        raise DocumentError(f"{target.name} is not valid JSON (line {exc.lineno}).") from None
    except ValidationError as exc:
        raise DocumentError(
            f"{target.name} is not a benchmark report: {validation_message(exc)}"
        ) from None
    except OSError as exc:
        raise DocumentError(f"Could not read {target}: {exc.strerror or exc}.") from None


def _set_description(path: str) -> str:
    try:
        about = json.loads(Path(path).expanduser().read_text(encoding="utf-8")).get("about")
    except (OSError, ValueError, AttributeError):
        return ""
    return about if isinstance(about, str) else ""


def cmd_bench(args: argparse.Namespace, out: Printer, err: Printer) -> int:
    sets = [read_eval_set(path) for path in args.datasets]
    names = [s.name for s in sets]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise UsageError(
            f"two question sets have the same file name ({', '.join(dupes)}); rename one."
        )
    descriptions = {
        s.name: _set_description(path) for s, path in zip(sets, args.datasets, strict=True)
    }
    for evalset in sets:
        if not evalset.pdf:
            raise DocumentError(f'{evalset.name} names no document (no "pdf" field).')
        if not Path(evalset.pdf).is_file():
            raise DocumentError(
                f"The document named in {evalset.name} ({evalset.pdf}) does not exist here."
            )
    previous = read_bench_report(args.resume) if args.resume else None
    out_file = _check_output_file(args.out) if args.out else None
    html_file = _check_output_file(args.html) if args.html else None
    settings = load_settings()
    resolve_api_key(settings)
    max_cost: float | None = args.max_cost
    info = asyncio.run(_key_info(settings))
    if info.get("valid") is False:
        raise JevAuthError("OpenRouter rejected the API key; nothing was asked.")
    remaining = info.get("remaining")
    if isinstance(remaining, (int, float)) and max_cost is not None and max_cost > remaining:
        max_cost = max(0.0, float(remaining) - 0.01)
        if max_cost <= 0:
            raise JevkitError(
                f"The key has {money(remaining)} left, too little to run; nothing was asked."
            )
        err(
            err.paint(
                f"The key has {money(remaining)} left; capping spending at {money(max_cost)}.",
                "yellow",
            )
        )
    pages = len(
        {
            (s.name, i.page, i.append, i.text_only)
            for s in sets
            for i in s.items
            if isinstance(i.page, int)
        }
    )
    if not args.quiet:
        llm_part = (
            f", LLMs: {', '.join(args.llm)} (reasoning {args.reasoning})"
            if args.llm
            else ", Jev only"
        )
        err(
            err.dim(
                f"{plural(sum(len(s.items) for s in sets), 'question')} on "
                f"{plural(pages, 'page')} from {plural(len(sets), 'set')}{llm_part}; "
                f"spending cap {money(max_cost)}"
            )
        )
    if previous is not None and not args.quiet:
        err(
            err.dim(
                f"continuing {args.resume}: {len(previous.rows)} questions already in it; "
                "only what is missing is asked"
            )
        )
    report = asyncio.run(
        _bench(
            settings,
            sets,
            args,
            BenchProgress(out, pages, args.llm),
            max_cost,
            previous,
            descriptions,
        )
    )
    print_bench_summary(out, report)
    problems: list[str] = []
    if out_file is not None:
        try:
            report.to_json(out_file)
        except (OSError, ValueError) as exc:
            problems.append(f"Could not write {out_file}: {getattr(exc, 'strerror', None) or exc}.")
        else:
            out(f"Report written to {out_file}")
    if html_file is not None:
        from .bench_report import render_html

        try:
            html_file.write_text(render_html(report), encoding="utf-8")
        except (OSError, ValueError) as exc:
            problems.append(
                f"Could not write {html_file}: {getattr(exc, 'strerror', None) or exc}."
            )
        else:
            out(f"HTML report written to {html_file}")
    if problems:
        raise JevkitError(" ".join(problems))
    return EXIT_OK


# -- grade -------------------------------------------------------------------------------

def cmd_grade(args: argparse.Namespace, out: Printer, err: Printer) -> int:
    from .grade import grade_table, read_table, write_table

    source = Path(args.file).expanduser()
    if not source.is_file():
        raise DocumentError(f"{source} does not exist.")
    target = Path(args.out).expanduser() if args.out else source.with_name(
        f"{source.stem}_graded{'.xlsx' if source.suffix.lower() in ('.xlsx', '.xlsm') else '.csv'}")
    _check_output_file(str(target))
    overrides = {"question": args.question_col, "golden": args.golden_col,
                 "generated": args.generated_col}
    if args.golden:
        from .grade import merge_tables

        golden = Path(args.golden).expanduser()
        if not golden.is_file():
            raise DocumentError(f"{golden} does not exist.")
        table = merge_tables(golden.read_bytes(), golden.name, source.read_bytes(), source.name)
    else:
        table = read_table(source.read_bytes(), source.name, overrides)
    if args.judge:
        from .grade import attach_judge_verdicts, read_judge_verdicts

        judge_file = Path(args.judge).expanduser()
        if not judge_file.is_file():
            raise DocumentError(f"{judge_file} does not exist.")
        attach_judge_verdicts(table, read_judge_verdicts(judge_file.read_bytes(), judge_file.name))
    settings = load_settings()
    resolve_api_key(settings)
    m = table.mapping
    todo = sum(1 for r in table.rows if str(r.get(m["generated"] or "", "") or "").strip())
    if not args.quiet:
        err(err.dim(f"{plural(len(table.rows), 'row')} in {source.name}; grading {todo} generated "
                    f"answers: question = {m['question']!r}, golden = {m['golden']!r}, "
                    f"generated = {m['generated']!r}"))

    async def run() -> Any:
        async with JevClient(settings) as jev:
            return await grade_table(table, jev, concurrency=args.concurrency)

    table = asyncio.run(run())
    write_table(table, target)
    s = table.summary()
    out()
    out(out.paint(f"{s['graded']} answers graded by Jev", "bold"))
    out(f"  {out.label('pass', 16)}{s['pass']}  (sure the answer is truthful)")
    out(f"  {out.label('review', 16)}{out.paint(str(s['review']), 'yellow')}  (unsure)")
    out(f"  {out.label('incomplete', 16)}{s['incomplete']}  (no answer, or main facts missing)")
    out(f"  {out.label('fail', 16)}{out.paint(str(s['fail']), 'red' if s['fail'] else 'green')}"
        "  (contradicts the golden answer)")
    if s["mean_p_truthful"] is not None:
        out(f"  {out.label('mean truthful', 16)}{percent(s['mean_p_truthful'], 1)}  ·  complete "
            f"{percent(s['mean_p_complete'], 1)}")
    for system, sy in (s.get("by_system") or {}).items():
        cost = sy["pipeline_cost_usd"]
        out(f"  {truncate(system, 16).ljust(16)}pass {percent(sy['pass_rate'], 1)} of "
            f"{sy['graded']}  ·  incomplete {sy['incomplete']}  ·  fail {sy['fail']}  ·  truthful "
            f"{percent(sy['mean_p_truthful'], 1)}  ·  complete {percent(sy['mean_p_complete'], 1)}"
            + (f"  ·  pipeline cost {money(cost)}" if cost is not None else ""))
    if "agreement_with_label" in s:
        auroc = s.get("auroc")
        out(f"  {out.label('vs binary_label', 16)}agreement {percent(s['agreement_with_label'], 1)}"
            f" on {s['labelled']} rows" + (f"  ·  AUROC {auroc:.3f}" if auroc is not None else ""))
    o = s.get("other_judge")
    if o:
        out(f"  {out.label('other judge', 16)}{o['model'] or 'judge'} flagged {o['flagged']} of "
            f"{o['judged']}; with Jev: both accept {o['both_accept']}, both flag {o['both_flag']}, "
            f"only Jev {o['only_jev_flags']}, only the other {o['only_other_flags']}")
    if s["skipped"]:
        out(out.dim(f"  {s['skipped']} rows had no generated or golden answer and were skipped"))
    if s["error"]:
        out(out.paint(f"  {s['error']} rows could not be graded (see jev_reason)", "red"))
    out(f"  {out.label('cost', 16)}{money(s['cost_usd'])}")
    out(f"\nWritten to {target}")
    return EXIT_OK


# -- judge -------------------------------------------------------------------------------


def _read_text_file(path: str, what: str, settings: Settings, err: Printer) -> str:
    """Text of a text or PDF file, or of stdin for ``-``."""
    if path == "-":
        if _isatty(sys.stdin):
            err(err.dim(f"{what}: reading from the terminal; end with Ctrl+D."))
        return sys.stdin.read()
    target = Path(path).expanduser()
    if target.is_dir():
        raise DocumentError(f"{what} {target} is a folder; give a text or PDF file.")
    if not target.is_file():
        raise DocumentError(f"{what} {target} does not exist.")
    suffix = target.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        raise UsageError(f"{what} must be a text or PDF file, not an image.")
    try:
        if suffix in PDF_EXTENSIONS:
            documents = load_path(target, settings)
            return "\n\n".join(p.text_with_header() for d in documents for p in d.pages)
        data = target.read_bytes()
    except OSError as exc:
        raise DocumentError(f"Could not read {target}: {exc.strerror or exc}.") from None
    if b"\x00" in data[:8192]:  # .docx, .xlsx, executables ...: Jev would get garbage
        raise DocumentError(
            f"{what} {target.name} is not a text file; use a text or PDF file "
            "(save Word documents as PDF or text)."
        )
    return data.decode("utf-8", errors="replace")


def _verdict_tone(name: str) -> str:
    lowered = name.lower()
    if lowered in ("pass", "passed", "correct", "yes", "true", "supported"):
        return "green"
    if lowered in ("fail", "failed", "incorrect", "no", "false", "unsupported"):
        return "red"
    return "yellow"


def print_verdict(out: Printer, verdict: Any, seconds: float) -> None:
    """A compact verdict: outcome, probability, certainty, reason, cost."""
    raw = getattr(verdict, "verdict", "?")
    name = ("pass" if raw else "fail") if isinstance(raw, bool) else str(getattr(raw, "value", raw))
    needs_review = bool(getattr(verdict, "needs_review", False))
    sep = out.dim(" · ")
    marker = out.paint("needs review", "yellow") if needs_review else out.paint("sure", "green")
    out(
        f"{out.paint(name.upper(), 'bold', _verdict_tone(name))}{sep}"
        f"p(pass) {percent(getattr(verdict, 'p_pass', None))}{sep}"
        f"certainty {percent(getattr(verdict, 'certainty', None))}{sep}{marker}"
    )
    reason = str(getattr(verdict, "reason", "") or "").strip()
    if reason:
        lines = reason.splitlines()
        out(f"{out.label('reason')}{lines[0]}")
        for line in lines[1:]:
            out(f"{' ' * 10}{line}")
    usage = getattr(verdict, "usage", None)
    cost = money(getattr(usage, "cost", None)) if usage is not None else "?"
    requests = int(getattr(usage, "requests", 0) or 0)
    out(f"{out.label('cost')}{cost}{sep}{plural(requests, 'request')}{sep}{duration(seconds)}")


async def _judge(
    settings: Settings,
    judge_cls: Any,
    question: str,
    answer: str,
    reference: str | None,
    context: str | None,
) -> Any:
    async with JevClient(settings) as jev:
        return await judge_cls(jev).grade_answer(
            question, answer, reference=reference, context=context
        )


def cmd_judge(args: argparse.Namespace, out: Printer, err: Printer) -> int:
    question = args.question.strip()
    if not question:
        raise UsageError("--question is empty.")
    if args.answer_file == "-" and args.context_file == "-":
        raise UsageError("only one of --answer-file and --context-file can read stdin.")
    reference = (args.reference or "").strip() or None
    if reference is None and not args.context_file:
        raise UsageError(
            "give --reference (the correct answer) or --context-file (material "
            "the answer must be supported by), or both."
        )
    settings = load_settings()
    answer = (
        args.answer
        if args.answer is not None
        else _read_text_file(args.answer_file, "Answer file", settings, err)
    ).strip()
    if not answer:
        raise UsageError("the answer is empty.")
    context = None
    if args.context_file:
        context = _read_text_file(args.context_file, "Context file", settings, err).strip()
        if not context:
            raise DocumentError(f"Context file {args.context_file} has no text.")
    try:
        from .judge import Judge
    except ImportError as exc:
        raise missing_feature(exc, feature="Judging", module="jevkit.judge") from None
    resolve_api_key(settings)
    if not args.quiet:
        err.status("Asking Jev…")
    started = time.perf_counter()
    try:
        verdict = asyncio.run(_judge(settings, Judge, question, answer, reference, context))
    finally:
        err.clear_status()
    if args.json:
        out.emit_json(to_json(verdict))
    else:
        print_verdict(out, verdict, time.perf_counter() - started)
    return EXIT_OK


# -- serve -------------------------------------------------------------------------------


def check_port(host: str, port: int) -> None:
    """Fail early, with a hint, when the server could not listen on ``host:port``.

    Binds a probe socket the way uvicorn does, so a busy port is reported before a
    browser opens on whatever else is listening there.
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except socket.gaierror:
            raise JevkitError(f"Cannot listen on {host}: unknown address.") from None
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                raise JevkitError(
                    f"Port {port} on {host} is in use or not allowed; try "
                    f"--port {port + 1 if port < 65535 else 8765}."
                ) from None
            raise JevkitError(f"Cannot listen on {host}:{port} ({exc.strerror or exc}).") from None


def cmd_serve(args: argparse.Namespace, out: Printer, err: Printer) -> int:
    feature = "The web app"
    try:
        from .server import run
    except ImportError as exc:
        raise missing_feature(
            exc, feature=feature, module="jevkit.server", extra="web", packages=_WEB_PACKAGES
        ) from None
    # jevkit.server imports FastAPI only when it starts, so check the extra here.
    for package in ("fastapi", "uvicorn"):
        if not _module_available(package):
            raise missing_feature(
                ModuleNotFoundError(name=package),
                feature=feature,
                module="jevkit.server",
                extra="web",
                packages=_WEB_PACKAGES,
            )
    check_port(args.host, args.port)
    try:
        run(host=args.host, port=args.port, open_browser=not args.no_open)
    except SystemExit as exc:  # uvicorn exits when it cannot start; it has logged why
        return _exit_code(exc.code)
    except KeyboardInterrupt:
        # uvicorn shuts down cleanly on Ctrl+C, then re-raises the signal: a normal stop.
        err(err.dim("jevkit stopped."))
    return EXIT_OK


# -- key ---------------------------------------------------------------------------------


async def _key_info(settings: Settings) -> dict[str, Any]:
    async with JevClient(settings) as jev:
        return await jev.key_info()


def cmd_key(args: argparse.Namespace, out: Printer, err: Printer) -> int:
    settings = load_settings()
    _, source = find_api_key(settings)  # the key itself is never shown
    if not source.found:
        raise JevAuthError(
            "No OpenRouter API key found. Put it in a k.txt file next to the "
            "project, or set OPENROUTER_API_KEY."
        )
    info = asyncio.run(_key_info(settings))
    if args.json:
        out.emit_json(json.dumps(info, indent=2, ensure_ascii=False))
        return EXIT_ERROR if info.get("error") else EXIT_OK
    out(f"{out.label('key')}{source.hint}  {out.dim(f'({source.source})')}")
    if info.get("error"):
        raise JevkitError(str(info["error"]))
    remaining, limit, used = info.get("remaining"), info.get("limit"), info.get("used")
    sep = out.dim(" · ")
    if limit is None:
        credit = "no spending limit on this key"
    else:
        left = out.paint(money(remaining), "bold", "green" if (remaining or 0) > 0 else "red")
        credit = f"{left} left of {money(limit)}"
    if used is not None:
        credit += f"{sep}used {money(used)}"
    out(f"{out.label('credit')}{credit}")
    return EXIT_OK


# -- parser ------------------------------------------------------------------------------


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def non_negative_money(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from None
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def port_number(value: str) -> int:
    number = positive_int(value)
    if number > 65535:
        raise argparse.ArgumentTypeError("must be 65535 or less")
    return number


_ASK_EXAMPLES = """\
examples:
  jevkit ask drawings/ "Is the F1 wall load-bearing?"
  jevkit ask plan.pdf "Which concrete class?" --options "Grade-C | Finish/Alpha | Finish/Beta"
  jevkit ask plan.pdf "Fire class of the roof?" --kind scale --options "low | medium | high"
  jevkit ask scan.png "Where is the north arrow?" --kind locate
  jevkit ask notes/ "Is a deadline given?" --json | jq .answer.label
"""

_EVAL_EXAMPLES = """\
examples:
  jevkit eval datasets/synthetic_manual_independent.json --limit 5
  jevkit eval my_set.json --docs drawings/ --out report.json --mlflow
"""

_BENCH_EXAMPLES = """\
examples:
  jevkit bench datasets/my-evaluation.json    # Jev only, plus the judge test
  jevkit bench datasets/bench/*.json --llm openai/gpt-6.2-sol --llm anthropic/claude-opus-5.5 \\
      --llm-pages 20 --max-cost 0.50 --out reports/bench.json --html reports/bench.html
  jevkit bench datasets/bench/*.json --llm openai/gpt-6.2-sol --llm anthropic/claude-opus-5.5 \\
      --resume reports/bench.json --out reports/bench.json --html reports/bench.html
"""

_GRADE_EXAMPLES = """\
examples:
  jevkit grade golden_dataset.xlsx                   # writes golden_dataset_graded.xlsx
  jevkit grade answers.csv --generated-col mistral_answer --out graded.xlsx
  jevkit grade pipeline_outputs.csv --golden golden_dataset.xlsx --out graded.xlsx
"""

_JUDGE_EXAMPLES = """\
examples:
  jevkit judge --question "Capital of France?" --answer "Paris" --reference "Paris"
  agent run | jevkit judge --question "Summarise the contract" --answer-file - \\
      --context-file contract.pdf --json
"""


def build_parser() -> argparse.ArgumentParser:
    """The ``jevkit`` argument parser (exposed for docs and tests)."""
    raw = argparse.RawDescriptionHelpFormatter

    def global_flags(target: argparse.ArgumentParser, default: Any) -> argparse.ArgumentParser:
        target.add_argument(
            "--debug", action="store_true", default=default, help="show full tracebacks on errors"
        )
        target.add_argument(
            "-q",
            "--quiet",
            action="store_true",
            default=default,
            help="no progress messages on stderr",
        )
        return target

    # Global flags work before or after the subcommand. The subcommand copies default to
    # SUPPRESS, so they do not overwrite a flag given before the subcommand. (The copies
    # are separate actions: argparse shares action objects between a parser and its parents.)
    common = global_flags(argparse.ArgumentParser(add_help=False), argparse.SUPPRESS)

    parser = global_flags(
        argparse.ArgumentParser(
            prog="jevkit",
            formatter_class=raw,
            description="Ask TypeSafe Jev questions about documents, run question sets, and\n"
            "judge other agents' answers.",
            epilog="Run 'jevkit COMMAND --help' for the options of a command.",
        ),
        False,
    )
    parser.set_defaults(command=None)
    parser.add_argument("--version", action="version", version=f"jevkit {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", title="commands")

    kinds = [k.value for k in QuestionKind]
    modes = [m.value for m in Mode]
    scopes = [s.value for s in Scope]
    mode_help = (
        "what Jev reads on a page: auto = text and page image (default), "
        "text = text only (cheapest), image = the page picture (scans, drawings)"
    )
    scope_help = (
        "auto = Jev decides (default), page = best pages one at a time, "
        "all = every page in one request (counting, comparing)"
    )

    ask = commands.add_parser(
        "ask",
        parents=[common],
        formatter_class=raw,
        epilog=_ASK_EXAMPLES,
        help="answer a question about a file or folder",
        description="Answer one question about a file or a folder of PDFs, images and text\n"
        "files. Jev gives a typed answer and a certainty; answers below 90%\n"
        "certainty are marked 'needs review'.",
    )
    ask.add_argument("path", metavar="PATH", help="a file or folder (PDF, images, text)")
    ask.add_argument("question", metavar="QUESTION", help="the question, in quotes")
    ask.add_argument(
        "--kind",
        choices=kinds,
        help="yesno (default), choice (pick one of --options), scale (--options "
        "are levels, lowest first), locate (find a region on the page "
        "image); with --options and no --kind: choice",
    )
    ask.add_argument(
        "--options",
        action="append",
        metavar='"A | B | C"',
        help='options separated by "|" (may contain "/", e.g. Finish/Alpha); '
        "write \\| for a literal bar; may be repeated",
    )
    ask.add_argument(
        "--no-not-stated",
        dest="allow_not_stated",
        action="store_false",
        help="choice only: do not add the 'Not stated in the material' option",
    )
    ask.add_argument("--mode", choices=modes, default="auto", help=mode_help)
    ask.add_argument("--scope", choices=scopes, default="auto", help=scope_help)
    ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    ask.set_defaults(func=cmd_ask, cmd_parser=ask)

    ev = commands.add_parser(
        "eval",
        parents=[common],
        formatter_class=raw,
        epilog=_EVAL_EXAMPLES,
        help="run a question set and score the answers",
        description="Ask every question in a set, print PASS/MISS per question as answers\n"
        "arrive, then accuracy, accuracy when sure, page hit rate and cost.",
    )
    ev.add_argument("dataset", metavar="DATASET", help="question set (JSON)")
    ev.add_argument(
        "--docs",
        metavar="PATH",
        help='file or folder to ask about (default: the set\'s "pdf" field)',
    )
    ev.add_argument(
        "--oracle",
        action="store_true",
        help="ask each question on its own page, read as the set says (measures "
        "reading alone, not finding pages); ignores --mode and --scope",
    )
    ev.add_argument("--mode", choices=modes, default="auto", help=mode_help)
    ev.add_argument("--scope", choices=scopes, default="auto", help=scope_help)
    ev.add_argument(
        "--concurrency",
        type=positive_int,
        default=4,
        metavar="N",
        help="questions in flight at once (default 4)",
    )
    ev.add_argument("--limit", type=positive_int, metavar="N", help="only the first N questions")
    ev.add_argument("--out", metavar="FILE", help="write the full report as JSON")
    ev.add_argument(
        "--mlflow",
        action="store_true",
        help="log the run to MLflow (needs the mlflow extra; the tracking server "
        "comes from MLFLOW_TRACKING_URI)",
    )
    ev.add_argument(
        "--experiment", default="jevkit", metavar="NAME", help="MLflow experiment (default: jevkit)"
    )
    ev.add_argument("--run-name", metavar="NAME", help="MLflow run name")
    ev.set_defaults(func=cmd_eval, cmd_parser=ev)

    bench = commands.add_parser(
        "bench",
        parents=[common],
        formatter_class=raw,
        epilog=_BENCH_EXAMPLES,
        help="compare Jev with LLMs on question sets; grade the LLMs with Jev",
        description="Ask Jev and LLMs (through OpenRouter) the same questions about the same\n"
        "pages: the page text and image, the same options. Then Jev grades the\n"
        "LLMs' answers, and a right and a wrong answer per question, without the\n"
        "answer key. Prints accuracy, calibration, cost and speed per system.",
    )
    bench.add_argument(
        "datasets",
        nargs="+",
        metavar="DATASET",
        help="question sets (JSON) with a page per question",
    )
    bench.add_argument(
        "--llm",
        action="append",
        default=[],
        metavar="MODEL",
        help="OpenRouter model to compare with, e.g. openai/gpt-6.2-sol (repeat for more)",
    )
    bench.add_argument(
        "--llm-pages",
        type=positive_int,
        metavar="N",
        help="LLMs answer only the first N pages of a shuffled order that "
        "takes pages from each set in turn (default: all pages)",
    )
    bench.add_argument(
        "--max-cost",
        type=non_negative_money,
        default=0.50,
        metavar="USD",
        help="spending cap for the whole run, Jev included (default 0.50); "
        "LLM pages stop before it would be passed, and it is lowered "
        "to the credit left on the key",
    )
    bench.add_argument(
        "--reasoning",
        choices=REASONING_EFFORTS,
        default="low",
        help="LLM reasoning effort (default low)",
    )
    bench.add_argument(
        "--repeat",
        type=positive_int,
        default=1,
        metavar="N",
        help="ask every LLM N times per page, as separate runs "
        "(model, model#2, ...), for spread and stability statistics",
    )
    bench.add_argument("--no-judge", dest="judge", action="store_false", help="skip the judge test")
    bench.add_argument("--seed", type=int, default=0, help="page order for --llm-pages (default 0)")
    bench.add_argument(
        "--concurrency",
        type=positive_int,
        default=4,
        metavar="N",
        help="pages in flight at once (default 4)",
    )
    bench.add_argument(
        "--resume",
        metavar="FILE",
        help="continue a report written with --out: keep its answers and ask "
        "only what is missing (more LLM pages after a top-up); --max-cost "
        "then caps the new spending",
    )
    bench.add_argument("--out", metavar="FILE", help="write the full report as JSON")
    bench.add_argument("--html", metavar="FILE", help="write a self-contained HTML report")
    bench.set_defaults(func=cmd_bench, cmd_parser=bench)

    grade = commands.add_parser(
        "grade", parents=[common], formatter_class=raw, epilog=_GRADE_EXAMPLES,
        help="grade generated answers against golden answers in a spreadsheet",
        description="For every row of a CSV or Excel file, Jev compares the generated answer\n"
                    "with the golden answer and writes its probability that the answer is\n"
                    "truthful and complete, a verdict (pass / review / fail) and a reason.")
    grade.add_argument("file", metavar="FILE", help=".csv or .xlsx with question, answer "
                       "(golden) and generated_answer columns")
    grade.add_argument("--out", metavar="FILE", help="where to write (.xlsx or .csv; default: "
                       "FILE_graded next to the input)")
    grade.add_argument("--golden", metavar="FILE",
                       help="golden dataset (question, answer); FILE is then a pipeline's "
                            "outputs (question, answer, sources), matched by question")
    grade.add_argument("--judge", metavar="FILE",
                       help="another judge's verdicts on the same answers (JSON lines, e.g. an "
                            "LLM judge run) to compare with Jev")
    grade.add_argument("--question-col", metavar="NAME", help="column with the question")
    grade.add_argument("--golden-col", metavar="NAME", help="column with the golden answer")
    grade.add_argument("--generated-col", metavar="NAME",
                       help="column with the generated answer")
    grade.add_argument("--concurrency", type=positive_int, default=8, metavar="N",
                       help="rows graded at once (default 8)")
    grade.set_defaults(func=cmd_grade, cmd_parser=grade)

    judge = commands.add_parser(
        "judge",
        parents=[common],
        formatter_class=raw,
        epilog=_JUDGE_EXAMPLES,
        help="judge another agent's answer with Jev",
        description="Grade an agent's answer against a reference answer or source material.\n"
        "Jev returns pass/fail with a probability; unsure verdicts are marked.",
    )
    judge.add_argument(
        "--question", required=True, metavar="TEXT", help="the question the agent answered"
    )
    answer_group = judge.add_mutually_exclusive_group(required=True)
    answer_group.add_argument("--answer", metavar="TEXT", help="the agent's answer")
    answer_group.add_argument(
        "--answer-file", metavar="FILE", help="read the agent's answer from a file ('-' for stdin)"
    )
    basis = judge.add_argument_group(
        "grade against",
        "Give one or both; with both, the reference decides and the material is background.",
    )
    basis.add_argument("--reference", metavar="TEXT", help="the correct answer")
    basis.add_argument(
        "--context-file",
        metavar="FILE",
        help="material the answer must be supported by (text or PDF; '-' for stdin)",
    )
    judge.add_argument("--json", action="store_true", help="print the verdict as JSON")
    judge.set_defaults(func=cmd_judge, cmd_parser=judge)

    serve = commands.add_parser(
        "serve",
        parents=[common],
        help="start the web app",
        description="Start the jevkit web app (needs the web extra).",
    )
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on (default 127.0.0.1, this computer only)",
    )
    serve.add_argument("--port", type=port_number, default=8765, help="port (default 8765)")
    serve.add_argument("--no-open", action="store_true", help="do not open a browser")
    serve.set_defaults(func=cmd_serve, cmd_parser=serve)

    key = commands.add_parser(
        "key",
        parents=[common],
        help="show where the API key comes from and the credit left",
        description="Show where the OpenRouter API key was found (masked) and the credit\n"
        "left on it. The key itself is never printed.",
    )
    key.add_argument("--json", action="store_true", help="print the key status as JSON")
    key.set_defaults(func=cmd_key, cmd_parser=key)
    return parser


# -- entry point --------------------------------------------------------------------------


def _exit_code(code: object) -> int:
    if code is None:
        return EXIT_OK
    return code if isinstance(code, int) else EXIT_ERROR


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the exit code (``jevkit`` calls ``sys.exit(main())``)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help, --version and usage errors
        return _exit_code(exc.code)
    if args.command is None:
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    out, err = Printer(sys.stdout), Printer(sys.stderr)
    try:
        return args.func(args, out, err)
    except UsageError as exc:
        args.cmd_parser.print_usage(sys.stderr)
        err(f"{args.cmd_parser.prog}: error: {exc}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        err.clear_status()
        err("interrupted")
        return EXIT_INTERRUPTED
    except BrokenPipeError:  # e.g. `jevkit eval ... | head`
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
        except (OSError, ValueError, AttributeError):
            pass
        return EXIT_ERROR
    except JevkitError as exc:
        if args.debug:
            raise
        err.clear_status()
        err(f"{err.paint('error:', 'red', 'bold')} {exc.message}")
        return EXIT_ERROR
    except Exception as exc:
        if args.debug:
            raise
        err.clear_status()
        err(
            f"{err.paint('error:', 'red', 'bold')} unexpected {type(exc).__name__}: {exc} "
            "(run with --debug for the traceback)"
        )
        return EXIT_ERROR
