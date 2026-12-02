"""Jev versus LLMs on the same questions, and Jev as a judge of their answers.

What one run does, page by page (every question belongs to one page):

1. **Answer.** Jev and each LLM get the same material (the page's text layer and its
   rendered image, which is what Jev reads in ``auto`` mode) and the same questions with the
   same options. Each system answers all of a page's questions in one request; cost and
   time are per request, shared out over its questions.
2. **Judge.** Jev, given the same page but not the answer key, grades proposed answers:
   every LLM answer, plus, for every question, the correct answer and one wrong one (a
   distractor, or the opposite yes/no). Comparing its verdicts with the key measures Jev as
   a cheap first-line grader of other models' output.
3. **Score.** Accuracy, calibration (does stated confidence match accuracy), cost and time
   per system; judge accuracy; and questions where every system disagrees with the key,
   which usually means the key needs a second look.

LLMs are called through OpenRouter's chat completions API with the same key as Jev. The
spending cap (``max_cost``) is checked before every LLM request against an estimate from
the model's price list, with room kept for the Jev requests still to come, so a run stops
sampling pages instead of overspending. LLMs answer the first ``llm_pages`` pages of a
shuffled, set-by-set interleaved order (``seed``), so every LLM sees the same pages.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import random
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from .client import Usage, _error_message, _usage_number, image_part, text_part
from .collection import Collection
from .config import KEY_PATTERN, Settings, check_key_destination, resolve_api_key
from .documents import Page
from .errors import (
    JevAuthError,
    JevkitError,
    JevQuotaError,
    JevRateLimitError,
    JevRequestError,
    JevServiceError,
)
from .evals import EvalItem, EvalSet, is_correct
from .questions import Answer, Box, Question, QuestionKind

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
#: The system name Jev's answers are stored under (LLMs use their model id).
JEV = "jev"
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
#: A cautious estimate of one Jev request with a page image (observed: about $0.0001).
JEV_REQUEST_ESTIMATE = 0.0002

LLM_SYSTEM_PROMPT = (
    "You answer questions about one page of a document (usually a construction drawing). "
    "You get the page's extracted text layer and an image of the page. Answer every question "
    "from this page only.\n"
    "- yes/no questions: answer \"yes\" or \"no\".\n"
    "- choice questions: answer with the letter of the one correct option.\n"
    "- locate questions: answer with the box around the target on the page image, as four "
    "numbers left,top,right,bottom, each a fraction of the image width or height "
    "(0,0 is the top-left corner, 1,1 the bottom-right), e.g. \"0.12,0.40,0.31,0.43\".\n"
    "For each answer give confidence: your probability, from 0 to 1, that the answer is "
    "correct. Reply with JSON only: {\"answers\": [{\"id\": \"q1\", \"answer\": \"B\", "
    "\"confidence\": 0.9}, ...]}"
)

#: Asked of Jev (state: the page) for every answer it grades; one yes/no question each.
JUDGE_QUESTION = (
    "Question: {question}\nProposed answer: {answer}\n"
    "Is the proposed answer a correct answer to the question according to this material?"
)

_REPLY_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["answers"],
    "properties": {"answers": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["id", "answer", "confidence"],
        "properties": {"id": {"type": "string"}, "answer": {"type": "string"},
                       "confidence": {"type": "number"}}}}},
}
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
#: Reasoning tokens to expect (for estimates) and to allow (for max_tokens), per effort.
_REASONING_TOKENS = {None: 0, "none": 0, "minimal": 300, "low": 1000, "medium": 4000,
                     "high": 12000}
_REASONING_ALLOWANCE = {None: 0, "none": 0, "minimal": 2000, "low": 6000, "medium": 12000,
                        "high": 16000}
#: Chat requests that failed before any work was done, so they are safe to repeat.
_CHAT_RETRY_STATUSES = {429, 502, 503}
_CHAT_RETRY_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
#: Attempts for a request that keeps getting 429 (about two minutes of backoff in all).
RATE_LIMIT_ATTEMPTS = 8
#: Statuses after which the model may have run (and billed) although no answer came back.
_MAYBE_BILLED_STATUSES = {408, 500, 504, 520, 522, 524}
#: Optional tuning-set names; no private document identifiers ship with the toolkit.
TUNED_DOCS: frozenset[str] = frozenset()


def safe_error(exc: BaseException) -> str:
    """A one-line error for the report, with any API key in it hidden."""
    text = exc.message if isinstance(exc, JevkitError) else f"{type(exc).__name__}: {exc}"
    return KEY_PATTERN.sub("sk-or-…", text)[:300]


def api_model(system: str) -> str:
    """The OpenRouter model id of a system name ("m/x#2" is the second run of "m/x")."""
    return system.split("#", 1)[0]


# -- results ------------------------------------------------------------------------

class SystemAnswer(BaseModel):
    """One system's answer to one question."""

    got: str = ""
    correct: bool = False
    #: Jev's certainty, or the LLM's stated confidence (None when it gave none).
    confidence: float | None = None
    #: confidence >= the sure threshold (0.9 by default), the same rule for every system.
    sure: bool = False
    #: This question's share of the request's cost (USD) and the request's wall time.
    cost: float = 0.0
    seconds: float = 0.0
    error: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class JudgeCheck(BaseModel):
    """Jev grading one proposed answer to a question, without the answer key."""

    #: "key" (the correct answer), "wrong" (a wrong option) or the system that answered.
    source: str
    answer: str
    #: Whether the proposed answer is actually correct (by the key).
    truth: bool
    p_pass: float
    verdict: Literal["pass", "fail", "unsure"]


class BenchRow(BaseModel):
    id: str
    set: str
    doc: str
    page: int
    kind: str
    level: str
    question: str
    options: list[str] = Field(default_factory=list)
    expect: str
    #: Resume is safe only when the material, prompt and model settings still match.
    input_fingerprint: str | None = None
    answers: dict[str, SystemAnswer] = Field(default_factory=dict)
    judged: list[JudgeCheck] = Field(default_factory=list)


class BenchReport(BaseModel):
    started: float
    seconds: float
    jev_model: str
    llms: list[str]
    options: dict[str, Any] = Field(default_factory=dict)
    rows: list[BenchRow]
    #: Usage per system (Jev's answers under "jev", Jev's grading under "judge").
    usage: dict[str, Usage] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @property
    def systems(self) -> list[str]:
        return [JEV, *self.llms]

    def metrics(self) -> dict[str, Any]:
        """Headline numbers per system, head to head, and for Jev as a judge."""
        systems = {name: _system_metrics(self.rows, name, self.usage.get(name))
                   for name in self.systems}
        head = {model: _head_to_head(self.rows, model) for model in self.llms}
        return {"systems": systems, "head_to_head": head, "judge": _judge_metrics(self.rows),
                "judge_disagreements": _judge_disagreements(self.rows),
                "judge_eval": _judge_eval(self.rows),
                "judge_stability": _judge_stability(self.rows),
                "repeats": _repeat_stability(self.rows, self.llms),
                "suspect_keys": _suspect_keys(self.rows, self.systems),
                "questions": len(self.rows),
                "cost_usd": sum((u.cost for u in self.usage.values()), 0.0)}

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(encoding="utf-8", data=json.dumps(
            {"metrics": self.metrics(), **self.model_dump(mode="json")}, indent=1,
            ensure_ascii=False))


def load_bench_report(path: str | Path) -> BenchReport:
    """Read a report written by :meth:`BenchReport.to_json`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data.pop("metrics", None)
    return BenchReport.model_validate(data)


# -- metrics -------------------------------------------------------------------------

def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def wilson(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval [low, high] for a proportion, or None when n is 0."""
    if not n:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def calibration(pairs: Sequence[tuple[float, bool]], bins: int = 10) -> dict[str, Any]:
    """Brier score and expected calibration error of (confidence, correct) pairs.

    Lower is better for both. ECE is the gap between stated confidence and accuracy,
    averaged over confidence bins weighted by how many answers fall in each.
    """
    if not pairs:
        return {"brier": None, "ece": None, "bins": []}
    brier = sum((c - float(ok)) ** 2 for c, ok in pairs) / len(pairs)
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for c, ok in pairs:
        buckets[min(int(c * bins), bins - 1)].append((c, ok))
    ece = 0.0
    table = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        conf = sum(c for c, _ in bucket) / len(bucket)
        acc = sum(ok for _, ok in bucket) / len(bucket)
        ece += abs(acc - conf) * len(bucket) / len(pairs)
        table.append({"from": i / bins, "to": (i + 1) / bins, "n": len(bucket),
                      "confidence": conf, "accuracy": acc})
    return {"brier": brier, "ece": ece, "bins": table}


def _group_accuracy(items: Sequence[tuple[str, SystemAnswer]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[SystemAnswer]] = defaultdict(list)
    for key, answer in items:
        groups[key].append(answer)
    return {key: {"n": len(rs), "accuracy": sum(r.correct for r in rs) / len(rs)}
            for key, rs in sorted(groups.items())}


def _system_metrics(rows: Sequence[BenchRow], name: str, usage: Usage | None) -> dict[str, Any]:
    pairs = [(row, row.answers[name]) for row in rows if name in row.answers]
    done = [(row, a) for row, a in pairs if a.error is None]
    answers = [a for _, a in done]
    n = len(answers)
    sure = [a for a in answers if a.sure]
    stated = [(a.confidence, a.correct) for a in answers if a.confidence is not None]
    seconds = [a.seconds for a in answers if a.seconds]
    # Usage includes paid failures and earlier attempts made before a resumed run.
    cost = usage.cost if usage is not None else sum(a.cost for _, a in pairs)
    return {
        "asked": len(pairs), "answered": n, "errors": len(pairs) - n,
        "correct": sum(a.correct for a in answers),
        "accuracy": _rate(sum(a.correct for a in answers), n),
        "accuracy_ci": wilson(sum(a.correct for a in answers), n),
        "sure_share": _rate(len(sure), n),
        "accuracy_when_sure": _rate(sum(a.correct for a in sure), len(sure)),
        "wrong_but_sure": sum(1 for a in sure if not a.correct),
        "no_confidence": n - len(stated),
        "calibration": calibration(stated),
        "cost_usd": cost,
        "cost_per_question": cost / len(pairs) if pairs else None,
        "requests": usage.requests if usage else None,
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "median_request_seconds": statistics.median(seconds) if seconds else None,
        "by_level": _group_accuracy([(row.level, a) for row, a in done]),
        "by_kind": _group_accuracy([(row.kind, a) for row, a in done]),
        "by_doc": _group_accuracy([(row.doc, a) for row, a in done]),
    }


def _paired(groups: Mapping[str, list[tuple[SystemAnswer, SystemAnswer]]]
            ) -> dict[str, dict[str, Any]]:
    return {key: {"n": len(ps), "jev": sum(j.correct for j, _ in ps) / len(ps),
                  "llm": sum(m.correct for _, m in ps) / len(ps)}
            for key, ps in sorted(groups.items())}


def _head_to_head(rows: Sequence[BenchRow], model: str) -> dict[str, Any]:
    """Jev against one LLM on the questions both answered."""
    common = [row for row in rows
              if JEV in row.answers and model in row.answers
              and row.answers[JEV].error is None and row.answers[model].error is None]
    both = [(row.answers[JEV], row.answers[model]) for row in common]
    by_level: dict[str, list[tuple[SystemAnswer, SystemAnswer]]] = defaultdict(list)
    by_kind: dict[str, list[tuple[SystemAnswer, SystemAnswer]]] = defaultdict(list)
    for row, pair in zip(common, both, strict=True):
        by_level[row.level].append(pair)
        by_kind[row.kind].append(pair)
    n = len(both)
    jev_cost = sum(j.cost for j, _ in both)
    llm_cost = sum(m.cost for _, m in both)
    jev_secs = [j.seconds for j, _ in both if j.seconds]
    llm_secs = [m.seconds for _, m in both if m.seconds]
    return {
        "questions": n,
        "jev_accuracy": _rate(sum(j.correct for j, _ in both), n),
        "llm_accuracy": _rate(sum(m.correct for _, m in both), n),
        "both_right": sum(1 for j, m in both if j.correct and m.correct),
        "only_jev_right": sum(1 for j, m in both if j.correct and not m.correct),
        "only_llm_right": sum(1 for j, m in both if m.correct and not j.correct),
        "both_wrong": sum(1 for j, m in both if not j.correct and not m.correct),
        "agreement": _rate(sum(1 for row, (j, m) in zip(common, both, strict=True)
                               if _same_answer(row, j, m)), n),
        "jev_cost": jev_cost, "llm_cost": llm_cost,
        "cost_ratio": (llm_cost / jev_cost) if jev_cost else None,
        "jev_median_seconds": statistics.median(jev_secs) if jev_secs else None,
        "llm_median_seconds": statistics.median(llm_secs) if llm_secs else None,
        "jev_wrong_but_sure": sum(1 for j, _ in both if j.sure and not j.correct),
        "llm_wrong_but_sure": sum(1 for _, m in both if m.sure and not m.correct),
        "by_level": _paired(by_level), "by_kind": _paired(by_kind),
    }


def _box_iou(a: Mapping[str, float] | None, b: Mapping[str, float] | None) -> float:
    if not a or not b:
        return 0.0
    width = min(a["right"], b["right"]) - max(a["left"], b["left"])
    height = min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = ((a["right"] - a["left"]) * (a["bottom"] - a["top"])
             + (b["right"] - b["left"]) * (b["bottom"] - b["top"]) - inter)
    return inter / union if union > 0 else 0.0


def _same_answer(row: BenchRow, a: SystemAnswer, b: SystemAnswer) -> bool:
    """Do two systems give the same answer? Locate answers agree when their boxes overlap."""
    if row.kind == "locate":
        box_a, box_b = a.detail.get("box"), b.detail.get("box")
        if not box_a or not box_b:
            return not box_a and not box_b
        return _box_iou(box_a, box_b) > 0.5
    return a.got.strip().lower() == b.got.strip().lower()


def _judge_group(checks: Sequence[JudgeCheck]) -> dict[str, Any]:
    n = len(checks)
    right = [c for c in checks if c.truth]
    wrong = [c for c in checks if not c.truth]
    sure = [c for c in checks if c.verdict != "unsure"]
    forced = sum((c.p_pass >= 0.5) == c.truth for c in checks)
    flagged = sum(c.verdict != "pass" for c in wrong)
    return {
        "n": n, "correct_answers": len(right), "wrong_answers": len(wrong),
        # forced decision: pass if p_pass >= 0.5
        "accuracy": _rate(forced, n), "accuracy_ci": wilson(forced, n),
        "wrong_flagged_ci": wilson(flagged, len(wrong)),
        "sure_share": _rate(len(sure), n),
        "accuracy_when_sure": _rate(sum((c.verdict == "pass") == c.truth for c in sure),
                                    len(sure)),
        # wrong answers Jev did not let through: failed or sent to review
        "wrong_flagged": _rate(sum(c.verdict != "pass" for c in wrong), len(wrong)),
        "wrong_passed_sure": sum(c.verdict == "pass" for c in wrong),
        # right answers Jev failed with certainty, and right answers sent to review
        "right_failed_sure": sum(c.verdict == "fail" for c in right),
        "right_sent_to_review": _rate(sum(c.verdict == "unsure" for c in right), len(right)),
    }


def _judge_metrics(rows: Sequence[BenchRow]) -> dict[str, Any]:
    by_source: dict[str, list[JudgeCheck]] = defaultdict(list)
    for row in rows:
        for check in row.judged:
            group = check.source if check.source in ("key", "wrong") else "llm"
            by_source[group].append(check)
            if group == "llm":
                by_source[f"llm:{check.source}"].append(check)
    every = [c for row in rows for c in row.judged]
    out = {"all": _judge_group(every)} if every else {}
    for name in sorted(by_source):
        out[name] = _judge_group(by_source[name])
    return out


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Probability that a random right answer gets a higher score than a random wrong one."""
    pos = [s for s, ok in zip(scores, labels, strict=True) if ok]
    neg = [s for s, ok in zip(scores, labels, strict=True) if not ok]
    if not pos or not neg:
        return None
    ranked = sorted(scores)
    # rank-sum (Mann-Whitney) with average ranks for ties
    ranks: dict[float, float] = {}
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1] == ranked[i]:
            j += 1
        ranks[ranked[i]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(ranks[s] for s in pos)
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def _judge_eval(rows: Sequence[BenchRow]) -> dict[str, Any]:
    """Jev's probability of correctness as an evaluator of the LLMs' answers (no key):
    its estimate of each model's accuracy against the truth, how well the probability ranks
    right above wrong answers, its calibration, and what a pass/review/fail filter does."""
    checks = [(row, c) for row in rows for c in row.judged if c.source not in ("key", "wrong")]
    if not checks:
        return {}

    def summary(cs: Sequence[JudgeCheck]) -> dict[str, Any]:
        n = len(cs)
        truth = [c.truth for c in cs]
        p = [c.p_pass for c in cs]
        return {"n": n, "true_accuracy": sum(truth) / n,
                "estimated_accuracy": sum(x >= 0.5 for x in p) / n,
                "mean_p": sum(p) / n, "auroc": auroc(p, truth),
                "wrong_answers": n - sum(truth)}

    by_model: dict[str, list[JudgeCheck]] = defaultdict(list)
    for _, c in checks:
        by_model[api_model(c.source)].append(c)
    every = [c for _, c in checks]
    accepted = [c for c in every if c.verdict == "pass"]
    review = [c for c in every if c.verdict == "unsure"]
    rejected = [c for c in every if c.verdict == "fail"]
    return {
        "all": summary(every),
        "models": {model: summary(cs) for model, cs in by_model.items()},
        "calibration": calibration([(c.p_pass, c.truth) for c in every]),
        "filter": {
            "n": len(every), "wrong": sum(not c.truth for c in every),
            "accepted": len(accepted), "accepted_wrong": sum(not c.truth for c in accepted),
            "review": len(review), "review_wrong": sum(not c.truth for c in review),
            "rejected": len(rejected), "rejected_right": sum(c.truth for c in rejected)},
    }


def _judge_disagreements(rows: Sequence[BenchRow]) -> list[dict[str, Any]]:
    """Verdicts Jev gave while sure that contradict the key: a wrong answer passed, or a right
    answer failed. Each is either a judging mistake or a wrong key entry."""
    out = []
    for row in rows:
        for check in row.judged:
            if check.verdict == "unsure" or (check.verdict == "pass") == check.truth:
                continue
            out.append({"id": row.id, "source": check.source, "answer": check.answer,
                        "truth": check.truth, "verdict": check.verdict,
                        "p_pass": check.p_pass, "question": row.question,
                        "expect": row.expect, "doc": row.doc, "page": row.page})
    return out


def _judge_stability(rows: Sequence[BenchRow]) -> dict[str, Any]:
    """How often Jev's verdict on the same answer text agrees between separate requests."""
    pairs = consistent = 0
    for row in rows:
        by_text: dict[str, list[JudgeCheck]] = defaultdict(list)
        for check in row.judged:
            by_text[check.answer.strip().lower()].append(check)
        for checks in by_text.values():
            if len({round(c.p_pass, 6) for c in checks}) == 1 and len(checks) > 1:
                # one shared request (deduplicated): not an independent repeat
                continue
            for i in range(len(checks)):
                for other in checks[i + 1:]:
                    pairs += 1
                    consistent += (checks[i].p_pass >= 0.5) == (other.p_pass >= 0.5)
    return {"pairs": pairs, "consistent": _rate(consistent, pairs),
            "consistent_ci": wilson(consistent, pairs)}


def _repeat_stability(rows: Sequence[BenchRow], llms: Sequence[str]) -> dict[str, Any]:
    """For models asked more than once ("m", "m#2", ...): spread of accuracy across runs,
    and how often every run gave the same answer to a question."""
    bases: dict[str, list[str]] = defaultdict(list)
    for name in llms:
        bases[api_model(name)].append(name)
    out: dict[str, Any] = {}
    for base, names in bases.items():
        if len(names) < 2:
            continue
        accuracies = []
        for name in names:
            done = [r.answers[name] for r in rows if _has_answer(r, name)]
            if done:
                accuracies.append(sum(a.correct for a in done) / len(done))
        common = [r for r in rows if all(_has_answer(r, n) for n in names)]
        same = sum(1 for r in common if all(
            _same_answer(r, r.answers[names[0]], r.answers[n]) for n in names[1:]))
        out[base] = {"runs": len(names), "accuracy_per_run": accuracies,
                     "accuracy_mean": statistics.mean(accuracies) if accuracies else None,
                     "accuracy_stdev": (statistics.stdev(accuracies)
                                        if len(accuracies) > 1 else None),
                     "questions_in_all_runs": len(common),
                     "same_answer_every_run": _rate(same, len(common))}
    return out


def _suspect_keys(rows: Sequence[BenchRow], systems: Sequence[str]) -> list[dict[str, Any]]:
    """Questions where at least two systems answered, all wrong, and all gave the same answer.

    When independent systems agree with each other against the key, the key is the first
    thing to re-check. Locate questions are left out: two wrong boxes are not one answer.
    """
    out = []
    for row in rows:
        if row.kind == "locate":
            continue
        done = [row.answers[s] for s in systems
                if s in row.answers and row.answers[s].error is None]
        if (len(done) >= 2 and not any(a.correct for a in done)
                and len({a.got.strip().lower() for a in done}) == 1):
            out.append({"id": row.id, "question": row.question, "expect": row.expect,
                        "systems_say": done[0].got, "doc": row.doc, "page": row.page})
    return out


# -- LLM client -----------------------------------------------------------------------

@dataclass
class LLMPageReply:
    """An LLM's replies for one page: (answer, confidence) per question id."""

    replies: dict[str, tuple[str, float | None]]
    usage: Usage
    raw: str = ""
    #: The reply was cut off at max_tokens (answers after the cut are missing).
    truncated: bool = False
    #: OpenRouter reported no cost; it was worked out from the tokens and price list.
    estimated_cost: bool = False


def question_block(items: Sequence[EvalItem]) -> tuple[str, dict[str, EvalItem]]:
    """The questions as the LLM sees them (q1, q2, ...), and the id -> item map."""
    lines: list[str] = []
    ids: dict[str, EvalItem] = {}
    for n, item in enumerate(items, 1):
        qid = f"q{n}"
        ids[qid] = item
        question = item.question
        tag = {QuestionKind.YESNO: "yes/no", QuestionKind.LOCATE: "locate"}.get(
            question.kind, "choice")
        lines.append(f"{qid} [{tag}] {question.text}")
        for letter, label in zip(_LETTERS, option_labels(question), strict=False):
            lines.append(f"    {letter}) {label}")
    return "\n".join(lines), ids


def option_labels(question: Question) -> list[str]:
    """The options exactly as Jev is offered them (incl. "not stated" when allowed)."""
    if question.kind is QuestionKind.CHOICE:
        return list(question.option_keys().values())
    if question.kind is QuestionKind.SCALE:
        return list(question.options)
    return []


def parse_json_reply(text: str) -> Any:
    """The JSON object in an LLM reply (tolerates code fences and text around it).

    Tries each fenced block, then the whole text, then the outermost braces, and prefers an
    object with an "answers" list. Raises ValueError when nothing parses.
    """
    text = text.strip()
    candidates = [block.strip() for block in re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)]
    candidates.append(text)
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start:end + 1])
    first: Any = None
    found = False
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("answers"), list):
            return value
        if not found:
            first, found = value, True
    if found:
        return first
    raise ValueError("no JSON object in the reply")


_ANSWER_OBJECT = re.compile(
    r'\{\s*"id"\s*:\s*"(?P<id>[^"]+)"\s*,\s*"answer"\s*:\s*"(?P<answer>(?:[^"\\]|\\.)*)"'
    r'\s*,\s*"confidence"\s*:\s*(?P<confidence>-?[\d.]+)\s*\}')


def _salvage_answers(text: str) -> list[dict[str, Any]]:
    """Complete answer objects from a reply that is not valid JSON (e.g. cut off)."""
    return [{"id": m["id"], "answer": m["answer"], "confidence": m["confidence"]}
            for m in _ANSWER_OBJECT.finditer(text)]


def _confidence(value: Any) -> float | None:
    """A stated confidence as 0..1 (percentages are converted), or None when unusable."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(%?)\s*", value)
        if not match:
            return None
        number = float(match.group(1)) / (100.0 if match.group(2) else 1.0)
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        return None
    if not math.isfinite(number):
        return None
    if 1.0 < number <= 100.0:
        number /= 100.0  # a percentage written without the % sign
    return min(max(number, 0.0), 1.0)


class LLMClient:
    """Asks LLMs through OpenRouter's chat completions API, with retries and price lookup."""

    def __init__(self, settings: Settings | None = None, *, reasoning: str | None = "low",
                 max_tokens: int | None = None, http: httpx.AsyncClient | None = None) -> None:
        if reasoning is not None and reasoning not in REASONING_EFFORTS:
            raise ValueError(f"reasoning must be one of {', '.join(REASONING_EFFORTS)}")
        self.settings = settings or Settings.from_env()
        self.reasoning = reasoning
        #: Fixed output limit; by default it grows with the effort and the question count.
        self.max_tokens = max_tokens
        self._http = http
        self._owns_http = http is None
        self._prices: dict[str, tuple[float, float]] | None = None
        self._prices_lock = asyncio.Lock()
        #: Models that refused a JSON schema response format (asked without it after that).
        self._no_schema: set[str] = set()
        #: Observed (questions, cost) per page request, per model (refines the estimates).
        self._observed: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self.total_usage = Usage()

    def output_limit(self, questions: int) -> int:
        """max_tokens for a page request: room for the reasoning effort and every answer."""
        if self.max_tokens is not None:
            return self.max_tokens
        return max(4000, _REASONING_ALLOWANCE.get(self.reasoning, 8000) + 150 * questions + 500)

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._http is not None and self._owns_http:
            await self._http.aclose()
            self._http = None

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=max(self.settings.timeout_s, 180.0))
        return self._http

    # -- prices ---------------------------------------------------------------
    async def prices(self) -> dict[str, tuple[float, float]]:
        """(prompt, completion) USD per token for every model OpenRouter lists.

        A failed or empty lookup is not cached (the next call tries again); models with a
        missing or odd price are left out, so they count as unknown (assumed expensive).
        """
        if self._prices is not None:
            return self._prices
        async with self._prices_lock:  # concurrent first estimates share one lookup
            if self._prices is not None:
                return self._prices
            prices: dict[str, tuple[float, float]] = {}
            try:
                response = await self._client().get(MODELS_URL, timeout=30.0)
                data = response.json().get("data", []) if response.status_code == 200 else []
            except (httpx.HTTPError, ValueError, AttributeError):
                data = []
            for model in data if isinstance(data, list) else []:
                pricing = model.get("pricing") if isinstance(model, dict) else None
                if not isinstance(pricing, dict):
                    continue
                prompt = _price(pricing.get("prompt"))
                completion = _price(pricing.get("completion"))
                if prompt is not None and completion is not None:
                    prices[str(model.get("id"))] = (prompt, completion)
            if prices:
                self._prices = prices
            return prices

    async def price(self, model: str) -> tuple[float, float] | None:
        prices = await self.prices()
        return prices.get(model) or prices.get(model.split(":", 1)[0])

    async def estimate(self, model: str, text_chars: int, questions: int,
                       image: bool = True) -> float:
        """A cautious estimate of one page request's cost (USD).

        From the price list at first; once the model has answered two pages, from a fit of
        what its pages really cost (a part per page plus a part per question), with a margin.
        """
        prompt, completion = await self.price(model) or (10e-6, 50e-6)  # unknown: expensive
        tokens_in = text_chars / 3.0 + (3000 if image else 600) + 120 * questions
        tokens_out = min(self.output_limit(questions),
                         80 * questions + 100 + _REASONING_TOKENS.get(self.reasoning, 4000))
        formula = (tokens_in * prompt + tokens_out * completion) * 1.3
        seen = self._observed.get(model)
        if not seen or len(seen) < 2:
            return formula
        counts = [q for q, _ in seen]
        costs = [c for _, c in seen]
        if len(set(counts)) >= 2:
            mean_q, mean_c = statistics.mean(counts), statistics.mean(costs)
            slope = max(0.0, sum((q - mean_q) * (c - mean_c) for q, c in seen)
                        / sum((q - mean_q) ** 2 for q in counts))
            fitted = max(0.0, mean_c - slope * mean_q) + slope * questions
        else:
            fitted = statistics.mean(costs) * questions / counts[0]
        return max(1.5 * fitted, 1.25 * statistics.median(costs), formula / 4)

    # -- requests ---------------------------------------------------------------
    async def answer_page(self, model: str, text: str, image: bytes | None,
                          items: Sequence[EvalItem]) -> LLMPageReply:
        """Ask ``model`` every question in ``items`` about one page (one request)."""
        block, ids = question_block(items)
        content: list[dict[str, Any]] = [text_part(text)]
        if image is not None:
            content.append(image_part(image))
        content.append(text_part("Questions:\n" + block))
        messages = [{"role": "system", "content": LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": content}]
        body: dict[str, Any] = {"model": model, "messages": messages,
                                "max_tokens": self.output_limit(len(items)),
                                "usage": {"include": True}}
        if self.reasoning is not None:
            body["reasoning"] = ({"enabled": False} if self.reasoning == "none"
                                 else {"effort": self.reasoning})
        if model not in self._no_schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "answers", "strict": True, "schema": _REPLY_SCHEMA}}
        try:
            data, usage = await self._post(body)
        except JevRequestError:
            # A 400 to a request with a response format: providers word the refusal in many
            # ways, so ask once more without it and remember the model.
            if "response_format" not in body:
                raise
            self._no_schema.add(model)
            del body["response_format"]
            data, usage = await self._post(body)
        estimated = False
        if not usage.cost and (usage.input_tokens or usage.output_tokens):
            prompt, completion = await self.price(model) or (10e-6, 50e-6)
            usage = usage.model_copy(update={"cost": usage.input_tokens * prompt
                                             + usage.output_tokens * completion})
            estimated = True
        raw = _message_text(data)
        truncated = _finish_reason(data) == "length"
        try:
            parsed = parse_json_reply(raw)
        except ValueError:
            parsed = None
        entries = parsed.get("answers") if isinstance(parsed, dict) else None
        if not isinstance(entries, list):
            entries = _salvage_answers(raw)
        replies: dict[str, tuple[str, float | None]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            qid = str(entry.get("id", "")).strip().lower()
            answer = entry.get("answer")
            if isinstance(answer, bool):
                answer = "yes" if answer else "no"
            if not isinstance(answer, (str, int, float)):
                continue  # null or a structure: counts as no answer
            if qid in ids and qid not in replies:
                replies[qid] = (str(answer).strip(), _confidence(entry.get("confidence")))
        if items and usage.cost:
            self._observed[model].append((len(items), usage.cost))
        return LLMPageReply(replies={ids[q].id: r for q, r in replies.items()},
                            usage=usage, raw=raw[:4000], truncated=truncated,
                            estimated_cost=estimated)

    async def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], Usage]:
        """Send one chat request. Retries only failures that did no work (no connection,
        429, 502, 503). A request that may have run without an answer coming back (read
        timeout, dropped connection, 500/504/52x) is not repeated: its error carries
        ``maybe_billed = 1`` so the caller can count its likely cost."""
        check_key_destination(self.settings, CHAT_URL)
        # 429s did no work, so they are retried patiently (rate limits clear in seconds).
        attempts = max(self.settings.max_retries + 1, RATE_LIMIT_ATTEMPTS)
        other_failures = 0
        last: JevkitError | None = None
        for attempt in range(attempts):
            wait: float | None = None
            key = resolve_api_key(self.settings)  # re-read each time: k.txt may change
            started = time.perf_counter()
            try:
                response = await self._client().post(
                    CHAT_URL, json=body, headers={"Authorization": f"Bearer {key}"})
            except _CHAT_RETRY_ERRORS as exc:
                last = JevServiceError(f"Could not reach OpenRouter ({type(exc).__name__}).")
                other_failures += 1
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                error = JevServiceError(
                    f"OpenRouter did not answer in time ({type(exc).__name__}).")
                error.maybe_billed = 1  # type: ignore[attr-defined]
                raise error from None
            else:
                seconds = time.perf_counter() - started
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        data = None
                    if isinstance(data, dict) and isinstance(data.get("choices"), list) \
                            and data["choices"]:
                        usage = _chat_usage(data, seconds)
                        self.total_usage = self.total_usage + usage
                        return data, usage
                    error = JevServiceError(
                        f"OpenRouter returned no answer: {_error_message(response)}")
                    error.maybe_billed = 1  # type: ignore[attr-defined]
                    raise error
                last = _chat_error(response)
                if response.status_code in _MAYBE_BILLED_STATUSES:
                    last.maybe_billed = 1  # type: ignore[attr-defined]
                    raise last
                if response.status_code not in _CHAT_RETRY_STATUSES:
                    raise last
                if response.status_code == 429:
                    wait = _retry_after(response)
                else:
                    other_failures += 1
            if other_failures > self.settings.max_retries:
                break  # only rate limits get the long run of retries
            if attempt + 1 < attempts:
                backoff = min(30.0, 1.0 * 2**attempt) * (0.8 + 0.4 * random.random())
                await asyncio.sleep(min(60.0, wait) if wait is not None else backoff)
        assert last is not None
        raise last


def _price(value: Any) -> float | None:
    """A per-token price, or None when it is missing, not a number or negative."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds to wait from a Retry-After header (or OpenRouter's reset time), if given."""
    value = response.headers.get("retry-after")
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            return None
    reset = response.headers.get("x-ratelimit-reset")
    if reset:
        try:
            stamp = float(reset)
            stamp = stamp / 1000.0 if stamp > 1e11 else stamp  # milliseconds or seconds
            return max(0.0, stamp - time.time())
        except ValueError:
            return None
    return None


def _finish_reason(data: Mapping[str, Any]) -> str | None:
    try:
        reason = data["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return reason if isinstance(reason, str) else None


def _message_text(data: Mapping[str, Any]) -> str:
    try:
        content = data["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""
    if isinstance(content, list):
        return "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def _chat_usage(data: Mapping[str, Any], seconds: float) -> Usage:
    raw = data.get("usage")
    raw = raw if isinstance(raw, dict) else {}
    cost = _usage_number(raw.get("cost"))
    details = raw.get("cost_details")
    if not cost and isinstance(details, dict):  # e.g. bring-your-own-key requests
        cost = _usage_number(details.get("upstream_inference_cost"))
    return Usage(requests=1, input_tokens=int(_usage_number(raw.get("prompt_tokens"))),
                 output_tokens=int(_usage_number(raw.get("completion_tokens"))),
                 cost=cost, seconds=seconds)


def _chat_error(response: httpx.Response) -> JevkitError:
    status = response.status_code
    message = _error_message(response)
    if status == 401:
        return JevAuthError("OpenRouter rejected the API key.", status=status)
    if status == 403:
        return JevRequestError(f"OpenRouter refused the request (403): {message}",
                               status=status)
    if status == 402:
        return JevQuotaError("The OpenRouter key has run out of credit.", status=status)
    if status == 429:
        return JevRateLimitError("OpenRouter is rate limiting requests.", status=status)
    if 400 <= status < 500:
        return JevRequestError(f"OpenRouter rejected the request: {message}", status=status)
    return JevServiceError(f"OpenRouter server error ({status}): {message}", status=status)


# -- scoring an LLM reply -------------------------------------------------------------

def _image_size(data: bytes | None) -> tuple[int, int] | None:
    if not data:
        return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            return image.size
    except Exception:
        return None


def parse_box(text: str, image_size: tuple[int, int] | None = None) -> Box | None:
    """Four numbers (left, top, right, bottom) as a box of fractions, or None.

    Values up to 1.05 are fractions; with a % sign, or all up to 100, percentages; above
    100, pixels of the page image (when its size is known and they fit in it).
    """
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)][:4]
    if len(numbers) < 4:
        return None
    left, top, right, bottom = numbers
    biggest = max(numbers)
    if "%" in text or 1.05 < biggest <= 100.0:
        left, top, right, bottom = (v / 100.0 for v in numbers)
    elif biggest > 100.0:
        if image_size is None:
            return None
        width, height = image_size
        if max(left, right) > width * 1.02 or max(top, bottom) > height * 1.02:
            return None
        left, right = left / width, right / width
        top, bottom = top / height, bottom / height
    left, right = sorted((min(max(left, 0.0), 1.0), min(max(right, 0.0), 1.0)))
    top, bottom = sorted((min(max(top, 0.0), 1.0), min(max(bottom, 0.0), 1.0)))
    if right <= left or bottom <= top:
        return None
    return Box(left=left, top=top, right=right, bottom=bottom)


def read_llm_answer(item: EvalItem, raw: str, image_size: tuple[int, int] | None = None
                    ) -> tuple[str, Box | None]:
    """The label an LLM's raw answer stands for ("Yes", an option label, "Found"), and a box."""
    kind = item.question.kind
    text = raw.strip()
    if kind is QuestionKind.YESNO:
        words = text.lower().strip("\"'*` ").split()
        word = words[0].strip(".,;:!\"'*`") if words else ""
        return {"yes": "Yes", "no": "No"}.get(word, text), None
    if kind is QuestionKind.LOCATE:
        box = parse_box(text, image_size)
        return ("Found" if box else text), box
    labels = option_labels(item.question)
    clean = re.sub(r"[*_`]+", "", text).strip()
    clean = re.sub(r"^(?:option|answer|choice)\s*[:\-]?\s*", "", clean, flags=re.I).strip()
    if len(clean) > 1:
        for label in labels:
            if clean.lower() == label.strip().lower():
                return label, None
    letter = re.fullmatch(r"\(?([A-Za-z])\)?[.):]?(?:\s.*)?", clean, re.S)
    if letter:
        index = _LETTERS.find(letter.group(1).upper())
        if 0 <= index < len(labels):
            return labels[index], None
    return text, None


def _score_label(item: EvalItem, label: str) -> bool:
    kind = item.question.kind
    if kind is QuestionKind.YESNO:
        return label.lower() == item.expect
    return label.strip().lower() == item.expect.strip().lower()


# -- running ---------------------------------------------------------------------------

@dataclass
class _Group:
    """The questions of one set on one page (read the same way)."""

    set_name: str
    pdf: str
    page_number: int
    append: str
    text_only: bool
    items: list[EvalItem]
    llm: bool = False


@dataclass
class _Budget:
    """Reserve estimates before sending requests; charge their actual cost afterwards.

    Jev's remaining work is kept free when admitting LLM requests. Both kinds of
    request still obey the remaining cap, including estimates already in flight.
    """

    limit: float | None
    spent: float = 0.0
    reserved: float = 0.0
    #: LLM requests holding a reservation (an integer, so float leftovers cannot hide 0).
    in_flight: int = 0
    #: Estimated cost of the Jev requests not made yet (kept free for them).
    jev_pending: float = 0.0
    jev_reserved: float = 0.0
    _waiters: list[asyncio.Future[None]] = field(default_factory=list)

    def reserve(self, amount: float, count: int = 1) -> bool:
        if self.limit is not None and (
                self.spent + self.reserved + self.jev_pending + amount > self.limit):
            return False
        self.reserved += amount
        self.in_flight += count
        return True

    def release(self, reserved: float, actual: float) -> None:
        """One LLM request finished (or failed): free its reservation, count its cost."""
        self.in_flight = max(0, self.in_flight - 1)
        self.reserved = 0.0 if self.in_flight == 0 else max(0.0, self.reserved - reserved)
        self.spent += actual
        self._wake()

    def charge_jev(self, actual: float, reserved: float) -> None:
        self.jev_reserved = max(0.0, self.jev_reserved - reserved)
        self.spent += actual
        self._wake()

    def reserve_jev(self, estimate: float) -> bool:
        if self.limit is not None and (
                self.spent + self.reserved + self.jev_reserved + estimate > self.limit):
            return False
        self.jev_reserved += estimate
        return True

    def _wake(self) -> None:
        waiters, self._waiters = self._waiters, []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)

    async def changed(self) -> None:
        """Wait until an LLM request finishes (more room may have opened up)."""
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        await waiter


@dataclass
class _Run:
    rows: dict[str, BenchRow] = field(default_factory=dict)
    usage: dict[str, Usage] = field(default_factory=lambda: defaultdict(Usage))
    notes: list[str] = field(default_factory=list)


def _row_id(set_name: str, item: EvalItem) -> str:
    return f"{set_name}/{item.id}"


def wrong_answer(item: EvalItem) -> str | None:
    """A deterministic wrong answer for the judge test (None for locate questions)."""
    kind = item.question.kind
    if kind is QuestionKind.YESNO:
        return "No" if item.expect == "yes" else "Yes"
    if kind is QuestionKind.LOCATE:
        return None
    others = [label for label in option_labels(item.question)
              if label.strip().lower() != item.expect.strip().lower()]
    if not others:
        return None
    index = int(hashlib.sha1(item.id.encode()).hexdigest(), 16) % len(others)
    return others[index]


def key_answer(item: EvalItem) -> str | None:
    kind = item.question.kind
    if kind is QuestionKind.YESNO:
        return "Yes" if item.expect == "yes" else "No"
    if kind is QuestionKind.LOCATE:
        return None
    return item.expect


def _groups(sets: Sequence[EvalSet], notes: list[str]) -> list[_Group]:
    groups: dict[tuple[str, str, int, str, bool], _Group] = {}
    for evalset in sets:
        if not evalset.pdf:
            notes.append(f"{evalset.name}: skipped, the set names no PDF.")
            continue
        skipped = 0
        for item in evalset.items:
            if not isinstance(item.page, int):
                skipped += 1
                continue
            key = (evalset.name, evalset.pdf, item.page, item.append, item.text_only)
            group = groups.get(key)
            if group is None:
                group = groups[key] = _Group(evalset.name, evalset.pdf, item.page, item.append,
                                             item.text_only, [])
            group.items.append(item)
        if skipped:
            notes.append(f"{evalset.name}: {skipped} question(s) without a single page "
                         "number were left out (the benchmark is page by page).")
    return list(groups.values())


def sample_order(groups: Sequence[_Group], seed: int) -> list[_Group]:
    """Shuffle each set's pages, then take one page from each set in turn."""
    rng = random.Random(seed)
    by_set: dict[str, list[_Group]] = defaultdict(list)
    for group in groups:
        by_set[group.set_name].append(group)
    queues = []
    for name in sorted(by_set):
        pages = sorted(by_set[name], key=lambda g: (g.page_number, g.append, g.text_only))
        rng.shuffle(pages)
        queues.append(pages)
    order: list[_Group] = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop(0))
    return order


def _has_answer(row: BenchRow, system: str) -> bool:
    answer = row.answers.get(system)
    return answer is not None and answer.error is None


def _input_fingerprint(item: EvalItem, document_fingerprint: str, settings: Settings,
                       llm_client: Any | None, group_fingerprint: str) -> str:
    """Hash the actual inputs; never put source text or credentials in metadata."""
    payload = {
        "version": 1,
        "document": document_fingerprint,
        "item": item.model_dump(mode="json"),
        "page_questions": group_fingerprint,
        "jev_model": settings.model,
        "decisions_url": settings.decisions_url,
        "image_dpi": settings.image_dpi,
        "text_engine": settings.text_engine,
        "sure_threshold": settings.sure_threshold,
        "batch_size": settings.batch_size,
        "llm_reasoning": getattr(llm_client, "reasoning", None),
        "llm_max_tokens": getattr(llm_client, "max_tokens", None),
        "answer_prompt": LLM_SYSTEM_PROMPT,
        "judge_prompt": JUDGE_QUESTION,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


async def run_bench(sets: Sequence[EvalSet], *, llms: Sequence[str] = (), client: Any,
                    llm_client: Any | None = None, llm_pages: int | None = None,
                    max_cost: float | None = None, judge: bool = True, seed: int = 0,
                    concurrency: int = 4, previous: BenchReport | None = None,
                    repeats: int = 1, descriptions: Mapping[str, str] | None = None,
                    on_page: Callable[[dict[str, Any]], None] | None = None) -> BenchReport:
    """Run the benchmark (see the module docstring).

    ``client`` is a :class:`~jevkit.client.JevClient` (or anything with ``ask_many`` and
    ``settings``); ``llm_client`` an :class:`LLMClient` (needed when ``llms`` is not empty).
    ``previous`` continues an earlier report: answers and verdicts already in it are kept and
    only what is missing is asked (Jev on pages it has not answered, LLMs on the next pages in
    the same order, the judge on answers it has not graded); ``max_cost`` is then the cap
    for the new spending. ``repeats`` asks every LLM that many times per page; the runs are
    separate systems "model", "model#2", ... (with ``previous``, numbering continues).
    ``descriptions`` (set name -> text, e.g. the sets' "about") go into the report.
    ``on_page`` gets a small summary dict after each page.
    """
    names = [s.name for s in sets]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"Two question sets have the same name ({', '.join(dupes)}); "
                         "rename one of the files.")
    if repeats < 1:
        raise ValueError("repeats must be 1 or more")
    base_llms = list(dict.fromkeys(llms))
    if base_llms and llm_client is None:
        raise ValueError("llm_client is needed to ask LLMs")
    done_before = set(previous.llms) if previous else set()
    systems: list[str] = []
    for model in base_llms:
        if repeats == 1:  # one run (or, resuming, finish that run's missing pages)
            systems.append(model)
            continue
        number, added = 1, 0
        while added < repeats:  # repeated runs take the next numbers not used before
            name = model if number == 1 else f"{model}#{number}"
            if name not in done_before:
                systems.append(name)
                added += 1
            number += 1
    llms = systems
    llm: Any = llm_client
    settings: Settings = client.settings
    threshold = settings.sure_threshold
    run = _Run()
    started = time.time()
    old_rows = {row.id: row for row in previous.rows} if previous else {}
    if previous:
        for name, usage in previous.usage.items():
            run.usage[name] = usage
    groups = sample_order(_groups(sets, run.notes), seed)
    group_fingerprints = {
        (g.set_name, g.pdf, g.page_number, g.append, g.text_only): hashlib.sha256(
            json.dumps([i.model_dump(mode="json") for i in g.items], sort_keys=True,
                       ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        for g in groups
    }
    if llms:
        for group in groups[: llm_pages if llm_pages is not None else len(groups)]:
            group.llm = True
    collections: dict[str, Collection] = {}
    for pdf in dict.fromkeys(g.pdf for g in groups):
        collections[pdf] = await asyncio.to_thread(Collection.from_path, pdf, settings)
    document_fingerprints = {
        pdf: hashlib.sha256(json.dumps(
            [(d.name, hashlib.sha256(d.data).hexdigest()) for d in collection.documents],
            separators=(",", ":")).encode()).hexdigest()
        for pdf, collection in collections.items()
    }
    pages: dict[tuple[str, int], Page] = {
        (pdf, p.number): p for pdf, c in collections.items() for p in c.pages}
    batch = max(1, settings.batch_size)
    for evalset in sets:  # rows in the sets' own order
        for item in evalset.items:
            if isinstance(item.page, int) and evalset.pdf:
                row_id = _row_id(evalset.name, item)
                old = old_rows.get(row_id)
                fingerprint = _input_fingerprint(
                    item, document_fingerprints[evalset.pdf], settings, llm_client,
                    group_fingerprints[(evalset.name, evalset.pdf, item.page,
                                        item.append, item.text_only)])
                reusable = old is not None and old.input_fingerprint == fingerprint
                run.rows[row_id] = BenchRow(
                    id=row_id, set=evalset.name, doc=Path(evalset.pdf).name, page=item.page,
                    kind=item.question.kind.value, level=item.level,
                    question=item.question.text, options=option_labels(item.question),
                    expect=item.expect,
                    input_fingerprint=fingerprint,
                    answers=dict(old.answers) if reusable and old is not None else {},
                    judged=list(old.judged) if reusable and old is not None else [])

    def group_rows(group: _Group) -> list[BenchRow]:
        return [run.rows[_row_id(group.set_name, item)] for item in group.items]

    def models_needed(group: _Group) -> list[str]:
        if not group.llm:
            return []
        rows = group_rows(group)
        return [m for m in llms if not all(_has_answer(row, m) for row in rows)]

    def jev_requests(group: _Group) -> int:
        rows = group_rows(group)
        answers = 0 if all(_has_answer(row, JEV) for row in rows) else math.ceil(len(rows) / batch)
        checks = sum(2 for row in rows if not row.judged) + len(rows) * len(models_needed(group))
        return answers + (math.ceil(checks / batch) if judge else 0)

    jev_estimate = sum(jev_requests(g) for g in groups) * JEV_REQUEST_ESTIMATE
    budget = _Budget(limit=max_cost, jev_pending=jev_estimate)
    llm_stopped = False
    fatal: str | None = None  # the key was rejected or ran out: stop asking anything
    skipped_pages = 0
    maybe_billed = 0
    estimated_costs = 0
    truncated_pages = 0
    limiter = asyncio.Semaphore(max(1, concurrency))

    def check_fatal(exc: BaseException, where: str) -> None:
        nonlocal fatal
        if fatal is None and isinstance(exc, (JevQuotaError, JevAuthError)):
            fatal = f"{exc.message} (at {where})"

    async def jev_call(state: Any, questions: dict[str, Question], label: str
                       ) -> tuple[dict[str, Answer], Usage]:
        estimate = math.ceil(len(questions) / batch) * JEV_REQUEST_ESTIMATE
        if fatal is not None:
            raise JevkitError(fatal)
        if not budget.reserve_jev(estimate):
            raise JevkitError("The spending cap was reached.")
        usage = Usage()
        try:
            answers, usage = await client.ask_many(state, questions)
        except JevkitError as exc:
            usage = getattr(exc, "usage", None) or Usage()
            run.usage[label] = run.usage[label] + usage
            check_fatal(exc, f"a Jev request ({label})")
            raise
        finally:
            budget.jev_pending = max(0.0, budget.jev_pending - estimate)
            budget.charge_jev(usage.cost, estimate)
        run.usage[label] = run.usage[label] + usage
        return answers, usage

    async def page_task(group: _Group) -> None:
        nonlocal llm_stopped, skipped_pages, maybe_billed, estimated_costs, truncated_pages
        async with limiter:
            if fatal is not None:
                skipped_pages += 1
                return
            page = pages.get((group.pdf, group.page_number))
            rows = [run.rows[_row_id(group.set_name, item)] for item in group.items]
            if page is None:
                for row in rows:
                    row.answers[JEV] = SystemAnswer(
                        error=f"page {group.page_number} is not in {Path(group.pdf).name}")
                return
            collection = collections[group.pdf]
            text = page.text_with_header() + group.append
            image = None
            if not group.text_only and page.can_render:
                try:
                    image = await collection.image_async(page)
                except JevkitError as exc:
                    run.notes.append(f"{group.set_name} page {group.page_number}: no page image "
                                     f"({exc.message}); asked with the text only.")
            state: Any = [text_part(text), image_part(image)] if image else text
            image_size = _image_size(image)
            summary: dict[str, Any] = {"set": group.set_name, "page": group.page_number,
                                       "questions": len(group.items)}

            # 1. Jev answers (unless a previous run already has its answers here).
            if not all(_has_answer(row, JEV) for row in rows):
                await _jev_answers(group, rows, state, jev_call, threshold)
            if all(JEV in row.answers for row in rows):
                summary[JEV] = sum(row.answers[JEV].correct for row in rows)

            # 2. LLMs answer (all the missing ones on this page, or none).
            needed = models_needed(group)
            reserved = False
            while needed and not llm_stopped and fatal is None:
                estimates = {m: await llm.estimate(api_model(m), len(text), len(group.items),
                                                   image is not None) for m in needed}
                total = sum(estimates.values())
                if budget.reserve(total, count=len(needed)):
                    reserved = True
                    break
                if budget.in_flight == 0:  # nothing in flight will free up room: stop here
                    llm_stopped = True
                    run.notes.append(
                        f"The spending cap stopped LLM questions at {group.set_name} page "
                        f"{group.page_number}; later pages were answered by Jev only.")
                    break
                await budget.changed()  # other LLM requests are running: wait for them
            if reserved:
                released: set[str] = set()
                try:
                    results = await asyncio.gather(*(
                        llm.answer_page(api_model(m), text, image, group.items)
                        for m in needed), return_exceptions=True)
                    for model, result in zip(needed, results, strict=True):
                        charged = 0.0
                        try:
                            if isinstance(result, BaseException):
                                check_fatal(result, f"{group.set_name} page {group.page_number}")
                                if getattr(result, "maybe_billed", 0):
                                    maybe_billed += 1
                            elif result.truncated:
                                truncated_pages += 1
                            if not isinstance(result, BaseException) and result.estimated_cost:
                                estimated_costs += 1
                            charged = _record_llm(model, result, group, rows, image_size,
                                                  threshold, run, estimates[model])
                        except Exception as exc:  # a bug must not drop the other models
                            for row in rows:
                                row.answers[model] = SystemAnswer(error=safe_error(exc))
                        finally:
                            budget.release(estimates[model], charged)
                            released.add(model)
                finally:
                    for model in needed:  # e.g. cancelled: never leave a reservation behind
                        if model not in released:
                            budget.release(estimates[model], 0.0)
            for model in llms:
                if all(model in row.answers for row in rows):
                    summary[model] = sum(row.answers[model].correct for row in rows)

            # 3. Jev grades answers without the key.
            if judge:
                await _judge_page(group, rows, state, jev_call, summary, threshold)
            if on_page:
                on_page(summary)

    outcomes = await asyncio.gather(*(page_task(g) for g in groups), return_exceptions=True)
    for group, outcome in zip(groups, outcomes, strict=True):
        if isinstance(outcome, BaseException):  # a bug, not a Jev/LLM error: keep the rest
            run.notes.append(f"{group.set_name} page {group.page_number} failed: "
                             f"{safe_error(outcome)}")
    if fatal is not None:
        run.notes.append(f"The run stopped early: {fatal}. {skipped_pages} page(s) were not "
                         "asked; continue with --resume once the key works again.")
    if maybe_billed:
        run.notes.append(f"{maybe_billed} LLM request(s) failed after being sent and may have "
                         "been billed; each is counted at its estimated cost.")
    if estimated_costs:
        run.notes.append(f"OpenRouter reported no cost for {estimated_costs} LLM request(s); "
                         "their cost was worked out from the tokens and the price list.")
    if truncated_pages:
        run.notes.append(f"{truncated_pages} LLM reply(ies) were cut off at the output limit; "
                         "answers after the cut count as missing.")
    rows = list(run.rows.values())
    all_llms = list(dict.fromkeys([*(previous.llms if previous else []), *llms]))
    for name in (JEV, *all_llms, "judge"):
        run.usage.setdefault(name, Usage())
    llm_pages_answered = sum(1 for g in groups if any(
        model in row.answers for model in all_llms for row in group_rows(g)))
    old_options = previous.options if previous else {}
    if previous:
        when = time.strftime("%d %b %Y %H:%M", time.localtime(previous.started))
        run.notes.append(f"Continued from a run of {when} (which spent "
                         f"${old_options.get('spent', 0.0):.4f}); its answers were kept.")
    return BenchReport(
        started=previous.started if previous else started,
        seconds=(previous.seconds if previous else 0.0) + time.time() - started,
        jev_model=settings.model, llms=all_llms,
        options={"llm_pages": llm_pages, "max_cost": max_cost, "judge": judge, "seed": seed,
                 "reasoning": (getattr(llm_client, "reasoning", None) if llms
                               else old_options.get("reasoning")),
                 "sure_threshold": threshold,
                 "spent": float(old_options.get("spent", 0.0)) + budget.spent,
                 "pages": len(groups), "llm_pages_answered": llm_pages_answered,
                 "sets": {**old_options.get("sets", {}), **(descriptions or {})}},
        rows=rows, usage=dict(run.usage), notes=run.notes)


async def _jev_answers(group: _Group, rows: list[BenchRow], state: Any,
                      jev_call: Callable[..., Any], threshold: float) -> None:
    """Ask Jev every question of the page in one request and score its answers."""
    names = {f"q{i}": item for i, item in enumerate(group.items, 1)}
    try:
        answers, usage = await jev_call(
            state, {n: item.question for n, item in names.items()}, JEV)
    except Exception as exc:
        usage = getattr(exc, "usage", None) or Usage()
        for row in rows:
            row.answers[JEV] = SystemAnswer(
                error=safe_error(exc), cost=usage.cost / len(rows), seconds=usage.seconds)
        return
    share = usage.cost / len(names)
    for (name, item), row in zip(names.items(), rows, strict=True):
        answer = answers[name]
        try:
            correct = is_correct(item, answer, group.pdf, group.page_number)
        except Exception:
            correct = False
        row.answers[JEV] = SystemAnswer(
            got=answer.label, correct=correct, confidence=answer.certainty,
            sure=answer.certainty >= threshold, cost=share, seconds=usage.seconds,
            detail={"p_yes": answer.p_yes, "probabilities": answer.probabilities,
                    "box": answer.box.model_dump() if answer.box else None})


def _record_llm(model: str, result: Any, group: _Group, rows: list[BenchRow],
                image_size: tuple[int, int] | None, threshold: float, run: _Run,
                estimate: float) -> float:
    """Store one model's answers for a page; returns the cost to count against the cap."""
    if isinstance(result, BaseException):
        usage = getattr(result, "usage", None) or Usage()
        if getattr(result, "maybe_billed", 0) and not usage.cost:
            usage = Usage(requests=1, cost=estimate)  # it may have run: count it
        run.usage[model] = run.usage[model] + usage
        for row in rows:
            row.answers[model] = SystemAnswer(
                error=safe_error(result), cost=usage.cost / len(rows), seconds=usage.seconds)
        return usage.cost
    reply: LLMPageReply = result
    run.usage[model] = run.usage[model] + reply.usage
    share = reply.usage.cost / len(rows)
    for item, row in zip(group.items, rows, strict=True):
        got = reply.replies.get(item.id)
        if got is None:
            row.answers[model] = SystemAnswer(
                error=("The reply was cut off before this answer." if reply.truncated
                       else "The model gave no answer to this question."), cost=share,
                seconds=reply.usage.seconds, detail={"raw": reply.raw[:500]})
            continue
        raw, confidence = got
        label, box = read_llm_answer(item, raw, image_size)
        if item.question.kind is QuestionKind.LOCATE:
            answer = Answer(kind=QuestionKind.LOCATE, label=label, certainty=confidence or 0.0,
                            sure=False, box=box)
            try:
                correct = box is not None and is_correct(item, answer, group.pdf,
                                                         group.page_number)
            except Exception:
                correct = False
        else:
            correct = _score_label(item, label)
        row.answers[model] = SystemAnswer(
            got=label, correct=correct, confidence=confidence,
            sure=confidence is not None and confidence >= threshold, cost=share,
            seconds=reply.usage.seconds,
            detail={"raw": raw[:200], "box": box.model_dump() if box else None})
    return reply.usage.cost


async def _judge_page(group: _Group, rows: list[BenchRow], state: Any,
                      jev_call: Callable[..., Any], summary: dict[str, Any],
                      threshold: float) -> None:
    """Ask Jev to grade, per question: the key, a wrong answer and every LLM answer."""
    # One Jev question per distinct (question, answer text); verdicts fan out to sources.
    texts: dict[tuple[str, str], str] = {}
    pending: list[tuple[BenchRow, EvalItem, str, str, bool]] = []
    for item, row in zip(group.items, rows, strict=True):
        candidates: list[tuple[str, str | None, bool]] = [
            ("key", key_answer(item), True), ("wrong", wrong_answer(item), False)]
        for source, answer in row.answers.items():
            if source != JEV and answer.error is None and answer.got:
                candidates.append((source, answer.got if item.question.kind
                                   is not QuestionKind.LOCATE else None, answer.correct))
        graded = {check.source for check in row.judged}
        for source, text, truth in candidates:
            if not text or source in graded:
                continue
            key = (row.id, text.strip().lower())
            if key not in texts:
                texts[key] = f"j{len(texts) + 1}"
            pending.append((row, item, source, text, truth))
    if not pending:
        return
    questions: dict[str, Question] = {}
    for row, item, _source, text, _truth in pending:
        name = texts[(row.id, text.strip().lower())]
        questions.setdefault(name, Question.yesno(
            JUDGE_QUESTION.format(question=item.question.text, answer=text)[:3900]))
    try:
        answers, _usage = await jev_call(state, questions, "judge")
    except Exception:
        summary["judge_error"] = True
        return
    for row, _item, source, text, truth in pending:
        answer = answers[texts[(row.id, text.strip().lower())]]
        p_pass = answer.p_yes if answer.p_yes is not None else 0.5
        certainty = max(p_pass, 1 - p_pass)
        verdict: Literal["pass", "fail", "unsure"] = (
            "unsure" if certainty < threshold else "pass" if p_pass >= 0.5 else "fail")
        row.judged.append(JudgeCheck(source=source, answer=text, truth=truth,
                                     p_pass=p_pass, verdict=verdict))
    summary["judged"] = len(pending)
