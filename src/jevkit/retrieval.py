"""Finding the pages that can answer a question.

Three signals, combined by :func:`combined_ranking`:

1. **Keywords.** :class:`KeywordIndex` (BM25) ranks pages by word overlap with
   the question. Free and instant; narrows a large collection down.
2. **Jev relevance.** :func:`judge_relevance` asks Jev, per candidate page,
   whether it contains what is needed. Catches
   synonyms, translations and paraphrases.
3. **Identifiers.** Codes in the question that are rare in the collection
   (``K3``, ``B1``, ``IE2000``) strongly favour pages containing them. Without
   this, a page that matches the *topic* ("fire requirement") can beat the page
   about the *item* the question names.

Public examples and test identifiers are fictional. Retrieval quality must be
measured on an authorized corpus, separately from page-oracle model quality.
"""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .questions import MAX_QUESTION_CHARS, Question

if TYPE_CHECKING:
    from .client import JevClient, State, Usage
    from .documents import Page

_TOKEN = re.compile(r"\d+(?:[.,/]\d+)*|[^\W\d_]+", re.UNICODE)
#: Tokens mixing letters and digits: item codes, model numbers, section ids.
_IDENTIFIER = re.compile(
    r"\b(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{1,15}\b"
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "does",
        "do",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "the",
        "this",
        "that",
        "to",
        "was",
        "what",
        "which",
        "who",
        "why",
        "with",
        "there",
        "their",
        "these",
        "those",
    }
)


def tokenize(text: str) -> list[str]:
    return [t for t in (m.group(0).lower() for m in _TOKEN.finditer(text)) if t not in _STOPWORDS]


def identifiers(text: str) -> set[str]:
    """Code-like tokens (letters and digits mixed), lower-cased."""
    return {m.group(0).lower() for m in _IDENTIFIER.finditer(text)}


class KeywordIndex:
    """Okapi BM25 over page texts, plus the identifiers on each page."""

    #: An identifier on more than this share of pages is too common to signal anything.
    RARE_SHARE = 0.25

    def __init__(self, texts: Sequence[str], k1: float = 1.4, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.page_ids = [identifiers(t) for t in texts]
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        frequency: Counter[str] = Counter()
        for counts in self.docs:
            frequency.update(counts.keys())
        n = len(self.docs)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()
        }

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        results = []
        for counts, length in zip(self.docs, self.lengths, strict=True):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1))
            for term in terms:
                tf = counts.get(term)
                if tf:
                    score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + norm)
            results.append(score)
        return results

    def top(self, query: str, limit: int) -> list[tuple[int, float]]:
        """``(index, score)`` of the best pages, best first."""
        ranked = sorted(enumerate(self.scores(query)), key=lambda x: -x[1])
        return ranked[:limit]

    def identifier_matches(self, query: str) -> list[float]:
        """Per page: share of the query's rare identifiers that appear on it (0..1)."""
        limit = max(1, round(self.RARE_SHARE * len(self.page_ids)))
        rare = [
            t for t in identifiers(query) if 1 <= sum(t in ids for ids in self.page_ids) <= limit
        ]
        if not rare:
            return [0.0] * len(self.page_ids)
        return [sum(t in ids for t in rare) / len(rare) for ids in self.page_ids]


@dataclass
class Candidate:
    page: Page
    keyword_score: float = 0.0
    #: Share of the question's rare identifiers found on the page.
    identifier_match: float = 0.0
    #: Jev's probability that this page holds the answer (None until checked).
    relevance: float | None = None
    #: Combined ranking score (higher is better).
    score: float = 0.0


def _reciprocal_ranks(values: Sequence[float]) -> list[float]:
    """1 / rank per value (largest is rank 1). Equal values share the better rank, so
    ties (e.g. every keyword score 0) give no page an edge from its position in the list."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0.0] * len(values)
    rank = 0
    for position, index in enumerate(order):
        if position == 0 or values[index] != values[order[position - 1]]:
            rank = position
        ranks[index] = 1.0 / (rank + 1)
    return ranks


def combined_ranking(candidates: list[Candidate]) -> list[Candidate]:
    """Sort by reciprocal rank of relevance + reciprocal rank of keywords + identifier match."""
    if not candidates:
        return candidates
    relevance = _reciprocal_ranks([c.relevance or 0.0 for c in candidates])
    keywords = _reciprocal_ranks([c.keyword_score for c in candidates])
    for candidate, rel, kw in zip(candidates, relevance, keywords, strict=True):
        candidate.score = rel + kw + candidate.identifier_match
    return sorted(candidates, key=lambda c: (-c.score, -(c.relevance or 0.0)))


_RELEVANCE_PREFIX = (
    "Does this page contain the information needed to answer the following question? Question: "
)


def relevance_question(question_text: str) -> Question:
    """The yes/no probe for one page. A long question is shortened (ending in "…") so the
    probe stays within Jev's question length limit."""
    text = question_text.strip()
    room = MAX_QUESTION_CHARS - len(_RELEVANCE_PREFIX)
    if len(text) > room:
        text = text[: room - 1].rstrip() + "…"
    return Question.yesno(_RELEVANCE_PREFIX + text)


async def judge_relevance(
    client: JevClient, candidates: list[Candidate], question_text: str, states: Sequence[State]
) -> Usage:
    """Fill ``candidate.relevance`` for every candidate (requests run in parallel)."""
    from .client import Usage
    from .errors import JevkitError

    probe = relevance_question(question_text)
    results = await asyncio.gather(
        *(client.ask(state, probe) for state in states), return_exceptions=True
    )
    usage = Usage()
    failure: BaseException | None = None
    for candidate, result in zip(candidates, results, strict=True):
        if isinstance(result, BaseException):
            failure = failure or result
            if isinstance(result, JevkitError) and result.usage is not None:
                usage = usage + result.usage  # paid part of a failed check
            continue
        answer, cost = result
        candidate.relevance = answer.p_yes
        usage = usage + cost
    if failure is not None:
        if isinstance(failure, JevkitError):
            failure.usage = usage  # the checks that succeeded were still paid for
        raise failure
    return usage
