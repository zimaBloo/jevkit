"""jevkit: ask TypeSafe Jev questions about documents, and judge agent outputs with Jev.

Quick start::

    import asyncio
    from jevkit import Collection, Engine, JevClient, Question

    async def main():
        docs = Collection.from_path("~/Downloads/drawings")
        async with JevClient() as jev:
            result = await Engine(jev).ask(docs, Question.yesno("Is the F1 wall load-bearing?"))
        print(result.answer.label, result.answer.certainty, result.needs_review)

    asyncio.run(main())

Modules:

* :mod:`jevkit.client` - the Jev API client (:class:`JevClient`)
* :mod:`jevkit.questions` - question and answer types
* :mod:`jevkit.documents` / :mod:`jevkit.collection` - loading files into pages
* :mod:`jevkit.retrieval` - finding relevant pages
* :mod:`jevkit.engine` - answering questions about a collection
* :mod:`jevkit.judge` - judging other agents' outputs with Jev
* :mod:`jevkit.evals` - running question sets and scoring them
* :mod:`jevkit.integrations` - Inspect AI scorer and MLflow logging (optional extras)
* :mod:`jevkit.server` - the web app (optional extra ``web``)
"""

from .client import Decision, JevClient, Usage, image_part, run_sync, text_part
from .collection import Collection, CollectionRegistry
from .config import Settings
from .documents import Document, Page, load_bytes, load_path
from .engine import AskOptions, AskResult, Engine, Mode, Scope
from .errors import (
    DocumentError,
    JevAuthError,
    JevkitError,
    JevQuotaError,
    JevRateLimitError,
    JevRequestError,
    JevServiceError,
    NotFoundError,
)
from .questions import Answer, Box, Question, QuestionKind

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "AskOptions",
    "AskResult",
    "Box",
    "Collection",
    "CollectionRegistry",
    "Decision",
    "Document",
    "DocumentError",
    "Engine",
    "JevAuthError",
    "JevClient",
    "JevQuotaError",
    "JevRateLimitError",
    "JevRequestError",
    "JevServiceError",
    "JevkitError",
    "Mode",
    "NotFoundError",
    "Page",
    "Question",
    "QuestionKind",
    "Scope",
    "Settings",
    "Usage",
    "image_part",
    "load_bytes",
    "load_path",
    "run_sync",
    "text_part",
]
