"""Collections: a set of loaded documents that questions are asked about.

A :class:`Collection` owns its documents, a keyword index and a small cache of
rendered page images. A :class:`CollectionRegistry` keeps several collections in
memory for the web server (oldest evicted first).
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .config import Settings
from .documents import Document, Limits, Page, load_many, load_path, render_page
from .errors import NotFoundError
from .retrieval import KeywordIndex

_ImageKey = tuple[str, int, int, str]


class _Render:
    """One render in progress; requests for the same image wait on its lock."""

    __slots__ = ("lock", "users")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.users = 0


class Collection:
    """Documents plus everything needed to answer questions about them."""

    def __init__(self, documents: list[Document], *, name: str, source: str,
                 settings: Settings | None = None) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.name = name
        self.source = source
        self.created = time.time()
        self.settings = settings or Settings.from_env()
        self.documents = documents
        self.pages: list[Page] = [p for d in documents for p in d.pages]
        self._docs = {d.id: d for d in documents}
        self._pages = {p.id: p for p in self.pages}
        self.index = KeywordIndex([p.text_with_header() for p in self.pages])
        self._images: OrderedDict[_ImageKey, bytes] = OrderedDict()
        self._image_lock = threading.Lock()  # guards _images and _renders
        self._renders: dict[_ImageKey, _Render] = {}
        self._max_cached_images = 96

    # -- construction --------------------------------------------------------
    @classmethod
    def from_path(cls, path: str | Path, settings: Settings | None = None,
                  limits: Limits | None = None) -> Collection:
        root = Path(path).expanduser().resolve()
        documents = load_path(root, settings, limits)
        return cls(documents, name=root.name or str(root), source=str(root), settings=settings)

    @classmethod
    def from_files(cls, files: Iterable[tuple[str, bytes]], *, name: str = "Uploaded files",
                   settings: Settings | None = None, limits: Limits | None = None) -> Collection:
        documents = load_many(((n, d, None) for n, d in files), settings, limits)
        return cls(documents, name=name, source="upload", settings=settings)

    # -- lookup --------------------------------------------------------------
    def page(self, page_id: str) -> Page:
        try:
            return self._pages[page_id]
        except KeyError:
            raise NotFoundError(f"No page {page_id} in this collection.") from None

    def document(self, doc_id: str) -> Document:
        try:
            return self._docs[doc_id]
        except KeyError:
            raise NotFoundError(f"No document {doc_id} in this collection.") from None

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    # -- images --------------------------------------------------------------
    def image(self, page: Page, *, dpi: int | None = None, max_side: int = 1568,
              fmt: str = "PNG") -> bytes:
        """Rendered page image, cached.

        Concurrent requests for the same image share one render (single flight),
        so a burst of identical requests costs one render's time and memory.
        """
        dpi = dpi or self.settings.image_dpi
        key = (page.id, dpi, max_side, fmt)
        with self._image_lock:
            cached = self._cached(key)
            if cached is not None:
                return cached
            render = self._renders.get(key)
            if render is None:
                render = self._renders[key] = _Render()
            render.users += 1
        try:
            with render.lock:
                with self._image_lock:
                    cached = self._cached(key)  # rendered while this request waited
                if cached is not None:
                    return cached
                data = render_page(self.document(page.doc_id), page, dpi=dpi,
                                   max_side=max_side, fmt=fmt)
                with self._image_lock:
                    self._images[key] = data
                    while len(self._images) > self._max_cached_images:
                        self._images.popitem(last=False)
                return data
        finally:
            with self._image_lock:
                render.users -= 1
                if not render.users:
                    del self._renders[key]

    def _cached(self, key: _ImageKey) -> bytes | None:
        """The cached image for ``key`` (call with ``_image_lock`` held)."""
        data = self._images.get(key)
        if data is not None:
            self._images.move_to_end(key)
        return data

    async def image_async(self, page: Page, **kwargs: Any) -> bytes:
        return await asyncio.to_thread(self.image, page, **kwargs)

    # -- serialisation -------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        warnings = [w for d in self.documents for w in d.warnings]
        return {
            "id": self.id,
            "name": self.name,
            "source": self.source,
            "created": self.created,
            "document_count": len(self.documents),
            "page_count": len(self.pages),
            "warnings": warnings,
            "documents": [
                {
                    "id": d.id,
                    "name": d.name,
                    "kind": d.kind,
                    "size": d.size,
                    "pages": [
                        {"id": p.id, "number": p.number, "has_text": p.has_text,
                         "can_render": p.can_render, "chars": len(p.text)}
                        for p in d.pages
                    ],
                }
                for d in self.documents
            ],
        }


class CollectionRegistry:
    """In-memory collections for the web server; the oldest is evicted when full."""

    def __init__(self, max_collections: int = 8) -> None:
        self._items: OrderedDict[str, Collection] = OrderedDict()
        self._lock = threading.Lock()
        self.max_collections = max_collections

    def add(self, collection: Collection) -> Collection:
        with self._lock:
            self._items[collection.id] = collection
            while len(self._items) > self.max_collections:
                self._items.popitem(last=False)
        return collection

    def get(self, collection_id: str) -> Collection:
        with self._lock:
            try:
                return self._items[collection_id]
            except KeyError:
                raise NotFoundError(
                    "That collection is no longer loaded. Load the folder again.") from None

    def remove(self, collection_id: str) -> None:
        with self._lock:
            self._items.pop(collection_id, None)

    def list(self) -> list[Collection]:
        with self._lock:
            return list(self._items.values())
