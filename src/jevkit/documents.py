"""Loading documents into pages.

A :class:`Document` is one file; it has one or more :class:`Page` objects. Each
page has its text layer (may be empty, e.g. for photos and scans) and can be
rendered to an image on demand, because some values in drawings exist only as
graphics and Jev can read them from the picture.

Supported files:

* PDF: one page per PDF page. Text via ``pdftotext -layout`` when poppler is
  installed (best layout), otherwise rebuilt from pdfium's text positions.
* Images (PNG, JPEG, WebP, GIF, BMP, TIFF): one page per frame, no text layer.
  EXIF orientation is applied; transparent areas are rendered on white.
* Text (TXT, MD, CSV, JSON, LOG): UTF-8 (UTF-16 with a byte-order mark), split
  into page-sized chunks.

Broken files and pages raise :class:`~jevkit.errors.DocumentError`, never a raw
PIL or pdfium exception, so a bad file becomes a warning and a bad page a clear
error instead of a crash.
"""

from __future__ import annotations

import codecs
import hashlib
import io
import math
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
from PIL import ExifTags, Image, ImageOps

from .config import JEV_MAX_IMAGE_SIDE, Settings
from .errors import DocumentError

PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".log", ".rst"}
SUPPORTED_EXTENSIONS = PDF_EXTENSIONS | IMAGE_EXTENSIONS | TEXT_EXTENSIONS

#: Text pages are cut to about this many characters.
TEXT_CHUNK_CHARS = 3500
#: A page with less text than this is treated as image-only for retrieval.
MIN_TEXT_CHARS = 40
#: A last text chunk shorter than this is joined to the chunk before it.
MIN_LAST_CHUNK_CHARS = 200
#: Images with more pixels than this in one frame are refused (decompression bombs).
MAX_IMAGE_PIXELS = 40_000_000
#: Image frames are decoded at load (a truncated file becomes a warning) until this
#: many pixels are done; later frames are checked when rendered. Without a cap, a
#: small file with thousands of large frames ties up the loader for half a minute.
MAX_LOAD_DECODE_PIXELS = 400_000_000
#: Formats where every frame has the canvas size and reaching frame N decodes
#: every frame before it.
_SEQUENTIAL_FORMATS = {"GIF", "PNG", "WEBP"}

# pdfium is not thread-safe; every pdfium call goes through this lock.
_PDFIUM_LOCK = threading.Lock()


@dataclass(frozen=True)
class Limits:
    """Guards against loading something huge by accident."""

    max_files: int = 500
    max_file_bytes: int = 150 * 1024 * 1024
    max_total_bytes: int = 600 * 1024 * 1024
    max_pages: int = 3000


@dataclass
class Page:
    id: str
    doc_id: str
    doc_name: str
    number: int
    page_count: int
    text: str
    kind: str  # "pdf" | "image" | "text"
    width: float = 0.0
    height: float = 0.0

    @property
    def has_text(self) -> bool:
        return len(self.text.strip()) >= MIN_TEXT_CHARS

    @property
    def can_render(self) -> bool:
        return self.kind in ("pdf", "image")

    @property
    def header(self) -> str:
        return f"Document: {self.doc_name}, page {self.number} of {self.page_count}"

    def text_with_header(self) -> str:
        return f"{self.header}\n\n{self.text.strip()}"


@dataclass
class Document:
    id: str
    name: str
    kind: str
    data: bytes = field(repr=False)
    pages: list[Page] = field(default_factory=list)
    path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.data)


def _doc_id(name: str, data: bytes) -> str:
    return hashlib.sha256(name.encode() + b"\0" + data).hexdigest()[:12]


class _PageLimitError(DocumentError):
    """A file has more pages than the page budget left for it."""


def _check_page_budget(name: str, count: int, max_pages: int | None) -> None:
    """Refuse a file with too many pages right after counting them, before any parsing."""
    if max_pages is not None and count > max_pages:
        raise _PageLimitError(f"{name}: {count} pages, more than the {max_pages} allowed.")


# -- text extraction --------------------------------------------------------

def _poppler_available() -> bool:
    return shutil.which("pdftotext") is not None


def _pdf_text_poppler(data: bytes, page_count: int) -> list[str] | None:
    """All page texts with layout, or None if pdftotext failed."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "doc.pdf"
        path.write_bytes(data)
        try:
            out = subprocess.run(
                ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
                capture_output=True, timeout=180, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
    if out.returncode != 0:
        return None
    pages = out.stdout.decode("utf-8", errors="replace").split("\f")
    if len(pages) < page_count:
        return None
    return pages[:page_count]


def _pdf_page_text_pdfium(page: pdfium.PdfPage) -> str:
    """Layout-preserving text from pdfium's text segments (fallback without poppler)."""
    textpage = page.get_textpage()
    try:
        segments = []
        for i in range(textpage.count_rects()):
            left, bottom, right, top = textpage.get_rect(i)
            text = textpage.get_text_bounded(left, bottom, right, top)
            text = " ".join(text.replace("\r", " ").replace("\n", " ").split())
            if text:
                segments.append((left, bottom, right, top, text))
    finally:
        textpage.close()
    if not segments:
        return ""
    widths = sorted((r - lft) / len(t) for lft, _, r, _, t in segments if len(t) > 3)
    char_width = widths[len(widths) // 2] if widths else 5.0
    segments.sort(key=lambda s: (-(s[1] + s[3]) / 2, s[0]))
    lines: list[dict] = []
    for seg in segments:
        middle, height = (seg[1] + seg[3]) / 2, seg[3] - seg[1]
        if lines and abs(lines[-1]["y"] - middle) <= max(height, lines[-1]["h"]) * 0.5:
            lines[-1]["segs"].append(seg)
        else:
            lines.append({"y": middle, "h": height, "segs": [seg]})
    rows = []
    for line in lines:
        row = ""
        for left, _, _, _, text in sorted(line["segs"], key=lambda s: s[0]):
            column = round(left / char_width)
            if column > len(row):
                row += " " * (column - len(row))
            elif row and not row.endswith(" "):
                row += " "
            row += text
        rows.append(row.rstrip())
    return "\n".join(rows)


# -- loaders ------------------------------------------------------------------

#: What pdfium raises for a broken file or page (PdfiumError is a RuntimeError).
_PDF_ERRORS = (pdfium.PdfiumError, OSError, ValueError, IndexError)


def _load_pdf(name: str, data: bytes, settings: Settings,
              max_pages: int | None = None) -> Document:
    doc_id = _doc_id(name, data)
    document = Document(id=doc_id, name=name, kind="pdf", data=data)
    with _PDFIUM_LOCK:
        try:
            pdf = pdfium.PdfDocument(data)
        except _PDF_ERRORS as exc:
            raise DocumentError(f"{name}: not a readable PDF ({exc}).") from exc
        try:
            count = len(pdf)
            _check_page_budget(name, count, max_pages)
            sizes = [pdf[i].get_size() for i in range(count)]
        except _PDF_ERRORS as exc:  # e.g. a page-tree entry that is not a page
            raise DocumentError(f"{name}: not a readable PDF ({exc}).") from exc
        finally:
            pdf.close()
    engine = settings.text_engine
    texts: list[str] | None = None
    if engine in ("auto", "poppler") and _poppler_available():
        texts = _pdf_text_poppler(data, count)  # outside the lock: may take a while
    if texts is None:
        if engine == "poppler":
            document.warnings.append("pdftotext failed or is missing; used pdfium text instead.")
        with _PDFIUM_LOCK:
            try:
                pdf = pdfium.PdfDocument(data)
                try:
                    texts = [_pdf_page_text_pdfium(pdf[i]) for i in range(count)]
                finally:
                    pdf.close()
            except _PDF_ERRORS as exc:
                raise DocumentError(f"{name}: not a readable PDF ({exc}).") from exc
    for i in range(count):
        width, height = sizes[i]
        document.pages.append(Page(
            id=f"{doc_id}-{i + 1}", doc_id=doc_id, doc_name=name, number=i + 1,
            page_count=count, text=texts[i], kind="pdf", width=width, height=height))
    if count and not any(p.has_text for p in document.pages):
        document.warnings.append("No text layer (scanned?); Jev will read the page images.")
    return document


def _check_pixels(name: str, size: tuple[int, int]) -> None:
    width, height = size
    if width * height > MAX_IMAGE_PIXELS:
        raise DocumentError(
            f"{name}: the image is too large ({width}x{height} pixels; the limit is "
            f"{MAX_IMAGE_PIXELS // 1_000_000} megapixels).")


def _oriented_size(image: Image.Image) -> tuple[int, int]:
    """The frame size as viewers show it, after its EXIF orientation is applied."""
    width, height = image.size
    if image.getexif().get(ExifTags.Base.Orientation, 1) in (5, 6, 7, 8):  # quarter turns
        return height, width
    return width, height


def _load_image(name: str, data: bytes, max_pages: int | None = None) -> Document:
    doc_id = _doc_id(name, data)
    sizes: list[tuple[int, int]] = []
    try:
        with Image.open(io.BytesIO(data)) as image:
            frames = max(1, getattr(image, "n_frames", 1))
            _check_page_budget(name, frames, max_pages)
            decoded = 0
            for i in range(frames):
                if decoded > MAX_LOAD_DECODE_PIXELS and image.format in _SEQUENTIAL_FORMATS:
                    sizes += [sizes[-1]] * (frames - i)  # same canvas; seeking on would decode
                    break
                image.seek(i)
                _check_pixels(name, image.size)
                if decoded <= MAX_LOAD_DECODE_PIXELS:
                    image.load()  # decode now, so a truncated file is a warning, not a render error
                    decoded += image.size[0] * image.size[1]
                sizes.append(_oriented_size(image))
    except DocumentError:
        raise
    except Image.DecompressionBombError as exc:
        raise DocumentError(f"{name}: the image is too large ({exc}).") from exc
    except Exception as exc:  # PIL raises many types for bad files
        raise DocumentError(f"{name}: not a readable image ({exc}).") from exc
    document = Document(id=doc_id, name=name, kind="image", data=data)
    for i, (width, height) in enumerate(sizes):
        document.pages.append(Page(
            id=f"{doc_id}-{i + 1}", doc_id=doc_id, doc_name=name, number=i + 1,
            page_count=frames, text="", kind="image", width=width, height=height))
    return document


def _chunk_text(text: str, size: int = TEXT_CHUNK_CHARS) -> list[str]:
    paragraphs = text.replace("\r\n", "\n").split("\n\n")
    chunks: list[str] = []
    # continues[i]: chunk i goes on with a paragraph that was cut at the end of chunk i-1
    continues: list[bool] = []
    current, current_continues = "", False
    for paragraph in paragraphs:
        cut = False
        while len(paragraph) > size:  # a single huge paragraph
            if current:
                chunks.append(current)
                continues.append(current_continues)
                current = ""
            chunks.append(paragraph[:size])
            continues.append(cut)
            paragraph = paragraph[size:]
            cut = True
        if current and len(current) + len(paragraph) + 2 > size:
            chunks.append(current)
            continues.append(current_continues)
            current, current_continues = paragraph, cut
        elif current:
            current = f"{current}\n\n{paragraph}"
        else:
            current, current_continues = paragraph, cut
    if current.strip():
        chunks.append(current)
        continues.append(current_continues)
    # A short tail alone on a page has little context and is easily missed by
    # retrieval; keep it with the page before it.
    if len(chunks) > 1 and len(chunks[-1]) < MIN_LAST_CHUNK_CHARS:
        tail = chunks.pop()
        chunks[-1] += tail if continues.pop() else f"\n\n{tail}"
    return chunks or [""]


#: Byte-order marks and their codecs; UTF-32 first, its LE mark starts like UTF-16's.
_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"),
)


def _decode_text(data: bytes) -> str:
    """UTF-8, or the encoding a byte-order mark names (e.g. Excel's UTF-16 'Unicode text')."""
    for bom, encoding in _BOMS:
        if data.startswith(bom):
            return data.decode(encoding, errors="replace")
    return data.decode("utf-8", errors="replace")


def _load_text(name: str, data: bytes, max_pages: int | None = None) -> Document:
    doc_id = _doc_id(name, data)
    text = _decode_text(data)
    chunks = _chunk_text(text)
    _check_page_budget(name, len(chunks), max_pages)
    document = Document(id=doc_id, name=name, kind="text", data=data)
    for i, chunk in enumerate(chunks):
        document.pages.append(Page(
            id=f"{doc_id}-{i + 1}", doc_id=doc_id, doc_name=name, number=i + 1,
            page_count=len(chunks), text=chunk, kind="text"))
    return document


def load_bytes(name: str, data: bytes, settings: Settings | None = None, *,
               max_pages: int | None = None) -> Document:
    """Load one file from memory. ``name`` (with extension) decides the type.

    ``max_pages`` refuses a file with more pages as soon as they are counted,
    before any text is extracted.
    """
    settings = settings or Settings.from_env()
    suffix = Path(name).suffix.lower()
    if suffix in PDF_EXTENSIONS:
        return _load_pdf(name, data, settings, max_pages)
    if suffix in IMAGE_EXTENSIONS:
        return _load_image(name, data, max_pages)
    if suffix in TEXT_EXTENSIONS:
        return _load_text(name, data, max_pages)
    raise DocumentError(f"{name}: unsupported file type. Use PDF, images or text files.")


def iter_supported_files(root: Path) -> Iterable[Path]:
    """Supported files under ``root`` (or ``root`` itself), skipping hidden ones."""
    if root.is_file():
        if root.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield root
        return
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS and _maybe_file(path):
            yield path


def _maybe_file(path: Path) -> bool:
    """``path.is_file()``, but True when the check itself fails, so load_path can warn."""
    try:
        return path.is_file()
    except OSError:
        return True


def _unreadable(name: object, exc: OSError) -> str:
    return f"{name}: could not be read ({exc.strerror or exc}), skipped."


def load_path(path: str | Path, settings: Settings | None = None,
              limits: Limits | None = None) -> list[Document]:
    """Load a file, or every supported file in a folder (recursively)."""
    settings = settings or Settings.from_env()
    limits = limits or Limits()
    root = Path(path).expanduser()
    try:
        if not root.exists():
            raise DocumentError(f"{root} does not exist.")
        files = list(iter_supported_files(root))
    except OSError as exc:
        raise DocumentError(f"{root} could not be read ({exc.strerror or exc}).") from exc
    if not files:
        raise DocumentError(f"No supported files in {root}. Use PDF, images or text files.")
    if len(files) > limits.max_files:
        raise DocumentError(f"{root} has {len(files)} files; the limit is {limits.max_files}.")
    base = root if root.is_dir() else root.parent
    # Check sizes before reading anything, so a huge file is never pulled into memory.
    # A file that cannot be stat'ed or read (permissions, deleted meanwhile) is skipped
    # with a warning instead of failing the whole folder.
    skipped: list[str] = []
    readable: list[Path] = []
    total = 0
    for f in files:
        try:
            size = f.stat().st_size
        except OSError as exc:
            skipped.append(_unreadable(f.relative_to(base), exc))
            continue
        if size > limits.max_file_bytes:
            skipped.append(f"{f.relative_to(base)}: larger than "
                           f"{limits.max_file_bytes // 2**20} MB, skipped.")
            continue
        total += size
        if total > limits.max_total_bytes:
            raise DocumentError(
                f"The files add up to more than {limits.max_total_bytes // 2**20} MB.")
        readable.append(f)
    if not readable:
        raise DocumentError("None of the files could be read. " + " ".join(skipped[:3]))

    def read_files() -> Iterator[tuple[str, bytes, Path | None]]:
        for f in readable:
            name = str(f.relative_to(base))
            try:
                data = f.read_bytes()
            except OSError as exc:
                skipped.append(_unreadable(name, exc))
                continue
            yield name, data, f

    return _load_many(read_files(), settings, limits, skipped)


def load_many(items: Iterable[tuple[str, bytes, Path | None]], settings: Settings | None = None,
              limits: Limits | None = None) -> list[Document]:
    """Load ``(name, data, path)`` items with limits; unreadable files become warnings."""
    return _load_many(items, settings or Settings.from_env(), limits or Limits(), [])


def _load_many(items: Iterable[tuple[str, bytes, Path | None]], settings: Settings,
               limits: Limits, errors: list[str]) -> list[Document]:
    """:func:`load_many`, adding to ``errors`` (which may already hold warnings)."""
    documents: list[Document] = []
    total = pages = 0
    for name, data, path in items:
        if len(data) > limits.max_file_bytes:
            errors.append(f"{name}: larger than {limits.max_file_bytes // 2**20} MB, skipped.")
            continue
        total += len(data)
        if total > limits.max_total_bytes:
            raise DocumentError(
                f"The files add up to more than {limits.max_total_bytes // 2**20} MB.")
        try:
            document = load_bytes(name, data, settings, max_pages=limits.max_pages - pages)
        except _PageLimitError as exc:
            raise DocumentError(f"More than {limits.max_pages} pages in total.") from exc
        except DocumentError as exc:
            errors.append(exc.message)
            continue
        document.path = path
        pages += len(document.pages)
        documents.append(document)
    if not documents:
        raise DocumentError("None of the files could be read. " + " ".join(errors[:3]))
    if errors:
        documents[0].warnings.extend(errors)
    return documents


# -- rendering ----------------------------------------------------------------

def _fit(image: Image.Image, max_side: int) -> Image.Image:
    """Shrink ``image`` (which the caller owns) in place to at most ``max_side``."""
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def _to_8bit(image: Image.Image) -> Image.Image:
    """16/32-bit greyscale as 8-bit "L". ``convert()`` alone clips everything above 255."""
    transparency = image.info.pop("transparency", None)
    if image.mode.startswith("I;16"):
        top = 65535.0
        image = image.convert("I")
    else:  # "I" or "F": the value range is not fixed, so look at the data
        high = image.getextrema()[1]
        top = float(high) if isinstance(high, (int, float)) else 65535.0
        if image.mode == "F" and top <= 1:
            top = 1.0
        elif top <= 255:
            top = 255.0
        elif top <= 65535:
            top = 65535.0
    scale = 255 / top
    image = image.point(lambda v: v * scale).convert("L")
    if isinstance(transparency, int):
        image.info["transparency"] = max(0, min(255, round(transparency * scale)))
    return image


def _to_rgb(image: Image.Image) -> Image.Image:
    """Any frame as RGB: high bit depths scaled down, transparency flattened onto white."""
    if image.mode.startswith("I") or image.mode == "F":
        image = _to_8bit(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        # Transparent pixels often store black; dropping alpha would turn a drawing
        # with a transparent background into a black square.
        rgba = image if image.mode == "RGBA" else image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, "white")
        flat.paste(rgba, mask=rgba)  # an RGBA mask pastes by its alpha band
        return flat
    return image if image.mode == "RGB" else image.convert("RGB")


def _render_pdf_page(document: Document, page: Page, dpi: int, max_side: int) -> Image.Image:
    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(document.data)
        try:
            pdf_page = pdf[page.number - 1]
            longest = max(pdf_page.get_size())  # points
            if not longest > 0:
                raise DocumentError(f"{page.doc_name}, page {page.number}: the page has no size.")
            # Never rasterise beyond max_side: a huge page at full dpi takes gigabytes.
            scale = min(dpi / 72, max_side / longest)
            return pdf_page.render(scale=scale).to_pil()
        finally:
            pdf.close()


def _encode(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    if fmt.upper() == "JPEG":
        image.save(buffer, "JPEG", quality=82, optimize=True)
    else:
        image.save(buffer, "PNG", optimize=False)
    return buffer.getvalue()


def _render_image_frame(document: Document, page: Page, max_side: int, fmt: str) -> bytes:
    with Image.open(io.BytesIO(document.data)) as source:
        source.seek(page.number - 1)
        _check_pixels(page.doc_name, source.size)
        width, height = source.size
        ratio = max_side / max(width, height)
        if source.format == "JPEG" and ratio < 1:  # let libjpeg decode at a smaller size
            source.draft(None, (math.ceil(width * ratio), math.ceil(height * ratio)))
        # Everything works on the decoded frame itself (a full-size copy of a big image
        # costs hundreds of MB), so it is encoded before ``source`` is closed.
        ImageOps.exif_transpose(source, in_place=True)  # phone photos are stored sideways
        return _encode(_fit(_to_rgb(source), max_side), fmt)


def render_page(document: Document, page: Page, *, dpi: int = 100,
                max_side: int = JEV_MAX_IMAGE_SIDE, fmt: str = "PNG") -> bytes:
    """The page as image bytes, longest side at most ``max_side`` pixels.

    Image files have no physical size, so for them ``dpi`` scales the size cap
    instead (100 dpi is full size): low-dpi relevance checks send smaller images.
    Raises :class:`DocumentError` for anything that cannot be rendered.
    """
    if page.kind == "text":
        raise DocumentError(f"{page.doc_name} is a text file; it has no page image.")
    if dpi <= 0 or max_side <= 0:
        raise DocumentError("The image resolution and size must be positive.")
    max_side = min(max_side, JEV_MAX_IMAGE_SIDE)
    try:
        if page.kind == "pdf":
            image = _render_pdf_page(document, page, dpi, max_side)
            return _encode(_fit(_to_rgb(image), max_side), fmt)
        max_side = min(max_side, max(1, round(JEV_MAX_IMAGE_SIDE * dpi / 100)))
        return _render_image_frame(document, page, max_side, fmt)
    except DocumentError:
        raise
    except Exception as exc:  # PIL and pdfium raise many types for broken input
        raise DocumentError(
            f"{page.doc_name}, page {page.number}: could not be rendered ({exc}).") from exc
