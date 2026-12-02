"""Loading files into pages (PDF, images, text), limits, rendering, and collections."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import pytest
from conftest import png_bytes
from PIL import Image

import jevkit.documents as documents_module
from jevkit import Collection, CollectionRegistry, DocumentError, NotFoundError, Settings
from jevkit.config import JEV_MAX_IMAGE_SIDE
from jevkit.documents import (
    MIN_TEXT_CHARS,
    TEXT_CHUNK_CHARS,
    Document,
    Limits,
    load_bytes,
    load_many,
    load_path,
    render_page,
)

HAS_POPPLER = shutil.which("pdftotext") is not None


def image_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as image:
        return image.size


def image_format(data: bytes) -> str | None:
    with Image.open(io.BytesIO(data)) as image:
        return image.format


# -- PDF ------------------------------------------------------------------------


def test_pdf_pages_and_metadata(
    synthetic_manual_docs: list[Document], synthetic_manual_path: Path
) -> None:
    assert len(synthetic_manual_docs) == 1
    doc = synthetic_manual_docs[0]
    assert doc.kind == "pdf"
    assert doc.name == "synthetic_manual.pdf"
    assert doc.path == synthetic_manual_path
    assert doc.size == synthetic_manual_path.stat().st_size
    assert len(doc.pages) == 15
    assert [p.number for p in doc.pages] == list(range(1, 16))
    assert all(p.page_count == 15 and p.kind == "pdf" for p in doc.pages)
    assert all(p.doc_id == doc.id and p.doc_name == doc.name for p in doc.pages)
    assert len({p.id for p in doc.pages}) == 15
    assert all(p.has_text and p.can_render for p in doc.pages)
    assert doc.pages[0].width == pytest.approx(595.56, abs=0.1)  # A4 portrait, in points
    assert doc.pages[0].height == pytest.approx(842.16, abs=0.1)
    assert doc.warnings == []


def test_pdf_page_14_text(synthetic_manual_docs: list[Document]) -> None:
    page = synthetic_manual_docs[0].pages[13]
    assert page.number == 14
    assert "F4" in page.text
    assert "Requirement ? dB" in page.text
    assert page.header == "Document: synthetic_manual.pdf, page 14 of 15"
    assert page.text_with_header().startswith(page.header + "\n\n")


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param(
            "poppler", marks=pytest.mark.skipif(not HAS_POPPLER, reason="pdftotext not installed")
        ),
        "pdfium",
    ],
)
def test_both_text_engines_read_the_drawings(engine: str, synthetic_manual_path: Path) -> None:
    doc = load_bytes("r.pdf", synthetic_manual_path.read_bytes(), Settings(text_engine=engine))
    assert len(doc.pages) == 15
    assert doc.warnings == []
    page_11 = doc.pages[10].text
    assert "Test-frame" in page_11 or "Steel" in page_11
    page_14 = doc.pages[13].text
    assert "F4" in page_14
    assert "Requirement ? dB" in page_14
    assert "NOISE RATING" in page_14


def test_pdfium_text_keeps_the_layout_in_rows(synthetic_manual_docs: list[Document]) -> None:
    lines = synthetic_manual_docs[0].pages[13].text.splitlines()
    row = next(line for line in lines if "NOISE RATING" in line)
    assert "Requirement ? dB" in row  # label and value stay on one line


def test_poppler_requested_but_missing_falls_back_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, synthetic_manual_path: Path
) -> None:
    monkeypatch.setattr(documents_module, "_poppler_available", lambda: False)
    doc = load_bytes("r.pdf", synthetic_manual_path.read_bytes(), Settings(text_engine="poppler"))
    assert any("pdfium" in w for w in doc.warnings)
    assert "F4" in doc.pages[13].text
    doc = load_bytes("r.pdf", synthetic_manual_path.read_bytes(), Settings(text_engine="auto"))
    assert doc.warnings == []


def test_poppler_failure_falls_back(
    monkeypatch: pytest.MonkeyPatch, synthetic_manual_path: Path
) -> None:
    monkeypatch.setattr(documents_module, "_poppler_available", lambda: True)
    monkeypatch.setattr(documents_module, "_pdf_text_poppler", lambda data, count: None)
    doc = load_bytes("r.pdf", synthetic_manual_path.read_bytes(), Settings(text_engine="auto"))
    assert "F4" in doc.pages[13].text


@pytest.mark.skipif(not HAS_POPPLER, reason="pdftotext not installed")
def test_poppler_on_a_broken_pdf_returns_none() -> None:
    assert documents_module._pdf_text_poppler(b"not a pdf", 1) is None


def test_poppler_errors_return_none(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    def fails(*args: object, **kwargs: object) -> object:
        raise subprocess.TimeoutExpired("pdftotext", 180)

    monkeypatch.setattr(documents_module.subprocess, "run", fails)
    assert documents_module._pdf_text_poppler(b"%PDF", 1) is None

    def too_few_pages(*args: object, **kwargs: object) -> object:
        return subprocess.CompletedProcess(args, 0, stdout=b"one page only\f", stderr=b"")

    monkeypatch.setattr(documents_module.subprocess, "run", too_few_pages)
    assert documents_module._pdf_text_poppler(b"%PDF", 3) is None


def test_render_pdf_page(synthetic_manual_docs: list[Document]) -> None:
    doc = synthetic_manual_docs[0]
    data = render_page(doc, doc.pages[13])
    assert data.startswith(b"\x89PNG")
    width, height = image_size(data)
    assert max(width, height) <= JEV_MAX_IMAGE_SIDE
    assert (width, height) == pytest.approx((827, 1170), abs=2)  # A4 at 100 dpi


def test_render_is_capped_at_jev_limit(synthetic_manual_docs: list[Document]) -> None:
    doc = synthetic_manual_docs[0]
    data = render_page(doc, doc.pages[0], dpi=300, max_side=5000)
    assert max(image_size(data)) == JEV_MAX_IMAGE_SIDE
    small = render_page(doc, doc.pages[0], dpi=100, max_side=400)
    assert max(image_size(small)) == 400


def test_render_jpeg(synthetic_manual_docs: list[Document]) -> None:
    doc = synthetic_manual_docs[0]
    data = render_page(doc, doc.pages[0], fmt="jpeg", dpi=50)
    assert image_format(data) == "JPEG"


def test_document_ids_depend_on_name_and_content(synthetic_manual_path: Path) -> None:
    data = synthetic_manual_path.read_bytes()
    settings = Settings(text_engine="pdfium")
    a = load_bytes("a.pdf", data, settings)
    assert load_bytes("a.pdf", data, settings).id == a.id
    assert load_bytes("b.pdf", data, settings).id != a.id
    assert a.pages[0].id == f"{a.id}-1"


@pytest.mark.parametrize("data", [b"", b"not a pdf at all", b"%PDF-1.7\n garbage"])
def test_corrupt_pdf_is_a_document_error(data: bytes) -> None:
    with pytest.raises(DocumentError, match=r"broken\.pdf"):
        load_bytes("broken.pdf", data, Settings())


def test_pdf_without_text_layer_gets_a_warning() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(buffer, "PDF")  # an image-only PDF
    doc = load_bytes("scan.pdf", buffer.getvalue(), Settings(text_engine="pdfium"))
    assert len(doc.pages) == 1
    assert not doc.pages[0].has_text
    assert any("No text layer" in w for w in doc.warnings)
    assert render_page(doc, doc.pages[0]).startswith(b"\x89PNG")


def pdf_bytes(objects: list[bytes]) -> bytes:
    """A hand-made PDF from raw object bodies (object 1 is the catalog)."""
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    out.write(b"".join(b"%010d 00000 n \n" % offset for offset in offsets))
    out.write(
        b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    )
    return out.getvalue()


CATALOG = b"<</Type/Catalog/Pages 2 0 R>>"
PAGE = b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 100 100]>>"
MALFORMED_PDFS = {
    "kid is not a page": pdf_bytes(
        [CATALOG, b"<</Type/Pages/Kids[3 0 R 4 0 R]/Count 2>>", PAGE, b"(not a page)"]
    ),
    "count too high": pdf_bytes([CATALOG, b"<</Type/Pages/Kids[3 0 R]/Count 3>>", PAGE]),
    "missing kid": pdf_bytes([CATALOG, b"<</Type/Pages/Kids[3 0 R 9 0 R]/Count 2>>", PAGE]),
}


def blank_pdf(width: float, height: float, pages: int = 1) -> bytes:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument.new()
    for _ in range(pages):
        pdf.new_page(width, height)
    buffer = io.BytesIO()
    pdf.save(buffer)
    pdf.close()
    return buffer.getvalue()


@pytest.mark.parametrize("engine", ["pdfium", "auto"])
@pytest.mark.parametrize("case", sorted(MALFORMED_PDFS))
def test_malformed_pdf_page_is_a_document_error(case: str, engine: str) -> None:
    with pytest.raises(DocumentError, match=r"bad\.pdf: not a readable PDF"):
        load_bytes("bad.pdf", MALFORMED_PDFS[case], Settings(text_engine=engine))


def test_malformed_pdf_is_a_warning_next_to_good_files() -> None:
    docs = load_many(
        [
            ("bad.pdf", MALFORMED_PDFS["kid is not a page"], None),
            ("notes.txt", b"hello " * 20, None),
        ],
        Settings(text_engine="pdfium"),
    )
    assert [d.name for d in docs] == ["notes.txt"]
    assert any("bad.pdf" in w for w in docs[0].warnings)


def test_huge_pdf_page_is_rendered_straight_at_the_size_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pypdfium2 as pdfium

    doc = load_bytes("big.pdf", blank_pdf(14400, 7200), Settings(text_engine="pdfium"))
    scales: list[float] = []
    real_render = pdfium.PdfPage.render

    def spy(self: pdfium.PdfPage, *args: object, **kwargs: object) -> object:
        scales.append(float(kwargs["scale"]))  # type: ignore[arg-type]
        return real_render(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pdfium.PdfPage, "render", spy)
    assert image_size(render_page(doc, doc.pages[0], dpi=110)) == (JEV_MAX_IMAGE_SIDE, 784)
    assert image_size(render_page(doc, doc.pages[0], dpi=48, max_side=420)) == (420, 210)
    # the bitmap itself never exceeds max_side (14400 pt at 110 dpi would be 22000 px)
    assert scales == pytest.approx([JEV_MAX_IMAGE_SIDE / 14400, 420 / 14400])


def test_small_pdf_page_keeps_its_dpi(synthetic_manual_docs: list[Document]) -> None:
    doc = synthetic_manual_docs[0]
    assert image_size(render_page(doc, doc.pages[0], dpi=36)) == pytest.approx((298, 421), abs=2)


def test_pdf_render_errors_are_document_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import pypdfium2 as pdfium

    doc = load_bytes("a.pdf", blank_pdf(200, 100), Settings(text_engine="pdfium"))

    def fails(*args: object, **kwargs: object) -> object:
        raise pdfium.PdfiumError("Failed to fill bitmap rectangle")

    monkeypatch.setattr(pdfium.PdfPage, "render", fails)
    with pytest.raises(DocumentError, match=r"a\.pdf, page 1: could not be rendered"):
        render_page(doc, doc.pages[0])
    broken = Document(id=doc.id, name=doc.name, kind="pdf", data=b"garbage", pages=doc.pages)
    with pytest.raises(DocumentError, match="could not be rendered"):
        render_page(broken, broken.pages[0])


def test_pdf_page_count_is_checked_before_text_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_run(*args: object) -> object:
        raise AssertionError("text extracted although the file has too many pages")

    monkeypatch.setattr(documents_module, "_pdf_page_text_pdfium", must_not_run)
    monkeypatch.setattr(documents_module, "_pdf_text_poppler", must_not_run)
    data = blank_pdf(100, 100, pages=6)
    with pytest.raises(DocumentError, match="6 pages, more than the 5 allowed"):
        load_bytes("many.pdf", data, Settings(), max_pages=5)
    with pytest.raises(DocumentError, match="More than 5 pages in total"):
        load_many([("many.pdf", data, None)], Settings(), Limits(max_pages=5))
    # the budget is what is left after the files before
    with pytest.raises(DocumentError, match="More than 6 pages in total"):
        load_many(
            [("a.txt", b"x", None), ("many.pdf", data, None)], Settings(), Limits(max_pages=6)
        )


# -- images ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "fmt"),
    [
        ("photo.png", "PNG"),
        ("photo.jpg", "JPEG"),
        ("photo.JPEG", "JPEG"),
        ("photo.webp", "WEBP"),
        ("photo.bmp", "BMP"),
        ("photo.gif", "GIF"),
    ],
)
def test_image_files_are_one_page_without_text(name: str, fmt: str) -> None:
    doc = load_bytes(name, png_bytes((320, 200), "navy", fmt), Settings())
    assert doc.kind == "image"
    assert len(doc.pages) == 1
    page = doc.pages[0]
    assert (page.kind, page.text, page.has_text, page.can_render) == ("image", "", False, True)
    assert (page.width, page.height) == (320, 200)
    rendered = render_page(doc, page)
    assert image_size(rendered) == (320, 200)
    assert image_format(rendered) == "PNG"


def test_multi_frame_tiff_has_one_page_per_frame(tmp_path: Path) -> None:
    colors = ["red", "green", "blue"]
    frames = [Image.new("RGB", (64, 48), c) for c in colors]
    path = tmp_path / "scan.tiff"
    frames[0].save(path, save_all=True, append_images=frames[1:])
    doc = load_bytes(path.name, path.read_bytes(), Settings())
    assert [p.number for p in doc.pages] == [1, 2, 3]
    assert all(p.page_count == 3 for p in doc.pages)
    for page, color in zip(doc.pages, colors, strict=True):
        with Image.open(io.BytesIO(render_page(doc, page))) as image:
            assert image.convert("RGB").getpixel((10, 10)) == Image.new(
                "RGB", (1, 1), color
            ).getpixel((0, 0))


def test_large_image_is_downscaled_when_rendered() -> None:
    doc = load_bytes("wide.png", png_bytes((4000, 1000)), Settings())
    width, height = image_size(render_page(doc, doc.pages[0]))
    assert width == JEV_MAX_IMAGE_SIDE
    assert height == pytest.approx(392, abs=1)


@pytest.mark.parametrize("mode", ["RGBA", "P", "L", "LA", "CMYK"])
def test_unusual_image_modes_render_as_rgb(mode: str) -> None:
    buffer = io.BytesIO()
    fmt = "JPEG" if mode == "CMYK" else "PNG"
    Image.new(mode, (40, 30)).save(buffer, fmt)
    name = "img.jpg" if fmt == "JPEG" else "img.png"
    doc = load_bytes(name, buffer.getvalue(), Settings())
    with Image.open(io.BytesIO(render_page(doc, doc.pages[0]))) as image:
        assert image.mode == "RGB"


def test_corrupt_image_is_a_document_error() -> None:
    with pytest.raises(DocumentError, match=r"photo\.png"):
        load_bytes("photo.png", b"\x89PNG but not really", Settings())


def noise_png(size: tuple[int, int] = (400, 400)) -> bytes:
    import random

    rng = random.Random(1)
    image = Image.frombytes(
        "RGB", size, bytes(rng.randrange(256) for _ in range(size[0] * size[1] * 3))
    )
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def test_truncated_image_is_a_warning_at_load() -> None:
    truncated = noise_png()[:5000]
    with pytest.raises(DocumentError, match=r"scan\.png: not a readable image"):
        load_bytes("scan.png", truncated, Settings())
    docs = load_many([("ok.txt", b"fine", None), ("scan.png", truncated, None)], Settings())
    assert [d.name for d in docs] == ["ok.txt"]
    assert any("scan.png" in w for w in docs[0].warnings)


def test_image_render_errors_are_document_errors() -> None:
    doc = load_bytes("scan.png", noise_png(), Settings())
    broken = Document(id=doc.id, name=doc.name, kind="image", data=doc.data[:5000], pages=doc.pages)
    with pytest.raises(DocumentError, match=r"scan\.png, page 1: could not be rendered"):
        render_page(broken, broken.pages[0])
    with pytest.raises(DocumentError, match="must be positive"):
        render_page(doc, doc.pages[0], dpi=0)


def test_huge_image_is_refused_at_load() -> None:
    buffer = io.BytesIO()
    Image.new("1", (6400, 6400), 1).save(buffer, "PNG")  # 41 megapixels, a few KB
    with pytest.raises(DocumentError, match=r"bomb\.png: the image is too large"):
        load_bytes("bomb.png", buffer.getvalue(), Settings())


def test_image_pixel_limit_applies_per_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(documents_module, "MAX_IMAGE_PIXELS", 5000)
    path = tmp_path / "scan.tiff"
    small, big = Image.new("RGB", (50, 50)), Image.new("RGB", (100, 100))
    small.save(path, save_all=True, append_images=[big])
    with pytest.raises(DocumentError, match="100x100 pixels"):
        load_bytes(path.name, path.read_bytes(), Settings())


def test_image_frame_count_is_checked_before_decoding(tmp_path: Path) -> None:
    path = tmp_path / "anim.gif"
    frames = [Image.new("RGB", (8, 8), (40 * i, 0, 0)) for i in range(6)]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    with pytest.raises(DocumentError, match="More than 5 pages in total"):
        load_many([(path.name, path.read_bytes(), None)], Settings(), Limits(max_pages=5))
    assert len(load_bytes(path.name, path.read_bytes(), Settings(), max_pages=6).pages) == 6


def test_frames_are_decoded_at_load_only_up_to_a_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from PIL import TiffImagePlugin

    path = tmp_path / "scan.tiff"
    frames = [Image.new("RGB", (40 + 10 * i, 30), "white") for i in range(3)]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    decoded: list[tuple[int, int]] = []
    real_load = TiffImagePlugin.TiffImageFile.load

    def load(self: TiffImagePlugin.TiffImageFile) -> object:
        if self.tile:  # there is pixel data left to decode
            decoded.append(self.size)
        return real_load(self)

    monkeypatch.setattr(TiffImagePlugin.TiffImageFile, "load", load)
    assert len(load_bytes(path.name, path.read_bytes(), Settings()).pages) == 3
    assert decoded == [(40, 30), (50, 30), (60, 30)]
    decoded.clear()
    monkeypatch.setattr(documents_module, "MAX_LOAD_DECODE_PIXELS", 1)
    doc = load_bytes(path.name, path.read_bytes(), Settings())
    assert decoded == [(40, 30)]  # the first frame only; the rest are checked when rendered
    assert [(p.width, p.height) for p in doc.pages] == [(40, 30), (50, 30), (60, 30)]


def test_gif_frames_past_the_decode_budget_are_not_reached_at_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from PIL import GifImagePlugin

    path = tmp_path / "anim.gif"
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
    frames = [Image.new("RGB", (30, 20), c) for c in colors]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    monkeypatch.setattr(documents_module, "MAX_LOAD_DECODE_PIXELS", 1)
    sought: list[int] = []
    real_seek = GifImagePlugin.GifImageFile.seek

    def seek(self: GifImagePlugin.GifImageFile, frame: int) -> None:
        sought.append(frame)
        real_seek(self, frame)

    monkeypatch.setattr(GifImagePlugin.GifImageFile, "seek", seek)
    doc = load_bytes(path.name, path.read_bytes(), Settings())
    # reaching frame N of a GIF decodes every frame before it, and all share one canvas
    assert max(sought) == 0
    assert [(p.width, p.height) for p in doc.pages] == [(30, 20)] * 5
    with Image.open(io.BytesIO(render_page(doc, doc.pages[4]))) as out:
        assert out.convert("RGB").getpixel((5, 5)) == (0, 255, 255)


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_render_makes_no_full_size_copy(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.BytesIO()
    Image.new(mode, (3000, 2000), "white").save(buffer, "PNG")
    doc = load_bytes("big.png", buffer.getvalue(), Settings())
    copies: list[tuple[int, int]] = []
    real_copy = Image.Image.copy

    def copy(self: Image.Image) -> Image.Image:
        copies.append(self.size)
        return real_copy(self)

    monkeypatch.setattr(Image.Image, "copy", copy)
    assert image_size(render_page(doc, doc.pages[0])) == (JEV_MAX_IMAGE_SIDE, 1045)
    assert (3000, 2000) not in copies  # each copy of a 40-megapixel frame is 120-160 MB


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_transparent_background_renders_white(mode: str) -> None:
    image = Image.new(mode, (400, 200), (0, 0, 0, 0) if mode == "RGBA" else (0, 0))
    image.paste((0, 0, 0, 255) if mode == "RGBA" else (0, 255), (50, 50, 150, 150))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    doc = load_bytes("plan.png", buffer.getvalue(), Settings())
    with Image.open(io.BytesIO(render_page(doc, doc.pages[0]))) as out:
        assert out.mode == "RGB"
        assert out.getpixel((10, 10)) == (255, 255, 255)
        assert out.getpixel((100, 100)) == (0, 0, 0)


def test_palette_transparency_renders_white() -> None:
    image = Image.new("P", (40, 30), 0)
    image.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    image.paste(1, (10, 10, 20, 20))
    buffer = io.BytesIO()
    image.save(buffer, "GIF", transparency=0)
    doc = load_bytes("icon.gif", buffer.getvalue(), Settings())
    with Image.open(io.BytesIO(render_page(doc, doc.pages[0]))) as out:
        assert out.convert("RGB").getpixel((2, 2)) == (255, 255, 255)
        assert out.convert("RGB").getpixel((15, 15)) == (255, 0, 0)


def test_16_bit_greyscale_is_scaled_not_clipped(tmp_path: Path) -> None:
    import array

    width, height = 40, 20
    values = array.array("H", [65535] * (width * height))  # white paper
    for x in range(10, 20):
        values[5 * width + x] = 5000  # dark-grey ink, about 8 % brightness
    image = Image.frombytes("I;16", (width, height), values.tobytes())
    for name in ("scan.png", "scan.tiff"):
        buffer = io.BytesIO()
        image.save(buffer, "PNG" if name.endswith("png") else "TIFF")
        doc = load_bytes(name, buffer.getvalue(), Settings())
        with Image.open(io.BytesIO(render_page(doc, doc.pages[0]))) as out:
            assert out.getpixel((0, 0)) == (255, 255, 255)
            assert out.getpixel((15, 5)) == pytest.approx((19, 19, 19), abs=1)


def test_32_bit_and_float_greyscale_are_scaled() -> None:
    to_rgb = documents_module._to_rgb
    wide = Image.new("I", (4, 4), 65535)
    wide.putpixel((0, 0), 0)
    assert to_rgb(wide).getpixel((1, 1)) == (255, 255, 255)
    assert to_rgb(wide).getpixel((0, 0)) == (0, 0, 0)
    narrow = Image.new("I", (4, 4), 200)  # already in 8-bit range: left alone
    assert to_rgb(narrow).getpixel((0, 0)) == (200, 200, 200)
    unit = Image.new("F", (4, 4), 0.5)  # 0..1 floats
    assert to_rgb(unit).getpixel((0, 0)) == pytest.approx((127, 127, 127), abs=1)


def test_exif_orientation_is_applied() -> None:
    from PIL import ExifTags

    image = Image.new("RGB", (400, 300), "white")
    image.paste((255, 0, 0), (0, 0, 100, 300))  # red band on the stored left edge
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6  # viewers turn it 90 degrees clockwise
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif, quality=95)
    doc = load_bytes("photo.jpg", buffer.getvalue(), Settings())
    page = doc.pages[0]
    assert (page.width, page.height) == (300, 400)
    with Image.open(io.BytesIO(render_page(doc, page))) as out:
        assert out.size == (300, 400)
        red, green, blue = out.getpixel((150, 20))  # the band is now along the top
        assert red > 200 and green < 60 and blue < 60


def test_image_files_honour_dpi() -> None:
    doc = load_bytes("photo.png", png_bytes((3000, 2000)), Settings())
    page = doc.pages[0]
    assert image_size(render_page(doc, page)) == (JEV_MAX_IMAGE_SIDE, 1045)
    assert image_size(render_page(doc, page, dpi=60)) == (941, 627)
    assert image_size(render_page(doc, page, dpi=110)) == (JEV_MAX_IMAGE_SIDE, 1045)
    assert image_size(render_page(doc, page, dpi=48, max_side=420)) == (420, 280)
    small = load_bytes("small.png", png_bytes((320, 200)), Settings())
    assert image_size(render_page(small, small.pages[0], dpi=60)) == (320, 200)


def test_large_jpeg_is_decoded_at_reduced_size() -> None:
    doc = load_bytes("photo.jpg", png_bytes((4000, 3000), "navy", "JPEG"), Settings())
    assert image_size(render_page(doc, doc.pages[0])) == (JEV_MAX_IMAGE_SIDE, 1176)


# -- text -----------------------------------------------------------------------


def test_short_text_file_is_one_page() -> None:
    doc = load_bytes("notes.md", b"# Notes\n\nThe F1 wall is non-load-bearing.", Settings())
    assert doc.kind == "text"
    assert len(doc.pages) == 1
    page = doc.pages[0]
    assert page.kind == "text"
    assert not page.can_render
    assert "F1" in page.text


def test_long_text_is_split_into_pages_at_paragraphs() -> None:
    paragraphs = [f"Paragraph {i}: " + "word " * 120 for i in range(40)]
    doc = load_bytes("long.txt", "\n\n".join(paragraphs).encode(), Settings())
    assert len(doc.pages) > 5
    assert all(len(p.text) <= TEXT_CHUNK_CHARS for p in doc.pages)
    assert all(p.page_count == len(doc.pages) for p in doc.pages)
    # nothing is lost, and no paragraph is cut in two
    joined = "\n\n".join(p.text for p in doc.pages)
    assert joined == "\n\n".join(paragraphs)
    for p in doc.pages:
        assert p.text.startswith("Paragraph ")


def test_single_huge_paragraph_is_cut_into_pages() -> None:
    text = "x" * (TEXT_CHUNK_CHARS * 2 + 300)
    doc = load_bytes("huge.txt", text.encode(), Settings())
    assert [len(p.text) for p in doc.pages] == [TEXT_CHUNK_CHARS, TEXT_CHUNK_CHARS, 300]
    assert "".join(p.text for p in doc.pages) == text


def test_huge_paragraph_between_normal_ones() -> None:
    text = "intro\n\n" + "y" * (TEXT_CHUNK_CHARS + 210) + "\n\noutro"
    chunks = documents_module._chunk_text(text)
    assert chunks[0] == "intro"
    assert chunks[1] == "y" * TEXT_CHUNK_CHARS
    assert chunks[2] == "y" * 210 + "\n\noutro"
    assert all(len(c) <= TEXT_CHUNK_CHARS for c in chunks)


def test_short_last_chunk_is_joined_to_the_one_before() -> None:
    long = "Lorem ipsum dolor sit amet. " * 125  # one paragraph, 3500 characters
    text = long + "\n\nFire class Test40."
    doc = load_bytes("spec.txt", text.encode(), Settings())
    assert len(doc.pages) == 1
    assert doc.pages[0].text == text
    # the rest of a cut paragraph is joined back without a paragraph break
    cut = "z" * (TEXT_CHUNK_CHARS + 50)
    assert documents_module._chunk_text(cut) == [cut]
    # a long enough last chunk stays a page of its own
    assert len(documents_module._chunk_text(long + "\n\n" + "w" * 200)) == 2


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-8-sig", "utf-32"])
def test_text_with_a_byte_order_mark_is_decoded(encoding: str) -> None:
    text = "Room 101: fire class Test40, noise rating R'w 47 dB. Äänieristys ✓"
    bom = {"utf-16-le": b"\xff\xfe", "utf-16-be": b"\xfe\xff"}.get(encoding, b"")
    doc = load_bytes("schedule.csv", bom + text.encode(encoding), Settings())
    assert doc.pages[0].text == text


def test_windows_line_endings_and_bad_bytes() -> None:
    data = b"first paragraph\r\n\r\nsecond \xff paragraph"
    doc = load_bytes("win.txt", data, Settings())
    assert doc.pages[0].text == "first paragraph\n\nsecond � paragraph"


def test_utf8_without_bom_still_works() -> None:
    assert load_bytes("a.txt", "Äänieristys".encode(), Settings()).pages[0].text == "Äänieristys"


def test_empty_text_file_has_one_empty_page() -> None:
    doc = load_bytes("empty.txt", b"", Settings())
    assert len(doc.pages) == 1
    assert doc.pages[0].text == ""
    assert not doc.pages[0].has_text


def test_has_text_threshold() -> None:
    short = load_bytes("a.txt", b"x" * (MIN_TEXT_CHARS - 1), Settings()).pages[0]
    enough = load_bytes("b.txt", b"x" * MIN_TEXT_CHARS, Settings()).pages[0]
    assert not short.has_text
    assert enough.has_text


def test_text_pages_cannot_be_rendered() -> None:
    doc = load_bytes("a.txt", b"some text", Settings())
    with pytest.raises(DocumentError, match="text file"):
        render_page(doc, doc.pages[0])


@pytest.mark.parametrize("name", ["report.docx", "archive.zip", "noextension", "data.xlsx"])
def test_unsupported_types_are_document_errors(name: str) -> None:
    with pytest.raises(DocumentError, match="unsupported file type"):
        load_bytes(name, b"whatever", Settings())


@pytest.mark.parametrize("name", ["data.csv", "data.json", "server.log", "README.rst", "NOTES.TXT"])
def test_text_like_extensions_are_supported(name: str) -> None:
    assert load_bytes(name, b'{"a": 1}', Settings()).kind == "text"


# -- folders and limits ---------------------------------------------------------


def make_folder(root: Path) -> Path:
    (root / "sub").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "a.txt").write_text("Alpha document. " * 5)
    (root / "sub" / "b.md").write_text("Beta document. " * 5)
    (root / "sub" / "c.png").write_bytes(png_bytes())
    (root / ".hidden.txt").write_text("secret")
    (root / ".git" / "config.txt").write_text("git internals")
    (root / "ignored.docx").write_bytes(b"not supported")
    return root


def test_load_path_folder_recursive_skipping_hidden_and_unsupported(tmp_path: Path) -> None:
    root = make_folder(tmp_path / "docs")
    docs = load_path(root, Settings())
    assert sorted(d.name for d in docs) == ["a.txt", "sub/b.md", "sub/c.png"]
    assert all(d.path is not None and d.path.is_file() for d in docs)
    assert all(d.warnings == [] for d in docs)


def test_load_path_single_file(tmp_path: Path) -> None:
    root = make_folder(tmp_path / "docs")
    docs = load_path(root / "sub" / "b.md", Settings())
    assert [d.name for d in docs] == ["b.md"]


def test_load_path_hidden_file_given_directly_is_loaded(tmp_path: Path) -> None:
    root = make_folder(tmp_path / "docs")
    assert [d.name for d in load_path(root / ".hidden.txt", Settings())] == [".hidden.txt"]


def test_load_path_in_hidden_parent_folder_still_works(tmp_path: Path) -> None:
    root = make_folder(tmp_path / ".cache" / "docs")
    assert len(load_path(root, Settings())) == 3


def test_load_path_expands_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_folder(tmp_path / "docs")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert len(load_path("~/docs", Settings())) == 3


def test_missing_path_is_a_document_error(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match="does not exist"):
        load_path(tmp_path / "nope", Settings())


def test_unsupported_single_file_is_a_document_error(tmp_path: Path) -> None:
    path = tmp_path / "report.docx"
    path.write_bytes(b"x")
    with pytest.raises(DocumentError, match="No supported files"):
        load_path(path, Settings())


def test_folder_without_supported_files_is_a_document_error(tmp_path: Path) -> None:
    (tmp_path / "x.docx").write_bytes(b"x")
    (tmp_path / ".hidden.txt").write_text("x")
    with pytest.raises(DocumentError, match="No supported files"):
        load_path(tmp_path, Settings())


def test_unreadable_files_become_warnings(tmp_path: Path) -> None:
    (tmp_path / "good.txt").write_text("fine")
    (tmp_path / "bad.pdf").write_bytes(b"garbage")
    (tmp_path / "bad.png").write_bytes(b"garbage")
    docs = load_path(tmp_path, Settings())
    assert [d.name for d in docs] == ["good.txt"]
    warnings = docs[0].warnings
    assert any("bad.pdf" in w for w in warnings)
    assert any("bad.png" in w for w in warnings)


def test_file_that_cannot_be_read_becomes_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes.txt").write_text("fine")
    (tmp_path / "locked.txt").write_text("secret")
    real_read = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self.name == "locked.txt":
            raise PermissionError(13, "Permission denied", str(self))
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    docs = load_path(tmp_path, Settings())
    assert [d.name for d in docs] == ["notes.txt"]
    assert "locked.txt: could not be read (Permission denied), skipped." in docs[0].warnings


def test_file_that_cannot_be_stated_becomes_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes.txt").write_text("fine")
    (tmp_path / "locked.txt").write_text("in a folder we may not search")
    real_stat = Path.stat

    def stat(self: Path, **kwargs: object) -> object:
        if self.name == "locked.txt":
            raise PermissionError(13, "Permission denied", str(self))
        return real_stat(self, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "stat", stat)
    docs = load_path(tmp_path, Settings())
    assert [d.name for d in docs] == ["notes.txt"]
    assert "locked.txt: could not be read (Permission denied), skipped." in docs[0].warnings


@pytest.mark.skipif(
    not hasattr(__import__("os"), "geteuid") or __import__("os").geteuid() == 0,
    reason="needs file permissions (not root)",
)
def test_chmod_000_file_is_skipped_with_a_warning(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("fine")
    locked = tmp_path / "unreadable.txt"
    locked.write_text("x")
    locked.chmod(0)
    try:
        docs = load_path(tmp_path, Settings())
    finally:
        locked.chmod(0o600)
    assert [d.name for d in docs] == ["notes.txt"]
    assert any("unreadable.txt: could not be read" in w for w in docs[0].warnings)
    locked.chmod(0)
    try:
        with pytest.raises(DocumentError, match=r"unreadable\.txt: could not be read"):
            load_path(locked, Settings())
    finally:
        locked.chmod(0o600)


def test_poppler_temp_copy_is_deleted(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    seen: list[Path] = []

    def run(args: list[str], **kwargs: object) -> object:
        path = Path(args[-2])
        assert path.read_bytes() == b"%PDF"
        seen.append(path)
        return subprocess.CompletedProcess(args, 0, stdout=b"page one\f", stderr=b"")

    monkeypatch.setattr(documents_module.subprocess, "run", run)
    assert documents_module._pdf_text_poppler(b"%PDF", 1) == ["page one"]
    assert len(seen) == 1
    assert not seen[0].exists() and not seen[0].parent.exists()


def test_all_files_unreadable_is_a_document_error(tmp_path: Path) -> None:
    (tmp_path / "bad.pdf").write_bytes(b"garbage")
    with pytest.raises(DocumentError, match="None of the files could be read"):
        load_path(tmp_path, Settings())


def test_max_files_limit(tmp_path: Path) -> None:
    for i in range(3):
        (tmp_path / f"{i}.txt").write_text("x")
    with pytest.raises(DocumentError, match="limit is 2"):
        load_path(tmp_path, Settings(), Limits(max_files=2))
    assert len(load_path(tmp_path, Settings(), Limits(max_files=3))) == 3


def test_max_file_bytes_skips_big_files_with_a_warning(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 5000)
    (tmp_path / "small.txt").write_text("small")
    docs = load_path(tmp_path, Settings(), Limits(max_file_bytes=1000))
    assert [d.name for d in docs] == ["small.txt"]
    assert any("big.txt" in w and "skipped" in w for w in docs[0].warnings)


def test_max_file_bytes_with_only_big_files(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 5000)
    with pytest.raises(DocumentError, match=r"big\.txt"):
        load_path(tmp_path, Settings(), Limits(max_file_bytes=1000))


def test_max_total_bytes_limit() -> None:
    items = [(f"{i}.txt", b"x" * 600, None) for i in range(3)]
    with pytest.raises(DocumentError, match="add up to more than"):
        load_many(items, Settings(), Limits(max_total_bytes=1000))


def test_max_pages_limit() -> None:
    text = ("p" * 3000 + "\n\n") * 5  # five pages
    with pytest.raises(DocumentError, match="More than 4 pages"):
        load_many([("t.txt", text.encode(), None)], Settings(), Limits(max_pages=4))


def test_load_many_sets_paths(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    docs = load_many([("a.txt", b"hello", path), ("b.txt", b"world", None)], Settings())
    assert [d.path for d in docs] == [path, None]


# -- collections ----------------------------------------------------------------


def test_collection_from_path(tmp_path: Path) -> None:
    root = make_folder(tmp_path / "docs")
    collection = Collection.from_path(root, Settings())
    assert collection.name == "docs"
    assert collection.source == str(root.resolve())
    assert len(collection.documents) == 3
    assert len(collection.pages) == 3
    assert collection.total_chars == sum(len(p.text) for p in collection.pages)
    assert len(collection.id) == 12


def test_collection_from_files() -> None:
    collection = Collection.from_files(
        [("a.txt", b"Alpha " * 20), ("b.png", png_bytes())], settings=Settings()
    )
    assert collection.name == "Uploaded files"
    assert collection.source == "upload"
    assert [p.kind for p in collection.pages] == ["text", "image"]


def test_collection_lookups(synthetic_manual: Collection) -> None:
    page = synthetic_manual.pages[13]
    assert synthetic_manual.page(page.id) is page
    assert synthetic_manual.document(page.doc_id) is synthetic_manual.documents[0]
    with pytest.raises(NotFoundError):
        synthetic_manual.page("nope-1")
    with pytest.raises(NotFoundError):
        synthetic_manual.document("nope")


def test_collection_keyword_index_covers_every_page(synthetic_manual: Collection) -> None:
    assert len(synthetic_manual.index.docs) == 15
    scores = synthetic_manual.index.scores("F4 equipment panel against AHU room")
    assert max(range(15), key=scores.__getitem__) == 13


def test_collection_image_cache(
    synthetic_manual: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = documents_module.render_page

    def counting(document: Document, page: object, **kwargs: object) -> bytes:
        calls.append(1)
        return real(document, page, **kwargs)  # type: ignore[arg-type]

    import jevkit.collection as collection_module

    monkeypatch.setattr(collection_module, "render_page", counting)
    page = synthetic_manual.pages[0]
    first = synthetic_manual.image(page, dpi=30)
    assert synthetic_manual.image(page, dpi=30) is first
    assert len(calls) == 1
    synthetic_manual.image(page, dpi=31)  # another resolution is another entry
    assert len(calls) == 2
    synthetic_manual._max_cached_images = 2
    synthetic_manual.image(
        synthetic_manual.pages[1], dpi=30
    )  # evicts the oldest (page 1 at 30 dpi)
    synthetic_manual.image(page, dpi=30)
    assert len(calls) == 4


def test_collection_image_renders_once_for_concurrent_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    import jevkit.collection as collection_module

    collection = Collection.from_files(
        [("a.png", png_bytes()), ("b.png", png_bytes())], settings=Settings()
    )
    calls: list[str] = []
    real = documents_module.render_page

    def slow(document: Document, page: object, **kwargs: object) -> bytes:
        calls.append(document.name)
        time.sleep(0.2)
        return real(document, page, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(collection_module, "render_page", slow)
    results: list[bytes] = []
    pages = [collection.pages[0]] * 6 + [collection.pages[1]] * 2
    threads = [
        threading.Thread(target=lambda p=p: results.append(collection.image(p))) for p in pages
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(calls) == ["a.png", "b.png"]
    assert len(results) == 8
    assert collection._renders == {}


def test_collection_image_failure_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    import jevkit.collection as collection_module

    collection = Collection.from_files([("a.png", png_bytes())], settings=Settings())
    page = collection.pages[0]

    def fails(*args: object, **kwargs: object) -> bytes:
        raise DocumentError("a.png, page 1: could not be rendered (boom).")

    monkeypatch.setattr(collection_module, "render_page", fails)
    with pytest.raises(DocumentError, match="boom"):
        collection.image(page)
    assert collection._renders == {}
    monkeypatch.setattr(collection_module, "render_page", documents_module.render_page)
    assert collection.image(page).startswith(b"\x89PNG")


async def test_collection_image_async(synthetic_manual: Collection) -> None:
    data = await synthetic_manual.image_async(synthetic_manual.pages[0], dpi=30)
    assert data.startswith(b"\x89PNG")


def test_collection_uses_settings_dpi(synthetic_manual_docs: list[Document]) -> None:
    collection = Collection(
        synthetic_manual_docs, name="x", source="x", settings=Settings(image_dpi=36)
    )
    width, height = image_size(collection.image(collection.pages[0]))
    assert (width, height) == pytest.approx((298, 421), abs=2)


def test_collection_summary(tmp_path: Path) -> None:
    (tmp_path / "good.txt").write_text("Alpha " * 20)
    (tmp_path / "bad.pdf").write_bytes(b"garbage")
    summary = Collection.from_path(tmp_path, Settings()).summary()
    assert summary["document_count"] == 1
    assert summary["page_count"] == 1
    assert any("bad.pdf" in w for w in summary["warnings"])
    page = summary["documents"][0]["pages"][0]
    assert page == {
        "id": page["id"],
        "number": 1,
        "has_text": True,
        "can_render": False,
        "chars": 120,
    }


def test_registry_evicts_oldest_and_reports_missing() -> None:
    registry = CollectionRegistry(max_collections=2)
    made = [
        registry.add(Collection.from_files([("a.txt", b"a")], settings=Settings()))
        for _ in range(3)
    ]
    assert [c.id for c in registry.list()] == [made[1].id, made[2].id]
    assert registry.get(made[2].id) is made[2]
    with pytest.raises(NotFoundError, match="no longer loaded"):
        registry.get(made[0].id)
    registry.remove(made[1].id)
    registry.remove("unknown")  # no error
    assert [c.id for c in registry.list()] == [made[2].id]
