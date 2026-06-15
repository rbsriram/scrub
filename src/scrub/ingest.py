"""Discover and load input documents (images or PDFs) into page images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS

# DPI to rasterize PDF pages at. 300 is the OCR sweet spot: it recovers small
# print (field labels, ID numbers) that 200 drops, at a tolerable file size.
PDF_RENDER_DPI = 300


class IngestError(Exception):
    """Raised when an input path cannot be used."""


@dataclass(frozen=True)
class Page:
    """One page to scrub: its pixels plus the 0-based page number.

    ``from_pdf`` marks pages rasterized out of a PDF; those carry no EXIF of
    their own (the document's metadata is reported separately, in
    :func:`load_pages`).
    """

    image: Image.Image
    index: int
    from_pdf: bool


def is_pdf(path: Path) -> bool:
    return path.suffix.lower() in PDF_EXTENSIONS


def collect_images(path: Path) -> list[Path]:
    """Return the list of input files to process for a file or folder input.

    Both images and PDFs are accepted. Folder inputs are scanned
    non-recursively and skip already-scrubbed ``*_safe.*`` outputs so
    re-running on the same folder is idempotent.
    """
    if not path.exists():
        raise IngestError(f"input path does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise IngestError(
                f"unsupported file type {path.suffix!r}; "
                f"supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        return [path]

    if path.is_dir():
        images = sorted(
            p
            for p in path.iterdir()
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
            and not p.stem.endswith("_safe")
        )
        if not images:
            raise IngestError(
                f"no supported images or PDFs found in folder: {path}"
            )
        return images

    raise IngestError(f"input path is neither a file nor a folder: {path}")


def load_image(path: Path) -> Image.Image:
    """Open an image and materialize its pixel data."""
    try:
        image = Image.open(path)
        image.load()
    except Exception as exc:  # Pillow raises a zoo of error types
        raise IngestError(f"cannot read image {path}: {exc}") from exc
    return image


def _rasterize_pdf(path: Path) -> tuple[list[Page], list[str]]:
    """Render every PDF page to an image and report dropped document metadata.

    Rasterizing is itself a privacy win: it flattens away the PDF's selectable
    text layer, embedded fonts, and document metadata, leaving only pixels for
    OCR to inspect.
    """
    try:
        import pymupdf  # PyMuPDF; optional dependency, imported lazily
    except ImportError as exc:  # pragma: no cover - exercised via env, not CI
        raise IngestError(
            "reading PDFs needs PyMuPDF. Install it with "
            "`pip install pymupdf` (or `pip install scrub-image[pdf]`)."
        ) from exc

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise IngestError(f"cannot read PDF {path}: {exc}") from exc

    try:
        dropped = [
            f"PDF:{key}"
            for key, value in (doc.metadata or {}).items()
            if value
        ]
        pages: list[Page] = []
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=PDF_RENDER_DPI)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pages.append(Page(image=image, index=i, from_pdf=True))
    finally:
        doc.close()

    if not pages:
        raise IngestError(f"PDF has no pages: {path}")
    return pages, dropped


def load_pages(path: Path) -> tuple[list[Page], list[str]]:
    """Load an input file into one or more page images.

    Returns the pages plus a list of document-level metadata fields that were
    dropped (only non-empty for PDFs; image EXIF is handled per page by the
    metadata module).
    """
    if is_pdf(path):
        return _rasterize_pdf(path)
    return [Page(image=load_image(path), index=0, from_pdf=False)], []


def output_path(path: Path) -> Path:
    """Return the ``<name>_safe.<ext>`` path next to the input."""
    return path.with_name(f"{path.stem}_safe{path.suffix}")
