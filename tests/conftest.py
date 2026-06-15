"""Shared fixtures: synthetic images with known PII text and metadata."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont


def _has_tesseract() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _has_model() -> bool:
    import spacy.util

    return spacy.util.is_package("en_core_web_sm")


def _has_pymupdf() -> bool:
    try:
        import pymupdf  # noqa: F401

        return True
    except ImportError:
        return False


def _has_cv2() -> bool:
    try:
        import cv2  # noqa: F401

        return True
    except ImportError:
        return False


requires_tesseract = pytest.mark.skipif(
    not _has_tesseract(), reason="tesseract binary not installed"
)
requires_model = pytest.mark.skipif(
    not _has_model(), reason="spaCy model en_core_web_sm not installed"
)
requires_pymupdf = pytest.mark.skipif(
    not _has_pymupdf(), reason="PyMuPDF not installed"
)
requires_cv2 = pytest.mark.skipif(
    not _has_cv2(), reason="OpenCV (vision extra) not installed"
)


@pytest.fixture(autouse=True)
def isolated_recognizer_store(tmp_path, monkeypatch):
    """Point learned-recognizer storage at a temp file so tests never read or
    write the real user config, and each test starts with none learned."""
    monkeypatch.setenv(
        "SCRUB_RECOGNIZERS_PATH", str(tmp_path / "recognizers.json")
    )
    from scrub.detect import build_analyzer

    build_analyzer.cache_clear()
    yield
    build_analyzer.cache_clear()


def render_text_image(lines: list[str], size=(900, 300)) -> Image.Image:
    """White canvas with the given lines in a large, OCR-friendly font."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=28)
    y = 40
    for line in lines:
        draw.text((30, y), line, fill="black", font=font)
        y += 60
    return image


def render_blocky_image(size=(700, 500)) -> Image.Image:
    """A high-contrast image with shapes but no readable text.

    Used to exercise the low-text warning: lots of pixel variation (so it
    isn't treated as blank) yet nothing for OCR to read.
    """
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for i in range(6):
        x = 30 + i * 100
        draw.rectangle([x, 60, x + 70, 260], fill=(20 + i * 30, 20, 20))
        draw.ellipse([x, 300, x + 70, 440], fill=(10, 10, 20 + i * 30))
    return image


def make_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a text PDF, one element of ``pages`` per page, and return path."""
    import pymupdf

    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        page.insert_text((72, 72), "\n".join(lines), fontsize=18)
    doc.save(path)
    doc.close()
    return path


def make_exif() -> Image.Exif:
    """EXIF block with camera fields and a GPS sub-IFD."""
    exif = Image.Exif()
    exif[0x010F] = "TestCam"  # Make
    exif[0x0110] = "Model X"  # Model
    exif[0x8825] = {  # GPSInfo sub-IFD
        1: "N",
        2: (40.0, 44.0, 30.0),  # GPSLatitude
        3: "W",
        4: (73.0, 59.0, 0.0),  # GPSLongitude
    }
    return exif


PII_LINES = [
    "Contact: John Smith",
    "Email: john.smith@example.com",
    "Phone: 212-555-0198",
    "Card: 4111 1111 1111 1111",
]


@pytest.fixture
def pii_jpeg(tmp_path: Path) -> Path:
    """JPEG containing PII text plus EXIF/GPS metadata."""
    path = tmp_path / "sample.jpg"
    render_text_image(PII_LINES).save(path, exif=make_exif(), quality=95)
    return path


@pytest.fixture
def clean_png(tmp_path: Path) -> Path:
    """PNG with no text and no metadata."""
    path = tmp_path / "clean.png"
    Image.new("RGB", (200, 100), "white").save(path)
    return path
