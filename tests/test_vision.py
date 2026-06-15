from pathlib import Path

from conftest import (
    render_text_image,
    requires_cv2,
    requires_model,
    requires_tesseract,
)
from PIL import Image

from scrub import vision
from scrub.ocr import extract_text
from scrub.redact import redact_regions
from scrub.report import PageReport, ScrubReport, format_report
from scrub.vision import deskew


def test_redact_regions_blacks_pixels_and_records():
    img = Image.new("RGB", (100, 100), "white")
    red = redact_regions(img, "FACE", [(10, 10, 40, 40)])
    assert red.detection.entity_type == "FACE"
    assert red.detection.text == ""  # visual, no char span
    assert img.getpixel((25, 25)) == (0, 0, 0)
    assert img.getpixel((90, 90)) == (255, 255, 255)


def test_report_renders_visual_redaction():
    img = Image.new("RGB", (50, 50), "white")
    page = PageReport(index=0, redactions=[redact_regions(img, "QR_BARCODE", [(1, 1, 9, 9)])])
    report = ScrubReport(source=Path("x.png"), output=Path("x_safe.png"), pages=[page])
    out = format_report(report)
    assert "QR_BARCODE  (1 box(es))" in out
    assert "''" not in out  # no empty masked text shown


@requires_cv2
def test_vision_available_and_blank_image_finds_nothing():
    assert vision.available()
    blank = Image.new("RGB", (300, 300), "white")
    assert vision.detect_faces(blank) == []
    assert vision.detect_codes(blank) == []


def test_fine_skew_finds_correction_angle():
    base = render_text_image(["Hello World Foo Bar Baz"], size=(900, 200))
    assert abs(vision._fine_skew(base)) < 1.5  # straight is near zero
    tilted = base.rotate(-7, expand=True, fillcolor="white")
    assert vision._fine_skew(tilted) > 4  # needs a positive rotation to fix


@requires_cv2
@requires_tesseract
def test_deskew_recovers_tilted_text():
    base = render_text_image(["Name RAVI KUMAR", "Address 12 MAIN ROAD"], size=(900, 300))
    straight = len(extract_text(base).words)
    tilted = base.rotate(11, expand=True, fillcolor="white")
    assert len(extract_text(deskew(tilted)).words) >= straight - 1  # recovered
    assert len(extract_text(deskew(base)).words) >= straight - 1  # no-op on straight


@requires_tesseract
@requires_model
def test_cli_accepts_no_faces_no_codes(pii_jpeg: Path):
    from scrub.cli import main

    assert main([str(pii_jpeg), "--no-faces", "--no-codes"]) == 0
    assert pii_jpeg.with_name("sample_safe.jpg").exists()
