from pathlib import Path

import pytest
from conftest import (
    PII_LINES,
    make_exif,
    render_text_image,
    requires_model,
    requires_tesseract,
)
from PIL import Image

from scrub.cli import main

pytestmark = [requires_tesseract, requires_model]


def test_end_to_end_single_image(pii_jpeg: Path, capsys):
    assert main([str(pii_jpeg)]) == 0

    out = capsys.readouterr().out
    assert "EXIF:Make" in out
    assert "GPS:GPSLatitude" in out
    assert "EMAIL_ADDRESS" in out
    assert "PHONE_NUMBER" in out

    safe = pii_jpeg.with_name("sample_safe.jpg")
    assert safe.exists()
    assert len(Image.open(safe).getexif()) == 0
    # Original untouched.
    assert len(Image.open(pii_jpeg).getexif()) > 0


def test_types_flag_limits_redactions(pii_jpeg: Path, capsys):
    assert main([str(pii_jpeg), "--types", "email"]) == 0
    out = capsys.readouterr().out
    assert "EMAIL_ADDRESS" in out
    assert "PHONE_NUMBER" not in out


def test_unknown_type_fails_fast(pii_jpeg: Path, capsys):
    assert main([str(pii_jpeg), "--types", "sock_color"]) == 1
    assert "unknown PII type" in capsys.readouterr().err


def test_folder_input(tmp_path: Path, capsys):
    for name in ("one.jpg", "two.jpg"):
        render_text_image(PII_LINES).save(tmp_path / name, exif=make_exif())

    assert main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "== one.jpg ==" in out
    assert "== two.jpg ==" in out
    assert (tmp_path / "one_safe.jpg").exists()
    assert (tmp_path / "two_safe.jpg").exists()


def test_review_decline_skips_write(pii_jpeg: Path, capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert main([str(pii_jpeg), "--review"]) == 0
    assert "not written (skipped)" in capsys.readouterr().out
    assert not pii_jpeg.with_name("sample_safe.jpg").exists()


def test_review_accept_writes(pii_jpeg: Path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert main([str(pii_jpeg), "--review"]) == 0
    assert pii_jpeg.with_name("sample_safe.jpg").exists()


def test_clean_image_reports_nothing(clean_png: Path, capsys):
    assert main([str(clean_png)]) == 0
    out = capsys.readouterr().out
    assert "none found" in out
    assert "no PII detected" in out


def test_missing_input_errors(tmp_path: Path, capsys):
    assert main([str(tmp_path / "ghost.png")]) == 1
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_help_and_version_exit_zero(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        main([flag])
    assert exc.value.code == 0
