from pathlib import Path

from conftest import (
    render_blocky_image,
    requires_model,
    requires_tesseract,
)
from PIL import Image

from scrub.ocr import has_visual_content


def test_blank_page_has_no_visual_content():
    assert not has_visual_content(Image.new("RGB", (300, 200), "white"))


def test_busy_page_has_visual_content():
    assert has_visual_content(render_blocky_image())


@requires_tesseract
@requires_model
def test_unreadable_content_triggers_low_text_warning(tmp_path: Path, capsys):
    from scrub.cli import main

    path = tmp_path / "scan.png"
    render_blocky_image().save(path)

    assert main([str(path)]) == 0
    captured = capsys.readouterr()
    # The warning lands on stderr and inside the per-file report.
    assert "could not reliably read" in captured.err
    assert "could not reliably read" in captured.out
    # And it still wrote an output rather than crashing.
    assert (tmp_path / "scan_safe.png").exists()


@requires_tesseract
@requires_model
def test_clean_blank_image_does_not_warn(tmp_path: Path, capsys):
    from scrub.cli import main

    path = tmp_path / "blank.png"
    Image.new("RGB", (300, 200), "white").save(path)

    assert main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "could not reliably read" not in captured.err
    assert "could not reliably read" not in captured.out
