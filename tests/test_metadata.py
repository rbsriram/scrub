from pathlib import Path

from PIL import Image, PngImagePlugin

from scrub.metadata import list_metadata_fields, strip_metadata


def test_lists_exif_and_gps_fields(pii_jpeg: Path):
    fields = list_metadata_fields(Image.open(pii_jpeg))
    assert "EXIF:Make" in fields
    assert "EXIF:Model" in fields
    assert "GPS:GPSLatitude" in fields
    assert "GPS:GPSLongitude" in fields


def test_lists_png_text_chunks(tmp_path: Path):
    path = tmp_path / "annotated.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("Author", "Jane Doe")
    info.add_text("Location", "40.7,-74.0")
    Image.new("RGB", (10, 10)).save(path, pnginfo=info)

    fields = list_metadata_fields(Image.open(path))
    assert any("Author" in f for f in fields)
    assert any("Location" in f for f in fields)


def test_no_metadata_reports_empty(clean_png: Path):
    assert list_metadata_fields(Image.open(clean_png)) == []


def test_strip_removes_everything_after_save(pii_jpeg: Path, tmp_path: Path):
    clean = strip_metadata(Image.open(pii_jpeg))
    out = tmp_path / "out.jpg"
    clean.save(out)

    reloaded = Image.open(out)
    assert len(reloaded.getexif()) == 0
    assert "exif" not in reloaded.info
    assert list_metadata_fields(reloaded) == []


def test_strip_preserves_pixels(pii_jpeg: Path):
    original = Image.open(pii_jpeg)
    clean = strip_metadata(original)
    assert clean.size == original.size
    assert clean.mode == original.mode
    assert clean.tobytes() == original.tobytes()
