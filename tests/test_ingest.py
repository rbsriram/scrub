from pathlib import Path

import pytest
from PIL import Image

from scrub.ingest import IngestError, collect_images, load_image, output_path


def test_single_file(pii_jpeg: Path):
    assert collect_images(pii_jpeg) == [pii_jpeg]


def test_missing_path(tmp_path: Path):
    with pytest.raises(IngestError, match="does not exist"):
        collect_images(tmp_path / "nope.png")


def test_unsupported_extension(tmp_path: Path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    with pytest.raises(IngestError, match="unsupported file type"):
        collect_images(bad)


def test_folder_collects_only_images(tmp_path: Path):
    for name in ("b.png", "a.jpg", "skip.txt"):
        (tmp_path / name).touch()
    assert [p.name for p in collect_images(tmp_path)] == ["a.jpg", "b.png"]


def test_folder_skips_prior_outputs(tmp_path: Path):
    (tmp_path / "photo.png").touch()
    (tmp_path / "photo_safe.png").touch()
    assert [p.name for p in collect_images(tmp_path)] == ["photo.png"]


def test_empty_folder(tmp_path: Path):
    with pytest.raises(IngestError, match="no supported images"):
        collect_images(tmp_path)


def test_load_image(pii_jpeg: Path):
    image = load_image(pii_jpeg)
    assert isinstance(image, Image.Image)
    assert image.size == (900, 300)


def test_load_corrupt_image(tmp_path: Path):
    bad = tmp_path / "fake.png"
    bad.write_bytes(b"not a png at all")
    with pytest.raises(IngestError, match="cannot read image"):
        load_image(bad)


def test_output_path():
    assert output_path(Path("/x/photo.jpg")) == Path("/x/photo_safe.jpg")
    assert output_path(Path("a.b.png")) == Path("a.b_safe.png")
