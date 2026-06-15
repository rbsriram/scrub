from pathlib import Path

import pytest
from conftest import (
    PII_LINES,
    make_pdf,
    requires_model,
    requires_pymupdf,
    requires_tesseract,
)

from scrub.cli import main
from scrub.ingest import collect_images, is_pdf, load_pages, output_path

pytestmark = requires_pymupdf


def test_pdf_is_recognized_input(tmp_path: Path):
    pdf = make_pdf(tmp_path / "doc.pdf", [["hello world"]])
    assert is_pdf(pdf)
    assert collect_images(pdf) == [pdf]
    assert output_path(pdf) == tmp_path / "doc_safe.pdf"


def test_load_pages_rasterizes_every_page(tmp_path: Path):
    pdf = make_pdf(tmp_path / "two.pdf", [["page one"], ["page two"]])
    pages, doc_metadata = load_pages(pdf)
    assert [p.index for p in pages] == [0, 1]
    assert all(p.from_pdf for p in pages)
    assert all(p.image.width > 0 and p.image.height > 0 for p in pages)
    assert isinstance(doc_metadata, list)


@requires_tesseract
@requires_model
def test_end_to_end_pdf_redacts_and_writes_pdf(tmp_path: Path, capsys):
    pdf = make_pdf(tmp_path / "form.pdf", [PII_LINES])
    assert main([str(pdf)]) == 0

    out = capsys.readouterr().out
    assert "== form.pdf ==" in out
    assert "EMAIL_ADDRESS" in out

    safe = tmp_path / "form_safe.pdf"
    assert safe.exists()
    # Output is a valid PDF that opens and is not the original.
    import pymupdf

    doc = pymupdf.open(safe)
    assert doc.page_count == 1
    doc.close()


@requires_tesseract
@requires_model
def test_multipage_pdf_keeps_all_pages(tmp_path: Path, capsys):
    pdf = make_pdf(
        tmp_path / "multi.pdf",
        [["Email: a@example.com"], ["Phone: 212-555-0198"]],
    )
    assert main([str(pdf)]) == 0
    out = capsys.readouterr().out
    assert "-- page 1 --" in out
    assert "-- page 2 --" in out

    import pymupdf

    doc = pymupdf.open(tmp_path / "multi_safe.pdf")
    assert doc.page_count == 2
    doc.close()
