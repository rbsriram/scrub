"""Build and format the per-document scrub report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .redact import Redaction


@dataclass
class PageReport:
    """Results for a single page of a document."""

    index: int  # 0-based page number
    metadata_removed: list[str] = field(default_factory=list)
    redactions: list[Redaction] = field(default_factory=list)
    ocr_text_length: int = 0
    low_text: bool = False  # content present but little/no readable text


@dataclass
class ScrubReport:
    source: Path
    output: Path | None  # None until (or unless) the file is written
    pages: list[PageReport] = field(default_factory=list)
    doc_metadata_removed: list[str] = field(default_factory=list)

    @property
    def multipage(self) -> bool:
        return len(self.pages) > 1

    @property
    def all_metadata_removed(self) -> list[str]:
        names = list(self.doc_metadata_removed)
        for page in self.pages:
            names.extend(page.metadata_removed)
        return names

    @property
    def total_redactions(self) -> int:
        return sum(len(p.redactions) for p in self.pages)

    @property
    def has_low_text(self) -> bool:
        return any(p.low_text for p in self.pages)


# Surfaced whenever a page clearly has content but OCR read little of it: the
# absence of detections must NOT be read as "this page is clean".
LOW_TEXT_WARNING = (
    "could not reliably read this page; it may contain personal info that "
    "was NOT redacted. Do not assume it is safe, check it by eye."
)


def _mask(text: str) -> str:
    """Show just enough of the matched text to identify it in the report."""
    flat = " ".join(text.split())
    if len(flat) <= 3:
        return flat[0] + "…" if flat else ""
    return f"{flat[:2]}…{flat[-2:]}"


def _format_redactions(redactions: list[Redaction]) -> str:
    if not redactions:
        return "  no PII detected in image text"
    lines = []
    for i, red in enumerate(redactions, 1):
        d = red.detection
        if d.text:
            lines.append(
                f"  {i}. {d.entity_type}  {_mask(d.text)!r}"
                f"  (score {d.score:.2f}, {len(red.boxes)} box(es))"
            )
        else:  # visual redaction (face, QR/barcode): no text to mask
            lines.append(f"  {i}. {d.entity_type}  ({len(red.boxes)} box(es))")
    return "\n".join(lines)


def format_detections(report: ScrubReport) -> str:
    """All proposed redactions across the document; used by --review too."""
    blocks = []
    for page in report.pages:
        if report.multipage:
            blocks.append(f"  -- page {page.index + 1} --")
        blocks.append(_format_redactions(page.redactions))
        if page.low_text:
            blocks.append(f"  {LOW_TEXT_WARNING}")
    return "\n".join(blocks)


def format_report(report: ScrubReport) -> str:
    lines = [f"== {report.source.name} =="]

    metadata = report.all_metadata_removed
    lines.append(f"metadata removed ({len(metadata)}):")
    if metadata:
        lines.extend(f"  - {name}" for name in metadata)
    else:
        lines.append("  none found")

    lines.append(f"redactions ({report.total_redactions}):")
    lines.append(format_detections(report))

    if report.output is not None:
        lines.append(f"saved: {report.output}")
    else:
        lines.append("not written (skipped)")

    return "\n".join(lines)
