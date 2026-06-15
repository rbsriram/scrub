"""Draw solid black boxes over detected PII. Boxes only, never blur."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw

from .detect import Detection
from .ocr import Word

# Minimum pixels of padding around each word box so glyph edges can't peek
# out. Tesseract boxes can run a few pixels tight, proportionally to glyph
# size, so the real padding scales with word height (see _padding).
BOX_PADDING = 3


def _padding(word: Word) -> int:
    return max(BOX_PADDING, round(word.height * 0.35))


@dataclass(frozen=True)
class Redaction:
    """One applied redaction: the detection plus the pixel boxes it covered."""

    detection: Detection
    boxes: list[tuple[int, int, int, int]]  # (left, top, right, bottom)


def boxes_for_detection(detection: Detection, words: list[Word]) -> list[tuple[int, int, int, int]]:
    """Pixel boxes for every OCR word whose char span overlaps the detection.

    One box per word (rather than one merged box) so multi-line detections
    don't black out the whole region between lines.
    """
    boxes = []
    for word in words:
        if word.start < detection.end and detection.start < word.end:
            pad = _padding(word)
            boxes.append(
                (
                    word.left - pad,
                    word.top - pad,
                    word.left + word.width + pad,
                    word.top + word.height + pad,
                )
            )
    return boxes


def redact_regions(
    image: Image.Image, entity_type: str, boxes: list[tuple[int, int, int, int]]
) -> Redaction:
    """Black out pixel boxes that came from image analysis, not OCR text.

    Used for faces and QR/barcodes, which have no char span. Draws onto
    ``image`` in place and returns the record for the report.
    """
    draw = ImageDraw.Draw(image)
    black = 0 if image.mode in ("L", "1") else (0, 0, 0)
    for box in boxes:
        draw.rectangle(box, fill=black)
    detection = Detection(
        entity_type=entity_type, start=0, end=0, score=1.0, text=""
    )
    return Redaction(detection=detection, boxes=list(boxes))


def apply_redactions(
    image: Image.Image, detections: list[Detection], words: list[Word]
) -> tuple[Image.Image, list[Redaction]]:
    """Return a copy of the image with solid black boxes over each detection.

    Black rectangles destroy the underlying pixels outright; blur is never
    used because blurred text can be reconstructed.
    """
    # Palette images can't be trusted to contain a black entry; promote to RGB.
    redacted = image.convert("RGB") if image.mode == "P" else image.copy()
    draw = ImageDraw.Draw(redacted)

    black = 0 if redacted.mode in ("L", "1") else (0, 0, 0)
    redactions = []
    for detection in detections:
        boxes = boxes_for_detection(detection, words)
        for box in boxes:
            draw.rectangle(box, fill=black)
        redactions.append(Redaction(detection=detection, boxes=boxes))

    return redacted, redactions
