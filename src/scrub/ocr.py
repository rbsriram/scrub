"""OCR an image into text plus per-word pixel bounding boxes."""

from __future__ import annotations

from dataclasses import dataclass

import pytesseract
from PIL import Image, ImageOps, ImageStat

# Photos of documents are often too small and low-contrast for Tesseract to
# read. Before OCR we grayscale + autocontrast, and upscale anything whose
# short side is below this many pixels (Tesseract likes generous resolution).
OCR_TARGET_SHORT_SIDE = 1400
OCR_MAX_UPSCALE = 4.0

# A page is "effectively blank" if its grayscale pixels barely vary. Used to
# tell a genuinely empty page (fine to report as clean) apart from a page that
# clearly has content OCR simply failed to read (a silent-failure risk).
BLANK_STDDEV = 8.0


class OcrUnavailableError(Exception):
    """Raised when the Tesseract binary is not installed."""


@dataclass(frozen=True)
class Word:
    """A single OCR'd word: its text, char span in the joined text, and box."""

    text: str
    start: int  # char offset in OcrResult.text (inclusive)
    end: int  # char offset in OcrResult.text (exclusive)
    left: int
    top: int
    width: int
    height: int
    confidence: float


@dataclass(frozen=True)
class OcrResult:
    text: str
    words: list[Word]


def check_tesseract() -> str:
    """Return the Tesseract version string, or raise OcrUnavailableError."""
    try:
        return str(pytesseract.get_tesseract_version())
    except pytesseract.TesseractNotFoundError as exc:
        raise OcrUnavailableError(
            "Tesseract binary not found. Install it first, e.g. "
            "`brew install tesseract` (macOS) or "
            "`apt-get install tesseract-ocr` (Debian/Ubuntu)."
        ) from exc


def group_lines(words: list[Word]) -> list[list[Word]]:
    """Cluster OCR words into visual lines by vertical position.

    Tesseract's reading order is unreliable on documents, so we regroup by the
    ``top`` coordinate. Each returned line is sorted left to right; lines are
    sorted top to bottom. Used by the key-value field redactor.
    """
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.top, w.left)):
        for line in lines:
            ref = line[0]
            if abs(ref.top - word.top) < max(ref.height, word.height) * 0.6:
                line.append(word)
                break
        else:
            lines.append([word])
    for line in lines:
        line.sort(key=lambda w: w.left)
    lines.sort(key=lambda line: min(w.top for w in line))
    return lines


def has_visual_content(image: Image.Image) -> bool:
    """True if the page has enough pixel variation to plausibly hold text.

    Lets the caller distinguish a blank page (no PII, safe to report clean)
    from a busy page that OCR failed to read (must warn, never call safe).
    """
    gray = image if image.mode == "L" else ImageOps.grayscale(image)
    return ImageStat.Stat(gray).stddev[0] > BLANK_STDDEV


# Below this many recognized words, a page that clearly has content is retried
# with adaptive thresholding, which reads faint or unevenly lit scans (e.g. a
# photographed passport) that the normal contrast pass cannot.
OCR_WEAK_WORDS = 8


def _adaptive_threshold(gray: Image.Image) -> Image.Image:
    """Local (adaptive) binarization via OpenCV, for uneven lighting.

    Falls back to autocontrast if OpenCV (the vision extra) is absent.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return ImageOps.autocontrast(gray)
    arr = np.asarray(gray)
    thresh = cv2.adaptiveThreshold(
        arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    return Image.fromarray(thresh)


def _preprocess(
    image: Image.Image, adaptive: bool = False
) -> tuple[Image.Image, float]:
    """Grayscale, binarize/contrast, and upscale small images for OCR.

    Returns the prepped image plus the scale factor applied, so word boxes can
    be mapped back onto the *original* image's coordinate space.
    """
    gray = ImageOps.grayscale(image)
    gray = _adaptive_threshold(gray) if adaptive else ImageOps.autocontrast(gray)

    short_side = min(gray.size)
    scale = 1.0
    if short_side and short_side < OCR_TARGET_SHORT_SIDE:
        scale = min(OCR_MAX_UPSCALE, OCR_TARGET_SHORT_SIDE / short_side)
        new_size = (round(gray.width * scale), round(gray.height * scale))
        gray = gray.resize(new_size, Image.LANCZOS)
    return gray, scale


def _ocr_pass(
    image: Image.Image, min_confidence: float, adaptive: bool
) -> OcrResult:
    prepped, scale = _preprocess(image, adaptive=adaptive)
    data = pytesseract.image_to_data(prepped, output_type=pytesseract.Output.DICT)

    words: list[Word] = []
    parts: list[str] = []
    cursor = 0
    for i, raw in enumerate(data["text"]):
        text = raw.strip()
        conf = float(data["conf"][i])
        if not text or conf < min_confidence:
            continue
        start = cursor
        end = start + len(text)
        words.append(
            Word(
                text=text,
                start=start,
                end=end,
                left=round(int(data["left"][i]) / scale),
                top=round(int(data["top"][i]) / scale),
                width=max(1, round(int(data["width"][i]) / scale)),
                height=max(1, round(int(data["height"][i]) / scale)),
                confidence=conf,
            )
        )
        parts.append(text)
        cursor = end + 1  # account for the joining space

    return OcrResult(text=" ".join(parts), words=words)


def extract_text(image: Image.Image, min_confidence: float = 30.0) -> OcrResult:
    """Run Tesseract and return the recognized text with word boxes.

    The image is preprocessed (grayscale/contrast/upscale) to read low-quality
    photos; box coordinates are scaled back so they line up with the original
    image. If the normal pass reads almost nothing from a page that clearly has
    content, it retries with adaptive thresholding, which recovers faint or
    unevenly lit scans. Words are joined with single spaces and line breaks
    flattened to spaces, so each Word's char offsets map directly into
    ``OcrResult.text``, which is what gets handed to the PII analyzer.
    """
    result = _ocr_pass(image, min_confidence, adaptive=False)
    if len(result.words) < OCR_WEAK_WORDS and has_visual_content(image):
        alt = _ocr_pass(image, min_confidence, adaptive=True)
        if len(alt.words) > len(result.words):
            result = alt
    return result
