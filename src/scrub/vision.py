"""Detect faces and QR/barcodes in an image, for black-box redaction.

Uses OpenCV only (an optional dependency): the bundled Haar cascade for faces
and OpenCV's own QR and barcode detectors. This avoids pyzbar's native zbar
system library, so the whole thing installs from one wheel and runs offline.

All detectors degrade to an empty list rather than raising, so a single odd
image never aborts a scrub run.
"""

from __future__ import annotations

from PIL import Image

Box = tuple[int, int, int, int]  # (left, top, right, bottom)


def available() -> bool:
    """True if OpenCV is importable (the ``vision`` extra is installed)."""
    try:
        import cv2  # noqa: F401

        return True
    except ImportError:
        return False


def _gray_array(image: Image.Image):
    import numpy as np

    rgb = image if image.mode == "RGB" else image.convert("RGB")
    return np.asarray(rgb)[:, :, ::-1].copy()  # PIL RGB -> OpenCV BGR


def _osd_rotation(image: Image.Image) -> int:
    """Coarse page orientation (0/90/180/270) from Tesseract OSD, or 0."""
    import pytesseract

    try:
        osd = pytesseract.image_to_osd(
            image, output_type=pytesseract.Output.DICT
        )
    except Exception:
        return 0
    if float(osd.get("orientation_conf", 0)) < 2.0:
        return 0
    return int(osd.get("rotate", 0)) % 360


def _fine_skew(image: Image.Image) -> float:
    """Small skew angle via a projection-profile search.

    For each candidate angle, rotate a downscaled copy and score how sharply
    the row sums vary: text aligned to rows produces the strongest variation.
    The angle to *apply* (the one that best aligns the text) is returned, so
    its sign already matches PIL's rotate. Robust and convention-free.
    """
    import numpy as np
    from PIL import ImageOps

    gray = ImageOps.grayscale(image).copy()
    gray.thumbnail((700, 700))
    best_angle, best_score = 0.0, -1.0
    for tenths in range(-150, 151, 5):  # -15.0 .. 15.0 in 0.5 steps
        angle = tenths / 10.0
        rotated = gray.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
        ink = 255.0 - np.asarray(rotated, dtype=np.float32)
        projection = ink.sum(axis=1)
        score = float(np.sum(np.diff(projection) ** 2))
        if score > best_score:
            best_score, best_angle = score, angle
    return best_angle


def deskew(image: Image.Image) -> Image.Image:
    """Return an upright, de-skewed copy of a scanned/photographed page.

    Corrects gross orientation (a sideways or upside-down photo) and small
    tilt. A page that is already straight is returned unchanged. No-op if
    OpenCV is absent.
    """
    try:
        import cv2  # noqa: F401
    except ImportError:
        return image

    out = image
    rotate = _osd_rotation(image)
    if rotate in (90, 180, 270):
        # OSD 'rotate' is the clockwise angle needed to right the page.
        out = out.rotate(rotate, expand=True, fillcolor="white")

    angle = _fine_skew(out)
    if abs(angle) >= 0.5:
        out = out.rotate(angle, expand=True, fillcolor="white")
    return out


def _pad_clamp(box: Box, pad: int, size: tuple[int, int]) -> Box:
    w, h = size
    l, t, r, b = box
    return (
        max(0, l - pad),
        max(0, t - pad),
        min(w, r + pad),
        min(h, b + pad),
    )


def detect_faces(image: Image.Image) -> list[Box]:
    """Bounding boxes around frontal faces (portraits on IDs, photos)."""
    import cv2

    bgr = _gray_array(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        return []
    # minSize ties detection to image scale so tiny noise blobs are ignored.
    short = min(image.size)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(max(24, short // 12), max(24, short // 12)),
    )
    boxes = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in faces]
    # Pad generously so hair/chin/ears are covered, not just the face box.
    return [_pad_clamp(b, max(8, short // 40), image.size) for b in boxes]


def _points_to_box(points, size: tuple[int, int]) -> Box | None:
    xs = [int(p[0]) for p in points]
    ys = [int(p[1]) for p in points]
    if not xs or not ys:
        return None
    return _pad_clamp((min(xs), min(ys), max(xs), max(ys)), 6, size)


def _overlaps(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _dedupe_boxes(boxes: list[Box]) -> list[Box]:
    """Drop boxes that overlap one already kept (same code found twice)."""
    kept: list[Box] = []
    for box in boxes:
        if not any(_overlaps(box, k) for k in kept):
            kept.append(box)
    return kept


def _zbar_codes(image: Image.Image) -> list[Box]:
    """QR and barcode boxes via zbar, which handles dense codes (Aadhaar's
    Secure QR) that OpenCV's detector misses. No-op if pyzbar is absent."""
    try:
        from pyzbar.pyzbar import decode
    except (ImportError, OSError):
        return []
    boxes = []
    for found in decode(image):
        r = found.rect
        box = (r.left, r.top, r.left + r.width, r.top + r.height)
        boxes.append(_pad_clamp(box, 6, image.size))
    return boxes


def _opencv_codes(image: Image.Image) -> list[Box]:
    import cv2

    bgr = _gray_array(image)
    boxes: list[Box] = []
    try:
        ok, points = cv2.QRCodeDetector().detectMulti(bgr)
        if ok and points is not None:
            boxes += [b for b in (_points_to_box(q, image.size) for q in points) if b]
    except cv2.error:
        pass
    try:
        ok, _, _, points = cv2.barcode.BarcodeDetector().detectAndDecodeWithType(bgr)
        if ok and points is not None:
            boxes += [b for b in (_points_to_box(q, image.size) for q in points) if b]
    except (cv2.error, AttributeError):
        pass
    return boxes


def detect_codes(image: Image.Image) -> list[Box]:
    """Bounding boxes around QR codes and barcodes (e.g. an Aadhaar QR).

    Unions zbar (best on dense codes) and OpenCV, then drops duplicates.
    """
    return _dedupe_boxes(_zbar_codes(image) + _opencv_codes(image))
