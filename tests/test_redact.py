from PIL import Image

from scrub.detect import Detection
from scrub.ocr import Word
from scrub.redact import apply_redactions, boxes_for_detection

# Text layout: "name: alice@example.org" -> two words.
WORDS = [
    Word(text="name:", start=0, end=5, left=10, top=10, width=50, height=20, confidence=95.0),
    Word(text="alice@example.org", start=6, end=23, left=70, top=10, width=170, height=20, confidence=95.0),
]
EMAIL = Detection(
    entity_type="EMAIL_ADDRESS", start=6, end=23, score=1.0, text="alice@example.org"
)


def test_boxes_only_cover_overlapping_words():
    boxes = boxes_for_detection(EMAIL, WORDS)
    assert len(boxes) == 1
    left, top, right, bottom = boxes[0]
    # Box must contain the word with some padding.
    assert left <= 70 and top <= 10
    assert right >= 70 + 170 and bottom >= 10 + 20


def test_partial_word_overlap_still_redacts_whole_word():
    # Detection covering only part of the email's chars must still box it.
    partial = Detection(entity_type="EMAIL_ADDRESS", start=12, end=19, score=1.0, text="example")
    assert len(boxes_for_detection(partial, WORDS)) == 1


def test_redaction_pixels_are_solid_black():
    image = Image.new("RGB", (300, 50), "white")
    redacted, redactions = apply_redactions(image, [EMAIL], WORDS)

    assert len(redactions) == 1
    left, top, right, bottom = redactions[0].boxes[0]
    # Every pixel inside the box is pure black: boxes, never blur.
    for x in range(max(left, 0), min(right, image.width - 1) + 1, 5):
        for y in range(max(top, 0), min(bottom, image.height - 1) + 1, 5):
            assert redacted.getpixel((x, y)) == (0, 0, 0)


def test_pixels_outside_boxes_untouched():
    image = Image.new("RGB", (300, 50), "white")
    redacted, _ = apply_redactions(image, [EMAIL], WORDS)
    assert redacted.getpixel((5, 5)) == (255, 255, 255)  # left of "name:"
    assert redacted.getpixel((299, 49)) == (255, 255, 255)


def test_original_image_not_mutated():
    image = Image.new("RGB", (300, 50), "white")
    apply_redactions(image, [EMAIL], WORDS)
    assert image.getpixel((150, 20)) == (255, 255, 255)


def test_palette_image_promoted_and_blacked():
    image = Image.new("P", (300, 50), 200)
    redacted, redactions = apply_redactions(image, [EMAIL], WORDS)
    assert redacted.mode == "RGB"
    left, top, *_ = redactions[0].boxes[0]
    assert redacted.getpixel((left + 5, top + 5)) == (0, 0, 0)


def test_no_detections_no_boxes():
    image = Image.new("RGB", (300, 50), "white")
    redacted, redactions = apply_redactions(image, [], WORDS)
    assert redactions == []
    assert redacted.tobytes() == image.tobytes()
