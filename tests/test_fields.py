"""Tests for key-value field redaction, plus a small format corpus.

The corpus renders synthetic ID layouts (fake data) and asserts the values
next to each label get covered. When a new real document leaks a field, add a
fixture that reproduces its layout here so it stays covered.
"""

from conftest import render_text_image, requires_tesseract

from scrub.fields import _looks_like_address_line, _match_label, field_redactions
from scrub.ocr import Word, extract_text


def _word(text: str, left: int, top: int, w: int = 20, h: int = 20) -> Word:
    return Word(text=text, start=0, end=0, left=left, top=top, width=w, height=h, confidence=90.0)


def _line(texts: list[str], top: int) -> list[Word]:
    return [_word(t, 50 + i * 60, top) for i, t in enumerate(texts)]


# ---- unit: label matching ------------------------------------------------


def test_match_name_value():
    cat, value = _match_label(_line(["Name", ":", "RAVI", "KUMAR"], 100))
    assert cat == "NAME"
    assert [w.text for w in value] == ["RAVI", "KUMAR"]


def test_match_parentage_value():
    cat, value = _match_label(_line(["S/D/W", "of:", "RR", "WHITMORE"], 100))
    assert cat == "NAME"
    assert [w.text for w in value] == ["RR", "WHITMORE"]


def test_dob_value_excludes_trailing_field():
    # "D.O.B 14/03/1990 B.G. O+": only the date is the value.
    cat, value = _match_label(_line(["D.O.B", "14/03/1990", "B.G.", "O+"], 100))
    assert cat == "DOB"
    assert [w.text for w in value] == ["14/03/1990"]


def test_non_label_line_returns_none():
    assert _match_label(_line(["Blood", "Group", "O+"], 100)) is None


def test_label_found_mid_line_after_garbage():
    cat, value = _match_label(
        _line(["ORR", "AP", "Name", "of", "Father", "ARTHUR", "WHITMORE"], 100)
    )
    assert cat == "NAME"
    assert "ARTHUR" in [w.text for w in value]


def test_caps_pass_redacts_names_keeps_headings():
    words = _line(["GOVERNMENT", "ARTHUR", "MALE", "WHITMORE"], 100)
    name_boxes = [b for c, bs in field_redactions(words) for b in bs if c == "NAME"]
    assert len(name_boxes) == 2  # ARTHUR, WHITMORE; not GOVERNMENT/MALE


def test_mrz_line_is_redacted():
    words = _line(["P<UTOWHITMORE<<ARTHUR<<<<<<<<"], 100)
    assert "MRZ" in [c for c, _ in field_redactions(words)]


def test_address_indicator_matches_real_addresses_not_prose():
    assert _looks_like_address_line(_line(["12", "MAIN", "ROAD"], 100))
    assert _looks_like_address_line(_line(["MAPLE", "STREET"], 100))
    assert _looks_like_address_line(_line(["SPRINGFIELD", "100001"], 100))  # pincode
    # Word boundaries: prose must not trip "cross"/"post".
    assert not _looks_like_address_line(_line(["across", "healthcare", "teams"], 100))
    assert not _looks_like_address_line(_line(["Post", "Graduate", "Diploma"], 100))


# ---- multi-line address --------------------------------------------------


def test_address_consumes_continuation_lines():
    words = (
        _line(["Address", ":", "12", "MAIN", "ROAD"], 100)
        + _line(["SECTOR", "5"], 140)
        + _line(["NEW", "DELHI", "110001"], 180)
        + _line(["Blood", "Group", "O+"], 220)  # stop here
    )
    results = field_redactions(words)
    cats = [c for c, _ in results]
    assert "ADDRESS" in cats
    addr_boxes = next(b for c, b in results if c == "ADDRESS")
    # value on the label line (3) + two continuation lines (2 + 3) = 8 words
    assert len(addr_boxes) == 8


# ---- corpus: synthetic ID render through OCR -----------------------------


@requires_tesseract
def test_corpus_indian_licence_layout_redacts_values():
    lines = [
        "Name : RAVI KUMAR",
        "Address : 12 MAIN ROAD",
        "NEW DELHI 110001",
        "D.O.B : 14/03/1990",
        "Blood Group : O+",
    ]
    image = render_text_image(lines, size=(1100, 520))
    ocr = extract_text(image)
    cats = {c for c, _ in field_redactions(ocr.words)}
    assert {"NAME", "ADDRESS", "DOB"} <= cats
