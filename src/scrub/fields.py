"""Key-value field redaction for ID-style documents.

Official documents are laid out as ``Label : value`` (Name, Address, Date of
Birth, S/D/W of, ...). Rather than hope the name/NER model guesses the value,
this finds a known *label* on a line and blacks out the *value* beside it (and
the lines below it for multi-line fields like an address).

The label dictionary is the extensible part: when a new document format leaks a
field, add its label here (and a fixture to the test corpus) and every similar
document is covered. It is deliberately not tied to one country or layout.
"""

from __future__ import annotations

import re

from .ocr import Word, group_lines

Box = tuple[int, int, int, int]

# Label text (lowercased) -> the category to tag the redacted value with.
# Longer/multi-word labels are matched first so "date of birth" wins over a
# bare "birth". Add new labels here as new formats appear.
FIELD_LABELS: dict[str, str] = {
    "date of birth": "DOB",
    "d.o.b": "DOB",
    "dob": "DOB",
    "year of birth": "DOB",
    "born": "DOB",
    "father's name": "NAME",
    "father name": "NAME",
    "mother's name": "NAME",
    "father": "NAME",
    "mother": "NAME",
    "husband": "NAME",
    "spouse": "NAME",
    "wife": "NAME",
    "guardian": "NAME",
    "holder's name": "NAME",
    "holder name": "NAME",
    "full name": "NAME",
    "given name": "NAME",
    "surname": "NAME",
    "sumame": "NAME",  # common OCR misread of "surname" (rn -> m)
    "name": "NAME",
    "s/d/w of": "NAME",
    "s/d/w": "NAME",
    "son of": "NAME",
    "daughter of": "NAME",
    "wife of": "NAME",
    "s/o": "NAME",
    "d/o": "NAME",
    "w/o": "NAME",
    "c/o": "NAME",
    "permanent address": "ADDRESS",
    "present address": "ADDRESS",
    "residence": "ADDRESS",
    "address": "ADDRESS",
}

# Words that mark the end of a multi-line address block (a new, non-PII field).
_ADDRESS_STOP = (
    "b.g", "bg", "blood", "sex", "gender", "valid", "d.o.i", "doi",
    "issue", "endorsement", "signature", "authority", "class", "cov",
)

_LABELS_BY_LENGTH = sorted(FIELD_LABELS, key=len, reverse=True)
_DATE_TOKEN = re.compile(r"^[\d][\d/.\-]*$")

# A passport machine-readable zone: starts with P< or is full of < fillers.
_MRZ_RX = re.compile(r"P<[A-Z<]|<<")

# Structural / header words on IDs that are NOT personal data. Everything else
# in ALL-CAPS on an ID page (names, places) is blacked out, since a leaked name
# is far worse than an over-covered heading.
_CAPS_KEEP = frozenset(
    {
        "GOVERNMENT", "INDIA", "REPUBLIC", "PASSPORT", "NATIONALITY", "INDIAN",
        "MALE", "FEMALE", "DATE", "BIRTH", "PLACE", "ISSUE", "EXPIRY", "NAME",
        "SURNAME", "SUMAME", "GIVEN", "ADDRESS", "FATHER", "MOTHER", "SPOUSE",
        "GUARDIAN", "LEGAL", "SIGNATURE", "HOLDER", "AUTHORITY", "DRIVING",
        "LICENCE", "LICENSE", "TRANSPORT", "FORM", "TYPE", "CODE", "BLOOD",
        "GROUP", "DETAILS", "NUMBER", "VALID", "UPTO", "SEX", "PIN", "DOOR",
        "ENDORSEMENT", "DESCRIPTION", "VEHICLES", "FOLLOWING", "CARD",
        "IDENTITY", "UNIQUE", "IDENTIFICATION", "PERMANENT", "ACCOUNT",
    }
)

# An address line can be recognised by its own words even when its label is
# unreadable (common on degraded scans). Whole-word address markers (so "cross"
# does not match "across", "post" not "Post Graduate") plus a 6-digit postal
# code. Used only on ID documents, where over-redacting a line is the safe way.
_ADDRESS_RX = re.compile(
    r"\b(road|street|nagar|colony|layout|avenue|lane|marg|taluk|tehsil|"
    r"village|mohalla|po\s*box|house\s*no|door\s*no|flat\s*no)\b",
    re.IGNORECASE,
)
_PINCODE = re.compile(r"\b\d{6}\b")


def _box(word: Word, pad: int = 2) -> Box:
    return (
        word.left - pad,
        word.top - pad,
        word.left + word.width + pad,
        word.top + word.height + pad,
    )


def _line_text(line: list[Word]) -> str:
    return " ".join(w.text for w in line)


def _match_label(line: list[Word]) -> tuple[str, list[Word]] | None:
    """If a known label appears anywhere in the line, return (category,
    value_words).

    The label is matched as a whole word anywhere (not just the line start), so
    a value still gets covered when OCR prefixes garbage ("ORR AP / Name of
    Father ARTHUR ..."). Value words are everything after the label; for a DOB
    the value is narrowed to the date tokens.
    """
    joined = _line_text(line)
    spans = _word_spans(line)
    low = joined.lower()
    for label in _LABELS_BY_LENGTH:
        match = re.search(
            r"(?<![a-z0-9])" + re.escape(label) + r"(?![a-z])", low
        )
        if not match:
            continue
        category = FIELD_LABELS[label]
        value = [w for start, _end, w in spans if start >= match.end()]
        value = [w for w in value if w.text.strip(":.-/") ]
        if category == "DOB":
            value = _leading_dates(value)
        if value:
            return category, value
    return None


def _word_spans(line: list[Word]) -> list[tuple[int, int, Word]]:
    """Char span (into the space-joined line text) of each word."""
    spans, cursor = [], 0
    for w in line:
        spans.append((cursor, cursor + len(w.text), w))
        cursor += len(w.text) + 1
    return spans


def _leading_dates(words: list[Word]) -> list[Word]:
    out = []
    for w in words:
        if _DATE_TOKEN.match(w.text):
            out.append(w)
        elif out:
            break
    return out


def _is_address_stop(line: list[Word]) -> bool:
    text = _line_text(line).lower()
    return any(stop in text for stop in _ADDRESS_STOP)


def _looks_like_address_line(line: list[Word]) -> bool:
    text = _line_text(line)
    return bool(_ADDRESS_RX.search(text)) or bool(_PINCODE.search(text))


def field_redactions(words: list[Word]) -> list[tuple[str, list[Box]]]:
    """Return (category, boxes) for every labelled field value found.

    Categories are NAME, ADDRESS, DOB. An ADDRESS consumes the following lines
    until the next labelled field or an end-of-address marker.
    """
    lines = group_lines(words)
    results: list[tuple[str, list[Box]]] = []
    i = 0
    while i < len(lines):
        match = _match_label(lines[i])
        if match:
            category, value_words = match
            if category == "ADDRESS":
                j = i + 1
                while (
                    j < len(lines)
                    and _match_label(lines[j]) is None
                    and not _is_address_stop(lines[j])
                ):
                    value_words = value_words + lines[j]
                    j += 1
                i = j - 1
            boxes = [_box(w) for w in value_words]
            if boxes:
                results.append((category, boxes))
        i += 1

    # Second pass: address lines whose label was unreadable, found by their own
    # address-marker words. Skip lines already covered by a labelled field.
    covered_tops = {w[1] for _, boxes in results for w in boxes}
    for line in lines:
        if _match_label(line) is not None:
            continue
        if _looks_like_address_line(line) and not any(
            abs(line[0].top - t) < line[0].height for t in covered_tops
        ):
            results.append(("ADDRESS", [_box(w) for w in line]))

    # Third pass: a passport MRZ line carries the name and number in machine
    # form; black the whole line.
    for line in lines:
        if _MRZ_RX.search(_line_text(line)):
            results.append(("MRZ", [_box(w) for w in line]))

    # Fourth pass: ALL-CAPS names and places that survived everything above.
    # Headings are kept via _CAPS_KEEP; the rest of the caps text is personal.
    caps_boxes = [
        _box(w)
        for line in lines
        for w in line
        if w.text.isalpha()
        and w.text.isupper()
        and len(w.text) >= 4
        and w.text not in _CAPS_KEEP
    ]
    if caps_boxes:
        results.append(("NAME", caps_boxes))
    return results
