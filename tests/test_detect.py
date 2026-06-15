import pytest
from conftest import requires_model

from scrub.detect import (
    ACCURATE_MODEL,
    DEFAULT_MODEL,
    DetectError,
    _titlecase_preserving,
    detect_pii,
    resolve_types,
    select_models,
)


def test_titlecase_preserves_length():
    for s in ["ARTHUR GEORGE WHITMORE", "joHN o'NEILL-smith", "123 ABC xyz"]:
        assert len(_titlecase_preserving(s)) == len(s)


def test_titlecase_capitalizes_word_starts():
    assert _titlecase_preserving("JOHN SMITH") == "John Smith"
    assert _titlecase_preserving("john smith") == "John Smith"


def test_select_models_default_and_accurate(monkeypatch):
    import scrub.detect as d

    # Default falls back to the small model when the large one is absent ...
    monkeypatch.setattr(d, "model_installed", lambda m: m == DEFAULT_MODEL)
    assert d.select_models(accurate=False, thorough=False) == [DEFAULT_MODEL]
    # ... and makes both available (large first) when both are installed.
    monkeypatch.setattr(d, "model_installed", lambda m: True)
    assert d.select_models(accurate=False, thorough=False) == [
        ACCURATE_MODEL,
        DEFAULT_MODEL,
    ]
    assert d.select_models(accurate=True, thorough=False) == [ACCURATE_MODEL]


def test_looks_like_id_distinguishes_id_from_prose():
    from scrub.detect import looks_like_id as _looks_like_id

    assert _looks_like_id("Name ARTHUR Date of Birth 01/1990 Driving Licence")
    assert _looks_like_id("GOVERNMENT OF INDIA RAVI KUMAR NEW DELHI")
    assert not _looks_like_id(
        "I led the delivery of an analytics platform and owned the "
        "customer success motion across several enterprise accounts over "
        "the past few years working with cross functional teams."
    )


def test_looks_like_id_detects_structural_fingerprints():
    from scrub.detect import looks_like_id as _looks_like_id

    # Sparse aadhaar text (no keyword), recognised by the number group.
    assert _looks_like_id("Arthur G W MALE 5678 1234 9012")
    assert _looks_like_id("Income via card ABCDE1234F only")  # PAN
    assert _looks_like_id("P<UTOWHITMORE<<ARTHUR<<<<<<<<<<")  # passport MRZ
    assert not _looks_like_id("Met the team at 9 30 for a 45 minute review")


def test_resolve_friendly_names():
    assert resolve_types(["email", "phone", "person"]) == [
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "PERSON",
    ]


def test_resolve_raw_entity_names_and_hyphens():
    assert resolve_types(["EMAIL_ADDRESS", "credit-card"]) == [
        "EMAIL_ADDRESS",
        "CREDIT_CARD",
    ]


def test_resolve_unknown_type():
    with pytest.raises(DetectError, match="unknown PII type 'pet_name'"):
        resolve_types(["pet_name"])


def test_empty_text_short_circuits():
    # Must not touch the model at all.
    assert detect_pii("   ") == []


@requires_model
def test_detects_core_pii_types():
    text = (
        "Contact John Smith at john.smith@example.com or 212-555-0198. "
        "Card on file: 4111 1111 1111 1111."
    )
    found = {d.entity_type for d in detect_pii(text)}
    assert {"EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "PERSON"} <= found


@requires_model
def test_detection_spans_match_text():
    text = "Write to alice@example.org today"
    detections = detect_pii(text, types=["email"])
    assert len(detections) == 1
    d = detections[0]
    assert d.entity_type == "EMAIL_ADDRESS"
    assert text[d.start : d.end] == d.text == "alice@example.org"


@requires_model
def test_types_filter_restricts_results():
    text = "John Smith's email is john@example.com"
    detections = detect_pii(text, types=["email"])
    assert {d.entity_type for d in detections} == {"EMAIL_ADDRESS"}


@requires_model
def test_min_score_filters():
    text = "Reach me at bob@example.com"
    assert detect_pii(text, types=["email"], min_score=1.01) == []


@requires_model
def test_all_caps_name_is_detected():
    # The headline fix: ALL-CAPS names (as printed on IDs) must be caught.
    text = "Name ARTHUR GEORGE WHITMORE Nationality Utopia"
    hits = detect_pii(text, types=["person"])
    assert hits, "ALL-CAPS name should be detected via recasing"
    covered = " ".join(h.text for h in hits)
    assert "ARTHUR" in covered or "GEORGE" in covered or "WHITMORE" in covered


@requires_model
def test_ensemble_accepts_model_list():
    text = "Contact Jane Doe at jane@example.com"
    hits = detect_pii(text, model_name=[DEFAULT_MODEL])
    assert {h.entity_type for h in hits} >= {"EMAIL_ADDRESS"}
