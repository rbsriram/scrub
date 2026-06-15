import re

from conftest import requires_model

from scrub import recognizers as R
from scrub.detect import detect_pii


def _valid_aadhaar(prefix11: str = "29941893031") -> str:
    for c in "0123456789":
        if R.verhoeff_ok(prefix11 + c):
            return prefix11 + c
    raise AssertionError("no valid check digit found")


# ---- pure-python: inference + checksum -----------------------------------


def test_infer_structured_pattern_matches_examples():
    pattern, structured = R.infer_pattern(["784-1990-1234567-1", "784-1985-7654321-9"])
    assert structured
    for ex in ["784-1990-1234567-1", "784-1985-7654321-9"]:
        assert re.fullmatch(pattern, ex)


def test_infer_fallback_when_structures_differ():
    # (letter,digit) vs (digit,letter): no shared run signature.
    pattern, structured = R.infer_pattern(["AB12", "34CD"])
    assert not structured
    assert re.search(pattern, "AB12")


def test_verhoeff_accepts_valid_rejects_invalid():
    valid = _valid_aadhaar()
    assert R.verhoeff_ok(valid)
    bad = valid[:-1] + ("0" if valid[-1] != "0" else "1")
    assert not R.verhoeff_ok(bad)


def test_learn_spec_and_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("SCRUB_RECOGNIZERS_PATH", str(tmp_path / "r.json"))
    spec = R.learn_spec("UAE Labour Card", ["12345678", "87654321"], ["labour"])
    assert spec.name == "uae_labour_card"
    assert spec.entity == "CUSTOM_UAE_LABOUR_CARD"
    R.save_user_spec(spec)
    loaded = R.load_user_specs()
    assert [s.name for s in loaded] == ["uae_labour_card"]
    assert "uae_labour_card" in R.alias_map()
    assert "CUSTOM_UAE_LABOUR_CARD" in R.default_entities()


# ---- live analyzer -------------------------------------------------------


@requires_model
def test_detects_valid_aadhaar_with_context():
    valid = _valid_aadhaar()
    grouped = f"{valid[:4]} {valid[4:8]} {valid[8:]}"
    found = detect_pii(f"Aadhaar No {grouped}")
    assert any(d.entity_type == "IN_AADHAAR" for d in found)


@requires_model
def test_rejects_aadhaar_with_bad_checksum():
    bad = "1234 5678 9012"  # 12 digits, not Verhoeff-valid
    found = detect_pii(f"Aadhaar No {bad}")
    assert not any(d.entity_type == "IN_AADHAAR" for d in found)


@requires_model
def test_detects_pan_and_emirates_id():
    found = detect_pii("PAN ABCDE1234F and ID 784-1990-1234567-1")
    types = {d.entity_type for d in found}
    assert "IN_PAN" in types
    assert "AE_EMIRATES_ID" in types


@requires_model
def test_indian_passport_only_next_to_label():
    # Loose 1-letter-7-digit shape must not fire on an order/tracking code.
    assert not any(
        d.entity_type == "IN_PASSPORT" for d in detect_pii("Order ref A1234567")
    )
    assert any(
        d.entity_type == "IN_PASSPORT"
        for d in detect_pii("Passport No K1234567 issued")
    )


@requires_model
def test_dob_only_next_to_a_label():
    found = detect_pii("Date of Birth: 14/03/1990  Issued 01/01/2020")
    dob = [d.text for d in found if d.entity_type == "DOB"]
    assert dob == ["14/03/1990"]


@requires_model
def test_bare_date_is_not_redacted():
    found = detect_pii("Invoice date 12/12/2024 total 50")
    assert not any(d.entity_type == "DOB" for d in found)


@requires_model
def test_learned_distinctive_recognizer_fires_on_shape(monkeypatch, tmp_path):
    monkeypatch.setenv("SCRUB_RECOGNIZERS_PATH", str(tmp_path / "r.json"))
    from scrub.detect import build_analyzer

    spec = R.learn_spec("Member ID", ["MB-1001", "MB-2002"])
    assert not spec.require_context  # has letters + dash, distinctive
    R.save_user_spec(spec)
    build_analyzer.cache_clear()
    found = detect_pii("Your Member ID is MB-3003 thanks")
    assert any(d.entity_type == "CUSTOM_MEMBER_ID" for d in found)


@requires_model
def test_learned_loose_recognizer_needs_a_label(monkeypatch, tmp_path):
    monkeypatch.setenv("SCRUB_RECOGNIZERS_PATH", str(tmp_path / "r.json"))
    from scrub.detect import build_analyzer

    spec = R.learn_spec("Labour Card", ["12345678", "87654321"], ["labour card"])
    assert spec.require_context  # bare digits, loose
    R.save_user_spec(spec)
    build_analyzer.cache_clear()

    near = detect_pii("Labour Card No 99887766 here")
    assert any(d.entity_type == "CUSTOM_LABOUR_CARD" for d in near)

    bare = detect_pii("Reference number 99887766 here")
    assert not any(d.entity_type == "CUSTOM_LABOUR_CARD" for d in bare)
