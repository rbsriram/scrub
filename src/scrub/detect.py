"""Detect PII in OCR text using Microsoft Presidio (fully local)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from . import recognizers

DEFAULT_MODEL = "en_core_web_sm"
ACCURATE_MODEL = "en_core_web_lg"

# Friendly CLI names -> Presidio entity types. Regional ID names and any
# user-learned formats are merged in at resolve time (see _alias_map).
TYPE_ALIASES: dict[str, str] = {
    "email": "EMAIL_ADDRESS",
    "phone": "PHONE_NUMBER",
    "person": "PERSON",
    "credit_card": "CREDIT_CARD",
    "ssn": "US_SSN",
    "passport": "US_PASSPORT",
    "driver_license": "US_DRIVER_LICENSE",
    "itin": "US_ITIN",
    "bank_account": "US_BANK_NUMBER",
    "iban": "IBAN_CODE",
    "ip": "IP_ADDRESS",
    "url": "URL",
    "location": "LOCATION",
    "date": "DATE_TIME",
    "crypto": "CRYPTO",
}


def _alias_map() -> dict[str, str]:
    """All friendly names, built-in plus regional plus user-learned."""
    return {**TYPE_ALIASES, **recognizers.alias_map()}

# What gets redacted when --types is not given: emails, phones, names,
# credit cards, and government/financial IDs.
DEFAULT_TYPES = (
    "email",
    "phone",
    "person",
    "credit_card",
    "ssn",
    "passport",
    "driver_license",
    "itin",
    "bank_account",
    "iban",
    "ip",
)


class DetectError(Exception):
    """Raised for bad type names or a missing spaCy model."""


@dataclass(frozen=True)
class Detection:
    """One piece of PII found in the OCR text."""

    entity_type: str  # Presidio name, e.g. EMAIL_ADDRESS
    start: int  # char offset into the OCR text
    end: int
    score: float
    text: str  # the matched substring


def resolve_types(names: list[str]) -> list[str]:
    """Map friendly names (or raw Presidio entity types) to entity types."""
    aliases = _alias_map()
    valid_entities = set(aliases.values())
    entities = []
    for name in names:
        key = name.strip().lower().replace("-", "_")
        if key in aliases:
            entities.append(aliases[key])
        elif name.strip().upper() in valid_entities:
            entities.append(name.strip().upper())
        else:
            known = ", ".join(sorted(aliases))
            raise DetectError(f"unknown PII type {name!r}; known types: {known}")
    return entities


def model_installed(model_name: str) -> bool:
    """True if the given spaCy model package is importable locally."""
    import spacy.util

    return spacy.util.is_package(model_name)


def select_models(accurate: bool, thorough: bool) -> list[str]:
    """Resolve the CLI model flags to the list of models to ensemble.

    ``--thorough`` unions every installed model (falling back to the default
    if none of the preferred ones are present); ``--accurate`` prefers the
    large model; the default is the small fast one.
    """
    # Large model first: it is the precise default for prose, and the head of
    # the ensemble the caller runs on ID-like documents.
    installed = [m for m in (ACCURATE_MODEL, DEFAULT_MODEL) if model_installed(m)]
    if accurate:
        return [ACCURATE_MODEL]
    # Both --thorough and the default make every installed model available; the
    # difference is that the default ensembles only on ID-like text (see
    # detect_pii's auto_ensemble), while --thorough always ensembles.
    return installed or [DEFAULT_MODEL]


@lru_cache(maxsize=2)
def build_analyzer(model_name: str = DEFAULT_MODEL):
    """Build a Presidio AnalyzerEngine backed by a local spaCy model.

    Cached so the (expensive) model load happens once per process even when
    scrubbing a whole folder. Imports are deferred so `scrub --help` stays
    fast.
    """
    import spacy.util

    if not spacy.util.is_package(model_name):
        raise DetectError(
            f"spaCy model {model_name!r} is not installed. Run:\n"
            f"  python -m spacy download {model_name}"
        )

    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": model_name}],
        }
    )
    analyzer = AnalyzerEngine(
        nlp_engine=provider.create_engine(), supported_languages=["en"]
    )
    recognizers.register_recognizers(analyzer)
    return analyzer


# spaCy's NER is case-sensitive and goes blind on ALL-CAPS text, which is
# exactly how names are printed on IDs, licenses, and passports. We detect
# these entity types a second time on a title-cased copy of the text and
# merge the hits back. Pattern recognizers (email/phone/etc.) don't need it.
_CASE_SENSITIVE_ENTITIES = frozenset(
    {"PERSON", "LOCATION", "NRP", "DATE_TIME"}
)

# Name-like entities with fewer than this many letters are dropped: a 1-2
# letter "name" is almost always OCR noise (e.g. "AI" misread as "Al") rather
# than redactable PII. ID numbers and emails are unaffected.
_NAME_LIKE_ENTITIES = frozenset({"PERSON", "LOCATION", "NRP"})
_MIN_NAME_LETTERS = 3


def _too_short_name(entity_type: str, matched: str) -> bool:
    if entity_type not in _NAME_LIKE_ENTITIES:
        return False
    return sum(c.isalpha() for c in matched) < _MIN_NAME_LETTERS


def _has_allcaps_word(span: str) -> bool:
    """True if any word in the span is a run of >=2 uppercase letters.

    This is the signal the recasing pass targets: a genuinely ALL-CAPS name
    (as printed on IDs). A spaCy match may bleed from the caps name into an
    adjacent lowercase word, so we look for any caps word rather than require
    the whole span to be uppercase.
    """
    for word in span.split():
        letters = [c for c in word if c.isalpha()]
        if len(letters) >= 2 and all(c.isupper() for c in letters):
            return True
    return False


def _titlecase_preserving(text: str) -> str:
    """Title-case ``text`` while guaranteeing the result has the SAME length,
    so character offsets map 1:1 back to the original.

    Plain ``str.title()`` is almost always length-preserving but a handful of
    Unicode characters expand under case mapping (e.g. ``ß`` -> ``SS``); we
    fall back to the original character whenever that would happen.
    """
    out = []
    at_word_start = True
    for ch in text:
        if not ch.isalpha():
            out.append(ch)
            at_word_start = True
            continue
        mapped = ch.upper() if at_word_start else ch.lower()
        out.append(mapped if len(mapped) == 1 else ch)
        at_word_start = False
    return "".join(out)


def _analyze(analyzer, text, entities, language="en"):
    return analyzer.analyze(text=text, entities=entities, language=language)


# Hints that a document is an ID/official record rather than prose. On these we
# favour recall (ensemble every model) because a missed name on an ID is far
# worse than an over-redacted word; prose gets the precise single model.
_ID_HINTS = (
    "date of birth",
    "driving licence",
    "driving license",
    "identity card",
    "permanent account",
    "income tax department",
    "aadhaar",
    "aadhar",
    "passport no",
    "passport number",
    "s/o",
    "d/o",
    "w/o",
    "s/d/w",
    "government of",
    "republic of",
    "emirates id",
    "resident identity",
    "nationality",
)


# Strong structural fingerprints that prose never carries: an Aadhaar number
# group, a PAN, an Emirates ID, or a passport MRZ line.
_ID_STRUCT = re.compile(
    r"[2-9]\d{3}\s\d{4}\s\d{4}"  # aadhaar
    r"|\b[A-Z]{5}\d{4}[A-Z]\b"  # pan
    r"|\b784[-\s]?\d{4}\b"  # emirates id
    r"|P<[A-Z<]|<<<"  # passport machine-readable zone
)


def looks_like_id(text: str) -> bool:
    low = text.lower()
    if any(hint in low for hint in _ID_HINTS):
        return True
    if _ID_STRUCT.search(text):
        return True
    # A short document dominated by long ALL-CAPS words is ID-shaped too. The
    # length>=4 bar excludes acronym-heavy prose (RAG, CGI, AED on a CV).
    words = text.split()
    if 0 < len(words) <= 60:
        caps = sum(1 for w in words if w.isalpha() and w.isupper() and len(w) >= 4)
        if caps >= 4:
            return True
    return False


# A date is treated as a date of birth only when one of these labels is the
# word immediately before it. This keeps issue/expiry dates from being swept
# up just because a "birth" label sits elsewhere on the page.
_DOB_LABELS = ("dob", "d.o.b", "date of birth", "birth", "born")


def _is_birth_date(text: str, start: int) -> bool:
    # Drop the punctuation/space between a label and the date ("DOB: ", "Born ")
    # and check whether what remains ends with a birth label.
    prefix = text[max(0, start - 40) : start].rstrip(" \t:.-,/()").lower()
    return any(prefix.endswith(label) for label in _DOB_LABELS)


# Loose learned formats only fire when a label word sits within this many
# characters before or after the match (a prefix or suffix on the same line).
_CONTEXT_WINDOW = 24


def _has_context_nearby(text: str, start: int, end: int, labels: list[str]) -> bool:
    before = text[max(0, start - _CONTEXT_WINDOW) : start].lower()
    after = text[end : end + _CONTEXT_WINDOW].lower()
    return any(label in before or label in after for label in labels)


def detect_pii(
    text: str,
    types: list[str] | None = None,
    model_name: str | list[str] = DEFAULT_MODEL,
    min_score: float = 0.4,
    auto_ensemble: bool = False,
    disabled: set[str] | None = None,
) -> list[Detection]:
    """Analyze text and return PII detections sorted by position.

    ``model_name`` may be a single spaCy model or a list of them. With a list
    (the ``--thorough`` ensemble) every model is run and the name/location
    hits are unioned; different models catch different fragments of the same
    name, so the union is far more complete on ID-style documents.

    To survive ALL-CAPS documents, case-sensitive entity types (names,
    locations) are also detected on a title-cased copy of the text and the
    results merged. See :func:`_titlecase_preserving`.
    """
    if not text.strip():
        return []

    if types:
        entities = resolve_types(list(types))
    else:
        # Default: the built-in defaults plus regional/DOB/learned recognizers.
        entities = resolve_types(list(DEFAULT_TYPES)) + recognizers.default_entities()
        # On ID documents, also redact places (the address line) by default.
        if looks_like_id(text):
            entities.append("LOCATION")

    if disabled:
        entities = [e for e in entities if e not in disabled]
    if not entities:
        return []
    models = [model_name] if isinstance(model_name, str) else list(model_name)
    # Auto mode: ensemble every model on ID-like text (recall, so a name on a
    # licence is never missed), but use just the first/most-precise model on
    # prose (so ordinary words are not over-redacted as names).
    if auto_ensemble and len(models) > 1 and not looks_like_id(text):
        models = models[:1]
    recase_entities = [e for e in entities if e in _CASE_SENSITIVE_ENTITIES]
    recased = _titlecase_preserving(text)
    can_recase = len(recased) == len(text)  # offsets only map back if equal

    raw = []
    for name in models:
        analyzer = build_analyzer(name)
        raw.extend(_analyze(analyzer, text, entities))
        if recase_entities and can_recase:
            # The recasing pass exists only to catch ALL-CAPS names (as on
            # IDs). Title-casing prose invents names from ordinary words
            # ("delivery experience" -> a "person"), so keep a recased hit
            # only where the ORIGINAL span actually contains an ALL-CAPS word.
            for r in _analyze(analyzer, recased, recase_entities):
                if _has_allcaps_word(text[r.start : r.end]):
                    raw.append(r)

    gates = recognizers.context_gates()
    detections = []
    for r in raw:
        if _too_short_name(r.entity_type, text[r.start : r.end]):
            continue
        if r.entity_type == "DOB":
            # DOB ignores the score threshold; it qualifies only by sitting
            # next to a birth label, which is the precise signal we want.
            if not _is_birth_date(text, r.start):
                continue
            score = 0.9
        elif r.entity_type in gates:
            # Loose format: require a label right before or after the match.
            if not _has_context_nearby(text, r.start, r.end, gates[r.entity_type]):
                continue
            score = r.score
        elif r.score >= min_score:
            score = r.score
        else:
            continue
        detections.append(
            Detection(
                entity_type=r.entity_type,
                start=r.start,
                end=r.end,
                score=score,
                text=text[r.start : r.end],
            )
        )
    return _dedupe(detections)


def _dedupe(detections: list[Detection]) -> list[Detection]:
    """Drop same-type detections whose spans overlap, keeping the higher
    score (then the wider span). Cross-type overlaps are kept; they redact
    the same pixels but read more honestly in the report."""
    detections.sort(key=lambda d: (d.start, -(d.end - d.start), -d.score))
    kept: list[Detection] = []
    for d in detections:
        if any(
            k.entity_type == d.entity_type
            and d.start < k.end
            and k.start < d.end
            for k in kept
        ):
            continue
        kept.append(d)
    kept.sort(key=lambda d: (d.start, -d.score))
    return kept
