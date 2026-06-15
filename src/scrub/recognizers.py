"""Regional ID recognizers plus example-driven learning of new formats.

Two kinds of recognizer feed the Presidio analyzer:

* **Built-in** UAE and India formats (Emirates ID, Aadhaar, PAN, ...), defined
  as :class:`RecognizerSpec` literals below.
* **Learned** formats the user teaches with ``scrub --learn`` from a handful of
  examples; these are inferred into a regex and saved to a JSON file under the
  user's config dir, then loaded on every run.

The pure-Python parts (pattern inference, checksums, the spec dataclass, load
and save) carry no Presidio dependency so they stay cheap to import and easy to
test. Presidio is imported lazily only when building the live recognizers.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RecognizerSpec:
    """A named pattern recognizer: one or more regexes plus context words."""

    name: str  # friendly slug, e.g. "emirates_id" or "uae_labour_card"
    entity: str  # Presidio entity label, e.g. "AE_EMIRATES_ID"
    patterns: list[str]
    context: list[str] = field(default_factory=list)
    score: float = 0.6
    validator: str | None = None  # name of a checksum to enforce, if any
    default: bool = True  # redacted when no --types is given
    examples: list[str] = field(default_factory=list)
    # When True, a match only counts if one of ``context`` appears right
    # before or after it. Used for loose formats (e.g. a bare run of digits)
    # where the shape alone would match unrelated numbers.
    require_context: bool = False


# --------------------------------------------------------------------------
# Checksums (raise precision so a random number of the right length is not
# mistaken for a real ID).
# --------------------------------------------------------------------------

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_ok(number: str) -> bool:
    """True if ``number`` (a digit string) passes the Verhoeff checksum.

    Aadhaar's 12th digit is a Verhoeff check over the first 11.
    """
    digits = [int(c) for c in reversed(number) if c.isdigit()]
    if len(digits) < 2:
        return False
    check = 0
    for i, d in enumerate(digits):
        check = _VERHOEFF_D[check][_VERHOEFF_P[i % 8][d]]
    return check == 0


_VALIDATORS = {"aadhaar_verhoeff": verhoeff_ok}


# --------------------------------------------------------------------------
# Built-in UAE + India recognizers.
# --------------------------------------------------------------------------

BUILTIN_SPECS: list[RecognizerSpec] = [
    RecognizerSpec(
        name="emirates_id",
        entity="AE_EMIRATES_ID",
        # 784 + 4-digit year + 7 digits + 1 check digit, dashes optional.
        patterns=[r"\b784[-\s]?\d{4}[-\s]?\d{7}[-\s]?\d\b"],
        context=["emirates", "id", "identity"],
        score=0.8,
    ),
    RecognizerSpec(
        name="uae_visa",
        entity="AE_VISA_FILE",
        patterns=[r"\b\d{3}/\d{4}/\d{6,8}\b"],
        context=["visa", "file", "residence", "permit"],
        score=0.5,
    ),
    RecognizerSpec(
        name="aadhaar",
        entity="IN_AADHAAR",
        # 12 digits, first 1-9, usually spaced in groups of four.
        patterns=[r"\b[2-9]\d{3}[-\s]?\d{4}[-\s]?\d{4}\b"],
        context=["aadhaar", "aadhar", "uidai", "uid"],
        score=0.5,
        validator="aadhaar_verhoeff",
    ),
    RecognizerSpec(
        name="pan",
        entity="IN_PAN",
        patterns=[r"\b[A-Z]{5}\d{4}[A-Z]\b"],
        context=["pan", "permanent", "income", "tax"],
        score=0.8,
    ),
    RecognizerSpec(
        name="indian_passport",
        entity="IN_PASSPORT",
        # One letter + 7 digits is loose (matches order/tracking codes), so it
        # only counts next to a passport label.
        patterns=[r"\b[A-PR-WYZ]\d{7}\b"],
        context=["passport"],
        score=0.4,
        require_context=True,
    ),
    RecognizerSpec(
        name="indian_license",
        entity="IN_DRIVING_LICENSE",
        patterns=[r"\b[A-Z]{2}[-\s]?\d{2}[-\s]?(?:19|20)\d{2}[-\s]?\d{7}\b"],
        context=["licence", "license", "driving", "dl"],
        score=0.6,
    ),
    RecognizerSpec(
        name="voter_id",
        entity="IN_VOTER_ID",
        # Three letters + 7 digits also matches product codes, so anchor it.
        patterns=[r"\b[A-Z]{3}\d{7}\b"],
        context=["voter", "epic", "election"],
        score=0.5,
        require_context=True,
    ),
    RecognizerSpec(
        name="dob",
        entity="DOB",
        # Common date shapes. Base score is tiny so a bare date is ignored;
        # only a date sitting next to a birth-context word clears min-score.
        patterns=[
            # \s* around the separators tolerates OCR splitting "09/05/1985"
            # into "09/05/ 1985".
            r"\b\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{2,4}\b",
            r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}\b",
            r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}\b",
        ],
        context=["dob", "birth", "born", "d.o.b"],
        score=0.05,
    ),
]


# --------------------------------------------------------------------------
# Learning a format from examples.
# --------------------------------------------------------------------------


def slugify(label: str) -> str:
    """Turn a human label into a lower_snake slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return slug or "custom"


def _runs(sample: str) -> list[tuple]:
    """Split a sample into runs of digits, letters, and separators."""
    runs: list[tuple] = []
    i = 0
    while i < len(sample):
        ch = sample[i]
        if ch.isdigit():
            j = i
            while j < len(sample) and sample[j].isdigit():
                j += 1
            runs.append(("D", j - i, sample[i:j]))
        elif ch.isalpha():
            j = i
            while j < len(sample) and sample[j].isalpha():
                j += 1
            runs.append(("A", j - i, sample[i:j]))
        else:
            j = i
            while j < len(sample) and not sample[j].isalnum():
                j += 1
            runs.append(("S", j - i, sample[i:j]))
        i = j
    return runs


def _quant(lengths: set[int]) -> str:
    lo, hi = min(lengths), max(lengths)
    if lo == hi:
        return f"{{{lo}}}"
    return f"{{{lo},{hi}}}"


def infer_pattern(examples: list[str]) -> tuple[str, bool]:
    """Infer a regex that matches the given example ID strings.

    Returns ``(pattern, structured)``. ``structured`` is True when every
    example shared the same sequence of digit, letter, and separator runs, so
    the pattern is precise (only run lengths were generalized). When examples
    disagree on structure it falls back to a charset-and-length pattern and
    ``structured`` is False.
    """
    samples = [e.strip() for e in examples if e.strip()]
    if not samples:
        raise ValueError("need at least one non-empty example")

    runs_per = [_runs(s) for s in samples]
    signatures = {tuple(r[0] for r in runs) for runs in runs_per}

    if len(signatures) == 1:
        parts = []
        for idx in range(len(runs_per[0])):
            cells = [runs[idx] for runs in runs_per]
            kind = cells[0][0]
            if kind == "D":
                parts.append(r"\d" + _quant({c[1] for c in cells}))
            elif kind == "A":
                all_upper = all(c[2].isupper() for c in cells)
                cls = "[A-Z]" if all_upper else "[A-Za-z]"
                parts.append(cls + _quant({c[1] for c in cells}))
            else:  # separator: forgive OCR by allowing a flexible connector
                parts.append(r"[\s\-/.]{0,2}")
        return r"\b" + "".join(parts) + r"\b", True

    # Mixed structures: build a charset + length-range pattern.
    has_digit = any(c.isdigit() for s in samples for c in s)
    has_upper = any(c.isupper() for s in samples for c in s)
    has_lower = any(c.islower() for s in samples for c in s)
    seps = sorted({c for s in samples for c in s if not c.isalnum()})
    charset = ""
    if has_digit:
        charset += "0-9"
    if has_upper:
        charset += "A-Z"
    if has_lower:
        charset += "a-z"
    charset += "".join(re.escape(c) for c in seps)
    lengths = {len(s) for s in samples}
    return r"\b[" + charset + "]" + _quant(lengths) + r"\b", False


def looks_distinctive(examples: list[str]) -> bool:
    """True if the format is specific enough to match on shape alone.

    A format earns standalone trust if it carries a letter, a separator, or a
    long run of digits (>= 9). A short bare digit string does not: any number
    of that length would match, so it needs a nearby label to disambiguate.
    """
    for ex in examples:
        ex = ex.strip()
        if any(c.isalpha() for c in ex):
            return True
        if any(not c.isalnum() for c in ex):
            return True
        runs = re.findall(r"\d+", ex)
        if runs and max(len(r) for r in runs) >= 9:
            return True
    return False


def learn_spec(
    label: str, examples: list[str], context: list[str] | None = None
) -> RecognizerSpec:
    """Build a RecognizerSpec for a user-taught format.

    Distinctive formats match on their shape. Loose ones (a bare run of
    digits) are marked ``require_context`` so they only fire next to a label.
    """
    pattern, structured = infer_pattern(examples)
    slug = slugify(label)
    distinctive = looks_distinctive(examples)
    return RecognizerSpec(
        name=slug,
        entity=f"CUSTOM_{slug.upper()}",
        patterns=[pattern],
        context=[c.strip().lower() for c in (context or []) if c.strip()],
        score=0.6 if structured else 0.4,
        examples=[e.strip() for e in examples if e.strip()],
        require_context=not distinctive,
    )


# --------------------------------------------------------------------------
# Persistence of learned recognizers.
# --------------------------------------------------------------------------


def user_store_path() -> Path:
    """Where learned recognizers live (overridable for tests)."""
    override = os.environ.get("SCRUB_RECOGNIZERS_PATH")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")
    return Path(base) / "scrub" / "recognizers.json"


def load_user_specs() -> list[RecognizerSpec]:
    path = user_store_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    specs = []
    for item in data.get("recognizers", []):
        specs.append(
            RecognizerSpec(
                name=item["name"],
                entity=item["entity"],
                patterns=item["patterns"],
                context=item.get("context", []),
                score=item.get("score", 0.6),
                validator=item.get("validator"),
                default=item.get("default", True),
                examples=item.get("examples", []),
                require_context=item.get("require_context", False),
            )
        )
    return specs


def save_user_spec(spec: RecognizerSpec) -> Path:
    """Add (or replace by name) a learned recognizer and persist it."""
    path = user_store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = [s for s in load_user_specs() if s.name != spec.name]
    existing.append(spec)
    payload = {
        "version": 1,
        "recognizers": [
            {
                "name": s.name,
                "entity": s.entity,
                "patterns": s.patterns,
                "context": s.context,
                "score": s.score,
                "validator": s.validator,
                "default": s.default,
                "examples": s.examples,
                "require_context": s.require_context,
            }
            for s in existing
        ],
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


# --------------------------------------------------------------------------
# Aggregation + Presidio bridge.
# --------------------------------------------------------------------------


def all_specs() -> list[RecognizerSpec]:
    return BUILTIN_SPECS + load_user_specs()


def default_entities() -> list[str]:
    """Entity labels redacted when the user passes no --types."""
    return [s.entity for s in all_specs() if s.default]


def alias_map() -> dict[str, str]:
    """Friendly-name -> entity label, for resolving --types selections."""
    return {s.name: s.entity for s in all_specs()}


def context_gates() -> dict[str, list[str]]:
    """Entity label -> required label words, for recognizers that only fire
    when one of those words sits next to the match."""
    return {
        s.entity: s.context
        for s in all_specs()
        if s.require_context and s.context
    }


def _build_recognizer(spec: RecognizerSpec):
    from presidio_analyzer import Pattern, PatternRecognizer

    patterns = [
        Pattern(name=f"{spec.name}_{i}", regex=rx, score=spec.score)
        for i, rx in enumerate(spec.patterns)
    ]
    check = _VALIDATORS.get(spec.validator) if spec.validator else None
    if check is None:
        return PatternRecognizer(
            supported_entity=spec.entity,
            patterns=patterns,
            context=spec.context or None,
        )

    class _ChecksumRecognizer(PatternRecognizer):
        def validate_result(self, pattern_text):
            digits = "".join(c for c in pattern_text if c.isdigit())
            return check(digits)

    return _ChecksumRecognizer(
        supported_entity=spec.entity,
        patterns=patterns,
        context=spec.context or None,
    )


def register_recognizers(analyzer) -> None:
    """Add every built-in and learned recognizer to a Presidio analyzer."""
    for spec in all_specs():
        analyzer.registry.add_recognizer(_build_recognizer(spec))
