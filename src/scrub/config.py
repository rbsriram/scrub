"""Per-folder redaction policy: choose which categories of value to redact.

A ``scrub.config`` file next to the input documents lists categories and
whether to redact them, e.g.::

    name    = on
    address = off      # keep addresses visible
    dob     = on

Everything is redacted by default; a category is only kept when explicitly
turned off, so a value is never silently left in because of a typo. Categories
map to detector entities, key-value field types, and the face/QR passes.
"""

from __future__ import annotations

import re
from pathlib import Path

CONFIG_FILENAME = "scrub.config"

# User-facing category -> the detector entity types it covers.
_CATEGORY_ENTITIES: dict[str, set[str]] = {
    "name": {"PERSON"},
    "address": {"LOCATION"},
    "dob": {"DOB"},
    "id": {
        "IN_AADHAAR", "IN_PAN", "IN_PASSPORT", "IN_DRIVING_LICENSE",
        "IN_VOTER_ID", "AE_EMIRATES_ID", "AE_VISA_FILE", "US_SSN",
        "US_PASSPORT", "US_DRIVER_LICENSE", "US_ITIN",
    },
    "email": {"EMAIL_ADDRESS"},
    "phone": {"PHONE_NUMBER"},
    "bank": {"CREDIT_CARD", "US_BANK_NUMBER", "IBAN_CODE"},
}

# Category -> the key-value field category (from fields.field_redactions).
_CATEGORY_FIELD = {
    "name": "NAME",
    "address": "ADDRESS",
    "dob": "DOB",
    "id": "MRZ",
}

ALL_CATEGORIES = (
    "name", "address", "dob", "id", "email", "phone", "bank", "face", "qr",
)

_OFF = {"off", "no", "false", "0", "skip", "keep"}
_ON = {"on", "yes", "true", "1", "redact"}


class Policy:
    """Which categories to redact. Anything not disabled stays enabled."""

    def __init__(self, enabled: set[str]):
        self.enabled = enabled

    def disabled_entities(self) -> set[str]:
        out: set[str] = set()
        for category, entities in _CATEGORY_ENTITIES.items():
            if category not in self.enabled:
                out |= entities
        return out

    def enabled_field_categories(self) -> set[str]:
        return {
            field
            for category, field in _CATEGORY_FIELD.items()
            if category in self.enabled
        }

    @property
    def redact_faces(self) -> bool:
        return "face" in self.enabled

    @property
    def redact_codes(self) -> bool:
        return "qr" in self.enabled

    def kept(self) -> list[str]:
        """Categories turned off, for reporting."""
        return [c for c in ALL_CATEGORIES if c not in self.enabled]


def all_on() -> Policy:
    return Policy(set(ALL_CATEGORIES))


def parse_policy(text: str) -> tuple[Policy, list[str]]:
    """Parse config text into a Policy plus any unknown-category warnings."""
    enabled = set(ALL_CATEGORIES)
    warnings: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.match(r"([\w-]+)\s*[=:]\s*(\w+)\s*$", line)
        if not match:
            warnings.append(f"ignored line: {raw.strip()!r}")
            continue
        category, value = match.group(1).lower(), match.group(2).lower()
        if category == "id-number":
            category = "id"
        if category not in ALL_CATEGORIES:
            warnings.append(f"unknown category {category!r}")
            continue
        if value in _OFF:
            enabled.discard(category)
        elif value in _ON:
            enabled.add(category)
        else:
            warnings.append(f"{category}: expected on/off, got {value!r}")
    return Policy(enabled), warnings


def load_policy(input_path: Path) -> tuple[Policy, list[str]]:
    """Load the policy for a file or folder input. No config file means
    everything is redacted."""
    folder = input_path if input_path.is_dir() else input_path.parent
    config = folder / CONFIG_FILENAME
    if not config.exists():
        return all_on(), []
    try:
        return parse_policy(config.read_text())
    except OSError as exc:
        return all_on(), [f"could not read {config}: {exc}"]
