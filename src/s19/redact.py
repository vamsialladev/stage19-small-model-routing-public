"""Redaction of personal data before any model sees an email (amendment 003, owner decision 2026-12-08).

Every arm gets the same redacted text, so the comparison stays fair and no personal data reaches the API:
each span the detector finds (name, email address, phone, booking reference, card ending, street address) is
replaced, wherever it appears in the subject or body, by a typed placeholder such as `[name]`.

Where the data records what was planted (train, validation, held-out), any planted span the detector missed is
also replaced (fail closed) and counted as a detector miss; misses are reported with mark M5. The API arm refuses
any email not marked as redacted, and any email in which the detector still finds personal data.

Routing is unchanged: the cascade decides on the original email (detected personal data stays local).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from s19.routing.sensitivity import detect, has_personal_data

PLACEHOLDER = {
    "name": "[name]",
    "email": "[email]",
    "phone": "[phone]",
    "booking_ref": "[booking ref]",
    "card": "[card]",
    "address": "[address]",
}


class NotRedacted(ValueError):
    """An email would reach the API without redaction, or with personal data the detector still finds."""


def _replace(text: str, span: str, placeholder: str) -> tuple[str, int]:
    pattern = re.compile(r"(?<![\w])" + re.escape(span) + r"(?![\w])")
    return pattern.subn(placeholder, text)


@dataclass
class Report:
    emails: int = 0
    redacted_emails: int = 0
    spans_by_type: Counter = field(default_factory=Counter)
    # planted spans the detector missed in full, or found only part of (e.g. the street but not the town)
    detector_misses: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "emails": self.emails,
            "redacted_emails": self.redacted_emails,
            "spans_by_type": dict(sorted(self.spans_by_type.items())),
            "detector_misses": len(self.detector_misses),
            "detector_misses_by_type": dict(sorted(Counter(m["type"] for m in self.detector_misses).items())),
            "detector_misses_by_extent": dict(sorted(Counter(m["extent"] for m in self.detector_misses).items())),
            "missed_ids": sorted({m["id"] for m in self.detector_misses}),
        }


def redact_email(email: Mapping[str, Any], report: Report | None = None) -> dict[str, Any]:
    """A copy with subject and body redacted and `redacted: True`. Labels and ids are unchanged."""
    subject, body = email.get("subject", ""), email["body"]
    spans = [(f.type, f.text) for f in detect(subject, body)]
    planted = [(p["type"], p["text"]) for p in email.get("pii", [])]
    found_texts = {t for _, t in spans}
    misses = [(k, t) for k, t in planted if t not in found_texts and not _covered(t, found_texts)]
    hits = 0
    # longest first, so "James Adeyemi" is replaced before a detected "James"
    for kind, text in sorted(set(spans) | set(misses), key=lambda kt: -len(kt[1])):
        subject, n1 = _replace(subject, text, PLACEHOLDER[kind])
        body, n2 = _replace(body, text, PLACEHOLDER[kind])
        if report is not None and n1 + n2:
            report.spans_by_type[kind] += n1 + n2
        hits += n1 + n2
    if report is not None:
        report.emails += 1
        report.redacted_emails += bool(hits)
        report.detector_misses += [  # no span text in the report: it is personal data
            {"id": email["id"], "type": k, "extent": "partial" if any(f in t for f in found_texts) else "full"}
            for k, t in misses
        ]
    out = {k: v for k, v in email.items() if k not in ("subject", "body")}
    out.update(subject=subject, body=body, redacted=True)
    # The final check is the strictest: plain substring, no word boundaries. Anything left fails closed.
    leftover = [t for _, t in planted if t in subject or t in body]
    if leftover:
        raise NotRedacted(f"{email['id']}: {len(leftover)} planted span(s) still present after redaction")
    return out


def _covered(text: str, found: set[str]) -> bool:
    """A planted span counts as found when a detected span contains it (e.g. a card ending inside a phrase)."""
    return any(text in f for f in found)


def redact_all(emails: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], Report]:
    report = Report()
    return [redact_email(e, report) for e in emails], report


def check_safe_for_api(email: Mapping[str, Any]) -> None:
    """Last check before the API: redacted, and the detector finds nothing left."""
    if email.get("redacted") is not True:
        raise NotRedacted(f"{email.get('id')}: not redacted; the API arm only takes redacted emails")
    if has_personal_data(email.get("subject", ""), email["body"]):
        raise NotRedacted(f"{email.get('id')}: personal data still detected after redaction")
