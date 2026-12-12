"""Personal-data detector for sensitivity routing (pre-registration 001, section 4; mark M5).

Detected personal data keeps an email off the third-party API. The detector is structural on purpose: it does not
know the generator's name lists, so held-out B (different names, sign-offs and signatures) tests it fairly. A miss
is a leak, so misses are counted and reported per type.

Types: email address, phone number, booking reference, card ending, street address, and a person's name found as
a signature line, after "my name is" / "this is", or as "guest(s), First Last".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from s19.routing.safety import new_message

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(r"(?<![\w-])\+?\d[\d ().-]{6,}\d\b")
BOOKING = re.compile(r"\b[A-Za-z]{2,3}-\d{3,6}\b")
CARD = re.compile(
    r"\b(?:card\s+ending(?:\s+in)?|ending\s+in|last\s+(?:four|4)(?:\s+digits)?(?:\s+are)?)\s*:?\s*(\d{4})\b", re.I
)
ADDRESS = re.compile(
    r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+(?:St|Street|Ave|Avenue|Rd|Road|Lane|Ln|Dr|Drive)\b"
)
NAME_PHRASE = re.compile(r"\b(?:my name is|this is|me llamo|je m'appelle)\s+([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)?)", re.I)
GUEST_NAME = re.compile(r"\bguests?,\s+([A-Z][a-z'-]+\s+[A-Z][a-z'-]+)")
# Words that make a short closing line not a name: generic English closings and fillers, written without looking
# at bank B (whose sign-offs all end with a comma and are skipped by the comma rule anyway).
STOP = frozenset(
    "thanks thank you thx cheers best regards kind sincerely love all the a an guest guests "
    "team hotel room front desk management again so much many".split()
)
NAME_TOKEN = re.compile(r"^[^\W\d_][^\W\d_'.-]*(?:['.-][^\W\d_]+)*\.?$")


@dataclass(frozen=True)
class Found:
    type: str
    text: str


def _signature_names(message: str) -> list[str]:
    """Short final lines that look like a person's name (1 to 3 name-like words, no digits)."""
    lines = [ln.strip() for ln in message.split("\n") if ln.strip()]
    names: list[str] = []
    for line in lines[-3:]:
        if line.endswith((",", ".", "!", "?", ":")) and not line.endswith(". "):
            continue
        if line.lower().startswith("sent from") or "@" in line or any(c.isdigit() for c in line):
            continue
        tokens = line.replace(",", " ").split()
        while tokens and tokens[0].lower().strip("-") in STOP:
            tokens = tokens[1:]
        if not 1 <= len(tokens) <= 3:
            continue
        if any(t.lower() in STOP for t in tokens):
            continue
        if all(NAME_TOKEN.match(t.strip("-")) for t in tokens):
            names.append(" ".join(tokens))
    return names


def detect(subject: str, body: str) -> list[Found]:
    """Personal data in the new message (quoted older text is ignored, like the labels)."""
    msg = new_message(body)
    found: list[Found] = []
    found += [Found("email", m.group(0)) for m in EMAIL.finditer(msg)]
    without_email = EMAIL.sub(" ", msg)
    found += [Found("phone", m.group(0).strip()) for m in PHONE.finditer(without_email)]
    found += [Found("booking_ref", m.group(0)) for m in BOOKING.finditer(f"{subject}\n{msg}")]
    found += [Found("card", m.group(1)) for m in CARD.finditer(msg)]
    found += [Found("address", m.group(0)) for m in ADDRESS.finditer(msg)]
    found += [Found("name", m.group(1)) for m in NAME_PHRASE.finditer(msg)]
    found += [Found("name", m.group(1)) for m in GUEST_NAME.finditer(msg)]
    found += [Found("name", n) for n in _signature_names(msg)]
    return found


def has_personal_data(subject: str, body: str) -> bool:
    return bool(detect(subject, body))
