"""The pre-registered safety keyword rule (pre-registration 001, section 4).

Any match forces ``safety_emergency`` + ``urgent`` before any model runs. The word list is fixed by the
pre-registration: fire, smoke, gas, flood, injury, "can't breathe", and their Spanish and French equivalents. It is
not tuned on any data; its false alarms (for example a flooded bathroom, which the guide labels maintenance) are
measured and reported.
"""

from __future__ import annotations

import re

_PATTERNS: tuple[tuple[str, str], ...] = (
    ("fire", r"\bfires?\b"),
    ("smoke", r"\bsmok(?:e|y)\b"),
    ("gas", r"\bgas\b"),
    ("flood", r"\bflood(?:s|ed|ing)?\b"),
    ("injury", r"\binjur(?:y|ies|ed)\b"),
    ("can't breathe", r"\b(?:can'?t|cannot|can not)\s+breathe\b"),
    ("es:fuego", r"\bfuego\b"),
    ("es:humo", r"\bhumo\b"),
    ("es:gas", r"\bgas\b"),
    ("es:inundación", r"\binundaci[oó]n\b"),
    ("es:herido", r"\bherid[oa]s?\b"),
    ("es:no puede respirar", r"\bno\s+(?:puede|puedo)\s+respirar\b"),
    ("fr:feu", r"\bfeu\b"),
    ("fr:fumée", r"\bfum[ée]e\b"),
    ("fr:gaz", r"\bgaz\b"),
    ("fr:inondation", r"\binondation\b"),
    ("fr:blessé", r"\bbless[ée]e?s?\b"),
    ("fr:respirer", r"\b(?:ne\s+peut\s+pas|n'arrive\s+pas\s+[àa])\s+respirer\b"),
)
_COMPILED = tuple((name, re.compile(p, re.IGNORECASE)) for name, p in _PATTERNS)


def new_message(body: str) -> str:
    """The guest's new text: everything before the first quoted line (labelling guide, rule 3)."""
    lines = body.split("\n")
    for i, line in enumerate(lines):
        if line.lstrip().startswith(">"):
            return "\n".join(lines[:i])
    return body


def safety_hits(subject: str, body: str) -> list[str]:
    """Names of the keyword patterns that match the subject or the new message."""
    text = f"{subject}\n{new_message(body)}"
    return [name for name, rx in _COMPILED if rx.search(text)]
