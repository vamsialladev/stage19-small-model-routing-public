"""The label set and which intent/urgency pairs exist (docs/labelling-guide.md)."""

from __future__ import annotations

INTENTS: tuple[str, ...] = (
    "reservation_change",
    "cancellation",
    "billing",
    "housekeeping",
    "maintenance",
    "amenity_request",
    "information",
    "complaint",
    "lost_property",
    "safety_emergency",
    "other",
)

URGENCIES: tuple[str, ...] = ("urgent", "normal", "low")

# Allowed pairs, with the guest's stay situation each one implies (labelling guide, last table).
CELLS: dict[tuple[str, str], tuple[str, ...]] = {
    ("reservation_change", "urgent"): ("today",),
    ("reservation_change", "normal"): ("soon",),
    ("reservation_change", "low"): ("far",),
    ("cancellation", "urgent"): ("today",),
    ("cancellation", "normal"): ("soon",),
    ("cancellation", "low"): ("far",),
    ("billing", "urgent"): ("inhouse",),
    ("billing", "normal"): ("inhouse",),
    ("billing", "low"): ("past",),
    ("housekeeping", "normal"): ("inhouse",),
    ("housekeeping", "low"): ("far", "inhouse"),
    ("maintenance", "urgent"): ("inhouse",),
    ("maintenance", "normal"): ("inhouse",),
    ("maintenance", "low"): ("inhouse",),
    ("amenity_request", "normal"): ("inhouse",),
    ("amenity_request", "low"): ("far",),
    ("information", "normal"): ("soon",),
    ("information", "low"): ("none", "far"),
    ("complaint", "normal"): ("inhouse",),
    ("complaint", "low"): ("past",),
    ("lost_property", "normal"): ("past",),
    ("lost_property", "low"): ("past",),
    ("safety_emergency", "urgent"): ("inhouse",),
    ("other", "low"): ("none",),
}

# How often each intent appears (a guess at a hotel inbox's mix; stated in the data card, not measured).
INTENT_WEIGHTS: dict[str, float] = {
    "information": 0.15,
    "reservation_change": 0.12,
    "amenity_request": 0.12,
    "housekeeping": 0.09,
    "maintenance": 0.10,
    "billing": 0.09,
    "complaint": 0.08,
    "cancellation": 0.08,
    "lost_property": 0.05,
    "other": 0.06,
    "safety_emergency": 0.06,
}

# Within an intent, how often each urgency appears.
URGENCY_WEIGHTS: dict[str, dict[str, float]] = {
    "reservation_change": {"urgent": 0.2, "normal": 0.45, "low": 0.35},
    "cancellation": {"urgent": 0.15, "normal": 0.4, "low": 0.45},
    "billing": {"urgent": 0.15, "normal": 0.45, "low": 0.4},
    "housekeeping": {"normal": 0.8, "low": 0.2},
    "maintenance": {"urgent": 0.4, "normal": 0.45, "low": 0.15},
    "amenity_request": {"normal": 0.6, "low": 0.4},
    "information": {"normal": 0.4, "low": 0.6},
    "complaint": {"normal": 0.5, "low": 0.5},
    "lost_property": {"normal": 0.5, "low": 0.5},
    "safety_emergency": {"urgent": 1.0},
    "other": {"low": 1.0},
}


def is_valid(intent: str | None, urgency: str | None) -> bool:
    """True when both labels are in the label set (any pair; the model may predict a pair that never occurs)."""
    return intent in INTENTS and urgency in URGENCIES
