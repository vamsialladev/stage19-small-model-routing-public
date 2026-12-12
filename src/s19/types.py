"""Shared record types: one model answer, one routing decision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Prediction:
    """One arm's answer for one email. An invalid answer has ``valid=False`` and counts as wrong."""

    id: str
    arm: str
    intent: str | None
    urgency: str | None
    valid: bool
    confidence: float | None = None  # small models: probability of the chosen label path
    latency_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Prediction:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass(frozen=True)
class Route:
    """Where the cascade sent one email and what it answered."""

    id: str
    destination: str  # "rule", "local", "api", "human"
    intent: str | None
    urgency: str | None
    personal_data: bool
    reason: str
