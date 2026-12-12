"""The GPU spend ledger and its cap. Copied from Stage 15 (`s15.ledger`), GPU only.

Owner decision 2026-12-10 (docs/gpu-plan.md): one L4 Secure Cloud session, at most 1 h and at most **$0.69**.
Nothing is created unless its worst case fits what is left of that cap. The API has its own ledger and $0.50 cap
(`results/api-ledger.jsonl`, `s19.cost`); the two together stay inside the stage's $10.

Amounts are whole micro-dollars (1,000,000 = $1.00), rounded up per entry, so sums are exact.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

CAPS_USD = {"gpu": 0.69}  # set by the owner on 2026-12-10; raising it needs the owner's word
LEDGER_RELPATH = "results/gpu/ledger.jsonl"


class CapError(RuntimeError):
    pass


def to_micros(usd: float) -> int:
    return math.ceil(round(usd * 1_000_000, 6))


@dataclass(frozen=True)
class Entry:
    kind: str
    step: str
    micros: int
    note: str
    at: str


class Ledger:
    def __init__(self, path: Path, cap_usd: dict[str, float] | None = None) -> None:
        self.path = path
        self.caps = {k: to_micros(v) for k, v in (cap_usd or CAPS_USD).items()}
        for kind, cap in self.caps.items():
            if kind not in CAPS_USD or cap > to_micros(CAPS_USD[kind]):
                raise CapError(f"{kind} cap ${cap / 1e6:.2f} is not one the owner set")
        self._reserved: dict[str, int] = {k: 0 for k in self.caps}

    def entries(self) -> list[Entry]:
        if not self.path.exists():
            return []
        return [Entry(**json.loads(line)) for line in self.path.read_text(encoding="utf-8").splitlines() if line]

    def spent(self, kind: str) -> int:
        return sum(e.micros for e in self.entries() if e.kind == kind)

    def remaining(self, kind: str) -> int:
        if kind not in self.caps:
            raise CapError(f"no cap for {kind!r}: nothing of this kind may be spent")
        return self.caps[kind] - self.spent(kind) - self._reserved[kind]

    def reserve(self, kind: str, worst_case_usd: float) -> int:
        """Reserve the worst case before a session; refuse if it would pass the cap."""
        micros = to_micros(worst_case_usd)
        if micros <= 0:
            raise CapError("a reservation must be positive")
        if micros > self.remaining(kind):
            raise CapError(f"{kind}: ${micros / 1e6:.6f} would pass the cap (left ${self.remaining(kind) / 1e6:.6f})")
        self._reserved[kind] += micros
        return micros

    def settle(self, kind: str, reserved: int, actual_usd: float, step: str, note: str = "") -> Entry:
        """Release a reservation and record what was spent (which may exceed it, and is recorded anyway)."""
        self._reserved[kind] = max(0, self._reserved[kind] - reserved)
        entry = Entry(kind, step, to_micros(actual_usd), note, datetime.now(UTC).isoformat(timespec="seconds"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(entry), sort_keys=True) + "\n")
        return entry
