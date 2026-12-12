"""Loading splits, guarding the held-out set, and storing predictions.

The held-out set is read only after its hash matches `data/sealed.sha256`, only once settings are frozen
(`results/frozen.json` exists), and each arm scores it once (three runs for the API arm). Every held-out read is
logged in `results/heldout-log.jsonl`, which is committed.

Stored predictions hold ids, labels, confidence, timing, tokens and dollars only, never email text.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from s19 import metrics
from s19.data.generate import read_jsonl, sha256_text
from s19.types import Prediction

ROOT = Path(__file__).resolve().parents[2]
SPLITS = {
    "train": "data/splits/train.jsonl",
    "validation": "data/splits/validation.jsonl",
    "transfer": "data/transfer/stage2.jsonl",
    "heldout": "sealed/heldout.jsonl",
}
API_HELDOUT_RUNS = 3


class SealBroken(RuntimeError):
    """The held-out file does not match its committed hash."""


class HeldoutRefused(RuntimeError):
    """Reading the held-out set is not allowed now."""


def sealed_hash(root: Path = ROOT, name: str = "sealed/heldout.jsonl") -> str:
    for line in (root / "data" / "sealed.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, path = line.split()
            if path == name:
                return digest
    raise SealBroken(f"no hash for {name}")


def load_split(name: str, root: Path = ROOT) -> list[dict[str, Any]]:
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}")
    path = root / SPLITS[name]
    if name == "heldout":
        text = path.read_text(encoding="utf-8")
        if sha256_text(text) != sealed_hash(root):
            raise SealBroken("sealed/heldout.jsonl differs from data/sealed.sha256")
    return read_jsonl(path)


class HeldoutGuard:
    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        self.frozen = root / "results" / "frozen.json"
        self.log = root / "results" / "heldout-log.jsonl"

    def scored(self, arm: str, run: str) -> bool:
        """True once the run has written its held-out score (only then has anyone seen a held-out number)."""
        out = self.root / "results" / "runs" / run
        return any((out / f"{arm}-heldout{suffix}").is_file() for suffix in (".jsonl", ".summary.json"))

    def entries(self) -> list[dict[str, Any]]:
        if not self.log.is_file():
            return []
        return [json.loads(x) for x in self.log.read_text(encoding="utf-8").splitlines() if x.strip()]

    def claim(self, arm: str, run: str) -> None:
        """Allow one held-out scoring per arm (three for the API arm), after the freeze. Logs the claim.

        A claim whose run never wrote its score (stopped by the power rule, amendment 004 §3.2) may be taken again
        by the same run; nothing was seen. A run that wrote its score is never claimed again."""
        if not self.frozen.is_file():
            raise HeldoutRefused("settings are not frozen (results/frozen.json is missing)")
        done = [e for e in self.entries() if e["arm"] == arm]
        allowed = API_HELDOUT_RUNS if arm.startswith("A") else 1
        if any(e["run"] == run for e in done):
            if self.scored(arm, run):
                raise HeldoutRefused(f"{arm} run {run!r} has already scored the held-out set")
            done = [e for e in done if e["run"] != run]  # retaking an unfinished claim
        if len({e["run"] for e in done}) >= allowed:
            raise HeldoutRefused(f"{arm} has already scored the held-out set {len(done)} time(s)")
        frozen_sha = sha256_text(self.frozen.read_text(encoding="utf-8"))
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8", newline="\n") as f:
            stamp = datetime.now(UTC).isoformat(timespec="seconds")
            f.write(json.dumps({"ts": stamp, "arm": arm, "run": run, "frozen_sha256": frozen_sha}) + "\n")


def write_predictions(preds: Iterable[Prediction], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for p in preds:
            f.write(json.dumps(p.as_dict(), sort_keys=True) + "\n")


def read_predictions(path: Path) -> list[Prediction]:
    return [Prediction.from_dict(d) for d in read_jsonl(path)]


def answers(preds: Sequence[Prediction]) -> metrics.Answer:
    return {p.id: (p.intent, p.urgency) if p.valid else (None, None) for p in preds}


def score(golds: Sequence[Mapping[str, Any]], preds: Sequence[Prediction]) -> dict[str, Any]:
    by_id = {p.id: p for p in preds}
    missing = [g["id"] for g in golds if g["id"] not in by_id]
    lat = sorted(p.latency_ms for p in preds if p.latency_ms is not None)
    out = metrics.summary(golds, answers(preds))
    out["n"] = len(golds)
    out["missing"] = len(missing)
    out["invalid"] = sum(not p.valid for p in preds)
    out["latency_ms"] = (
        {"p50": metrics.percentile(lat, 50), "p95": metrics.percentile(lat, 95), "n": len(lat)} if lat else None
    )
    out["tokens"] = {
        "input": sum(p.input_tokens for p in preds),
        "output": sum(p.output_tokens for p in preds),
    }
    out["cost_usd"] = sum(p.cost_usd for p in preds)
    return out
