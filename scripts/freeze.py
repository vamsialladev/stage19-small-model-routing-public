"""Set the cascade threshold on validation and freeze every setting before the held-out set (amendment 004).

    python scripts/freeze.py                  # choose on validation, write results/threshold.json + frozen.json
    python scripts/freeze.py --check          # recompute every hash; exit 1 on any difference
    python scripts/freeze.py --check --code-only   # CI: code and data hashes only (the models are not in CI)

`results/frozen.json` is written once. After the first held-out claim it is never rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from s19 import metrics, runs
from s19.arms import api
from s19.prompting import pick_examples
from s19.redact import redact_all
from s19.routing import cascade
from s19.types import Prediction

AMENDMENT = "docs/amendment-004-freeze.md"
FROZEN = "results/frozen.json"
THRESHOLD = "results/threshold.json"

# Every file that turns an email into a score. Hashed with CRLF turned into LF (as scripts/check_pins.py does).
CODE = (
    "src/s19/arms/api.py",
    "src/s19/arms/local.py",
    "src/s19/batch.py",
    "src/s19/cost.py",
    "src/s19/data/generate.py",
    "src/s19/labels.py",
    "src/s19/metrics.py",
    "src/s19/prompting.py",
    "src/s19/redact.py",
    "src/s19/routing/cascade.py",
    "src/s19/routing/safety.py",
    "src/s19/routing/sensitivity.py",
    "src/s19/runs.py",
    "src/s19/types.py",
    "scripts/freeze.py",
    "scripts/run_arm.py",
    "scripts/score_final.py",
    "data/splits/validation.jsonl",
    "data/transfer/stage2.jsonl",
    "data/downloads.json",
)
# The models each arm runs with (git-ignored; checked on the laptop, not in CI).
MODELS = (
    "models/qwen3-0.6b/model.safetensors",  # B0, B5, and C's base
    "adapters/c/adapter_model.safetensors",  # C
    "adapters/c/adapter_config.json",
    "models/gguf/c-q4_k_m.gguf",  # D
    "tools/bin/llama-server.exe",  # D's server, llama.cpp b13006
)
VALIDATION_RUNS = {
    "A": "results/runs/val-1/A-validation.jsonl",
    "B0": "results/runs/val/B0-validation.jsonl",
    "B5": "results/runs/val/B5-validation.jsonl",
    "C": "results/runs/val/C-validation.jsonl",
    "D": "results/runs/val-q4/D-validation.jsonl",
}
LATENCY = {"C": "results/latency/lat-c.json", "D": "results/latency/lat-q4.json"}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    if path.suffix in {".py", ".json", ".jsonl", ".md", ".txt", ".toml"}:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
        return h.hexdigest()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_list(root: Path, rels: Sequence[str]) -> list[dict[str, str]]:
    """`[{"file", "sha256"}]`: a hash never shares a line with a name like `api.py`, which gitleaks' generic-api-key
    rule reads as a key (2026-12-12, a false positive, as with results/c-adapter.json)."""
    return [{"file": rel, "sha256": file_hash(root / rel)} for rel in rels]


def as_dict(entries: Sequence[Mapping[str, str]]) -> dict[str, str]:
    return {e["file"]: e["sha256"] for e in entries}


def text_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def choose_small_arm(c_rate: float, d_rate: float, c_p95: float, d_p95: float) -> dict[str, Any]:
    """Amendment 004 §1.2: D (Q4_K_M) if M4 holds on validation, else C."""
    accuracy_ok = 100 * d_rate >= 100 * c_rate - 1.0
    faster = d_p95 < c_p95
    arm = "D" if accuracy_ok and faster else "C"
    return {
        "arm": arm,
        "rule": "D if D joint >= C joint - 1.0 point and D p95 < C p95 (validation), else C",
        "c_joint": c_rate,
        "d_joint": d_rate,
        "c_p95_ms": c_p95,
        "d_p95_ms": d_p95,
        "latency_note": "provisional (shared laptop)",
    }


def b_star(b0_rate: float, b5_rate: float) -> str:
    return "B5" if b5_rate > b0_rate else "B0"


def m2(c_rate: float, bstar_rate: float) -> dict[str, Any]:
    diff = 100 * (c_rate - bstar_rate)
    return {"c": c_rate, "b_star": bstar_rate, "diff_points": diff, "pass": diff >= 5.0}


def m3(golds: Sequence[Mapping[str, Any]], answers: metrics.Answer) -> dict[str, Any]:
    """The small arm on personal-data emails (planted personal data): joint >= 85% and urgent recall >= 95%."""
    pii = [g for g in golds if g.get("pii") or g.get("has_pii")]
    joint = metrics.joint_accuracy(pii, answers)
    urgent = metrics.urgent_recall(pii, answers)
    ok = joint["rate"] is not None and joint["rate"] >= 0.85 and (urgent["rate"] or 0.0) >= 0.95
    return {"emails": len(pii), "joint": joint, "urgent_recall": urgent, "pass": ok}


def _preds(root: Path, rel: str) -> dict[str, Prediction]:
    return {p.id: p for p in runs.read_predictions(root / rel)}


def _rate(golds: Sequence[Mapping[str, Any]], preds: Mapping[str, Prediction]) -> float:
    return metrics.joint_accuracy(golds, runs.answers(list(preds.values())))["rate"]


def choose(root: Path) -> dict[str, Any]:
    """Every choice amendment 004 §1 makes on validation, with its evidence."""
    golds = runs.load_split("validation", root)
    preds = {arm: _preds(root, rel) for arm, rel in VALIDATION_RUNS.items()}
    rates = {arm: _rate(golds, p) for arm, p in preds.items()}
    p95 = {arm: json.loads((root / rel).read_text(encoding="utf-8"))["all"]["p95"] for arm, rel in LATENCY.items()}
    small = choose_small_arm(rates["C"], rates["D"], p95["C"], p95["D"])
    bstar = b_star(rates["B0"], rates["B5"])
    tuned = cascade.tune_threshold(golds, preds[small["arm"]], preds["A"])
    m2_val = m2(rates["C"], rates[bstar])
    m3_val = m3(golds, runs.answers(list(preds[small["arm"]].values())))
    return {
        "split": "validation",
        "rates": rates,
        "b_star": bstar,
        "small_arm": small,
        "m2_validation": m2_val,
        "m3_validation": m3_val,
        "fallback_to_1_7b": not (m2_val["pass"] and m3_val["pass"]),
        "threshold": tuned["threshold"],
        "target_joint_points": tuned["target"],
        "chosen": tuned["chosen"],
        "table": tuned["table"],
    }


def settings(root: Path, chosen: Mapping[str, Any], models: bool = True) -> dict[str, Any]:
    examples, _ = redact_all(pick_examples(runs.load_split("train", root)))
    out: dict[str, Any] = {
        "amendment": AMENDMENT,
        "amendment_sha256": file_hash(root / AMENDMENT),
        "small_arm": chosen["small_arm"]["arm"],
        "small_arm_gguf": "Q4_K_M" if chosen["small_arm"]["arm"] == "D" else None,
        "b_star": chosen["b_star"],
        "threshold": chosen["threshold"],
        "api": {"model": api.MODEL, "max_tokens": api.MAX_TOKENS, "effort": "low", "thinking": "disabled"},
        "examples": {"ids": [e["id"] for e in examples], "redacted_sha256": text_hash(examples)},
        "heldout_seal": runs.sealed_hash(root),
        "code": hash_list(root, CODE),
    }
    if models:
        out["models"] = hash_list(root, MODELS)
    return out


def check(root: Path, code_only: bool = False) -> list[str]:
    """Differences between results/frozen.json and the files now; empty means frozen."""
    path = root / FROZEN
    if not path.is_file():
        return [f"{FROZEN} is missing: run scripts/freeze.py first"]
    frozen = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in ("amendment_sha256", "heldout_seal", "code", "models", "examples") if k not in frozen]
    if missing:
        return [f"{FROZEN} lacks {', '.join(missing)}"]
    problems = []
    if file_hash(root / AMENDMENT) != frozen["amendment_sha256"]:
        problems.append(f"{AMENDMENT} changed")
    if runs.sealed_hash(root) != frozen["heldout_seal"]:
        problems.append("the held-out seal changed")
    groups = [("code", as_dict(frozen["code"]))] + ([] if code_only else [("models", as_dict(frozen["models"]))])
    for name, hashes in groups:
        for rel, digest in hashes.items():
            p = root / rel
            if not p.is_file():
                problems.append(f"{name}: {rel} is missing")
            elif file_hash(p) != digest:
                problems.append(f"{name}: {rel} changed")
    if set(as_dict(frozen["code"])) != set(CODE):
        problems.append("the list of frozen code files changed")
    if not code_only:
        examples, _ = redact_all(pick_examples(runs.load_split("train", root)))
        if text_hash(examples) != frozen["examples"]["redacted_sha256"]:
            problems.append("the six API examples changed")
    return problems


def freeze(root: Path) -> int:
    if (root / FROZEN).exists():
        print(f"REFUSED: {FROZEN} exists; it is written once (amendment 004 §2). Use --check.")
        return 2
    if runs.HeldoutGuard(root).entries():
        print("REFUSED: the held-out set has already been claimed; nothing can be chosen now.")
        return 2
    chosen = choose(root)
    (root / THRESHOLD).write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    if chosen["fallback_to_1_7b"]:
        print("STOP: M2 or M3 fails on validation; pre-registration section 4 switches to Qwen3-1.7B. Not frozen.")
        return 3
    frozen = settings(root, chosen)
    frozen["threshold_record_sha256"] = file_hash(root / THRESHOLD)
    (root / FROZEN).write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    c = chosen["chosen"]
    print(
        f"small arm {chosen['small_arm']['arm']}, B* {chosen['b_star']}, threshold {chosen['threshold']} "
        f"(validation cascade joint {c['joint_accuracy']:.1f}% vs target {chosen['target_joint_points']:.1f}%; "
        f"local {c['local']:.1%}, rule {c['rule']:.1%}, api {c['api']:.1%}, person {c['human']:.1%})"
    )
    print(f"wrote {THRESHOLD} and {FROZEN}")
    return 0


def main(argv: Sequence[str], root: Path = runs.ROOT) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    p.add_argument("--code-only", action="store_true", help="with --check: skip the model files (CI)")
    a = p.parse_args(list(argv))
    if not a.check:
        return freeze(root)
    problems = check(root, code_only=a.code_only)
    for line in problems:
        print("NOT FROZEN: " + line)
    if not problems:
        print("frozen: every hash matches " + FROZEN + (" (code and data only)" if a.code_only else ""))
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
