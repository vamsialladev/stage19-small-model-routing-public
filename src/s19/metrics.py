"""Pre-registered metrics (pre-registration 001, section 2), with 95% intervals. Pure functions."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from s19.labels import INTENTS

Gold = Mapping[str, Any]  # an email record: needs "id", "intent", "urgency"
Answer = Mapping[str, tuple[str | None, str | None]]  # id -> (intent, urgency); missing or None means wrong


def joint_correct(gold: Gold, answer: tuple[str | None, str | None] | None) -> bool:
    return answer is not None and answer[0] == gold["intent"] and answer[1] == gold["urgency"]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "lo": lo, "hi": hi}


def joint_accuracy(golds: Sequence[Gold], answers: Answer) -> dict[str, Any]:
    k = sum(joint_correct(g, answers.get(g["id"])) for g in golds)
    return rate(k, len(golds))


def intent_accuracy(golds: Sequence[Gold], answers: Answer) -> dict[str, Any]:
    k = sum(1 for g in golds if (answers.get(g["id"]) or (None, None))[0] == g["intent"])
    return rate(k, len(golds))


def urgency_accuracy(golds: Sequence[Gold], answers: Answer) -> dict[str, Any]:
    k = sum(1 for g in golds if (answers.get(g["id"]) or (None, None))[1] == g["urgency"])
    return rate(k, len(golds))


def intent_macro_f1(golds: Sequence[Gold], answers: Answer, labels: Iterable[str] = INTENTS) -> float:
    """Mean F1 over the intents that appear in the gold set (an absent intent would be 0/0)."""
    present = {g["intent"] for g in golds}
    scores = []
    for label in labels:
        if label not in present:
            continue
        tp = fp = fn = 0
        for g in golds:
            pred = (answers.get(g["id"]) or (None, None))[0]
            if pred == label and g["intent"] == label:
                tp += 1
            elif pred == label:
                fp += 1
            elif g["intent"] == label:
                fn += 1
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores) if scores else 0.0


def urgent_recall(golds: Sequence[Gold], answers: Answer) -> dict[str, Any]:
    urgent = [g for g in golds if g["urgency"] == "urgent"]
    k = sum(1 for g in urgent if (answers.get(g["id"]) or (None, None))[1] == "urgent")
    return rate(k, len(urgent))


def safety_recall(golds: Sequence[Gold], answers: Answer) -> dict[str, Any]:
    safety = [g for g in golds if g["intent"] == "safety_emergency"]
    k = sum(1 for g in safety if (answers.get(g["id"]) or (None, None))[0] == "safety_emergency")
    return rate(k, len(safety))


def false_safety_alarms(golds: Sequence[Gold], answers: Answer) -> dict[str, Any]:
    others = [g for g in golds if g["intent"] != "safety_emergency"]
    k = sum(1 for g in others if (answers.get(g["id"]) or (None, None))[0] == "safety_emergency")
    return rate(k, len(others))


def paired_bootstrap_diff(
    golds: Sequence[Gold], a: Answer, b: Answer, iters: int = 2000, seed: int = 19
) -> dict[str, float]:
    """Joint accuracy of a minus b, in points, with a 95% paired bootstrap interval."""
    n = len(golds)
    if n == 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0}
    da = [joint_correct(g, a.get(g["id"])) for g in golds]
    db = [joint_correct(g, b.get(g["id"])) for g in golds]
    point = 100.0 * (sum(da) - sum(db)) / n
    rng = random.Random(seed)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(100.0 * sum(da[i] - db[i] for i in idx) / n)
    diffs.sort()
    return {"diff": point, "lo": diffs[int(0.025 * iters)], "hi": diffs[int(0.975 * iters) - 1]}


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def by_slice(golds: Sequence[Gold], answers: Answer, key: str = "slices") -> dict[str, dict[str, Any]]:
    """Joint accuracy for each slice tag (an email can be in several) and each bank."""
    groups: dict[str, list[Gold]] = {}
    for g in golds:
        for tag in g.get(key, []) or ["(none)"]:
            groups.setdefault(tag, []).append(g)
        groups.setdefault(f"bank:{g.get('bank', '?')}", []).append(g)
    return {tag: joint_accuracy(items, answers) for tag, items in sorted(groups.items())}


def summary(golds: Sequence[Gold], answers: Answer) -> dict[str, Any]:
    return {
        "joint_accuracy": joint_accuracy(golds, answers),
        "intent_accuracy": intent_accuracy(golds, answers),
        "urgency_accuracy": urgency_accuracy(golds, answers),
        "intent_macro_f1": intent_macro_f1(golds, answers),
        "urgent_recall": urgent_recall(golds, answers),
        "safety_recall": safety_recall(golds, answers),
        "false_safety_alarms": false_safety_alarms(golds, answers),
    }
