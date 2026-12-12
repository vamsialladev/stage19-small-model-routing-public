"""The routing cascade and its threshold tuner (pre-registration 001, section 4; amendment 002).

Order for one email:

1. The safety keyword rule fires: answer ``safety_emergency`` + ``urgent`` at once (destination "rule").
2. The small model is confident (valid answer, confidence >= threshold): use its answer ("local").
3. Not confident and the email has personal data: a person labels it ("human"); never the API.
4. Not confident, no personal data: the API model answers ("api").

The small model's answer can still set ``safety_emergency``; the rule only adds catches, never removes them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from s19 import metrics
from s19.routing.safety import safety_hits
from s19.routing.sensitivity import has_personal_data
from s19.types import Prediction, Route

Email = Mapping[str, Any]
Detector = Callable[[str, str], bool]
Rule = Callable[[str, str], list[str]]


def route_one(
    email: Email,
    small: Prediction | None,
    api: Prediction | None,
    threshold: float,
    detector: Detector = has_personal_data,
    rule: Rule = safety_hits,
) -> Route:
    pii = detector(email["subject"], email["body"])
    hits = rule(email["subject"], email["body"])
    if hits:
        return Route(email["id"], "rule", "safety_emergency", "urgent", pii, "safety rule: " + ", ".join(hits))
    confident = small is not None and small.valid and (small.confidence or 0.0) >= threshold
    if confident and small is not None:
        return Route(email["id"], "local", small.intent, small.urgency, pii, f"confidence {small.confidence:.3f}")
    if pii:
        return Route(email["id"], "human", None, None, True, "personal data and not confident: to a person")
    if api is None:
        return Route(email["id"], "api", None, None, False, "escalated but no API answer recorded")
    return Route(email["id"], "api", api.intent if api.valid else None, api.urgency if api.valid else None, False, "")


def route_all(
    emails: Sequence[Email],
    small: Mapping[str, Prediction],
    api: Mapping[str, Prediction],
    threshold: float,
    detector: Detector = has_personal_data,
    rule: Rule = safety_hits,
) -> list[Route]:
    return [route_one(e, small.get(e["id"]), api.get(e["id"]), threshold, detector, rule) for e in emails]


def answers(routes: Sequence[Route], golds: Sequence[Email], human_correct: bool = True) -> metrics.Answer:
    """Final labels per email. A person's label is the gold label when ``human_correct`` (amendment 002);
    with ``human_correct=False`` it counts as wrong (the lower bound reported beside it)."""
    gold_by_id = {g["id"]: g for g in golds}
    out: dict[str, tuple[str | None, str | None]] = {}
    for r in routes:
        if r.destination == "human":
            g = gold_by_id[r.id]
            out[r.id] = (g["intent"], g["urgency"]) if human_correct else (None, None)
        else:
            out[r.id] = (r.intent, r.urgency)
    return out


def shares(routes: Sequence[Route]) -> dict[str, float]:
    n = len(routes) or 1
    return {d: sum(1 for r in routes if r.destination == d) / n for d in ("rule", "local", "api", "human")}


def personal_data_sent_to_api(routes: Sequence[Route], golds: Sequence[Email]) -> int:
    """Mark M5: emails with planted personal data (ground truth) that the cascade sent to the API."""
    planted = {g["id"] for g in golds if g.get("pii") or g.get("has_pii")}
    return sum(1 for r in routes if r.destination == "api" and r.id in planted)


def tune_threshold(
    validation: Sequence[Email],
    small: Mapping[str, Prediction],
    api: Mapping[str, Prediction],
    tolerance_points: float = 1.0,
    detector: Detector = has_personal_data,
    rule: Rule = safety_hits,
) -> dict[str, Any]:
    """The lowest threshold whose cascade joint accuracy on validation is within ``tolerance_points`` of API-only.

    Refuses any record that is not from the validation split: the held-out set is never used to tune.
    """
    bad = [e["id"] for e in validation if e.get("split") != "validation"]
    if bad:
        raise ValueError(f"threshold tuning uses validation only; got {len(bad)} other records, e.g. {bad[0]}")
    api_only = {e["id"]: _pair(api.get(e["id"])) for e in validation}
    target = 100.0 * metrics.joint_accuracy(validation, api_only)["rate"] - tolerance_points
    candidates = sorted({0.0, 1.01} | {p.confidence for p in small.values() if p.confidence is not None})
    table = []
    chosen = None
    for t in candidates:
        routes = route_all(validation, small, api, t, detector, rule)
        acc = 100.0 * metrics.joint_accuracy(validation, answers(routes, validation))["rate"]
        row = {"threshold": t, "joint_accuracy": acc, **shares(routes)}
        table.append(row)
        if chosen is None and acc >= target:
            chosen = row
    if chosen is None:
        chosen = table[-1]
    return {"threshold": chosen["threshold"], "target": target, "chosen": chosen, "table": table}


def _pair(p: Prediction | None) -> tuple[str | None, str | None] | None:
    if p is None or not p.valid:
        return None
    return (p.intent, p.urgency)
