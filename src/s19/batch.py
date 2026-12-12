"""Batch planning: which API work can wait, what it saves, and what waiting costs (mark M7).

Every email gets the local model's real-time pass first, so urgency is known before anything waits. An API
escalation can be deferred to the overnight batch only when the local pass says ``low`` urgency and the safety rule
did not fire. The cost of deferring is measured against the gold labels: an email that was really urgent but
waited is a miss, counted and reported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from s19.types import Prediction, Route

DEFERRABLE = frozenset({"low"})


def batch_ids(routes: Sequence[Route], small: Mapping[str, Prediction]) -> frozenset[str]:
    """API escalations whose local pass said low urgency (the rule never fired on them: they'd be 'rule')."""
    out = set()
    for r in routes:
        p = small.get(r.id)
        if r.destination == "api" and p is not None and p.valid and p.urgency in DEFERRABLE:
            out.add(r.id)
    return frozenset(out)


def deferral_misses(ids: frozenset[str], golds: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """How many deferred emails were really urgent or normal (gold labels)."""
    gold = {g["id"]: g for g in golds}
    return {
        "deferred": len(ids),
        "really_urgent": sum(1 for i in ids if gold[i]["urgency"] == "urgent"),
        "really_normal": sum(1 for i in ids if gold[i]["urgency"] == "normal"),
    }


def urgent_on_time(
    routes: Sequence[Route],
    golds: Sequence[Mapping[str, Any]],
    deferred: frozenset[str],
    realtime_seconds: Mapping[str, float],
    limit_seconds: float = 300.0,
    human_seconds: float = 900.0,
) -> dict[str, Any]:
    """Business outcome: share of truly urgent emails that reach the right queue within ``limit_seconds``.

    Right queue = correct intent and ``urgent``. Time = the email's measured real-time path; a person-routed email
    takes ``human_seconds`` (an assumption: a 15-minute review target); a deferred email misses by definition.
    """
    gold = {g["id"]: g for g in golds}
    urgent = [r for r in routes if gold[r.id]["urgency"] == "urgent"]
    ok = 0
    for r in urgent:
        g = gold[r.id]
        if r.id in deferred:
            continue
        if r.destination == "human":
            seconds = human_seconds
            right = True
        else:
            seconds = realtime_seconds.get(r.id, float("inf"))
            right = r.intent == g["intent"] and r.urgency == "urgent"
        if right and seconds <= limit_seconds:
            ok += 1
    n = len(urgent)
    return {"k": ok, "n": n, "rate": ok / n if n else None, "limit_seconds": limit_seconds}
