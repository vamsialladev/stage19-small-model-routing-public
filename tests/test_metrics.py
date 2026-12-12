"""Metrics: hand-checked numbers."""

from __future__ import annotations

import pytest

from s19 import metrics as m

GOLDS = [
    {"id": "1", "intent": "billing", "urgency": "low", "slices": ["typo"], "bank": "A"},
    {"id": "2", "intent": "safety_emergency", "urgency": "urgent", "slices": [], "bank": "A"},
    {"id": "3", "intent": "maintenance", "urgency": "urgent", "slices": ["typo", "pii"], "bank": "B"},
    {"id": "4", "intent": "billing", "urgency": "normal", "slices": [], "bank": "B"},
]
ANS = {
    "1": ("billing", "low"),  # right
    "2": ("maintenance", "urgent"),  # wrong intent, right urgency
    "3": ("maintenance", "urgent"),  # right
    "4": (None, None),  # invalid
}


def test_joint_intent_urgency() -> None:
    assert m.joint_accuracy(GOLDS, ANS)["k"] == 2
    assert m.intent_accuracy(GOLDS, ANS)["k"] == 2
    assert m.urgency_accuracy(GOLDS, ANS)["k"] == 3
    assert m.joint_accuracy(GOLDS, {})["k"] == 0  # a missing answer is wrong


def test_recalls_and_false_alarms() -> None:
    assert m.urgent_recall(GOLDS, ANS)["k"] == 2 and m.urgent_recall(GOLDS, ANS)["n"] == 2
    assert m.safety_recall(GOLDS, ANS)["k"] == 0
    alarms = m.false_safety_alarms(GOLDS, {**ANS, "4": ("safety_emergency", "urgent")})
    assert (alarms["k"], alarms["n"]) == (1, 3)


def test_macro_f1() -> None:
    # billing: tp1 fp0 fn1 -> 2/3; safety: tp0 -> 0; maintenance: tp1 fp1 fn0 -> 2/3
    assert m.intent_macro_f1(GOLDS, ANS) == pytest.approx((2 / 3 + 0 + 2 / 3) / 3)
    assert m.intent_macro_f1([], {}) == 0.0


def test_wilson() -> None:
    lo, hi = m.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert m.wilson(0, 0) == (0.0, 1.0)
    assert m.rate(0, 0)["rate"] is None


def test_paired_bootstrap() -> None:
    better = {**ANS, "2": ("safety_emergency", "urgent")}
    d = m.paired_bootstrap_diff(GOLDS, better, ANS, iters=500)
    assert d["diff"] == pytest.approx(25.0)
    assert d["lo"] <= d["diff"] <= d["hi"]
    assert m.paired_bootstrap_diff([], {}, {}) == {"diff": 0.0, "lo": 0.0, "hi": 0.0}


def test_percentile() -> None:
    assert m.percentile([], 95) is None
    vals = list(range(1, 101))
    assert m.percentile(vals, 50) == 50
    assert m.percentile(vals, 95) == 95
    assert m.percentile([7.0], 95) == 7.0


def test_by_slice_and_summary() -> None:
    s = m.by_slice(GOLDS, ANS)
    assert s["typo"]["k"] == 2 and s["typo"]["n"] == 2
    assert s["(none)"]["n"] == 2
    assert s["bank:B"]["k"] == 1
    assert set(m.summary(GOLDS, ANS)) >= {"joint_accuracy", "urgent_recall", "safety_recall", "intent_macro_f1"}
