"""Safety rule, personal-data detector, cascade, threshold tuner, batch planner and cost model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from s19 import batch, cost
from s19.routing import cascade as c
from s19.routing.safety import new_message, safety_hits
from s19.routing.sensitivity import detect, has_personal_data
from s19.types import Prediction, Route

ROOT = Path(__file__).resolve().parents[1]


# ---------- safety rule ----------


@pytest.mark.parametrize(
    "text,hit",
    [
        ("There's smoke in the hallway", "smoke"),
        ("I smell GAS near the stove", "gas"),
        ("the bathroom is flooding", "flood"),
        ("my son can't breathe", "can't breathe"),
        ("Hay humo en el pasillo", "es:humo"),
        ("Il y a de la fumée", "fr:fumée"),
        ("he is injured", "injury"),
    ],
)
def test_safety_rule_fires(text: str, hit: str) -> None:
    assert hit in safety_hits("", text)


@pytest.mark.parametrize(
    "text", ["We'd like a non-smoking room", "The fireplace is lovely", "Is there a gas station near?x"]
)
def test_safety_rule_word_boundaries(text: str) -> None:
    hits = safety_hits("", text)
    assert "smoke" not in hits and "fire" not in hits
    if "gas station" in text:
        assert "gas" in hits  # a known false alarm of the pre-registered list, kept and measured


def test_safety_rule_ignores_quoted_text() -> None:
    body = "Please change my dates.\n\n> On Monday, Front Desk wrote:\n> The fire drill is at 10."
    assert safety_hits("Dates", body) == []
    assert new_message(body) == "Please change my dates.\n"


# ---------- personal-data detector ----------


@pytest.mark.parametrize(
    "body,kind",
    [
        ("Write to me at ana.p@example.org please", "email"),
        ("Call +1 555-0142 any time", "phone"),
        ("Booking BR-1042 needs a change", "booking_ref"),
        ("It's the card ending in 4417.", "card"),
        ("Ship it to 12 Harbor St, Fairview", "address"),
        ("Hello, my name is Dana Whitfield and I have a question.", "name"),
        ("We want to surprise one of your guests, Elena Marsh, tonight.", "name"),
        ("Can I check out late?\n\nKind regards,\nMateo Ferreira", "name"),
        ("can i get late chekout?\n\nthx aisha", "name"),
    ],
)
def test_detector_finds_each_kind(body: str, kind: str) -> None:
    assert kind in {f.type for f in detect("", body)}


@pytest.mark.parametrize(
    "body",
    [
        "Can I check out late?\n\nThanks,\nSent from my phone",
        "What time is breakfast?\n\nCheers,\n- room 412",
        "Is the pool open?\n\nThank you,\nA guest",
        "The TV remote isn't working. Could someone look into it today?",
        "We're staying in room 214. Fresh towels please.\n\nThanks!",
    ],
)
def test_detector_leaves_anonymous_emails_alone(body: str) -> None:
    assert detect("Question", body) == []
    assert not has_personal_data("Question", body)


def test_detector_ignores_quoted_text() -> None:
    body = "Is parking free?\n\n> On Monday, Ana Silva <ana@example.com> wrote:\n> see you"
    assert detect("", body) == []


def test_detector_on_committed_splits_misses_nothing_with_planted_data() -> None:
    rows = [json.loads(x) for x in (ROOT / "data/splits/validation.jsonl").read_text("utf-8").splitlines()]
    missed = [r["id"] for r in rows if r["pii"] and not has_personal_data(r["subject"], r["body"])]
    false_pos = [r["id"] for r in rows if not r["pii"] and has_personal_data(r["subject"], r["body"])]
    assert missed == []
    assert false_pos == []


# ---------- cascade ----------


def _email(i: str, body: str = "The TV remote is broken.", split: str = "validation", **kw: object) -> dict:
    return {
        "id": i,
        "subject": "Room",
        "body": body,
        "intent": "maintenance",
        "urgency": "normal",
        "split": split,
        **kw,
    }


def _p(i: str, intent: str, urg: str, conf: float | None = None, valid: bool = True, arm: str = "c") -> Prediction:
    return Prediction(i, arm, intent, urg, valid, conf, 10.0, 100, 10)


def test_route_order() -> None:
    small = _p("x", "maintenance", "normal", 0.9)
    api = _p("x", "billing", "low", arm="a")
    smoke = _email("x", "There is smoke in my room!")
    assert c.route_one(smoke, small, api, 0.5).destination == "rule"
    assert c.route_one(smoke, small, api, 0.5).intent == "safety_emergency"
    assert c.route_one(_email("x"), small, api, 0.5).destination == "local"
    low = _p("x", "maintenance", "normal", 0.2)
    assert c.route_one(_email("x"), low, api, 0.5).destination == "api"
    assert c.route_one(_email("x"), low, api, 0.5).intent == "billing"
    pii = _email("x", "The TV remote is broken.\n\nBest,\nIngrid Lindqvist")
    r = c.route_one(pii, low, api, 0.5)
    assert r.destination == "human" and r.personal_data
    assert c.route_one(_email("x"), None, None, 0.5).destination == "api"
    assert c.route_one(_email("x"), _p("x", "x", "y", 0.99, valid=False), api, 0.5).destination == "api"
    bad_api = _p("x", "billing", "low", valid=False, arm="a")
    assert c.route_one(_email("x"), low, bad_api, 0.5).intent is None


def test_personal_data_never_reaches_the_api() -> None:
    emails = [_email(str(i), f"Remote broken.\n\nRegards,\nPerson{chr(65 + i)} Name") for i in range(5)]
    small = {e["id"]: _p(e["id"], "maintenance", "normal", 0.0) for e in emails}
    api = {e["id"]: _p(e["id"], "maintenance", "normal", arm="a") for e in emails}
    routes = c.route_all(emails, small, api, threshold=1.0)
    assert {r.destination for r in routes} == {"human"}
    golds = [{**e, "pii": [{"type": "name"}]} for e in emails]
    assert c.personal_data_sent_to_api(routes, golds) == 0
    leaky = [Route(e["id"], "api", "maintenance", "normal", False, "") for e in emails]
    assert c.personal_data_sent_to_api(leaky, golds) == 5


def test_answers_counts_people_both_ways() -> None:
    golds = [_email("1"), _email("2")]
    routes = [Route("1", "human", None, None, True, ""), Route("2", "local", "maintenance", "normal", False, "")]
    assert c.answers(routes, golds)["1"] == ("maintenance", "normal")
    assert c.answers(routes, golds, human_correct=False)["1"] == (None, None)
    assert c.shares(routes) == {"rule": 0.0, "local": 0.5, "api": 0.0, "human": 0.5}


def test_tuner_picks_the_lowest_threshold_within_tolerance() -> None:
    emails = [_email(str(i)) for i in range(10)]
    # Small model: right and confident on 0..6, wrong and unsure on 7..9. API right everywhere.
    small = {str(i): _p(str(i), "maintenance", "normal", 0.9) for i in range(7)}
    small |= {str(i): _p(str(i), "billing", "low", 0.3) for i in range(7, 10)}
    api = {str(i): _p(str(i), "maintenance", "normal", arm="a") for i in range(10)}
    out = c.tune_threshold(emails, small, api)
    assert out["threshold"] == pytest.approx(0.9)
    assert out["chosen"]["joint_accuracy"] == pytest.approx(100.0)
    assert out["chosen"]["api"] == pytest.approx(0.3)


def test_tuner_falls_back_to_always_escalate() -> None:
    emails = [_email(str(i)) for i in range(4)]
    small = {str(i): _p(str(i), "billing", "low", 0.99) for i in range(4)}  # confidently wrong
    api = {str(i): _p(str(i), "maintenance", "normal", arm="a") for i in range(4)}
    assert c.tune_threshold(emails, small, api)["threshold"] == pytest.approx(1.01)


def test_tuner_refuses_heldout() -> None:
    emails = [_email("1"), _email("2", split="heldout-a")]
    with pytest.raises(ValueError, match="validation only"):
        c.tune_threshold(emails, {}, {})


def test_tuner_target_falls_short_of_everything() -> None:
    # Nothing reaches the target: the last candidate (always escalate) is chosen.
    emails = [_email("1")]
    out = c.tune_threshold(emails, {"1": _p("1", "billing", "low", 0.5)}, {}, tolerance_points=-50)
    assert out["threshold"] == pytest.approx(1.01)


# ---------- batch ----------


def test_batch_defers_only_low_urgency_escalations() -> None:
    routes = [
        Route("1", "api", "information", "low", False, ""),
        Route("2", "api", "maintenance", "urgent", False, ""),
        Route("3", "local", "information", "low", False, ""),
        Route("4", "rule", "safety_emergency", "urgent", False, ""),
    ]
    small = {
        "1": _p("1", "information", "low", 0.4),
        "2": _p("2", "maintenance", "urgent", 0.4),
        "3": _p("3", "information", "low", 0.9),
        "4": _p("4", "information", "low", 0.1),
    }
    ids = batch.batch_ids(routes, small)
    assert ids == frozenset({"1"})
    golds = [{"id": "1", "urgency": "urgent", "intent": "information"}]
    assert batch.deferral_misses(ids, golds) == {"deferred": 1, "really_urgent": 1, "really_normal": 0}


def test_urgent_on_time() -> None:
    golds = [
        {"id": "1", "intent": "maintenance", "urgency": "urgent"},
        {"id": "2", "intent": "maintenance", "urgency": "urgent"},
        {"id": "3", "intent": "billing", "urgency": "urgent"},
        {"id": "4", "intent": "billing", "urgency": "urgent"},
        {"id": "5", "intent": "billing", "urgency": "low"},
    ]
    routes = [
        Route("1", "local", "maintenance", "urgent", False, ""),  # on time
        Route("2", "local", "maintenance", "normal", False, ""),  # wrong urgency
        Route("3", "human", None, None, True, ""),  # 15 minutes: late
        Route("4", "api", "billing", "urgent", False, ""),  # deferred: misses
        Route("5", "local", "billing", "low", False, ""),
    ]
    out = batch.urgent_on_time(routes, golds, frozenset({"4"}), {"1": 0.3, "2": 0.3, "4": 1.0})
    assert (out["k"], out["n"]) == (1, 4)
    assert batch.urgent_on_time([], [], frozenset(), {})["rate"] is None


# ---------- cost ----------


def test_api_cost_and_batch_price() -> None:
    assert cost.api_cost(1_000_000, 0) == pytest.approx(0.10)
    assert cost.api_cost(0, 1_000_000) == pytest.approx(0.50)
    assert cost.api_cost(1_000_000, 1_000_000, batch=True) == pytest.approx(0.30)
    preds = [_p("1", "a", "b"), _p("2", "a", "b")]
    assert cost.mean_api_cost(preds) == pytest.approx((100 * 0.1 + 10 * 0.5) / 1e6)
    assert cost.mean_api_cost([]) == 0.0


def test_local_and_review_costs() -> None:
    base = cost.SCENARIOS[1]
    assert cost.local_cost_per_email(base) == pytest.approx(40 / 30_000)
    assert cost.review_cost(base) == pytest.approx(0.5 * 25 / 60)


def test_cascade_and_api_only_costs() -> None:
    base = cost.SCENARIOS[1]
    routes = [
        Route("1", "local", "a", "b", False, ""),
        Route("2", "api", "a", "b", False, ""),
        Route("3", "api", "a", "b", False, ""),
        Route("4", "human", None, None, True, ""),
    ]
    out = cost.cascade(routes, 0.0002, base, batch_ids=frozenset({"3"}))
    local = 40 / 30_000
    assert out["per_email"] == pytest.approx(local + (0.0002 + 0.0001) / 4)
    assert out["workflow_per_email"] == pytest.approx(out["per_email"] + cost.review_cost(base) / 4)
    assert out["per_1000"] == pytest.approx(1000 * out["per_email"])
    api = cost.api_only(0.0002, base)
    assert api["per_1000"] == pytest.approx(0.2)
    assert api["per_month"] == pytest.approx(0.0002 * 1000 * 30)


def test_break_even_and_table() -> None:
    assert cost.break_even_emails_per_day(0.0002, 40.0) == pytest.approx(40 / (30 * 0.0002))
    assert cost.break_even_emails_per_day(0.0, 40.0) is None
    rows = {"API only": {"pessimistic": 0.2, "base": 0.2, "optimistic": 0.2}}
    lines = cost.scenario_table(rows)
    assert lines[0].startswith("| Option | pessimistic")
    assert lines[2] == "| API only | $0.2000 | $0.2000 | $0.2000 |"


def test_prediction_round_trip() -> None:
    p = _p("1", "billing", "low", 0.5)
    assert Prediction.from_dict({**p.as_dict(), "extra": 1}) == p
