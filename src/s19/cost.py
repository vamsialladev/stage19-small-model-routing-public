"""Unit economics (pre-registration 001, section 5). Every assumption is a named input; nothing is measured here.

Measured inputs (tokens, latency) come from stored runs. Assumptions (volume, hosting, review time, hourly rate)
come in three scenarios: pessimistic, base, optimistic. Results built on them are estimates and are labelled so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from s19.types import Prediction, Route


@dataclass(frozen=True)
class Prices:
    """US dollars per million tokens."""

    input: float = 0.10
    output: float = 0.50
    batch_discount: float = 0.50  # batch price = (1 - discount) x real-time price


HAIKU_5_5 = Prices()


@dataclass(frozen=True)
class Scenario:
    name: str
    emails_per_day: int
    host_usd_per_month: float
    review_minutes: float
    hourly_rate_usd: float


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("pessimistic", 300, 80.0, 1.0, 30.0),
    Scenario("base", 1000, 40.0, 0.5, 25.0),
    Scenario("optimistic", 3000, 20.0, 0.3, 22.0),
)


def api_cost(input_tokens: int, output_tokens: int, prices: Prices = HAIKU_5_5, batch: bool = False) -> float:
    usd = (input_tokens * prices.input + output_tokens * prices.output) / 1_000_000
    return usd * (1 - prices.batch_discount) if batch else usd


def local_cost_per_email(s: Scenario) -> float:
    """A fixed-price CPU host spread over the month's emails (an estimate from the scenario's assumptions)."""
    return s.host_usd_per_month / (s.emails_per_day * 30)


def review_cost(s: Scenario) -> float:
    return s.review_minutes * s.hourly_rate_usd / 60


def mean_api_cost(preds: Sequence[Prediction], prices: Prices = HAIKU_5_5, batch: bool = False) -> float:
    """Mean measured API cost per email from stored token counts."""
    if not preds:
        return 0.0
    return sum(api_cost(p.input_tokens, p.output_tokens, prices, batch) for p in preds) / len(preds)


def api_only(api_cost_per_email: float, s: Scenario) -> dict[str, float]:
    per_email = api_cost_per_email
    return {"per_email": per_email, "per_1000": 1000 * per_email, "per_month": per_email * s.emails_per_day * 30}


def cascade(
    routes: Sequence[Route],
    api_cost_per_email: float,
    s: Scenario,
    batch_ids: frozenset[str] = frozenset(),
    prices: Prices = HAIKU_5_5,
) -> dict[str, float]:
    """Blended cost per email: every email pays its share of the local host; escalations pay the API (at the
    batch price if deferred); person-routed emails pay review time (the 'completed workflow' cost)."""
    n = len(routes) or 1
    local = local_cost_per_email(s)
    api_ids = [r.id for r in routes if r.destination == "api"]
    api_usd = sum(api_cost_per_email * ((1 - prices.batch_discount) if i in batch_ids else 1.0) for i in api_ids)
    human = sum(1 for r in routes if r.destination == "human")
    classify = local + api_usd / n
    workflow = classify + human * review_cost(s) / n
    return {
        "per_email": classify,
        "per_1000": 1000 * classify,
        "workflow_per_email": workflow,
        "workflow_per_1000": 1000 * workflow,
        "per_month": workflow * s.emails_per_day * 30,
    }


def break_even_emails_per_day(api_cost_per_email: float, host_usd_per_month: float) -> float | None:
    """Daily volume above which a fixed-price host costs less than the API for every email. None if never."""
    if api_cost_per_email <= 0:
        return None
    return host_usd_per_month / (30 * api_cost_per_email)


def scenario_table(rows: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Markdown rows: one line per option, columns per scenario (values already in dollars per 1,000)."""
    header = "| Option | " + " | ".join(s.name for s in SCENARIOS) + " |"
    sep = "|---|" + "---|" * len(SCENARIOS)
    lines = [header, sep]
    for name, by_scenario in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"${by_scenario[s.name]:.4f}" for s in SCENARIOS) + " |")
    return lines
