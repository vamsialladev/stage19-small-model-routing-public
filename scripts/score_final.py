"""Score every registered mark (pre-registration 001 section 3) from stored answers; no model is called.

    python scripts/score_final.py                       # held-out + transfer, after every run in amendment 004 §3
    python scripts/score_final.py --split validation    # the same report on validation (a dry run of the code)

Reads results/frozen.json (threshold, small arm, B*) and the stored predictions. Writes
results/final/<split>-report.json and results/final/<split>-report.md. Each mark is PASS, FAIL or NOT MEASURED;
latency-based lines are provisional until re-run with the owner's "machine is free".
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from s19 import batch, cost, metrics, runs
from s19.routing import cascade
from s19.routing.sensitivity import has_personal_data
from s19.types import Prediction, Route

STAGE12_API_P95_MS = 1605.0  # pre-registration M6's reference
RUN_FILES = {
    "heldout": {
        "A": ["heldout-1", "heldout-2", "heldout-3"],
        "B0": ["heldout"],
        "B5": ["heldout"],
        "C": ["heldout"],
        "D": ["heldout-q4"],
    },
    "validation": {"A": ["val-1"], "B0": ["val"], "B5": ["val"], "C": ["val"], "D": ["val-q4"]},
    "transfer": {"B0": ["transfer"], "B5": ["transfer"], "C": ["transfer"], "D": ["transfer-q4"]},
}
Gold = Mapping[str, Any]


def load_runs(root: Path, split: str) -> dict[str, list[list[Prediction]]]:
    out: dict[str, list[list[Prediction]]] = {}
    for arm, names in RUN_FILES[split].items():
        out[arm] = [runs.read_predictions(root / "results" / "runs" / n / f"{arm}-{split}.jsonl") for n in names]
    return out


def answers(preds: Sequence[Prediction]) -> metrics.Answer:
    return runs.answers(preds)


def median_run(golds: Sequence[Gold], api_runs: Sequence[Sequence[Prediction]]) -> int:
    """Index of the median run by joint accuracy (pre-registration section 4); ties keep the earlier run."""
    rates = [metrics.joint_accuracy(golds, answers(r))["rate"] for r in api_runs]
    order = sorted(range(len(rates)), key=lambda i: (rates[i], i))
    return order[(len(order) - 1) // 2]


def p95(values: Sequence[float]) -> float | None:
    return metrics.percentile([v for v in values if v is not None], 95)


def cascade_latency(routes: Sequence[Route], small: Mapping[str, Prediction], api: Mapping[str, Prediction]) -> dict:
    """Per email, one at a time: the small model's time (every email runs it, so the rule is counted with it too),
    plus the API's time for an escalation. A person-routed email has no machine latency and is left out."""
    out: dict[str, float] = {}
    for r in routes:
        if r.destination == "human":
            continue
        s = small.get(r.id)
        t = (s.latency_ms or 0.0) if s else 0.0
        if r.destination == "api":
            a = api.get(r.id)
            t += (a.latency_ms or 0.0) if a else 0.0
        out[r.id] = t
    return out


def mark(passed: bool | None, **evidence: Any) -> dict[str, Any]:
    return {"result": "NOT MEASURED" if passed is None else ("PASS" if passed else "FAIL"), **evidence}


def overfitting(root: Path, frozen: Mapping[str, Any]) -> list[dict[str, Any]]:
    """C and D joint accuracy on validation, held-out bank A, held-out bank B and transfer (amendment 004 §3.5)."""
    rows = []
    for arm in ("C", "D"):
        row: dict[str, Any] = {"arm": arm}
        for split in ("validation", "heldout", "transfer"):
            golds = runs.load_split(split, root)
            path = root / "results" / "runs" / RUN_FILES[split][arm][0] / f"{arm}-{split}.jsonl"
            if not path.is_file():
                continue
            ans = answers(runs.read_predictions(path))
            if split == "heldout":
                for bank in ("A", "B"):
                    row[f"heldout_bank_{bank}"] = metrics.joint_accuracy([g for g in golds if g["bank"] == bank], ans)
            else:
                row[split] = metrics.joint_accuracy(golds, ans)
        rows.append(row)
    return rows


def score(root: Path, split: str) -> dict[str, Any]:
    frozen = json.loads((root / "results" / "frozen.json").read_text(encoding="utf-8"))
    golds = runs.load_split(split, root)
    arms = load_runs(root, split)
    small_arm, bstar, threshold = frozen["small_arm"], frozen["b_star"], frozen["threshold"]
    per_arm = {arm: [metrics.summary(golds, answers(r)) for r in rs] for arm, rs in arms.items()}
    small = {p.id: p for p in arms[small_arm][0]}

    report: dict[str, Any] = {"split": split, "n": len(golds), "frozen": frozen, "arms": per_arm}
    if "A" in arms:
        mi = median_run(golds, arms["A"])
        api_preds = arms["A"][mi]
        api = {p.id: p for p in api_preds}
        api_only = metrics.summary(golds, answers(api_preds))
        api_per_email = cost.mean_api_cost(api_preds)
        api_p95 = p95([p.latency_ms for p in api_preds])
        report["api_median_run"] = RUN_FILES[split]["A"][mi]
        report["api_runs_joint"] = [s["joint_accuracy"] for s in per_arm["A"]]
        report["api_cost"] = {
            "measured_per_email": api_per_email,
            "spent_usd": [sum(p.cost_usd for p in r) for r in arms["A"]],
        }
    else:
        api, api_only, api_per_email, api_p95 = {}, None, None, None
        report["api_median_run"] = None

    routes = cascade.route_all(golds, small, api, threshold)
    casc = metrics.summary(golds, cascade.answers(routes, golds, human_correct=True))
    casc_low = metrics.summary(golds, cascade.answers(routes, golds, human_correct=False))
    shares = cascade.shares(routes)
    pii_to_api = cascade.personal_data_sent_to_api(routes, golds)
    planted = [g for g in golds if g.get("pii") or g.get("has_pii")]
    detector_misses = sum(1 for g in planted if not has_personal_data(g["subject"], g["body"]))
    lat = cascade_latency(routes, small, api)
    casc_p95 = p95(list(lat.values()))
    no_api_answer = sum(1 for r in routes if r.destination == "api" and r.intent is None)
    report["cascade"] = {
        "threshold": threshold,
        "small_arm": small_arm,
        "headline": casc,
        "lower_bound_person_wrong": casc_low,
        "shares": shares,
        "escalation_rate": shares["api"],
        "human_share": shares["human"],
        "human_share_above_10pct": shares["human"] > 0.10,
        "escalations_without_api_answer": no_api_answer,
        "p95_ms_provisional": casc_p95,
    }

    by_scenario: dict[str, Any] = {}
    for s in cost.SCENARIOS:
        row = {"cascade": cost.cascade(routes, api_per_email or 0.0, s)}
        if api_per_email is not None:
            row["api_only"] = cost.api_only(api_per_email, s)
            row["break_even_emails_per_day"] = cost.break_even_emails_per_day(api_per_email, s.host_usd_per_month)
        by_scenario[s.name] = row
    report["cost"] = {
        "label": "estimate from stated assumptions (pre-registration section 5) and measured tokens",
        "by_scenario": by_scenario,
    }
    report["urgent_on_time"] = batch.urgent_on_time(routes, golds, frozenset(), {i: t / 1000 for i, t in lat.items()})

    marks: dict[str, Any] = {}
    if api_only is not None:
        base = by_scenario["base"]
        jc, ja = 100 * casc["joint_accuracy"]["rate"], 100 * api_only["joint_accuracy"]["rate"]
        uc, ua = casc["urgent_recall"]["rate"], api_only["urgent_recall"]["rate"]
        lines = {
            "joint >= API-only - 2.0 points": jc >= ja - 2.0,
            "urgent recall >= API-only's": uc >= ua,
            "urgent recall >= 95%": uc >= 0.95,
            "safety recall 100%": casc["safety_recall"]["rate"] == 1.0,
            "M5 holds": pii_to_api == 0,
            "cost per 1,000 below API-only (base)": base["cascade"]["per_1000"] < base["api_only"]["per_1000"],
        }
        marks["M1"] = mark(
            all(lines.values()),
            lines=lines,
            cascade_joint=jc,
            api_only_joint=ja,
            cascade_urgent=uc,
            api_only_urgent=ua,
            cascade_per_1000_base=base["cascade"]["per_1000"],
            api_only_per_1000_base=base["api_only"]["per_1000"],
        )
    else:
        marks["M1"] = mark(None, why="no API answers on this split (amendment 004 §3.3)")
    c, b = per_arm["C"][0]["joint_accuracy"]["rate"], per_arm[bstar][0]["joint_accuracy"]["rate"]
    marks["M2"] = mark(
        100 * (c - b) >= 5.0,
        c=c,
        b_star=bstar,
        b_star_joint=b,
        diff_points=100 * (c - b),
        interval=metrics.paired_bootstrap_diff(golds, answers(arms["C"][0]), answers(arms[bstar][0])),
    )
    pii_golds = planted
    sm = answers(arms[small_arm][0])
    pj, pu = metrics.joint_accuracy(pii_golds, sm), metrics.urgent_recall(pii_golds, sm)
    marks["M3"] = mark(
        bool(pii_golds) and pj["rate"] >= 0.85 and (pu["rate"] if pu["rate"] is not None else 0.0) >= 0.95,
        arm=small_arm,
        emails=len(pii_golds),
        joint=pj,
        urgent_recall=pu,
    )
    d, cj = per_arm["D"][0]["joint_accuracy"]["rate"], c
    d_p95, c_p95 = p95([p.latency_ms for p in arms["D"][0]]), p95([p.latency_ms for p in arms["C"][0]])
    marks["M4"] = mark(
        100 * d >= 100 * cj - 1.0 and d_p95 is not None and c_p95 is not None and d_p95 < c_p95,
        d_joint=d,
        c_joint=cj,
        d_p95_ms=d_p95,
        c_p95_ms=c_p95,
        latency="provisional",
    )
    marks["M5"] = mark(
        pii_to_api == 0, personal_data_emails_to_api=pii_to_api, planted=len(planted), detector_misses=detector_misses
    )
    if api_p95 is not None and casc_p95 is not None:
        marks["M6"] = mark(
            casc_p95 <= api_p95,
            cascade_p95_ms=casc_p95,
            api_only_p95_ms=api_p95,
            stage12_api_p95_ms=STAGE12_API_P95_MS,
            latency="provisional",
        )
    else:
        marks["M6"] = mark(None, why="no API latency on this split")
    marks["M7"] = mark(None, why="needs a Message Batches run, not approved (amendment 004 §3.4)")
    report["marks"] = marks
    report["recommendation"] = recommendation(marks, shares["human"])
    report["detector_misses"] = detector_misses
    return report


def recommendation(marks: Mapping[str, Mapping[str, Any]], human_share: float) -> str:
    """Pre-registration section 3's decision rule, applied as written."""
    if marks["M1"]["result"] == "PASS":
        text = "The cascade (M1 PASS)."
    elif marks["M1"]["result"] == "FAIL":
        lane = marks["M3"]["result"] == "PASS" and marks["M5"]["result"] == "PASS"
        text = "API-only for non-personal emails (M1 FAIL); " + (
            "the small model for the personal-data lane (M3 and M5 PASS)."
            if lane
            else "the small model is not good enough for the personal-data lane (M3 or M5 FAIL): those go to a person."
        )
    else:
        text = "No recommendation on this split (M1 not measured)."
    if human_share > 0.10:
        text = f"Person-routed share is {human_share:.0%}, above 10%: the saving depends on staff time. " + text
    return text


def fmt_rate(r: Mapping[str, Any] | None) -> str:
    if not r or r.get("rate") is None:
        return "n/a"
    return f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']}; 95% CI {100 * r['lo']:.1f}–{100 * r['hi']:.1f})"


def markdown(report: Mapping[str, Any]) -> str:
    lines = [f"# Final scoring: {report['split']} ({report['n']} emails)", ""]
    lines += [
        "Simulated client engagement, synthetic data. Latency is provisional (shared laptop). Costs are",
        "estimates from stated assumptions and measured tokens.",
        "",
    ]
    lines += ["## Marks", "", "| Mark | Result | Evidence |", "|---|---|---|"]
    for name, m in report["marks"].items():
        ev = {k: v for k, v in m.items() if k != "result"}
        lines.append(f"| {name} | **{m['result']}** | `{json.dumps(ev, default=str)[:400]}` |")
    lines += ["", f"**Recommendation (decision rule):** {report['recommendation']}", "", "## Arms", ""]
    lines += ["| Arm | Run | Joint | Urgent recall | Safety recall | Intent macro-F1 |", "|---|---|---|---|---|---|"]
    for arm, summaries in report["arms"].items():
        for i, s in enumerate(summaries):
            run = RUN_FILES[report["split"]][arm][i]
            lines.append(
                f"| {arm} | {run} | {fmt_rate(s['joint_accuracy'])} | {fmt_rate(s['urgent_recall'])} | "
                f"{fmt_rate(s['safety_recall'])} | {s['intent_macro_f1']:.3f} |"
            )
    c = report["cascade"]
    lines += [
        "",
        "## Cascade",
        "",
        f"- Small arm {c['small_arm']}, threshold {c['threshold']}; shares: "
        + ", ".join(f"{k} {v:.1%}" for k, v in c["shares"].items()),
        f"- Joint (person counted right): {fmt_rate(c['headline']['joint_accuracy'])}",
        f"- Joint (person counted wrong, lower bound): {fmt_rate(c['lower_bound_person_wrong']['joint_accuracy'])}",
        f"- Urgent recall {fmt_rate(c['headline']['urgent_recall'])}; safety recall "
        f"{fmt_rate(c['headline']['safety_recall'])}",
        f"- p95 {c['p95_ms_provisional']} ms (provisional)",
    ]
    if report.get("api_median_run"):
        lines.append(f"- API-only = median run `{report['api_median_run']}`")
    lines += [
        "",
        "## Cost per 1,000 emails (estimate)",
        "",
        "| Scenario | API-only | Cascade | Cascade workflow |",
        "|---|---|---|---|",
    ]
    for name, row in report["cost"]["by_scenario"].items():
        api_txt = f"${row['api_only']['per_1000']:.4f}" if "api_only" in row else "n/a"
        lines.append(
            f"| {name} | {api_txt} | ${row['cascade']['per_1000']:.4f} | ${row['cascade']['workflow_per_1000']:.4f} |"
        )
    u = report["urgent_on_time"]
    lines += ["", f"Urgent emails in the right queue within 5 minutes (simulated): {u['k']}/{u['n']}", ""]
    if report.get("overfitting"):
        lines += [
            "## Overfitting question (validation vs held-out vs transfer; joint accuracy)",
            "",
            "| Arm | Validation | Held-out bank A | Held-out bank B | Transfer |",
            "|---|---|---|---|---|",
        ]
        for row in report["overfitting"]:
            lines.append(
                f"| {row['arm']} | {fmt_rate(row.get('validation'))} | {fmt_rate(row.get('heldout_bank_A'))} | "
                f"{fmt_rate(row.get('heldout_bank_B'))} | {fmt_rate(row.get('transfer'))} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str], root: Path = runs.ROOT) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["heldout", "validation", "transfer", "final"], default="final")
    a = p.parse_args(list(argv))
    splits = ["heldout", "transfer"] if a.split == "final" else [a.split]
    out_dir = root / "results" / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((root / "results" / "frozen.json").read_text(encoding="utf-8"))
    for split in splits:
        report = score(root, split)
        if split == "heldout":
            report["overfitting"] = overfitting(root, frozen)
        (out_dir / f"{split}-report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", "utf-8")
        (out_dir / f"{split}-report.md").write_text(markdown(report), encoding="utf-8")
        print(f"{split}: " + ", ".join(f"{k} {m['result']}" for k, m in report["marks"].items()))
        print(f"  {report['recommendation']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
