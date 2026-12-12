"""Score mark M7 (batch) by amendment 005, from stored answers only; no model or API is called.

    python scripts/score_m7.py      # needs results/runs/heldout-batch/A-batch-heldout.jsonl (+ .summary.json)

Refuses (exit 2) unless every answer file matches `results/answers.sha256` (`s19.answers`). Writes
results/final/m7-report.json and results/final/m7-report.md.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

for _path in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "src"):
    if str(_path) not in sys.path:  # runs as `python scripts/score_m7.py`, no PYTHONPATH needed
        sys.path.insert(0, str(_path))

from s19 import answers, batch, cost, metrics, runs  # noqa: E402
from s19.routing import cascade  # noqa: E402
from scripts import score_final  # noqa: E402

BATCH_RUN = "heldout-batch"
API_ONLY_THRESHOLD = 1.01  # amendment 002's "always escalate" candidate
COST_RATIO_MAX = 0.60
TURNAROUND_MAX_S = 24 * 3600


def per_1000(preds: Sequence[Any], batch_price: bool = False) -> float:
    """From the stored token counts, at the real-time or the batch price."""
    return 1000 * cost.mean_api_cost(preds, batch=batch_price)


def agreement(a: Sequence[Any], b: Sequence[Any]) -> dict[str, Any]:
    left = {p.id: (p.intent, p.urgency) for p in a}
    same = sum(1 for p in b if left.get(p.id) == (p.intent, p.urgency))
    return {"same": same, "n": len(b), "rate": same / len(b) if b else None}


def score(root: Path) -> dict[str, Any]:
    frozen = json.loads((root / "results" / "frozen.json").read_text(encoding="utf-8"))
    golds = runs.load_split("heldout", root)
    arms = score_final.load_runs(root, "heldout")
    mi = score_final.median_run(golds, arms["A"])
    realtime = arms["A"][mi]
    run_dir = root / "results" / "runs" / BATCH_RUN
    batch_preds = runs.read_predictions(run_dir / "A-batch-heldout.jsonl")
    info = json.loads((run_dir / "A-batch-heldout.summary.json").read_text(encoding="utf-8"))["batch"]

    rt_cost, b_cost = per_1000(realtime), per_1000(batch_preds, batch_price=True)
    ratio = b_cost / rt_cost if rt_cost else None
    counts: Mapping[str, int] = info["counts"]
    failed = {k: v for k, v in counts.items() if k != "succeeded" and v}
    small = {p.id: p for p in arms[frozen["small_arm"]][0]}
    api = {p.id: p for p in realtime}
    recommended = cascade.route_all(golds, small, api, API_ONLY_THRESHOLD)
    deferred = batch.batch_ids(recommended, small)
    misses = batch.deferral_misses(deferred, golds)
    frozen_routes = cascade.route_all(golds, small, api, frozen["threshold"])
    frozen_workload = batch.batch_ids(frozen_routes, small)

    lines = {
        "batch cost per 1,000 <= 60% of real time": ratio is not None and ratio <= COST_RATIO_MAX,
        "every request returned within 24 hours": info["turnaround_s"] <= TURNAROUND_MAX_S
        and counts.get("succeeded", 0) == len(golds)
        and not failed,
        "the workload holds no urgent email": misses["really_urgent"] == 0,
    }
    return {
        "amendment": "docs/amendment-005-batch.md",
        "n": len(golds),
        "result": "PASS" if all(lines.values()) else "FAIL",
        "lines": lines,
        "cost": {
            "label": "measured from tokens on the same 600 emails",
            "realtime_run": score_final.RUN_FILES["heldout"]["A"][mi],
            "realtime_per_1000_usd": rt_cost,
            "batch_per_1000_usd": b_cost,
            "batch_spent_usd": sum(p.cost_usd for p in batch_preds),
            "ratio": ratio,
        },
        "turnaround": {"seconds": info["turnaround_s"], "counts": dict(counts), "created_at": info["created_at"]},
        "workload": {
            "routing": "API-only for non-personal emails (cascade at threshold 1.01), local pass D",
            "api_routed": sum(1 for r in recommended if r.destination == "api"),
            **misses,
            "frozen_cascade_workload": len(frozen_workload),
        },
        "accuracy": {
            "batch": metrics.summary(golds, score_final.answers(batch_preds))["joint_accuracy"],
            "realtime": metrics.summary(golds, score_final.answers(realtime))["joint_accuracy"],
            "same_label_as_realtime": agreement(realtime, batch_preds),
        },
    }


def markdown(r: Mapping[str, Any]) -> str:
    c, t, w, a = r["cost"], r["turnaround"], r["workload"], r["accuracy"]
    same = a["same_label_as_realtime"]
    rows = "\n".join(f"| {k} | {'yes' if v else '**no**'} |" for k, v in r["lines"].items())
    return "\n".join(
        [
            f"# Mark M7 (batch): **{r['result']}**",
            "",
            "Simulated client engagement, synthetic data. Measured by amendment 005 on the 600 held-out emails.",
            "",
            "| Line | Holds |",
            "|---|---|",
            rows,
            "",
            f"- Cost per 1,000: batch ${c['batch_per_1000_usd']:.4f} vs real time ${c['realtime_per_1000_usd']:.4f}"
            f" ({c['realtime_run']}); ratio {c['ratio']:.3f} (limit 0.60). Batch spend ${c['batch_spent_usd']:.4f}.",
            f"- Turnaround {t['seconds']:.0f} s (limit 86,400); counts {t['counts']}.",
            f"- Workload ({w['routing']}): {w['api_routed']} emails to the API, {w['deferred']} deferred, of which"
            f" {w['really_urgent']} urgent and {w['really_normal']} normal in the gold labels. The frozen cascade"
            f" (threshold 0) defers {w['frozen_cascade_workload']}.",
            f"- Joint accuracy: batch {score_final.fmt_rate(a['batch'])},"
            f" real time {score_final.fmt_rate(a['realtime'])}; same label {same['same']}/{same['n']}.",
            "",
        ]
    )


def main(argv: Sequence[str], root: Path = runs.ROOT) -> int:
    del argv
    try:
        answers.verify(root)
    except answers.AnswersChanged as err:
        print(f"REFUSED: nothing scored. {err}")
        return 2
    report = score(root)
    out = root / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "m7-report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    (out / "m7-report.md").write_text(markdown(report), encoding="utf-8")
    print(f"M7 {report['result']}: " + ", ".join(f"{k}: {v}" for k, v in report["lines"].items()))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
