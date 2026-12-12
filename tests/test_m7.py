"""Mark M7 (batch) by amendment 005, on stand-in held-out answers (the fixtures of test_final)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from s19 import answers
from s19.data.generate import sha256_text
from s19.routing.safety import safety_hits
from s19.routing.sensitivity import has_personal_data
from scripts import freeze, score_m7
from tests.test_final import VAL, heldout_runs, make_root, preds, write

GOOD = {"turnaround_s": 3600.0, "created_at": "2026-12-12T20:00:00+00:00"}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def batch_run(root, held, tokens=(1500, 20), turnaround_s=3600.0, counts=None):
    """A-batch answers: arm A's right answers. The batch price is half; `tokens` moves the measured cost."""
    items = [dataclasses.replace(p, arm="A-batch", cost_usd=p.cost_usd / 2) for p in preds(held, "A", tokens=tokens)]
    write(root, score_m7.BATCH_RUN, "A-batch", "heldout", items)
    info = {**GOOD, "turnaround_s": turnaround_s, "counts": counts or {"succeeded": len(held), "errored": 0}}
    path = root / "results" / "runs" / score_m7.BATCH_RUN / "A-batch-heldout.summary.json"
    path.write_text(json.dumps({"batch": info}), encoding="utf-8")


def setup(root, d_wrong_every=0):
    assert freeze.main([], root=root) == 0
    held = heldout_runs(root)
    write(root, "heldout-q4", "D", "heldout", preds(held, "D", wrong_every=d_wrong_every, latency=300.0))
    return held


def report(root):
    return json.loads((root / "results" / "final" / "m7-report.json").read_text(encoding="utf-8"))


def test_m7_passes_when_all_three_lines_hold(root):
    held = setup(root)
    batch_run(root, held)
    answers.record(root)
    assert score_m7.main([], root=root) == 0
    r = report(root)
    assert r["result"] == "PASS" and all(r["lines"].values())
    assert abs(r["cost"]["ratio"] - 0.5) < 1e-9 and r["cost"]["realtime_run"] == "heldout-1"
    assert r["workload"]["api_routed"] > 0 and r["workload"]["really_urgent"] == 0
    assert r["workload"]["frozen_cascade_workload"] == 0  # threshold 0: nothing goes to the API
    assert r["accuracy"]["same_label_as_realtime"]["n"] == len(held)
    assert "# Mark M7 (batch): **PASS**" in (root / "results" / "final" / "m7-report.md").read_text(encoding="utf-8")


def test_each_line_can_fail_on_its_own(root):
    held = setup(root)
    batch_run(root, held, tokens=(2100, 28))  # 1.4x the tokens: ratio 0.70
    answers.record(root)
    assert score_m7.main([], root=root) == 0
    r = report(root)
    assert r["result"] == "FAIL" and not r["lines"]["batch cost per 1,000 <= 60% of real time"]


def test_a_late_or_errored_batch_fails_line_two(root):
    held = setup(root)
    batch_run(root, held, turnaround_s=24 * 3600 + 1)
    answers.record(root)
    assert score_m7.main([], root=root) == 0
    assert not report(root)["lines"]["every request returned within 24 hours"]


def test_an_errored_request_fails_line_two(root):
    held = setup(root)
    batch_run(root, held, counts={"succeeded": len(held) - 1, "errored": 1})
    answers.record(root)
    assert score_m7.main([], root=root) == 0
    assert not report(root)["lines"]["every request returned within 24 hours"]


def reseal_with_an_api_bound_urgent_email(root):
    """The 20-email stand-in has no urgent email without personal data that the safety rule misses; swap one in."""
    pick = next(
        e
        for e in VAL[20:]
        if e["urgency"] == "urgent"
        and not has_personal_data(e["subject"], e["body"])
        and not safety_hits(e["subject"], e["body"])
    )
    path = root / "sealed" / "heldout.jsonl"
    held = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    held[0] = {**pick, "id": held[0]["id"], "split": "heldout", "bank": held[0]["bank"]}
    text = "".join(json.dumps(e) + "\n" for e in held)
    path.write_text(text, encoding="utf-8")
    (root / "data" / "sealed.sha256").write_text(
        f"# test\n{sha256_text(text)}  sealed/heldout.jsonl\n{'0' * 64}  sealed/bank_b.json\n", encoding="utf-8"
    )
    return held[0]["id"]


def test_an_urgent_email_the_local_pass_calls_low_fails_line_three(root):
    urgent_id = reseal_with_an_api_bound_urgent_email(root)
    held = setup(root)
    d = [dataclasses.replace(p, urgency="low") if p.id == urgent_id else p for p in preds(held, "D", latency=300.0)]
    write(root, "heldout-q4", "D", "heldout", d)
    batch_run(root, held)
    answers.record(root)
    assert score_m7.main([], root=root) == 0
    r = report(root)
    assert r["workload"]["really_urgent"] >= 1 and not r["lines"]["the workload holds no urgent email"]


def test_a_changed_answer_file_stops_m7(root, capsys):
    held = setup(root)
    batch_run(root, held)
    answers.record(root)
    path = root / "results" / "runs" / score_m7.BATCH_RUN / "A-batch-heldout.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"low"', '"normal"', 1), encoding="utf-8")
    assert score_m7.main([], root=root) == 2
    assert not (root / "results" / "final" / "m7-report.json").exists()
    assert "A-batch-heldout.jsonl differs" in capsys.readouterr().out
