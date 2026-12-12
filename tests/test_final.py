"""The freeze (amendment 004) and the final scoring of every registered mark, on stand-in data and answers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from s19 import runs
from s19.data.generate import read_jsonl, sha256_text
from s19.types import Prediction
from scripts import freeze, score_final

ROOT = Path(__file__).resolve().parents[1]
VAL = read_jsonl(ROOT / "data" / "splits" / "validation.jsonl")
TRANSFER = read_jsonl(ROOT / "data" / "transfer" / "stage2.jsonl")
WRONG = ("other", "low")


def preds(golds, arm, wrong_every=0, confidence=0.99, latency=100.0, tokens=(1500, 20)):
    """Right answers, except every `wrong_every`-th email (low confidence there)."""
    out = []
    for i, g in enumerate(golds):
        bad = wrong_every and i % wrong_every == 0 and (g["intent"], g["urgency"]) != WRONG
        intent, urgency = WRONG if bad else (g["intent"], g["urgency"])
        cost = (tokens[0] * 0.10 + tokens[1] * 0.50) / 1e6 if arm == "A" else 0.0
        inp, outp = tokens if arm == "A" else (0, 0)
        conf = None if arm == "A" else (0.5 if bad else confidence)
        out.append(Prediction(g["id"], arm, intent, urgency, True, conf, latency, inp, outp, cost))
    return out


def write(root, run, arm, split, items):
    runs.write_predictions(items, root / "results" / "runs" / run / f"{arm}-{split}.jsonl")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def make_root(tmp_path: Path) -> Path:
    """A stand-in repo: real code and splits, stand-in models, a 20-email held-out set and validation answers."""
    for rel in ("data/splits/train.jsonl", "data/splits/validation.jsonl", "data/transfer/stage2.jsonl"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    for rel in (*freeze.CODE, freeze.AMENDMENT):
        if not (tmp_path / rel).exists():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, tmp_path / rel)
    for rel in freeze.MODELS:  # stand-in model files
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"model " + rel.encode())
    # a stand-in held-out set: 20 validation emails, half "bank A", half "bank B"
    held = [{**e, "id": f"heldout-{i:05d}", "split": "heldout", "bank": "AB"[i % 2]} for i, e in enumerate(VAL[:20])]
    text = "".join(json.dumps(e) + "\n" for e in held)
    (tmp_path / "sealed").mkdir()
    (tmp_path / "sealed" / "heldout.jsonl").write_text(text, encoding="utf-8")
    (tmp_path / "data" / "sealed.sha256").write_text(
        f"# test\n{sha256_text(text)}  sealed/heldout.jsonl\n{'0' * 64}  sealed/bank_b.json\n", encoding="utf-8"
    )
    write(tmp_path, "val-1", "A", "validation", preds(VAL, "A", wrong_every=10, latency=600.0))
    write(tmp_path, "val", "B0", "validation", preds(VAL, "B0", wrong_every=2))
    write(tmp_path, "val", "B5", "validation", preds(VAL, "B5", wrong_every=3))
    write(tmp_path, "val", "C", "validation", preds(VAL, "C", latency=1500.0))
    write(tmp_path, "val-q4", "D", "validation", preds(VAL, "D", wrong_every=250, latency=300.0))
    for name, p95 in (("lat-c", 1907.0), ("lat-q4", 393.0)):
        (tmp_path / "results" / "latency").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results" / "latency" / f"{name}.json").write_text(json.dumps({"all": {"p95": p95}}), "utf-8")
    return tmp_path


def test_the_small_arm_rule_mirrors_m4():
    assert freeze.choose_small_arm(1.0, 0.996, 1907, 393)["arm"] == "D"
    assert freeze.choose_small_arm(1.0, 0.985, 1907, 393)["arm"] == "C"  # more than 1 point worse
    assert freeze.choose_small_arm(1.0, 1.0, 300, 393)["arm"] == "C"  # not faster
    assert freeze.b_star(0.138, 0.316) == "B5" and freeze.b_star(0.4, 0.3) == "B0"
    assert freeze.m2(1.0, 0.316)["pass"] and not freeze.m2(0.35, 0.316)["pass"]


def test_m3_counts_planted_and_hand_labelled_personal_data():
    golds = [g for g in VAL if g.get("pii")][:40] + [g for g in TRANSFER if g.get("has_pii")][:10]
    right = {g["id"]: (g["intent"], g["urgency"]) for g in golds}
    assert freeze.m3(golds, right)["emails"] == 50 and freeze.m3(golds, right)["pass"]
    urgent = [g["id"] for g in golds if g["urgency"] == "urgent"]
    missed = {**right, **{i: (right[i][0], "normal") for i in urgent}}
    assert urgent and not freeze.m3(golds, missed)["pass"]


def test_freeze_writes_once_and_check_catches_any_change(root, capsys):
    assert freeze.main([], root=root) == 0
    chosen = json.loads((root / freeze.THRESHOLD).read_text(encoding="utf-8"))
    frozen = json.loads((root / freeze.FROZEN).read_text(encoding="utf-8"))
    assert chosen["small_arm"]["arm"] == "D" and chosen["b_star"] == "B5" and not chosen["fallback_to_1_7b"]
    assert chosen["threshold"] == 0.0  # the stand-in small arm already beats API-only - 1 point at 0
    assert (
        frozen["threshold"] == 0.0
        and frozen["small_arm"] == "D"
        and set(freeze.as_dict(frozen["models"])) == set(freeze.MODELS)
    )
    assert freeze.main(["--check"], root=root) == 0
    assert freeze.main([], root=root) == 2  # written once
    (root / "models/gguf/c-q4_k_m.gguf").write_bytes(b"other weights")
    assert freeze.main(["--check", "--code-only"], root=root) == 0  # CI does not see the models
    assert freeze.main(["--check"], root=root) == 1
    assert "models/gguf/c-q4_k_m.gguf changed" in capsys.readouterr().out


def test_no_line_of_the_frozen_file_pairs_a_file_name_with_a_hash(root):
    """gitleaks' generic-api-key rule read '"src/s19/arms/api.py": "<sha256>"' as a key (2026-12-12)."""
    assert freeze.main([], root=root) == 0
    lines = (root / freeze.FROZEN).read_text(encoding="utf-8").splitlines()
    assert not [x for x in lines if ".py" in x and any(len(w.strip('",')) == 64 for w in x.split())]


def test_freeze_refuses_after_a_heldout_claim(root):
    (root / "results" / "heldout-log.jsonl").write_text('{"arm": "C", "run": "x"}\n', encoding="utf-8")
    assert freeze.main([], root=root) == 2 and not (root / freeze.FROZEN).exists()


def test_freeze_stops_when_validation_says_fall_back(root):
    write(root, "val", "C", "validation", preds(VAL, "C", wrong_every=3))  # C no better than B5: M2 fails
    write(root, "val-q4", "D", "validation", preds(VAL, "D", wrong_every=3, latency=300.0))
    assert freeze.main([], root=root) == 3 and not (root / freeze.FROZEN).exists()


def heldout_runs(root, a_wrong=(10, 5, 20)):
    held = runs.load_split("heldout", root)
    for i, w in enumerate(a_wrong, 1):
        write(root, f"heldout-{i}", "A", "heldout", preds(held, "A", wrong_every=w, latency=600.0))
    write(root, "heldout", "B0", "heldout", preds(held, "B0", wrong_every=2))
    write(root, "heldout", "B5", "heldout", preds(held, "B5", wrong_every=3))
    write(root, "heldout", "C", "heldout", preds(held, "C", latency=1500.0))
    write(root, "heldout-q4", "D", "heldout", preds(held, "D", wrong_every=7, latency=300.0))
    tr = runs.load_split("transfer", root)
    for arm, run in (("B0", "transfer"), ("B5", "transfer"), ("C", "transfer"), ("D", "transfer-q4")):
        write(root, run, arm, "transfer", preds(tr, arm, wrong_every=4))
    return held


def test_score_final_reports_every_mark(root, capsys):
    assert freeze.main([], root=root) == 0
    held = heldout_runs(root)
    assert score_final.main([], root=root) == 0
    report = json.loads((root / "results/final/heldout-report.json").read_text(encoding="utf-8"))
    assert list(report["marks"]) == ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    assert report["marks"]["M7"]["result"] == "NOT MEASURED"
    assert report["api_median_run"] == "heldout-1"  # wrong every 10 / 5 / 20: the middle accuracy is run 1
    assert report["cascade"]["shares"]["api"] == 0.0 and report["cascade"]["shares"]["human"] == 0.0  # threshold 0
    assert report["marks"]["M2"]["result"] == "PASS" and report["marks"]["M6"]["result"] == "PASS"
    assert report["marks"]["M5"]["personal_data_emails_to_api"] == 0
    # M1's cost line: the base scenario's host ($40 a month for 1,000 emails a day) costs more than the API here
    m1 = report["marks"]["M1"]
    assert m1["lines"]["cost per 1,000 below API-only (base)"] is False and m1["result"] == "FAIL"
    assert report["recommendation"].startswith("API-only for non-personal emails")
    rows = {r["arm"]: r for r in report["overfitting"]}
    assert rows["C"]["heldout_bank_A"]["n"] + rows["C"]["heldout_bank_B"]["n"] == len(held)
    assert rows["C"]["validation"]["n"] == 500 and "transfer" in rows["D"]
    transfer = json.loads((root / "results/final/transfer-report.json").read_text(encoding="utf-8"))
    assert transfer["marks"]["M1"]["result"] == "NOT MEASURED" and transfer["api_median_run"] is None
    md = (root / "results/final/heldout-report.md").read_text(encoding="utf-8")
    assert "| M7 | **NOT MEASURED** |" in md and "Overfitting question" in md and "synthetic data" in md
    assert "heldout:" in capsys.readouterr().out


def test_score_final_on_validation_is_a_dry_run(root):
    assert freeze.main([], root=root) == 0
    assert score_final.main(["--split", "validation"], root=root) == 0
    report = json.loads((root / "results/final/validation-report.json").read_text(encoding="utf-8"))
    assert report["n"] == 500 and report["cascade"]["threshold"] == 0.0


def test_a_person_routed_share_above_ten_percent_leads_the_recommendation():
    marks = {"M1": {"result": "PASS"}, "M3": {"result": "PASS"}, "M5": {"result": "PASS"}}
    assert score_final.recommendation(marks, 0.2).startswith("Person-routed share is 20%")
    marks["M1"] = {"result": "FAIL"}
    marks["M3"] = {"result": "FAIL"}
    assert "those go to a person" in score_final.recommendation(marks, 0.0)
