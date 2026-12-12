"""The Results Explorer's figures trace to their sources, and the checks catch planted errors."""

from __future__ import annotations

import dataclasses
import importlib.util
import shutil
import socket
from pathlib import Path

import pytest

from s19 import explorer as rx

ROOT = Path(__file__).resolve().parents[1]


def figures() -> list[rx.Figure]:
    return rx.load()


def one(figure_id: str) -> rx.Figure:
    return rx.by_id(figures())[figure_id]


def test_every_figure_traces_to_its_source():
    assert rx.problems(figures()) == []


def test_the_app_data_holds_no_heldout_email_or_private_source():
    assert rx.snapshot_problems() == []


def test_the_owner_headline_and_the_safety_miss_are_there():
    lookup = rx.by_id(figures())
    assert [lookup[i].value for i in ("fit-bank-a", "fit-bank-b", "fit-transfer")] == ["100.0%", "80.0%", "46.6%"]
    assert lookup["decision"].value.startswith("API-only for non-personal emails")
    assert lookup["safety-miss"].value == "0.9997" and lookup["safety-miss"].group == "headline"
    marks = {f.id: f.verdict for f in figures() if f.group == "marks"}
    assert marks == {
        "m1": "FAIL", "m2": "PASS", "m3": "PASS", "m4": "FAIL", "m5": "PASS", "m6": "PASS", "m7": "PASS",
        "t-m3": "FAIL",
    }  # fmt: skip


@pytest.mark.parametrize(
    ("figure_id", "change", "expected"),
    [
        ("arm-c", {"value": "91.0%"}, "does not show"),  # a wrong number
        ("arm-c", {"quote": "C 99.0%"}, "quote not found"),  # a quote the row does not hold
        ("m4", {"verdict": "PASS"}, "records FAIL"),  # a verdict typed in, not the report's
        ("m1", {"mark_field": ""}, "needs mark_field"),
        ("lat-d", {"file": "results/latency/lat-q4.json"}, "must say PROVISIONAL"),  # a shared-laptop record
        ("arm-a", {"note": "Up 12 points."}, "numbers not in its source"),
        ("arm-b0", {"file": "sealed/heldout.jsonl"}, "may not be cited"),
        ("arm-b0", {"file": "results/runs/heldout/C-heldout.jsonl"}, "may not be cited"),  # the private store
        ("arm-b0", {"row": 999}, "no row 999"),
    ],
)
def test_planted_errors_are_caught(figure_id, change, expected):
    planted = [dataclasses.replace(f, **change) if f.id == figure_id else f for f in figures()]
    found = rx.problems(planted)
    assert any(expected in p for p in found), found


def test_a_heldout_email_id_in_the_app_data_is_caught(tmp_path):
    for rel in ("explorer/figures.toml", "explorer/streamlit_app.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    path = tmp_path / "explorer" / "figures.toml"
    path.write_text(path.read_text(encoding="utf-8") + "\n# e.g. heldout-b-99999\n", encoding="utf-8")
    assert any("heldout-b-99999" in p for p in rx.snapshot_problems(tmp_path))


def test_product_names_are_not_counted_as_results():
    assert rx.tokens("Claude Haiku 5.5 and Qwen3-0.6B, 4-bit, Stage 2: 88.2% of 1,000") == {"88.2", "1000"}


def test_an_unmarked_test_cannot_connect_even_to_loopback():
    with socket.socket() as sock, pytest.raises(RuntimeError, match="network use in a test"):
        sock.connect(("127.0.0.1", 9))


@pytest.mark.loopback
@pytest.mark.skipif(importlib.util.find_spec("streamlit") is None, reason="streamlit is not installed here")
def test_the_app_renders_every_tab_without_errors():  # pragma: no cover - needs streamlit
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "explorer" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "Small Model Routing Results Explorer"
    assert len(app.tabs) == 8
    text = " ".join(m.value for m in app.markdown)
    assert "0.9997" in " ".join(e.value for e in app.error) and "API-only for non-personal emails" in text
