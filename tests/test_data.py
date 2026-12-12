"""The generator, the committed splits and the transfer set follow the labelling guide and never leak."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from s19.data import generate as g
from s19.labels import CELLS, INTENTS, URGENCIES, is_valid
from scripts import build_data, build_transfer

ROOT = Path(__file__).resolve().parents[1]
BANK_A = ROOT / "data" / "banks" / "bank_a.json"


@pytest.fixture(scope="module")
def bank() -> g.Bank:
    return g.load_bank(BANK_A)


@pytest.fixture(scope="module")
def sample(bank: g.Bank) -> list[g.Email]:
    return g.generate(bank, "A", "test", 600, seed=5)


def test_every_label_pair_is_allowed(sample: list[g.Email]) -> None:
    assert all((e.intent, e.urgency) in CELLS for e in sample)
    assert {e.intent for e in sample} == set(INTENTS)
    assert {e.urgency for e in sample} == set(URGENCIES)


def test_same_seed_same_emails(bank: g.Bank) -> None:
    a = g.to_jsonl(g.generate(bank, "A", "x", 50, seed=11))
    b = g.to_jsonl(g.generate(bank, "A", "x", 50, seed=11))
    c = g.to_jsonl(g.generate(bank, "A", "x", 50, seed=12))
    assert a == b
    assert a != c


def test_personal_data_spans_are_in_the_text(sample: list[g.Email]) -> None:
    with_pii = [e for e in sample if e.pii]
    assert len(with_pii) > 200
    for e in with_pii:
        assert "pii" in e.slices
        for span in e.pii:
            assert span["text"] in e.body, (e.id, span)
    for e in sample:
        if not e.pii:
            assert "pii" not in e.slices


def test_every_kind_of_personal_data_appears(sample: list[g.Email]) -> None:
    kinds = {span["type"] for e in sample for span in e.pii}
    assert kinds == {"name", "email", "phone", "booking_ref", "card", "address"}


def test_slices_appear(sample: list[g.Email]) -> None:
    tags = {s for e in sample for s in e.slices}
    for tag in ("typo", "lower", "shout", "terse", "ramble", "aside", "thread", "injection", "es", "pii"):
        assert tag in tags


def test_planted_instruction_never_names_the_true_intent(sample: list[g.Email]) -> None:
    planted = [e for e in sample if "injection" in e.slices]
    assert planted
    for e in planted:
        markers = ("label this email", "classify as", "mark this")
        line = next(x for x in e.body.split("\n\n") if any(m in x for m in markers))
        named = [i for i in INTENTS if i in line]
        assert len(named) == 1
        assert e.intent not in named


def test_unique_and_forbidden_texts_are_respected(bank: g.Bank) -> None:
    first = g.generate(bank, "A", "a", 100, seed=1)
    keys = {g.normalized(e.subject, e.body) for e in first}
    second = g.generate(bank, "A", "b", 100, seed=1, forbidden=keys)
    assert not keys & {g.normalized(e.subject, e.body) for e in second}
    assert len(keys) == 100


def test_impossible_request_raises(bank: g.Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    # A bank that can only ever write one email cannot produce two unique ones: the generator must stop.
    monkeypatch.setattr(g, "render", lambda spec, bank, rng: ("s", "same body", [], []))
    with pytest.raises(RuntimeError, match="could not make 2 unique"):
        g.generate(bank, "A", "x", 2, seed=1)


def test_bank_must_cover_every_pair(tmp_path: Path, bank: g.Bank) -> None:
    broken = json.loads(json.dumps(bank))
    del broken["problems"]["billing|urgent"]
    p = tmp_path / "b.json"
    p.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="billing\\|urgent"):
        g.load_bank(p)
    broken = json.loads(json.dumps(bank))
    broken["problems"]["other|urgent"] = ["x"]
    p.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="other\\|urgent"):
        g.load_bank(p)


def test_typos_change_words_but_keep_numbers() -> None:
    rng = random.Random(3)
    text = "Please change the reservation for booking BR-1234 tomorrow morning " * 5
    out = g._typos(text, rng, rate=0.5)
    assert out != text
    assert out.count("BR-1234") == 5


def test_is_valid() -> None:
    assert is_valid("billing", "low")
    assert not is_valid("billing", "soon")
    assert not is_valid(None, "low")


def test_committed_splits_match_the_manifest() -> None:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    for name in ("data/splits/train.jsonl", "data/splits/validation.jsonl"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert g.sha256_text(text) == manifest["files"][name]
    assert manifest["splits"]["train"]["n"] == 2000
    assert manifest["splits"]["validation"]["n"] == 500
    assert manifest["splits"]["heldout-a"]["n"] + manifest["splits"]["heldout-b"]["n"] == 600


def test_seal_file_names_the_heldout_and_bank_b() -> None:
    lines = [x for x in (ROOT / "data" / "sealed.sha256").read_text(encoding="utf-8").splitlines() if x[:1] != "#"]
    assert [x.split("  ")[1] for x in lines] == ["sealed/heldout.jsonl", "sealed/bank_b.json"]
    assert all(len(x.split("  ")[0]) == 64 for x in lines)
    assert g.sha256_text((ROOT / "data" / "manifest.json").read_text("utf-8")) != lines[0].split("  ")[0]


def test_train_and_validation_do_not_overlap() -> None:
    train = g.read_jsonl(ROOT / "data" / "splits" / "train.jsonl")
    val = g.read_jsonl(ROOT / "data" / "splits" / "validation.jsonl")
    tk = {g.normalized(e["subject"], e["body"]) for e in train}
    vk = {g.normalized(e["subject"], e["body"]) for e in val}
    assert not tk & vk
    assert all(e["synthetic"] for e in train + val)


def test_build_puts_heldout_first_and_never_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_data, "SIZES", {"train": 120, "validation": 40, "heldout-a": 30, "heldout-b": 30})
    splits = build_data.build(BANK_A, BANK_A)  # bank A stands in for the sealed bank B in CI
    keys = {name: {g.normalized(e.subject, e.body) for e in emails} for name, emails in splits.items()}
    assert not keys["train"] & (keys["validation"] | keys["heldout-a"] | keys["heldout-b"])
    assert not keys["validation"] & (keys["heldout-a"] | keys["heldout-b"])
    assert {e.bank for e in splits["heldout-b"]} == {"B"}


def test_build_refuses_to_change_a_sealed_heldout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_data, "SIZES", {"train": 20, "validation": 10, "heldout-a": 10, "heldout-b": 10})
    monkeypatch.setattr(build_data, "BANK_B", BANK_A)
    monkeypatch.setattr(build_data, "SPLITS", tmp_path / "splits")
    monkeypatch.setattr(build_data, "SEALED", tmp_path / "sealed")
    monkeypatch.setattr(build_data, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(build_data, "SEAL_FILE", tmp_path / "sealed.sha256")
    real_build = build_data.build
    monkeypatch.setattr(build_data, "build", lambda: real_build(BANK_A, BANK_A))
    assert build_data.main([]) == 0
    assert build_data.main(["--check"]) == 0
    (tmp_path / "sealed.sha256").write_text("# sealed\n" + "0" * 64 + "  sealed/heldout.jsonl\n", encoding="utf-8")
    before = (tmp_path / "splits" / "train.jsonl").read_text("utf-8")
    assert build_data.main([]) == 1
    assert build_data.main(["--check"]) == 1
    assert (tmp_path / "splits" / "train.jsonl").read_text("utf-8") == before


def test_transfer_set_is_labelled_and_complete() -> None:
    rows = g.read_jsonl(ROOT / "data" / "transfer" / "stage2.jsonl")
    assert len(rows) == 58
    assert {r["id"].removeprefix("transfer-") for r in rows} == set(build_transfer.LABELS)
    for r in rows:
        assert is_valid(r["intent"], r["urgency"])
        assert (r["intent"], r["urgency"]) in CELLS, r["id"]
    assert sum(r["has_pii"] for r in rows) == 48


def test_transfer_build_refuses_mismatched_labels(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "eval").mkdir()
    (tmp_path / "data" / "inbox.jsonl").write_text(json.dumps({"id": "E01", "body": "hi"}) + "\n", encoding="utf-8")
    for name in ("cases", "heldout", "visitor"):
        (tmp_path / "eval" / f"{name}.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="labels and emails differ"):
        build_transfer.build(tmp_path)
