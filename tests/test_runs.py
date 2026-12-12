"""Run plumbing: splits and the seal, the held-out guard, the run command, env, GGUF plan, training helpers."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from s19 import env, runs
from s19.data.generate import read_jsonl, sha256_text
from s19.prompting import answer_json
from s19.train import (
    IGNORE,
    Example,
    LoraSettings,
    batches,
    lr_at,
    make_example,
    make_examples,
    pad,
    run_fingerprint,
    save_run,
)
from s19.types import Prediction
from scripts import freeze, key_status, make_gguf, run_arm, train_c
from tests.fakes import CharBackend, FakeClient, answer_from, bodies

ROOT = Path(__file__).resolve().parents[1]
VAL = read_jsonl(ROOT / "data" / "splits" / "validation.jsonl")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A copy of the data folder with a small stand-in held-out file (never the real sealed one)."""
    for rel in ("data/splits/train.jsonl", "data/splits/validation.jsonl", "data/transfer/stage2.jsonl"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    fake = "".join(
        json.dumps({**e, "id": f"heldout-{i:05d}", "split": "heldout"}) + "\n" for i, e in enumerate(VAL[:5])
    )
    (tmp_path / "sealed").mkdir()
    (tmp_path / "sealed" / "heldout.jsonl").write_text(fake, encoding="utf-8")
    (tmp_path / "data" / "sealed.sha256").write_text(
        f"# test\n{sha256_text(fake)}  sealed/heldout.jsonl\n{'0' * 64}  sealed/bank_b.json\n", encoding="utf-8"
    )
    return tmp_path


def by_body_target(emails):
    by_body = bodies(emails)

    def target(prompt):
        tail = prompt.rsplit("<email>", 1)[1]
        e = next(e for b, e in by_body.items() if b in tail)
        return answer_json(e["intent"], e["urgency"])

    return target


# --- splits and the held-out guard -----------------------------------------------------------------------------


def test_the_real_seal_file_names_the_heldout_hash():
    assert len(runs.sealed_hash(ROOT)) == 64


def test_a_changed_heldout_file_is_refused(root):
    assert len(runs.load_split("heldout", root)) == 5
    path = root / "sealed" / "heldout.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(runs.SealBroken):
        runs.load_split("heldout", root)
    with pytest.raises(ValueError):
        runs.load_split("test", root)
    with pytest.raises(runs.SealBroken):
        runs.sealed_hash(root, "sealed/other.jsonl")


def test_heldout_guard_needs_the_freeze_and_allows_one_scoring(root):
    guard = runs.HeldoutGuard(root)
    with pytest.raises(runs.HeldoutRefused, match="not frozen"):
        guard.claim("C", "final")
    (root / "results").mkdir()
    (root / "results" / "frozen.json").write_text("{}", encoding="utf-8")
    guard.claim("C", "final")
    with pytest.raises(runs.HeldoutRefused, match="already scored"):
        guard.claim("C", "again")
    for r in ("api-1", "api-2", "api-3"):
        guard.claim("A", r)
    with pytest.raises(runs.HeldoutRefused):
        guard.claim("A", "api-4")
    (root / "results" / "runs" / "api-1").mkdir(parents=True)
    (root / "results" / "runs" / "api-1" / "A-heldout.summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(runs.HeldoutRefused, match="already scored"):
        guard.claim("A", "api-1")
    assert len(guard.entries()) == 4 and all(len(e["frozen_sha256"]) == 64 for e in guard.entries())


def test_predictions_round_trip_and_score(tmp_path):
    preds = [
        Prediction(VAL[0]["id"], "C", VAL[0]["intent"], VAL[0]["urgency"], True, 0.9, 120.0),
        Prediction(VAL[1]["id"], "C", None, None, False, None, 300.0),
    ]
    runs.write_predictions(preds, tmp_path / "p.jsonl")
    assert runs.read_predictions(tmp_path / "p.jsonl") == preds
    s = runs.score(VAL[:3], preds)
    assert s["joint_accuracy"]["k"] == 1 and s["missing"] == 1 and s["invalid"] == 1
    assert s["latency_ms"] == {"p50": 120.0, "p95": 300.0, "n": 2}


# --- the run command -----------------------------------------------------------------------------------------


def test_run_arm_api_on_validation_writes_predictions_and_spend(root, capsys):
    emails = VAL[:4]
    client = FakeClient(answer_from({e["id"]: e for e in emails}))
    assert (
        run_arm.main(["--arm", "A", "--split", "validation", "--run", "t1", "--limit", "4"], root=root, client=client)
        == 0
    )
    out = root / "results" / "runs" / "t1"
    summary = json.loads((out / "A-validation.summary.json").read_text(encoding="utf-8"))
    assert summary["joint_accuracy"]["k"] == 4 and summary["spent_usd_total"] > 0
    rows = (out / "A-validation.jsonl").read_text(encoding="utf-8")
    assert emails[0]["body"] not in rows
    assert "joint 4/4" in capsys.readouterr().out


def test_run_arm_batch(root):
    emails = VAL[:3]
    client = FakeClient(answer_from({e["id"]: e for e in emails}))
    run_arm.main(
        ["--arm", "A-batch", "--split", "validation", "--run", "b1", "--limit", "3", "--poll-s", "0"],
        root=root,
        client=client,
    )
    summary = json.loads((root / "results/runs/b1/A-batch-validation.summary.json").read_text(encoding="utf-8"))
    assert summary["batch"]["turnaround_s"] == 840 and summary["joint_accuracy"]["k"] == 3


def test_run_arm_local_with_a_fake_backend(root):
    emails = VAL[:6]
    backend = CharBackend(by_body_target(emails))
    run_arm.main(["--arm", "B0", "--split", "validation", "--run", "l1", "--limit", "6"], root=root, backend=backend)
    summary = json.loads((root / "results/runs/l1/B0-validation.summary.json").read_text(encoding="utf-8"))
    assert summary["joint_accuracy"]["k"] == 6 and summary["backend"] == "fake"


class PrefixCharBackend(CharBackend):
    """The fake model with the prefix-cache interface: records the prefix it was given."""

    def __init__(self, target) -> None:
        super().__init__(target)
        self.prefix, self.prefix_hits, self.prefix_misses = "", 0, 0

    def set_prefix(self, text: str) -> int:
        self.prefix = text
        return len(text)

    def session(self, prompt: str):
        if prompt.startswith(self.prefix):
            self.prefix_hits += 1
        else:
            self.prefix_misses += 1
        return super().session(prompt)


def test_run_arm_b5_uses_the_shared_prefix_unless_told_not_to(root):
    emails = VAL[:4]
    backend = PrefixCharBackend(by_body_target(emails))
    run_arm.main(["--arm", "B5", "--split", "validation", "--run", "p1", "--limit", "4"], root=root, backend=backend)
    summary = json.loads((root / "results/runs/p1/B5-validation.summary.json").read_text(encoding="utf-8"))
    assert backend.prefix.count("<|im_start|>user") == 5
    assert summary["prefix_tokens"] == len(backend.prefix) and summary["joint_accuracy"]["k"] == 4
    assert (summary["prefix_hits"], summary["prefix_misses"]) == (4, 0)

    backend = PrefixCharBackend(by_body_target(emails))
    run_arm.main(
        ["--arm", "B5", "--split", "validation", "--run", "p2", "--limit", "4", "--no-prefix-cache"],
        root=root,
        backend=backend,
    )
    summary = json.loads((root / "results/runs/p2/B5-validation.summary.json").read_text(encoding="utf-8"))
    assert backend.prefix == "" and "prefix_tokens" not in summary and summary["joint_accuracy"]["k"] == 4


def freeze_stand_in(root: Path) -> None:
    """Freeze the stand-in folder: the real code files copied in, hashed by scripts/freeze.py (no models)."""
    for rel in (*freeze.CODE, freeze.AMENDMENT):
        if not (root / rel).exists():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, root / rel)
    chosen = {"small_arm": {"arm": "D"}, "b_star": "B5", "threshold": 0.0}
    frozen = {**freeze.settings(root, chosen, models=False), "models": []}
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "frozen.json").write_text(json.dumps(frozen), encoding="utf-8")


def test_a_changed_code_file_blocks_the_heldout_run(root, capsys):
    freeze_stand_in(root)
    backend = CharBackend(by_body_target(VAL[:5]))
    argv = ["--arm", "D", "--split", "heldout", "--run", "h", "--heldout-once"]
    path = root / "src/s19/routing/cascade.py"
    path.write_text(path.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    assert run_arm.main(argv, root=root, backend=backend) == 2
    assert "src/s19/routing/cascade.py changed" in capsys.readouterr().out
    assert not runs.HeldoutGuard(root).entries()


def test_an_unfinished_claim_may_be_retaken_but_a_scored_run_never(root):
    (root / "results").mkdir()
    (root / "results" / "frozen.json").write_text("{}", encoding="utf-8")
    guard = runs.HeldoutGuard(root)
    guard.claim("D", "heldout-q4")  # then the power rule stops it before any output
    guard.claim("D", "heldout-q4")  # nothing was seen: the same run may go again
    with pytest.raises(runs.HeldoutRefused):
        guard.claim("D", "other")  # but never a second run of the arm
    out = root / "results" / "runs" / "heldout-q4"
    out.mkdir(parents=True)
    (out / "D-heldout.jsonl").write_text("", encoding="utf-8")  # predictions written: it counts as seen
    with pytest.raises(runs.HeldoutRefused, match="already scored"):
        guard.claim("D", "heldout-q4")


def test_run_arm_heldout_rules(root, capsys):
    backend = CharBackend(by_body_target(VAL[:5]))
    assert run_arm.main(["--arm", "C", "--adapter", "a", "--split", "heldout", "--run", "h"], root=root) == 2
    assert (
        run_arm.main(["--arm", "D", "--split", "heldout", "--run", "h", "--heldout-once", "--limit", "2"], root=root)
        == 2
    )
    argv = ["--arm", "D", "--split", "heldout", "--run", "h", "--heldout-once"]
    assert run_arm.main(argv, root=root, backend=backend) == 2  # not frozen: refused before any claim
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "frozen.json").write_text("{}", encoding="utf-8")
    assert run_arm.main(argv, root=root, backend=backend) == 2  # a frozen file without the hashes is refused too
    assert not runs.HeldoutGuard(root).entries()
    freeze_stand_in(root)
    assert (
        run_arm.main(["--arm", "D", "--split", "heldout", "--run", "h", "--heldout-once"], root=root, backend=backend)
        == 0
    )
    with pytest.raises(runs.HeldoutRefused):
        run_arm.main(["--arm", "D", "--split", "heldout", "--run", "h2", "--heldout-once"], root=root, backend=backend)
    assert "REFUSED" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["--arm", "C", "--split", "validation", "--run", "x"],  # C without an adapter
        ["--arm", "A", "--split", "train", "--run", "x"],
        ["--arm", "A", "--split", "validation", "--run", "../x"],
    ],
)
def test_run_arm_refuses_bad_arguments(argv):
    with pytest.raises(SystemExit):
        run_arm.parse(argv)


# --- env and key status ----------------------------------------------------------------------------------------


def test_dotenv_loads_without_overriding_and_never_echoes(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("S19_API_CAP_USD", raising=False)
    monkeypatch.setenv("S19_KEEP", "outer")
    (tmp_path / ".env").write_text(
        '# comment\nANTHROPIC_API_KEY="test-value-not-a-key"\nexport S19_KEEP=inner\nS19_API_CAP_USD=0.25\nbad line\n',
        encoding="utf-8",
    )
    assert key_status.main([], root=tmp_path) == 0
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY: set" in out and "test-value-not-a-key" not in out and "$0.25" in out
    assert os.environ["S19_KEEP"] == "outer"
    assert env.load_dotenv(tmp_path / "missing.env") == []


def test_key_status_missing_and_cap_rules(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("S19_API_CAP_USD", raising=False)
    assert key_status.main([], root=tmp_path) == 1
    assert "missing" in capsys.readouterr().out
    assert env.api_cap_usd() == 0.50
    monkeypatch.setenv("S19_API_CAP_USD", "2.00")
    with pytest.raises(ValueError, match="above the approved"):
        env.api_cap_usd()
    monkeypatch.setenv("S19_API_CAP_USD", "lots")
    with pytest.raises(ValueError):
        env.api_cap_usd()
    monkeypatch.setenv("S19_API_CAP_USD", "-1")
    with pytest.raises(ValueError):
        env.api_cap_usd()


# --- GGUF build ------------------------------------------------------------------------------------------------


def test_gguf_plan_converts_once_then_quantizes_twice(tmp_path):
    cmds = make_gguf.plan(Path("m"), Path("src"), Path("bin"), tmp_path, python="py")
    assert cmds[0][:2] == ["py", str(Path("src") / "convert_hf_to_gguf.py")] and "f16" in cmds[0]
    assert [c[-1] for c in cmds[1:]] == ["Q4_K_M", "Q8_0"]
    assert all(c[1] == str(tmp_path / "c-f16.gguf") for c in cmds[1:])


def test_gguf_build_waits_for_downloads_then_records_hashes(tmp_path, capsys):
    args = [
        "--merged",
        str(tmp_path / "merged"),
        "--llama-src",
        str(tmp_path / "src"),
        "--llama-bin",
        str(tmp_path / "bin"),
        "--out",
        str(tmp_path / "out"),
        "--record",
        str(tmp_path / "gguf.json"),
    ]
    assert make_gguf.main(args, run=lambda c, env: None) == 2
    assert "MISSING" in capsys.readouterr().out
    for d in ("merged", "src", "bin"):
        (tmp_path / d).mkdir()
    (tmp_path / "src" / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")

    envs = []

    def fake_run(cmd, env):
        envs.append(env)
        target = Path(cmd[cmd.index("--outfile") + 1]) if "--outfile" in cmd else Path(cmd[2])
        target.write_bytes(b"gguf" + target.name.encode())

    assert make_gguf.main(args, run=fake_run) == 0
    record = json.loads((tmp_path / "gguf.json").read_text(encoding="utf-8"))
    assert sorted(record) == ["c-f16.gguf", "c-q4_k_m.gguf", "c-q8_0.gguf"]
    assert all(len(r["sha256"]) == 64 for r in record.values())
    # only the converter gets the stand-in sentencepiece, first on its path; the quantizer runs as it is
    assert envs[0]["PYTHONPATH"].split(os.pathsep)[0] == str(make_gguf.SHIM) and envs[1:] == [None, None]


def test_gguf_shim_lets_the_converter_reach_its_fallback_and_refuses_real_use(monkeypatch):
    """llama.cpp b13006 imports sentencepiece before checking for tokenizer.model (2026-12-12: the real build
    failed with ModuleNotFoundError on Qwen3). The stand-in imports; using it raises."""
    env = make_gguf.convert_env({"PYTHONPATH": "elsewhere"})
    assert env["PYTHONPATH"].split(os.pathsep) == [str(make_gguf.SHIM), "elsewhere"]
    assert make_gguf.convert_env({})["PYTHONPATH"] == str(make_gguf.SHIM)
    monkeypatch.syspath_prepend(str(make_gguf.SHIM))
    monkeypatch.delitem(sys.modules, "sentencepiece", raising=False)
    import sentencepiece

    assert Path(sentencepiece.__file__).parent == make_gguf.SHIM
    with pytest.raises(RuntimeError, match="refused rather than building a wrong vocabulary"):
        sentencepiece.SentencePieceProcessor()


# --- training helpers (no torch) ---------------------------------------------------------------------------------


def chars(text: str) -> list[int]:
    return [ord(c) for c in text]


TRAIN = read_jsonl(ROOT / "data" / "splits" / "train.jsonl")


def test_only_answer_tokens_are_learned():
    ex = make_example(TRAIN[0], chars, end_id=0, max_len=100_000)
    answer = [*chars(answer_json(TRAIN[0]["intent"], TRAIN[0]["urgency"])), 0]
    assert ex.input_ids[-len(answer) :] == answer
    assert ex.labels[-len(answer) :] == answer
    assert set(ex.labels[: -len(answer)]) == {IGNORE}
    assert not ex.truncated


def test_long_examples_keep_the_answer_and_lose_the_prompt_start():
    ex = make_example(TRAIN[0], chars, end_id=0, max_len=120)
    assert len(ex.input_ids) == 120 and ex.truncated
    assert ex.input_ids[-1] == 0 and ex.labels[-1] == 0
    with pytest.raises(ValueError):
        make_example(TRAIN[0], chars, end_id=0, max_len=10)


def test_training_refuses_validation_or_heldout_emails():
    with pytest.raises(ValueError, match="only the training split"):
        make_examples(VAL[:1], chars, 0, 100_000)
    assert len(make_examples(TRAIN[:3], chars, 0, 100_000)) == 3


def test_batches_are_seeded_and_cover_every_example_once_per_epoch():
    exs = [Example(str(i), [i], [i], False) for i in range(21)]
    b0 = batches(exs, 8, seed=19, epoch=0)
    assert [len(b) for b in b0] == [8, 8, 5]
    assert sorted(e.id for b in b0 for e in b) == sorted(e.id for e in exs)
    assert b0 == batches(exs, 8, seed=19, epoch=0) and b0 != batches(exs, 8, seed=19, epoch=1)


def test_padding_masks_and_ignores_pad_tokens():
    ids, mask, labels = pad([Example("a", [5, 6, 7], [IGNORE, 6, 7], False), Example("b", [9], [9], False)], 0)
    assert ids == [[5, 6, 7], [9, 0, 0]] and mask == [[1, 1, 1], [1, 0, 0]] and labels[1] == [9, IGNORE, IGNORE]


def test_learning_rate_warms_up_then_decays_to_zero():
    s = LoraSettings()
    lrs = [lr_at(i, 100, s) for i in range(100)]
    assert lrs[0] < lrs[4] == pytest.approx(s.lr)
    assert lrs[-1] < lrs[50] < lrs[5] and lrs[-1] >= 0


def test_train_c_defaults_point_at_git_ignored_folders():
    a = train_c.parse([])
    assert (a.model_dir, a.adapter_out, a.merged_out, a.limit) == (
        "models/qwen3-0.6b",
        "adapters/c",
        "models/c-merged",
        None,
    )
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "models/" in ignored and "adapters/" in ignored
    assert a.checkpoint.parts[0] == "adapters" and a.checkpoint_every_s <= 1800


@pytest.mark.parametrize("every", ["0", "1801", "-5"])
def test_train_c_refuses_checkpoints_further_apart_than_30_minutes(every):
    with pytest.raises(SystemExit):
        train_c.parse(["--checkpoint-every-s", every])
    assert train_c.parse(["--checkpoint-every-s", "1800"]).checkpoint_every_s == 1800


def test_a_checkpoint_fingerprint_changes_with_the_settings_or_the_data():
    a, b = Example("a", [1, 2], [-100, 2], False), Example("b", [3, 4], [-100, 4], False)
    base = run_fingerprint(LoraSettings(), [a, b])
    assert base == run_fingerprint(LoraSettings(), [a, b])
    assert base != run_fingerprint(LoraSettings(lr=1e-4), [a, b])
    assert base != run_fingerprint(LoraSettings(), [b, a])
    assert base != run_fingerprint(LoraSettings(), [a, Example("b", [3, 5], [-100, 5], False)])


def test_training_record(tmp_path):
    path = save_run(tmp_path, LoraSettings(), [2.0, 1.0], [Example("a", [1], [1], True)])
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["settings"]["rank"] == 16 and rec["truncated"] == 1 and rec["last_loss"] == 1.0
