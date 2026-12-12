"""The answer-file hash record and the verify-then-score front door (owner decision 2026-12-12)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from s19 import answers
from scripts import score_verified

ROOT = Path(__file__).resolve().parents[1]
STORE_FILES = [
    f"results/runs/heldout/{arm}-heldout.{ext}" for arm in ("B0", "B5", "C") for ext in ("jsonl", "summary.json")
]


def put(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    put(tmp_path, "results/runs/heldout/C-heldout.jsonl", '{"id": "heldout-a-99999", "intent": "other"}\n')
    put(tmp_path, "results/runs/heldout/C-heldout.summary.json", '{\r\n  "joint": 1\r\n}\r\n')
    put(tmp_path, "results/runs/heldout-1/A-heldout.jsonl", '{"id": "heldout-a-99999", "intent": "complaint"}\n')
    put(tmp_path, "results/runs/transfer/C-transfer.jsonl", '{"id": "transfer-E01", "intent": "other"}\n')
    return tmp_path


@pytest.fixture
def scored(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []
    monkeypatch.setattr(score_verified.score_final, "main", lambda argv, root: calls.append(list(argv)) or 0)
    return calls


def test_record_then_score_passes_arguments_through(root, scored):
    assert score_verified.main(["--record"], root=root) == 0
    assert len(answers.read(root)) == 4
    assert score_verified.main(["--split", "heldout"], root=root) == 0
    assert scored == [["--split", "heldout"]]


def test_one_changed_byte_stops_the_scorer(root, scored, capsys):
    answers.record(root)
    path = root / "results/runs/heldout/C-heldout.jsonl"
    path.write_bytes(path.read_bytes().replace(b"other", b"otheR"))
    assert score_verified.main([], root=root) == 2
    assert scored == []  # nothing scored
    out = capsys.readouterr().out
    assert "REFUSED: nothing scored" in out and "results/runs/heldout/C-heldout.jsonl differs" in out


def test_a_missing_store_file_names_the_private_store(root, scored, capsys):
    answers.record(root)
    (root / "results/runs/heldout/C-heldout.jsonl").unlink()
    assert score_verified.main([], root=root) == 2
    assert scored == []
    out = capsys.readouterr().out
    assert "C-heldout.jsonl is missing" in out and "vamsialladev/stage19-heldout" in out


def test_an_unrecorded_answer_file_stops_the_scorer(root, scored, capsys):
    answers.record(root)
    put(root, "results/runs/heldout-b/A-batch-heldout.jsonl", "{}\n")
    assert score_verified.main([], root=root) == 2
    assert scored == []
    assert "A-batch-heldout.jsonl is not recorded" in capsys.readouterr().out


def test_no_record_means_no_score(root, scored):
    assert score_verified.main([], root=root) == 2
    assert scored == []


def test_record_is_append_only(root):
    answers.record(root)
    before = answers.read(root)
    put(root, "results/runs/heldout-b/A-batch-heldout.jsonl", "{}\n")
    assert answers.record(root) == ["results/runs/heldout-b/A-batch-heldout.jsonl"]
    after = answers.read(root)
    assert {k: after[k] for k in before} == before  # recorded hashes unchanged
    (root / "results/runs/heldout-1/A-heldout.jsonl").write_text("changed\n", encoding="utf-8")
    with pytest.raises(answers.AnswersChanged, match=re.escape("heldout-1/A-heldout.jsonl differs")):
        answers.record(root)
    assert answers.read(root) == after  # a refused record writes nothing


def test_crlf_and_lf_copies_hash_the_same(tmp_path):
    a = put(tmp_path, "a.json", '{\r\n  "joint": 1\r\n}\r\n')
    b = put(tmp_path, "b.json", '{\n  "joint": 1\n}\n')
    assert answers.file_hash(a) == answers.file_hash(b)


def test_the_committed_record_lists_the_six_store_files_and_no_json_pairs():
    text = (ROOT / answers.MANIFEST).read_text(encoding="utf-8")
    recorded = answers.read(ROOT)
    for rel in STORE_FILES:
        assert re.fullmatch(r"[0-9a-f]{64}", recorded[rel]), rel
    assert '": "' not in text  # never a JSON name/hash pair (gitleaks' generic-api-key rule)
    assert len(recorded) == len(set(recorded)) >= 22


def test_the_store_folder_is_ignored_and_the_hook_still_refuses_heldout_folders():
    assert "results/runs/heldout/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    hook = (ROOT / "hooks" / "pre-commit").read_text(encoding="utf-8")
    assert "grep -E '(^|/)(sealed|heldout)/'" in hook  # owner 2026-12-12: the hook is not loosened
