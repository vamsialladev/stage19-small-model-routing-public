"""The pod's job (scripts/pod_job.py) and the GPU options of scripts/train_c.py, without a GPU or a download."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from scripts import pod_job, train_c

ROOT = Path(__file__).resolve().parents[1]


def test_model_files_are_the_pinned_official_ones() -> None:
    files = pod_job.model_files(json.loads((ROOT / "data" / "downloads.json").read_text(encoding="utf-8")))
    names = sorted(Path(f["path"]).name for f in files)
    assert "model.safetensors" in names and "config.json" in names and "tokenizer.json" in names
    assert all("/resolve/c1899de289a04d12100db370d81485cdf75e47ca/" in f["source"] for f in files)
    weights = next(f for f in files if f["path"].endswith("model.safetensors"))
    assert int(weights["bytes"]) > 1_000_000_000  # the real 0.6B weights in fp32/bf16, not a stand-in
    bad = {"files": [{"path": "models/qwen3-0.6b/model.safetensors", "source": "https://example.invalid/x",
                      "sha256": "0" * 64, "bytes": 1}]}  # fmt: skip
    with pytest.raises(RuntimeError, match="official Qwen repo"):
        pod_job.model_files(bad)
    with pytest.raises(RuntimeError, match="no model weights"):
        pod_job.model_files({"files": []})


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a) -> bool:
        return False


def test_download_refuses_and_deletes_a_file_that_is_not_the_pinned_one(tmp_path: Path, monkeypatch) -> None:
    body = b"weights" * 1000
    seen: list[str] = []

    def opener(req, timeout):
        seen.append(req.full_url)
        return FakeResp(body)

    monkeypatch.setattr(pod_job.urllib.request, "urlopen", opener)
    good = tmp_path / "m" / "model.safetensors"
    pod_job.download_to("https://huggingface.co/x", good, len(body), hashlib.sha256(body).hexdigest())
    assert good.read_bytes() == body and seen == ["https://huggingface.co/x"]
    for size, digest in ((len(body) + 1, hashlib.sha256(body).hexdigest()), (len(body), "0" * 64)):
        path = tmp_path / "m" / "bad.bin"
        with pytest.raises(RuntimeError, match="not the pinned file"):
            pod_job.download_to("https://huggingface.co/x", path, size, digest)
        assert not path.exists()  # never left on disk to be trained on


def test_summary_is_rewritten_whole_after_every_step(tmp_path: Path) -> None:
    s = pod_job.Summary(tmp_path / "out" / "summary.json")
    s.begin("model")
    assert json.loads(s.path.read_text(encoding="utf-8"))["current"]["step"] == "model"
    s.end("model", 1.5, source="x")
    s.adapter("c.tgz", "a" * 64, 10)
    data = json.loads(s.path.read_text(encoding="utf-8"))
    assert data["current"] is None and data["steps"] == [{"step": "model", "seconds": 1.5, "source": "x"}]
    assert data["adapters"] == {"c.tgz": {"sha256": "a" * 64, "bytes": 10}}
    assert data["started_utc"].endswith("Z") and not list(s.path.parent.glob("*.tmp"))


def test_pack_puts_the_adapter_where_the_server_serves_it(tmp_path: Path) -> None:
    adapter = tmp_path / "work" / "adapter" / "c"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"lora")
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    s = pod_job.Summary(tmp_path / "out" / "summary.json")
    facts = pod_job.step_pack(tmp_path / "work", tmp_path / "out", s)
    pack = tmp_path / "out" / "adapters" / "c.tgz"
    assert facts == {"sha256": hashlib.sha256(pack.read_bytes()).hexdigest(), "bytes": pack.stat().st_size}
    assert json.loads(s.path.read_text(encoding="utf-8"))["adapters"]["c.tgz"] == facts
    with tarfile.open(pack) as tar:
        assert sorted(tar.getnames()) == ["c", "c/adapter_config.json", "c/adapter_model.safetensors"]


def test_run_keeps_the_order_and_trains_on_the_gpu_by_default(tmp_path: Path, monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(pod_job, "step_model", lambda work: calls.append(("model",)) or (tmp_path / "m", {}))
    monkeypatch.setattr(pod_job, "step_train", lambda m, w, o, d, lim: calls.append(("train", d, lim)) or {})
    monkeypatch.setattr(pod_job, "step_pack", lambda w, o, s: calls.append(("pack",)) or {})
    assert pod_job.main(["--work", str(tmp_path / "w"), "--out", str(tmp_path / "o")]) == 0
    assert calls == [("model",), ("train", "cuda", None), ("pack",)]
    steps = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))["steps"]
    assert [s["step"] for s in steps] == ["model", "train", "pack"]


def test_the_training_command_is_the_registered_run(tmp_path: Path, monkeypatch) -> None:
    ran: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(pod_job.subprocess, "run", lambda cmd, check, cwd, env: ran.append((cmd, env)))
    pod_job.step_train(tmp_path / "m", tmp_path / "w", tmp_path / "o", "cuda", None)
    cmd, env = ran[0]
    assert cmd[1].endswith("train_c.py") and "--limit" not in cmd  # all 2,000 emails, all 500 steps
    for flag in ("--device", "--deterministic", "--no-merge", "--no-checkpoint"):
        assert flag in cmd
    assert cmd[cmd.index("--device") + 1] == "cuda" and env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    a = train_c.parse(cmd[2:])
    assert a.device == "cuda" and a.deterministic and not a.merge and not a.use_checkpoint
    assert a.limit is None and a.record_dir == tmp_path / "o" / "training" / "c"


def test_train_c_defaults_are_the_laptop_run() -> None:
    a = train_c.parse([])
    assert a.device == "cpu" and not a.deterministic and a.merge and a.use_checkpoint
    assert a.record_dir is None and a.log_path is None and a.checkpoint == Path("adapters/c-train/checkpoint.pt")


@pytest.mark.torch
def test_deterministic_mode_sets_the_flags() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from s19.train import deterministic_torch

    was = torch.are_deterministic_algorithms_enabled()
    try:
        deterministic_torch()
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.use_deterministic_algorithms(was)
