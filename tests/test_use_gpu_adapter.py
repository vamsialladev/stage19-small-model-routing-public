"""scripts/use_gpu_adapter.py: the GPU adapter is used only with its recorded SHA-256, unpacked safely, never over
other files, and merged (a real tiny model and a real LoRA adapter, on CPU)."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from scripts import use_gpu_adapter as uga

SESSION = "c-gpu-1"


def pack(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def place(root: Path, archive: bytes, record: dict | None = None) -> Path:
    path = root / "adapters" / "c-gpu" / SESSION / "c.tgz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(archive)
    entry = record or {"name": "c.tgz", "sha256": hashlib.sha256(archive).hexdigest(), "bytes": len(archive),
                       "commit": "e54b48c"}  # fmt: skip
    (root / uga.RECORD).parent.mkdir(parents=True, exist_ok=True)
    (root / uga.RECORD).write_text(json.dumps({SESSION: entry}), encoding="utf-8")
    return path


FILES = {"c/adapter_config.json": b"{}", "c/adapter_model.safetensors": b"weights", "c/README.md": b"r"}


def test_an_archive_that_is_not_the_recorded_one_is_refused_and_nothing_is_unpacked(tmp_path: Path, capsys) -> None:
    archive = pack(FILES)
    place(tmp_path, archive, {"name": "c.tgz", "sha256": "0" * 64, "bytes": len(archive)})
    assert uga.main(["--session", SESSION], root=tmp_path) == 2
    assert "do not match the record" in capsys.readouterr().out and not (tmp_path / "adapters" / "c").exists()
    assert uga.main(["--session", "c-gpu-9"], root=tmp_path) == 2
    assert "no adapter recorded for session 'c-gpu-9'" in capsys.readouterr().out


def test_unpack_is_safe_idempotent_and_never_overwrites(tmp_path: Path) -> None:
    archive = place(tmp_path, pack(FILES))
    dest = tmp_path / "adapters" / "c"
    hashes = uga.unpack(archive, dest)
    assert hashes["adapter_model.safetensors"] == hashlib.sha256(b"weights").hexdigest()
    assert uga.unpack(archive, dest) == hashes  # the same files: nothing changes
    (dest / "adapter_model.safetensors").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="already exists with other files"):
        uga.unpack(archive, dest)
    assert (dest / "adapter_model.safetensors").read_bytes() == b"other weights"  # untouched


def test_an_archive_without_the_adapter_files_or_with_an_escape_is_refused(tmp_path: Path) -> None:
    archive = place(tmp_path, pack({"c/README.md": b"r"}))
    with pytest.raises(ValueError, match=r"adapter_config\.json"):
        uga.unpack(archive, tmp_path / "adapters" / "c")
    archive = place(tmp_path, pack({**FILES, "../escape.txt": b"x"}))
    with pytest.raises(Exception):  # noqa: B017 - pod.safe_extract's own refusal
        uga.unpack(archive, tmp_path / "adapters" / "c")
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "adapters" / "c").exists()


@pytest.mark.torch
def test_end_to_end_on_a_tiny_model_merges_and_records(tmp_path: Path, capsys) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from scripts import make_tiny_model

    base = make_tiny_model.make(tmp_path / "models" / "tiny")
    lora = get_peft_model(
        AutoModelForCausalLM.from_pretrained(base),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
    )
    lora.save_pretrained(tmp_path / "trained" / "c")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(tmp_path / "trained" / "c", arcname="c")
    place(tmp_path, buf.getvalue())

    argv = ["--session", SESSION, "--model-dir", "models/tiny"]
    assert uga.main(argv, root=tmp_path) == 0
    record = json.loads((tmp_path / uga.OUT_RECORD).read_text(encoding="utf-8"))
    assert record["session"] == SESSION and record["archive"]["sha256"] == hashlib.sha256(buf.getvalue()).hexdigest()
    adapter_files = {f["file"] for f in record["adapter_files"]}
    merged_files = {f["file"] for f in record["merged_files"]}
    assert set(uga.ADAPTER_FILES) <= adapter_files
    assert {"model.safetensors", "config.json", "tokenizer.json"} <= merged_files
    text = (tmp_path / uga.OUT_RECORD).read_text(encoding="utf-8")
    assert not [line for line in text.splitlines() if "token" in line and "sha256" in line]  # the gitleaks rule
    merged = AutoModelForCausalLM.from_pretrained(tmp_path / "models" / "c-merged")
    assert not any("lora" in name for name, _ in merged.named_parameters())  # a plain model: merged in
    assert uga.main(argv, root=tmp_path) == 2  # the merged folder exists: refused, never overwritten
    assert "models" in capsys.readouterr().out
