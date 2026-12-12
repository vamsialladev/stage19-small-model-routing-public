"""Arm C from the GPU retrain: check the pod's adapter, unpack it as adapters/c, and merge it for arm D.

    python scripts/use_gpu_adapter.py --session c-gpu-1

Owner decisions 2026-12-10 (retrain C on one RunPod L4, docs/gpu-plan.md) and 2026-12-11 (run C, then the 4-bit
build and D, then latency, on the laptop). This replaces the laptop's own training step in scripts/overnight.py.
The laptop run stopped for good at step 323 after the third loss of mains power (verification row 31).

1. The archive `adapters/c-gpu/<session>/c.tgz` must have the size and SHA-256 recorded when `pod.py` fetched it
   (`results/gpu/adapters.json`). Anything else is refused and nothing is unpacked.
2. It is unpacked safely (`pod.safe_extract`: no absolute paths, no `..`, no links) and its `c/` folder becomes
   `adapters/c`. If `adapters/c` already holds exactly these files, nothing changes. If it holds anything else, the
   script refuses, and never overwrites or deletes it.
3. Merge (CPU, fp32, as `train_c.py` would have done): base model + adapter -> `models/c-merged`, written to a
   `.part` folder first. It refuses if `models/c-merged` already exists.
4. `results/c-adapter.json` records the session, the archive's SHA-256, and the SHA-256 of every adapter file and
   merged file.

No network, no API, no GPU. adapters/ and models/ are git-ignored. Only the record is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RECORD = Path("results") / "gpu" / "adapters.json"
OUT_RECORD = Path("results") / "c-adapter.json"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def as_list(hashes: dict[str, str]) -> list[dict[str, str]]:
    """`[{"file": ..., "sha256": ...}]`: with one key per line, a hash never shares a line with a file name like
    `tokenizer.json`, which gitleaks' generic-api-key rule reads as a token (2026-12-12, a false positive)."""
    return [{"file": name, "sha256": digest} for name, digest in sorted(hashes.items())]


def checked_archive(root: Path, session: str) -> tuple[Path, dict[str, Any]]:
    """The fetched archive, only if its size and SHA-256 are the ones recorded at fetch time."""
    record = json.loads((root / RECORD).read_text(encoding="utf-8")).get(session)
    if not record:
        raise ValueError(f"no adapter recorded for session {session!r} in {RECORD.as_posix()}")
    archive = root / "adapters" / "c-gpu" / session / record["name"]
    if not archive.is_file():
        raise ValueError(f"{archive.relative_to(root).as_posix()} is missing")
    size, digest = archive.stat().st_size, sha256_file(archive)
    if size != record["bytes"] or digest != record["sha256"]:
        raise ValueError(f"{archive.name}: size {size} / SHA-256 {digest[:12]} do not match the record "
                         f"({record['bytes']} / {record['sha256'][:12]}); nothing unpacked")  # fmt: skip
    return archive, record


def unpack(archive: Path, dest: Path) -> dict[str, str]:
    """`c/` from the archive becomes `dest`. Idempotent for the same files; refuses anything else already there."""
    from scripts.pod import safe_extract

    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        safe_extract(archive.read_bytes(), Path(tmp))
        src = Path(tmp) / "c"
        missing = [n for n in ADAPTER_FILES if not (src / n).is_file()]
        if missing:
            raise ValueError(f"{archive.name} has no c/{', c/'.join(missing)}")
        hashes = file_hashes(src)
        if dest.exists():
            if file_hashes(dest) != hashes:
                raise ValueError(f"{dest} already exists with other files; refused (nothing is overwritten)")
            return hashes
        shutil.move(str(src), str(dest))
    return hashes


def merge(model_dir: Path, adapter_dir: Path, out: Path) -> dict[str, str]:  # pragma: no cover - torch + peft
    """Base model + adapter, merged on CPU in fp32 (as train_c.py merges), written via a `.part` folder.
    tests/test_use_gpu_adapter.py runs it on a tiny model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if out.exists():
        raise ValueError(f"{out} already exists; refused (nothing is overwritten)")
    part = out.with_name(out.name + ".part")
    if part.exists():
        raise ValueError(f"{part} is left from an interrupted merge; remove it by hand first")
    base = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(part, safe_serialization=True)
    AutoTokenizer.from_pretrained(model_dir).save_pretrained(part)
    part.rename(out)
    return file_hashes(out)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--session", required=True, help="the pod session whose adapter to use, e.g. c-gpu-1")
    p.add_argument("--model-dir", default="models/qwen3-0.6b")
    p.add_argument("--adapter-out", default="adapters/c")
    p.add_argument("--merged-out", default="models/c-merged")
    a = p.parse_args(argv)
    try:
        archive, record = checked_archive(root, a.session)
        adapter_dir = root / a.adapter_out
        adapter_dir.parent.mkdir(parents=True, exist_ok=True)
        adapter = unpack(archive, adapter_dir)
        print(f"adapter {archive.name} (SHA-256 {record['sha256'][:12]}) checked and unpacked to {a.adapter_out}")
        merged = merge(root / a.model_dir, adapter_dir, root / a.merged_out)
    except ValueError as exc:
        print(f"REFUSED: {exc}")
        return 2
    out = {
        "session": a.session,
        "archive": {"name": record["name"], "sha256": record["sha256"], "bytes": record["bytes"]},
        "trained_at_commit": record.get("commit"),
        "base_model": a.model_dir,
        "adapter_dir": a.adapter_out,
        "adapter_files": as_list(adapter),
        "merged_dir": a.merged_out,
        "merged_files": as_list(merged),
    }
    (root / OUT_RECORD).parent.mkdir(parents=True, exist_ok=True)
    (root / OUT_RECORD).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"merged into {a.merged_out} ({len(merged)} files); record {OUT_RECORD.as_posix()}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
