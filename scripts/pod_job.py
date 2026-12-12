"""Runs on the GPU pod (docs/gpu-plan.md): download the pinned base model, train arm C, pack the adapter.

    python3 scripts/pod_job.py --work /s19/work --out /s19/out

Steps, each recorded in `out/summary.json` (rewritten whole after every step; the pod's server serves it live):

1. `model`: every `models/qwen3-0.6b/*` file in `data/downloads.json`, from its pinned official Hugging Face URL
   (revision c1899de), refused and deleted unless its size and SHA-256 equal the record (owner approval item 3).
   The local rehearsal sets `S19_MODEL_DIR` to a tiny model instead; a real pod never has it.
2. `train`: `scripts/train_c.py` with the registered settings on all 2,000 redacted training emails, all 500
   steps, deterministic (`--deterministic`), on the GPU (`--device cuda`; refused if there is no GPU). No merge
   here: arm D's merge runs on the laptop.
3. `pack`: the adapter folder as `out/adapters/c.tgz`, its SHA-256 and size in the summary, so the laptop's
   `pod.py wait` fetches it and checks it before any teardown. The training record and log go in `results.tgz`.

Adapted from Stage 15's `scripts/pod_job.py` (download_to, Summary, the pack step).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "data" / "downloads.json"
MODEL_PREFIX = "models/qwen3-0.6b/"
ADAPTER = "c.tgz"


def utc() -> str:
    """UTC, labelled Z. (Stage 15's copy used local time with a Z: fine on a UTC pod, wrong on a laptop.)"""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_files(downloads: dict[str, Any]) -> list[dict[str, Any]]:
    """The base model's files from the approved-downloads record: pinned Hugging Face URLs with size and SHA-256."""
    files = [f for f in downloads["files"] if f["path"].startswith(MODEL_PREFIX)]
    for f in files:
        if not f["source"].startswith("https://huggingface.co/Qwen/Qwen3-0.6B/resolve/"):
            raise RuntimeError(f"{f['path']}: not from the official Qwen repo at a pinned revision")
        if len(f["sha256"]) != 64 or int(f["bytes"]) <= 0:
            raise RuntimeError(f"{f['path']}: no recorded size and SHA-256")
    if not any(f["path"].endswith("model.safetensors") for f in files):
        raise RuntimeError("the record has no model weights")
    return files


def download_to(url: str, path: Path, size: int, digest: str) -> None:
    """Streams a pinned file to disk; refuses (and deletes it) unless size and SHA-256 match. From Stage 15."""
    h, n = hashlib.sha256(), 0
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "stage19-pod/1"})  # noqa: S310 (pinned https source)
    with urllib.request.urlopen(req, timeout=300) as resp, path.open("wb") as fh:  # noqa: S310
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
            fh.write(chunk)
    if n != size or h.hexdigest() != digest:
        path.unlink()
        raise RuntimeError(f"{path.name}: {n} bytes, SHA-256 {h.hexdigest()[:12]}: not the pinned file")


class Summary:
    """`out/summary.json`, rewritten whole after every step. At the in-pod stop the server serves and packs it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = {"task": "train", "started_utc": utc(),
                                     "current": None, "steps": [], "adapters": {}}  # fmt: skip
        self.save()

    def adapter(self, name: str, digest: str, size: int) -> None:
        self.data["adapters"][name] = {"sha256": digest, "bytes": size}
        self.save()

    def save(self) -> None:
        self.data["updated_utc"] = utc()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)  # whole file or none: the server may copy it at any moment

    def begin(self, step: str) -> None:
        self.data["current"] = {"step": step, "started_utc": utc()}
        self.save()

    def end(self, step: str, seconds: float, **facts: Any) -> None:
        self.data["steps"].append({"step": step, "seconds": seconds, **facts})
        self.data["current"] = None
        self.save()


def step_model(work: Path) -> tuple[Path, dict[str, Any]]:
    rehearsal = os.environ.get("S19_MODEL_DIR")
    if rehearsal:
        log(f"model: rehearsal model {rehearsal} (no download)")
        return Path(rehearsal), {"source": "rehearsal"}
    folder = work / "model"
    files = model_files(json.loads(DOWNLOADS.read_text(encoding="utf-8")))
    for f in files:
        download_to(f["source"], folder / Path(f["path"]).name, int(f["bytes"]), f["sha256"])
        log(f"model: {Path(f['path']).name} {int(f['bytes']):,} bytes, SHA-256 checked")
    return folder, {"source": "huggingface, pinned", "files": len(files), "bytes": sum(int(f["bytes"]) for f in files)}


def step_train(model_dir: Path, work: Path, out: Path, device: str, limit: int | None) -> dict[str, Any]:
    cmd = [sys.executable, str(ROOT / "scripts" / "train_c.py"), "--model-dir", str(model_dir),
           "--adapter-out", str(work / "adapter" / "c"), "--device", device, "--deterministic", "--no-merge",
           "--no-checkpoint", "--record-dir", str(out / "training" / "c"),
           "--log-path", str(out / "training" / "train-c-log.jsonl")]  # fmt: skip
    if limit:
        cmd += ["--limit", str(limit)]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)
    return {"train_s": round(time.perf_counter() - t0, 1), "device": device}


def step_pack(work: Path, out: Path, summary: Summary) -> dict[str, Any]:
    pack = out / "adapters" / ADAPTER
    pack.parent.mkdir(parents=True, exist_ok=True)
    part = pack.with_suffix(".part")
    with tarfile.open(part, "w:gz") as tar:
        tar.add(work / "adapter" / "c", arcname="c")
    part.replace(pack)  # whole file or none
    digest, size = sha256_file(pack), pack.stat().st_size
    summary.adapter(ADAPTER, digest, size)
    log(f"pack: {ADAPTER} {size / 1e6:.1f} MB, SHA-256 {digest[:12]}, ready for the laptop")
    return {"sha256": digest, "bytes": size}


def run(work: Path, out: Path, device: str, limit: int | None) -> dict[str, Any]:
    summary = Summary(out / "summary.json")
    model_dir: Path | None = None
    for name in ("model", "train", "pack"):
        summary.begin(name)
        log(f"step {name}: started")
        t0 = time.perf_counter()
        if name == "model":
            model_dir, facts = step_model(work)
        elif name == "train":
            assert model_dir is not None  # noqa: S101 - the order above
            facts = step_train(model_dir, work, out, device, limit)
        else:
            facts = step_pack(work, out, summary)
        seconds = round(time.perf_counter() - t0, 1)
        summary.end(name, seconds, **facts)
        log(f"step {name}: done in {seconds} s")
    return summary.data


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cpu: the local rehearsal only")
    p.add_argument("--limit", type=int, help="the local rehearsal only: first N training emails")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    data = run(a.work, a.out, a.device, a.limit)
    log(f"done: {len(data['steps'])} steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
