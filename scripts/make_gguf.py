"""Arm D: convert the merged model to GGUF (F16) with llama.cpp, then quantize to Q4_K_M and Q8_0.

    python scripts/make_gguf.py --merged models/c-merged --llama-src tools/llama.cpp-b13006 --llama-bin tools/bin

Uses llama.cpp's own `convert_hf_to_gguf.py` (source at tag b13006) and `llama-quantize` (the b13006 Windows CPU
build), both pinned and license-checked (MIT). Writes results/gguf.json: file sizes and SHA-256 of every output.
The .gguf files are git-ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

QUANTS = ("Q4_K_M", "Q8_0")


def exe(bin_dir: Path, name: str) -> Path:
    win = bin_dir / f"{name}.exe"
    return win if win.exists() or sys.platform == "win32" else bin_dir / name


def plan(merged: Path, llama_src: Path, llama_bin: Path, out: Path, python: str = sys.executable) -> list[list[str]]:
    f16 = out / "c-f16.gguf"
    cmds = [[python, str(llama_src / "convert_hf_to_gguf.py"), str(merged), "--outtype", "f16", "--outfile", str(f16)]]
    for q in QUANTS:
        cmds.append([str(exe(llama_bin, "llama-quantize")), str(f16), str(out / f"c-{q.lower()}.gguf"), q])
    return cmds


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SHIM = Path(__file__).resolve().parent / "gguf_shim"  # the stand-in `sentencepiece`: see its docstring


def convert_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The converter's environment: the stand-in `sentencepiece` first on its path (only for the converter)."""
    env = dict(os.environ if base is None else base)
    env["PYTHONPATH"] = os.pathsep.join([str(SHIM), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
    return env


def _run(cmd: list[str], env: dict[str, str] | None) -> object:  # pragma: no cover - real processes
    return subprocess.run(cmd, check=True, env=env)


def main(argv: Sequence[str], run: Callable[[list[str], dict[str, str] | None], object] = _run) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merged", type=Path, default=Path("models/c-merged"))
    p.add_argument("--llama-src", type=Path, default=Path("tools/llama.cpp-b13006"))
    p.add_argument("--llama-bin", type=Path, default=Path("tools/bin"))
    p.add_argument("--out", type=Path, default=Path("models/gguf"))
    p.add_argument("--record", type=Path, default=Path("results/gguf.json"))
    a = p.parse_args(list(argv))
    missing = [x for x in (a.merged, a.llama_src / "convert_hf_to_gguf.py", a.llama_bin) if not x.exists()]
    if missing:
        print("MISSING (download step waits for the owner): " + ", ".join(str(m) for m in missing))
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    for i, cmd in enumerate(plan(a.merged, a.llama_src, a.llama_bin, a.out)):
        run(cmd, convert_env() if i == 0 else None)  # the first command is the converter
    files = sorted(a.out.glob("c-*.gguf"))
    record = {f.name: {"bytes": f.stat().st_size, "sha256": sha256_file(f)} for f in files}
    a.record.parent.mkdir(parents=True, exist_ok=True)
    a.record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("\n".join(f"{n}: {r['bytes'] / 1e6:.0f} MB" for n, r in record.items()))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
