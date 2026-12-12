"""Get the pinned `runpodctl` (v3.1.1, the release Stage 11 checked and Stage 15 used) into git-ignored `tools/bin/`.

    .venv\\Scripts\\python.exe scripts\\get_runpodctl.py

Copied from Stage 15. Downloads the Windows release zip from GitHub, refuses unless its SHA-256 equals the pin in
`s19.pod.runpod`, extracts `runpodctl.exe`, refuses unless the binary's SHA-256 equals the one Stage 15 recorded from
the same zip, and records it next to the binary (the preflight checks it before every session). GPL-3.0: run as a
tool, never committed or redistributed (license recorded in docs/gpu-plan.md). Free; no key.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s19.pod.runpod import RUNPODCTL_EXE_SHA256, RUNPODCTL_URL, RUNPODCTL_ZIP_SHA256  # noqa: E402

BIN = ROOT / "tools" / "bin"


def install(zip_bytes: bytes, bin_dir: Path) -> str:
    if hashlib.sha256(zip_bytes).hexdigest() != RUNPODCTL_ZIP_SHA256:
        raise SystemExit("the downloaded zip does not match the pinned SHA-256; nothing written")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [n for n in zf.namelist() if n.rsplit("/", 1)[-1] == "runpodctl.exe"]
        if len(names) != 1:
            raise SystemExit("the zip does not hold exactly one runpodctl.exe")
        exe = zf.read(names[0])
    digest = hashlib.sha256(exe).hexdigest()
    if digest != RUNPODCTL_EXE_SHA256:
        raise SystemExit("runpodctl.exe in the zip is not the binary Stage 15 recorded; nothing written")
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "runpodctl.exe").write_bytes(exe)
    (bin_dir / "runpodctl.exe.sha256").write_text(f"{digest}  runpodctl.exe\n", encoding="utf-8", newline="\n")
    return digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, help="use a zip already on disk instead of downloading")
    args = parser.parse_args(argv)
    if args.zip:
        data = args.zip.read_bytes()
    else:
        req = urllib.request.Request(RUNPODCTL_URL, headers={"User-Agent": "stage19/1"})  # noqa: S310 (https pin)
        with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
            data = resp.read()
    digest = install(data, BIN)
    print(f"runpodctl.exe installed in tools/bin (SHA-256 {digest[:12]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
