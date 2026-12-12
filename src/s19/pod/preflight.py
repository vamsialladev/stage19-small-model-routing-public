"""Is a GPU session allowed to start? Prints setting names and READY / NOT READY only, never a value.

Copied from Stage 15. Needs, in this folder's git-ignored `.env` (set with `scripts/set_env_secret.ps1`, hidden
typing):
- `RUNPOD_API_KEY`: the owner's restricted `s19-pods` key (removed afterwards with `-Off`);
- `S19_POD_TOKEN`: a random token for the pod's file server (`set_env_secret.ps1 -Name S19_POD_TOKEN -Generate`).
And `tools/bin/runpodctl.exe`, extracted by `scripts/get_runpodctl.py` from the pinned release zip.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Mapping
from pathlib import Path

REQUIRED = ("RUNPOD_API_KEY", "S19_POD_TOKEN")
MIN_TOKEN = 32


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; quotes around a value are removed; comments and blank lines skipped."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def env_is_ignored(root: Path) -> bool:
    done = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=root, check=False, capture_output=True)
    return done.returncode == 0


def runpodctl_ok(exe: Path, recorded: Path) -> bool:
    """The binary's SHA-256 equals the one written when it was extracted from the pinned zip."""
    if not exe.exists() or not recorded.exists():
        return False
    return hashlib.sha256(exe.read_bytes()).hexdigest() == recorded.read_text(encoding="utf-8").split()[0]


def check(values: Mapping[str, str], env_ignored: bool, ctl_ok: bool) -> tuple[list[str], bool]:
    lines: list[str] = []
    ready = True
    for name in REQUIRED:
        present = bool(values.get(name))
        lines.append(f"{name}: {'set' if present else 'missing'}")
        ready &= present
    if values.get("S19_POD_TOKEN") and len(values["S19_POD_TOKEN"]) < MIN_TOKEN:
        lines.append(f"S19_POD_TOKEN: shorter than {MIN_TOKEN} characters (use -Generate)")
        ready = False
    lines.append(f".env git-ignored: {'yes' if env_ignored else 'NO'}")
    lines.append(f"runpodctl pinned binary: {'yes' if ctl_ok else 'NO (run scripts/get_runpodctl.py)'}")
    ready &= env_ignored and ctl_ok
    lines.append("READY" if ready else "NOT READY")
    return lines, ready
