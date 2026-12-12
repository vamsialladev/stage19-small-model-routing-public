"""Check that pinned files are unchanged: the pre-registration and every amendment listed in prereg.sha256.

Usage:
    python scripts/check_pins.py           # verify; exit 1 on any mismatch or missing file
    python scripts/check_pins.py --print   # print the hash lines for the files given after --print

Hashes are of the file's bytes with CRLF turned into LF, so a Windows checkout and CI agree.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN_FILE = ROOT / "prereg.sha256"


def file_hash(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def read_pins(pin_file: Path) -> list[tuple[str, str]]:
    pins: list[tuple[str, str]] = []
    for raw in pin_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        if len(digest) != 64 or not name:
            raise ValueError(f"bad pin line: {raw!r}")
        pins.append((digest, name))
    return pins


def check(root: Path = ROOT, pin_file: Path = PIN_FILE) -> list[str]:
    """Return a list of problems; empty means every pin holds."""
    problems: list[str] = []
    pins = read_pins(pin_file)
    if not pins:
        return ["no pins in " + pin_file.name]
    for digest, name in pins:
        path = root / name
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif file_hash(path) != digest:
            problems.append(f"changed: {name}")
    return problems


def main(argv: list[str]) -> int:
    if argv[:1] == ["--print"]:
        for name in argv[1:]:
            print(f"{file_hash(ROOT / name)}  {name}")
        return 0
    problems = check()
    for p in problems:
        print("PIN FAIL:", p)
    if problems:
        return 1
    print(f"pins OK ({len(read_pins(PIN_FILE))} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
