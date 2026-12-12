"""Check every downloaded file against what its official source publishes, and record size and SHA-256.

    python scripts/verify_downloads.py            # check; writes measured size and SHA-256 into data/downloads.json
    python scripts/verify_downloads.py --check    # check only; exit 1 on any mismatch or missing file

A file is used only after this passes. Nothing is downloaded here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "downloads.json"


def hashes(path: Path) -> tuple[int, str, str]:
    """Size, SHA-256, and the git blob SHA-1 (what Hugging Face shows for small files)."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha256.update(chunk)
            blob.update(chunk)
    return size, sha256.hexdigest(), blob.hexdigest()


def check(entry: dict[str, Any], root: Path) -> tuple[bool, str, dict[str, Any]]:
    path = root / entry["path"]
    if not path.is_file():
        return False, "missing", {}
    size, sha256, blob = hashes(path)
    exp = entry["expect"]
    problems = []
    if "bytes" in exp and exp["bytes"] != size:
        problems.append(f"size {size} != {exp['bytes']}")
    if "sha256" in exp and exp["sha256"] != sha256:
        problems.append("sha256 differs from the source")
    if "git_blob_sha1" in exp and exp["git_blob_sha1"] != blob:
        problems.append("git blob id differs from the source")
    if entry.get("sha256") and entry["sha256"] != sha256:
        problems.append("sha256 differs from the recorded value")
    verdict = "; ".join(problems) or ("ok" if set(exp) - {"note"} else "recorded (no published digest)")
    return not problems, verdict, {"bytes": size, "sha256": sha256}


def main(argv: list[str], root: Path = ROOT, manifest: Path = MANIFEST) -> int:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    all_ok = True
    for entry in data["files"]:
        ok, verdict, measured = check(entry, root)
        all_ok &= ok
        if ok and "--check" not in argv:
            entry.update(measured)
        size = f"{measured['bytes']:>13,}" if measured else " " * 13
        print(f"{'OK ' if ok else 'BAD'} {size}  {entry['path']}: {verdict}")
    if "--check" not in argv and all_ok:
        manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
