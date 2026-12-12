"""Unpack the two approved llama.cpp b13006 archives for arm D, after checking each against data/downloads.json.

    python scripts/extract_llama.py           # tools/bin/ (Windows CPU build) and tools/llama.cpp-b13006/ (source)

Each archive's size and SHA-256 are checked first; a mismatch stops before anything is unpacked. Each goes into its
own new, empty folder (refused if the folder exists and is not empty, unless it holds this script's marker from an
earlier run, which makes a re-run a no-op). Members with absolute paths or `..` are refused. Nothing is downloaded.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

for _path in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "src"):
    if str(_path) not in sys.path:  # runs as `python scripts/extract_llama.py`, no PYTHONPATH needed
        sys.path.insert(0, str(_path))

from scripts.verify_downloads import MANIFEST, ROOT, hashes  # noqa: E402

MARKER = ".s19-extracted.json"
ARCHIVES = {
    # archive (as recorded in data/downloads.json) -> (folder, prefix inside the archive to strip)
    "tools/dl/llama-bin/llama-b13006-bin-win-cpu-x64.zip": ("tools/bin", ""),
    "tools/dl/llama-src/llama.cpp-b13006.zip": ("tools/llama.cpp-b13006", "llama.cpp-b13006/"),
}


def safe_members(zf: zipfile.ZipFile, strip: str) -> list[tuple[zipfile.ZipInfo, PurePosixPath]]:
    out = []
    for info in zf.infolist():
        name = info.filename
        if strip:
            if not name.startswith(strip):
                raise ValueError(f"unexpected member outside {strip!r}: {name!r}")
            name = name[len(strip) :]
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or ":" in name:
            raise ValueError(f"unsafe member path: {info.filename!r}")
        if name and not info.is_dir():
            out.append((info, rel))
    return out


def extract(archive: Path, dest: Path, strip: str, expected: dict) -> str:
    size, sha256, _ = hashes(archive)
    if (size, sha256) != (expected["bytes"], expected["sha256"]):
        raise ValueError(f"{archive}: size or SHA-256 does not match data/downloads.json; nothing unpacked")
    marker = dest / MARKER
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("sha256") == sha256:
        return "already unpacked"
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"{dest} exists and is not empty; refusing to unpack over it")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        members = safe_members(zf, strip)
        for info, rel in members:
            target = dest.joinpath(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                out.write(src.read())
    record = {"archive": archive.name, "sha256": sha256, "files": len(members)}
    marker.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return f"unpacked {len(members)} files"


def main(argv: list[str], root: Path = ROOT, manifest: Path = MANIFEST) -> int:
    records = {f["path"]: f for f in json.loads(manifest.read_text(encoding="utf-8"))["files"]}
    for rel, (folder, strip) in ARCHIVES.items():
        print(f"{rel} -> {folder}: {extract(root / rel, root / folder, strip, records[rel])}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
