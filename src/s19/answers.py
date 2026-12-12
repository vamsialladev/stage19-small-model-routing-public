"""SHA-256 record of every held-out and transfer answer file the scorer reads (owner decision 2026-12-12).

B0, B5 and C's held-out answers live in the private store `vamsialladev/stage19-heldout`, cloned into the git-ignored
`results/runs/heldout/`, because the pre-commit hook refuses every `heldout/` folder. The main repo commits only
`results/answers.sha256`: one ``<sha256>  <path>`` line per file (the format of `data/sealed.sha256`; a hash never
shares a JSON line with a file name, which gitleaks reads as a key). Before scoring, every listed file must exist and
match, or nothing is scored.

The record is append-only: a new answer file (the batch run) may be added; a recorded hash never changes. Hashes are
taken with CRLF turned into LF, so a Windows copy and a git checkout of the same answers agree.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from s19 import runs

MANIFEST = "results/answers.sha256"
HEADER = (
    "# SHA-256 of every held-out and transfer answer file the scorer reads (CRLF read as LF).\n"
    "# B0, B5 and C held-out answers are in the private store vamsialladev/stage19-heldout (results/runs/heldout/).\n"
)
PATTERNS = ("results/runs/*/*-heldout.jsonl", "results/runs/*/*-heldout.summary.json")
PATTERNS += ("results/runs/*/*-transfer.jsonl", "results/runs/*/*-transfer.summary.json")
STORE_HINT = (
    "B0, B5 and C held-out answers are in the private store: "
    "git clone https://github.com/vamsialladev/stage19-heldout.git results/runs/heldout"
)


class AnswersChanged(RuntimeError):
    """A recorded answer file is missing or differs from its recorded SHA-256. Nothing is scored."""


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(root: Path = runs.ROOT) -> dict[str, str]:
    path = root / MANIFEST
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, rel = line.split(maxsplit=1)
        out[rel.strip()] = digest
    return out


def found(root: Path = runs.ROOT) -> list[str]:
    return sorted({p.relative_to(root).as_posix() for pattern in PATTERNS for p in root.glob(pattern)})


def problems(root: Path = runs.ROOT) -> list[str]:
    """Every recorded file that is missing or changed, plus any answer file on disk that was never recorded."""
    recorded = read(root)
    if not recorded:
        return [f"{MANIFEST} is missing or empty"]
    out = []
    for rel, digest in recorded.items():
        path = root / rel
        if not path.is_file():
            out.append(f"{rel} is missing")
        elif file_hash(path) != digest:
            out.append(f"{rel} differs from its recorded SHA-256")
    out += [f"{rel} is not recorded in {MANIFEST}" for rel in found(root) if rel not in recorded]
    return out


def verify(root: Path = runs.ROOT) -> None:
    bad = problems(root)
    if bad:
        hint = [STORE_HINT] if any(p.startswith("results/runs/heldout/") and "missing" in p for p in bad) else []
        raise AnswersChanged("; ".join(bad + hint))


def record(root: Path = runs.ROOT, rels: Iterable[str] | None = None) -> list[str]:
    """Add answer files not yet recorded. Refuses (raises) if a recorded file is missing or changed. Returns added."""
    recorded = read(root)
    changed = [p for p in problems(root) if "not recorded" not in p and "missing or empty" not in p]
    if changed:
        raise AnswersChanged("; ".join(changed))
    new = [rel for rel in (rels if rels is not None else found(root)) if rel not in recorded]
    if not new:
        return []
    for rel in new:
        recorded[rel] = file_hash(root / rel)
    lines = [f"{recorded[rel]}  {rel}" for rel in sorted(recorded)]
    (root / MANIFEST).write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return new
