"""Build the splits and seal the held-out set.

    python scripts/build_data.py           # build once: train, validation (committed), held-out (sealed/)
    python scripts/build_data.py --check   # rebuild in memory; every committed file and seal must match

The held-out set is built first, so train and validation can never contain a held-out text. Once sealed, it is
never rebuilt: the script refuses to write a held-out file that differs from its committed hash.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):  # runs as `python scripts/build_data.py`, no PYTHONPATH needed
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from s19.data.generate import Email, generate, load_bank, normalized, sha256_text, to_jsonl  # noqa: E402

BANK_A = ROOT / "data" / "banks" / "bank_a.json"
BANK_B = ROOT / "sealed" / "bank_b.json"
SPLITS = ROOT / "data" / "splits"
SEALED = ROOT / "sealed"
SEAL_FILE = ROOT / "data" / "sealed.sha256"
MANIFEST = ROOT / "data" / "manifest.json"

SIZES = {"train": 2000, "validation": 500, "heldout-a": 300, "heldout-b": 300}
SEEDS = {"train": 19001, "validation": 19002, "heldout-a": 19003, "heldout-b": 19004}


def build(bank_a_path: Path = BANK_A, bank_b_path: Path = BANK_B) -> dict[str, list[Email]]:
    bank_a = load_bank(bank_a_path)
    bank_b = load_bank(bank_b_path)
    taken: set[str] = set()
    out: dict[str, list[Email]] = {}
    for split, bank, name in (
        ("heldout-b", bank_b, "B"),
        ("heldout-a", bank_a, "A"),
        ("validation", bank_a, "A"),
        ("train", bank_a, "A"),
    ):
        emails = generate(bank, name, split, SIZES[split], SEEDS[split], forbidden=taken)
        taken |= {normalized(e.subject, e.body) for e in emails}
        out[split] = emails
    return out


def summary(emails: list[Email]) -> dict[str, object]:
    return {
        "n": len(emails),
        "intent": dict(sorted(Counter(e.intent for e in emails).items())),
        "urgency": dict(sorted(Counter(e.urgency for e in emails).items())),
        "slices": dict(sorted(Counter(s for e in emails for s in e.slices).items())),
        "with_personal_data": sum(1 for e in emails if e.pii),
    }


def texts(splits: dict[str, list[Email]]) -> dict[str, str]:
    return {
        "train": to_jsonl(splits["train"]),
        "validation": to_jsonl(splits["validation"]),
        "heldout": to_jsonl(splits["heldout-a"] + splits["heldout-b"]),
    }


def manifest(splits: dict[str, list[Email]], files: dict[str, str]) -> dict[str, object]:
    return {
        "about": "Synthetic guest emails, Stage 19 (simulated engagement). Built by scripts/build_data.py.",
        "seeds": SEEDS,
        "bank_a_sha256": sha256_text(BANK_A.read_text(encoding="utf-8")),
        "files": {
            "data/splits/train.jsonl": sha256_text(files["train"]),
            "data/splits/validation.jsonl": sha256_text(files["validation"]),
            "sealed/heldout.jsonl": sha256_text(files["heldout"]),
        },
        "splits": {name: summary(emails) for name, emails in splits.items()},
    }


def seal_lines(files: dict[str, str]) -> str:
    bank_b = BANK_B.read_text(encoding="utf-8")
    return (
        "# Sealed before any training (git-ignored files; only these hashes are committed).\n"
        f"{sha256_text(files['heldout'])}  sealed/heldout.jsonl\n"
        f"{sha256_text(bank_b)}  sealed/bank_b.json\n"
    )


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main(argv: list[str]) -> int:
    splits = build()
    files = texts(splits)
    man = json.dumps(manifest(splits, files), indent=2, sort_keys=True) + "\n"
    seals = seal_lines(files)
    targets = {
        SPLITS / "train.jsonl": files["train"],
        SPLITS / "validation.jsonl": files["validation"],
        SEALED / "heldout.jsonl": files["heldout"],
        MANIFEST: man,
        SEAL_FILE: seals,
    }
    if argv[:1] == ["--check"]:
        bad = [p.name for p, t in targets.items() if not p.is_file() or p.read_text("utf-8") != t]
        for b in bad:
            print("DATA CHECK FAIL:", b)
        if not bad:
            print("data OK: train, validation, held-out, manifest and seals match a fresh build")
        return 1 if bad else 0
    if SEAL_FILE.is_file() and SEAL_FILE.read_text("utf-8") != seals:
        print("REFUSED: the held-out set is sealed and this build differs from its hash. Nothing written.")
        return 1
    for path, text in targets.items():
        write(path, text)
    print(json.dumps({k: v["n"] for k, v in json.loads(man)["splits"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
