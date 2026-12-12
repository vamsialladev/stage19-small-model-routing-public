"""Check every answer file against `results/answers.sha256`, then run the frozen scorer (owner decision 2026-12-12).

    python scripts/score_verified.py                 # verify, then score held-out + transfer (score_final.py)
    python scripts/score_verified.py --split heldout # any score_final.py argument passes through
    python scripts/score_verified.py --record        # add answer files not yet recorded (a recorded hash never changes)

`scripts/score_final.py` itself is unchanged: its SHA-256 is part of `results/frozen.json`. This front door refuses
(exit 2, nothing written) if any recorded file is missing or changed, or an answer file on disk was never recorded.
B0, B5 and C's held-out answers come from the private store (see `s19.answers`).
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

for _path in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "src"):
    if str(_path) not in sys.path:  # runs as `python scripts/score_verified.py`, no PYTHONPATH needed
        sys.path.insert(0, str(_path))

from s19 import answers, runs  # noqa: E402
from scripts import score_final  # noqa: E402


def main(argv: Sequence[str], root: Path = runs.ROOT) -> int:
    args = list(argv)
    if args == ["--record"]:
        try:
            added = answers.record(root)
        except answers.AnswersChanged as err:
            print(f"REFUSED: {err}")
            return 2
        print(f"recorded {len(added)} new file(s)" + "".join(f"\n  {a}" for a in added))
        return 0
    try:
        answers.verify(root)
    except answers.AnswersChanged as err:
        print(f"REFUSED: nothing scored. {err}")
        return 2
    print(f"answers: every file matches {answers.MANIFEST}")
    return score_final.main(args, root=root)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
