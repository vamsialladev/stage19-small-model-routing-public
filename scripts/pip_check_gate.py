"""Run `pip check` and fail on any conflict that is not in the pinned baseline.

    python scripts/pip_check_gate.py                       # this interpreter's `pip check` vs the baseline
    python scripts/pip_check_gate.py --output FILE         # judge saved `pip check` output instead (tests, planted bug)

The GPU pod's image ships conflicts of its own (vllm, opentelemetry, torch/nccl), so a plain `pip check` always fails
there. The owner's rule (2026-12-10): pin those lines in data/pod-pip-check-baseline.txt and stop on anything else.
Standard library only: it runs on the pod image's own Python before anything else is trusted. Exit 0 = only baseline
lines (or none), 1 = a new conflict, 2 = `pip check` could not run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "data" / "pod-pip-check-baseline.txt"
CLEAN = "No broken requirements found."


def lines(text: str) -> list[str]:
    """Non-empty lines; `#` comments are allowed only in the baseline file."""
    return [s.strip() for s in text.splitlines() if s.strip() and not s.strip().startswith("#")]


def new_conflicts(output: str, baseline: str) -> list[str]:
    """Lines of `pip check` output that the baseline does not list, in output order."""
    allowed = set(lines(baseline))
    return [s for s in lines(output) if s != CLEAN and s not in allowed]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--baseline", type=Path, default=BASELINE)
    p.add_argument("--output", type=Path, help="saved `pip check` output to judge instead of running it")
    a = p.parse_args(argv)
    if a.output:
        output = a.output.read_text(encoding="utf-8")
    else:
        try:
            run = subprocess.run(  # fixed arguments, this interpreter
                [sys.executable, "-m", "pip", "check"], capture_output=True, text=True, timeout=300, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"PIP_CHECK_GATE could not run pip check: {e}")
            return 2
        output = run.stdout + run.stderr
    baseline = a.baseline.read_text(encoding="utf-8")
    print("== pip check")
    print(output.strip() or "(no output)")
    new = new_conflicts(output, baseline)
    seen = [s for s in lines(baseline) if s in set(lines(output))]
    print(f"== baseline lines seen: {len(seen)} of {len(lines(baseline))}")
    if new:
        print(f"PIP_CHECK_GATE FAILED: {len(new)} conflict(s) not in {a.baseline.name}:")
        print("\n".join(f"  {s}" for s in new))
        return 1
    print("PIP_CHECK_GATE PASSED: no conflict outside the baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
