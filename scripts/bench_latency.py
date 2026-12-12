"""Latency test for a local arm on the laptop CPU (the deployment target): one email at a time, wall clock.

    python scripts/bench_latency.py --arm C --adapter adapters/c --run lat-c --threads 4
    python scripts/bench_latency.py --arm D --run lat-q4      # needs llama-server on 127.0.0.1:19080

The first N validation emails (redacted, as every arm sees them) are classified `--repeats` times after `--warmup`
emails that are not counted. Writes results/latency/<run>.json: p50 / p95 / mean per repeat and over all, whether
the answers were the same in every repeat, and the conditions (threads, power, CPU busy before the start). No email
text is written. Laptop numbers are provisional unless measured with the owner's "machine is free".
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

for _path in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "src"):
    if str(_path) not in sys.path:  # runs as `python scripts/bench_latency.py`, no PYTHONPATH needed
        sys.path.insert(0, str(_path))

from s19 import metrics, runs  # noqa: E402
from s19.arms import local  # noqa: E402
from s19.redact import redact_all  # noqa: E402

MODES = {"B0": "zero", "C": "short", "D": "short"}


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=sorted(MODES), required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--model-dir", default="models/qwen3-0.6b")
    p.add_argument("--adapter")
    p.add_argument("--llama-url", default=f"http://127.0.0.1:{local.S19_LLAMA_PORT}")
    p.add_argument("--threads", type=int)
    p.add_argument("--conditions", default="provisional (shared laptop)", help="recorded as given")
    a = p.parse_args(argv)
    if a.arm == "C" and not a.adapter:
        p.error("arm C needs --adapter")
    if min(a.n, a.repeats) < 1 or a.warmup < 0:
        p.error("--n and --repeats must be at least 1, --warmup at least 0")
    return a


def summarize(latencies: Sequence[Sequence[float]], answers: Sequence[Sequence[tuple[str, str]]]) -> dict[str, Any]:
    """Per-repeat and overall latency (ms), and how many emails got a different answer in some repeat."""

    def stats(xs: Sequence[float]) -> dict[str, float | int | None]:
        return {
            "n": len(xs),
            "p50": metrics.percentile(xs, 50),
            "p95": metrics.percentile(xs, 95),
            "mean": statistics.fmean(xs) if xs else None,
        }

    flat = [x for rep in latencies for x in rep]
    unstable = sum(len(set(col)) > 1 for col in zip(*answers, strict=True)) if answers else 0
    return {"repeats": [stats(r) for r in latencies], "all": stats(flat), "answers_changed_between_repeats": unstable}


def main(argv: list[str], *, root: Path = runs.ROOT, backend: Any = None, conditions: dict | None = None) -> int:
    a = parse(argv)
    emails, _ = redact_all(runs.load_split("validation", root)[: a.warmup + a.n])
    warm, timed = emails[: a.warmup], emails[a.warmup :]
    if backend is None:  # pragma: no cover - real model
        backend = (
            local.LlamaServer(a.llama_url)
            if a.arm == "D"
            else local.HFBackend.load(a.model_dir, a.adapter if a.arm == "C" else None, a.threads)
        )
    mode = MODES[a.arm]
    local.run_local(backend, warm, arm=a.arm, mode=mode)
    latencies, answers = [], []
    for _ in range(a.repeats):
        preds = local.run_local(backend, timed, arm=a.arm, mode=mode)
        latencies.append([p.latency_ms for p in preds])
        answers.append([(p.intent, p.urgency) for p in preds])
    record = {
        "arm": a.arm,
        "run": a.run,
        "backend": backend.name,
        "emails": len(timed),
        "warmup": len(warm),
        "threads": a.threads,
        "conditions": a.conditions,
        **(conditions or {}),
        **summarize(latencies, answers),
    }
    out = root / "results" / "latency" / f"{a.run}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    s = record["all"]
    print(f"{a.run}: p50 {s['p50']:.0f} ms, p95 {s['p95']:.0f} ms over {s['n']} classifications")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
