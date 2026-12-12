"""Run one arm on one split and store its predictions and scores.

    python scripts/run_arm.py --arm A --split validation --run val-1            # API, real time (spends money)
    python scripts/run_arm.py --arm A-batch --split validation --run val-batch  # API, Message Batches (50% price)
    python scripts/run_arm.py --arm B0 --split validation --run val --model-dir models/qwen3-0.6b
    python scripts/run_arm.py --arm C --split validation --run val --model-dir models/qwen3-0.6b --adapter adapters/c
    python scripts/run_arm.py --arm D --split validation --run val-q4      # needs llama-server on 127.0.0.1:19080

Writes results/runs/<run>/<arm>-<split>.jsonl (no email text) and <arm>-<split>.summary.json.
The held-out split needs --heldout-once, a frozen settings file, and is allowed once per arm (three API runs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from s19 import env, runs
from s19.arms import api, local
from s19.prompting import pick_examples
from s19.redact import redact_all
from scripts import freeze

ARMS = ("A", "A-batch", "B0", "B5", "C", "D")
LOCAL_MODES = {"B0": "zero", "B5": "five", "C": "short", "D": "short"}


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--split", choices=sorted(runs.SPLITS), required=True)
    p.add_argument("--run", required=True, help="run name, e.g. val-1")
    p.add_argument("--limit", type=int, help="first N emails only (smoke test)")
    p.add_argument("--model-dir", default="models/qwen3-0.6b")
    p.add_argument("--adapter", help="LoRA adapter directory (arm C)")
    p.add_argument("--llama-url", default=f"http://127.0.0.1:{local.S19_LLAMA_PORT}")
    p.add_argument("--threads", type=int)
    p.add_argument("--poll-s", type=float, default=60.0)
    p.add_argument("--heldout-once", action="store_true", help="confirm this is the one held-out scoring")
    p.add_argument(
        "--no-prefix-cache",
        action="store_true",
        help="B5: compute the 5 examples for every email (the cache gives the same answers; tested)",
    )
    a = p.parse_args(argv)
    if not a.run.replace("-", "").replace("_", "").isalnum():
        p.error("--run may hold letters, digits, '-' and '_' only")
    if a.split == "train":
        p.error("arms are not scored on the training split")
    if a.arm == "C" and not a.adapter:
        p.error("arm C needs --adapter")
    return a


def main(argv: list[str], *, root: Path = runs.ROOT, client: Any = None, backend: Any = None) -> int:
    a = parse(argv)
    if a.split == "heldout":
        if not a.heldout_once:
            print("REFUSED: scoring the held-out set needs --heldout-once (it is scored once, after the freeze).")
            return 2
        if a.limit:
            print("REFUSED: the held-out set is scored whole, never in part.")
            return 2
    if a.arm.startswith("A") and a.split == "transfer":
        print("REFUSED: the transfer set records which emails hold personal data but not the exact text, so its")
        print("redaction cannot be checked; it needs span labels before any API run (amendment 003).")
        return 2
    raw = runs.load_split(a.split, root)[: a.limit]  # checks the seal before anything is claimed
    if a.split == "heldout":
        problems = freeze.check(root, code_only=backend is not None or client is not None)  # tests have no models
        if problems:
            print("REFUSED: the settings differ from results/frozen.json (amendment 004 §2): " + "; ".join(problems))
            return 2
        runs.HeldoutGuard(root).claim(a.arm, a.run)
    # Amendment 003: every arm sees the same redacted text, examples included.
    emails, report = redact_all(raw)
    examples, _ = redact_all(pick_examples(runs.load_split("train", root)))
    out_dir = root / "results" / "runs" / a.run
    extra: dict[str, Any] = {"redaction": report.as_dict()}

    if a.arm in ("A", "A-batch"):
        env.load_dotenv(root / ".env")
        ledger = api.Ledger(root / "results" / "api-ledger.jsonl", env.api_cap_usd())
        client = client or api.make_client(root / ".env")
        if a.arm == "A":
            preds = api.run_realtime(client, emails, examples=examples, run=a.run, ledger=ledger)
        else:
            batch_id = api.submit_batch(client, emails, examples=examples, run=a.run, ledger=ledger)
            extra["batch"] = api.wait_batch(client, batch_id, poll_s=a.poll_s)
            preds = api.collect_batch(client, batch_id, run=a.run, ledger=ledger)
        extra["spent_usd_total"] = round(ledger.spent(), 6)
    else:
        if backend is None:  # pragma: no cover - real model; Part 5
            if a.arm == "D":
                backend = local.LlamaServer(a.llama_url)
            else:
                backend = local.HFBackend.load(a.model_dir, a.adapter if a.arm == "C" else None, a.threads)
        mode = LOCAL_MODES[a.arm]
        if a.arm == "B5" and not a.no_prefix_cache and hasattr(backend, "set_prefix"):
            extra["prefix_tokens"] = backend.set_prefix(local.shared_prefix(mode, examples))
        preds = local.run_local(backend, emails, arm=a.arm, mode=mode, examples=examples)
        extra["backend"] = backend.name
        if "prefix_tokens" in extra:
            extra["prefix_hits"], extra["prefix_misses"] = backend.prefix_hits, backend.prefix_misses

    stem = f"{a.arm}-{a.split}"
    runs.write_predictions(preds, out_dir / f"{stem}.jsonl")
    summary = {"arm": a.arm, "split": a.split, "run": a.run, "limit": a.limit, **runs.score(emails, preds), **extra}
    (out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    j = summary["joint_accuracy"]
    print(f"{stem} ({a.run}): joint {j['k']}/{j['n']}, invalid {summary['invalid']}, cost ${summary['cost_usd']:.4f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
