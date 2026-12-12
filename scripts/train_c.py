"""Train arm C (LoRA on the training split), save the adapter, and merge it for arm D.

    python scripts/train_c.py --model-dir models/qwen3-0.6b --adapter-out adapters/c --merged-out models/c-merged

Needs the downloaded base model and requirements-local.txt. CPU only; on this laptop it is a long run, so it
waits for "machine is free". The adapter and merged weights are git-ignored; the training record
(results/training/c/training.json: settings, losses, truncation count) is committed.

Interruptions (owner decision 2026-12-09): the state is saved to adapters/c-train/checkpoint.pt at least every 25
minutes (so never more than 30 apart), and a run that finds a checkpoint for the same settings and data resumes
from it. On Windows it stops itself, after a checkpoint, if the laptop switches to battery (exit code 3); run the
same command again to resume.

GPU pod (owner decision 2026-12-10, docs/gpu-plan.md): `scripts/pod_job.py` runs this with `--device cuda
--deterministic --no-merge --no-checkpoint`: all 500 steps from step 0, the adapter only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

for _path in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "src"):
    if str(_path) not in sys.path:  # runs as `python scripts/train_c.py`, no PYTHONPATH needed
        sys.path.insert(0, str(_path))

from s19 import runs  # noqa: E402
from s19.redact import redact_all  # noqa: E402
from s19.train import (  # noqa: E402
    Checkpointing,
    LoraSettings,
    TrainingStopped,
    deterministic_torch,
    make_examples,
    save_run,
    train_lora,
)

STOPPED = 3


def parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default="models/qwen3-0.6b")
    p.add_argument("--adapter-out", default="adapters/c")
    p.add_argument("--merged-out", default="models/c-merged")
    p.add_argument("--threads", type=int)
    p.add_argument("--limit", type=int, help="first N training emails (dry run only; never for arm C's result)")
    p.add_argument("--checkpoint", type=Path, default=Path("adapters/c-train/checkpoint.pt"))
    p.add_argument("--checkpoint-every-s", type=float, default=1500.0, help="at most 1800 (owner: every 30 min)")
    # GPU pod (owner decision 2026-12-10, docs/gpu-plan.md): all 500 steps from step 0, deterministic, no merge
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--deterministic", action="store_true", help="deterministic kernels, TF32 off (the GPU run)")
    p.add_argument("--no-merge", dest="merge", action="store_false", help="adapter only (the GPU run)")
    p.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false",
                   help="the GPU run: minutes long, and the in-pod deadline is its guard")  # fmt: skip
    p.add_argument("--record-dir", type=Path, help="where training.json goes (default results/training/c)")
    p.add_argument("--log-path", type=Path, help="the per-step log (default results/raw/train-c-log.jsonl)")
    a = p.parse_args(argv)
    if not 0 < a.checkpoint_every_s <= 1800:
        p.error("--checkpoint-every-s must be above 0 and at most 1800 (owner decision: at least every 30 minutes)")
    return a


def main(argv: list[str]) -> int:  # pragma: no cover - needs the real model; Part 5
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    a = parse(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but torch sees no GPU: refused (a CPU run on a paid pod wastes money)")
    if a.deterministic:
        deterministic_torch()
    settings = LoraSettings()
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.float32).to(a.device)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_id
    emails, _ = redact_all(runs.load_split("train")[: a.limit])  # amendment 003: train on what inference sees
    examples = make_examples(
        emails, lambda t: list(tok(t, add_special_tokens=False)["input_ids"]), end_id, settings.max_len
    )
    log_path = a.log_path or runs.ROOT / "results" / "raw" / "train-c-log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        from s19.machine import battery_stop_reason as should_stop
    else:
        should_stop = lambda: None  # noqa: E731
    with log_path.open("a", encoding="utf-8") as log:  # appended: a resumed run keeps the interrupted run's lines
        try:
            peft_model, losses = train_lora(
                model,
                examples,
                pad_id=pad_id,
                settings=settings,
                log=lambda r: (log.write(json.dumps(r) + "\n"), log.flush()),
                checkpoint=Checkpointing(a.checkpoint, every_s=a.checkpoint_every_s) if a.use_checkpoint else None,
                should_stop=should_stop,
            )
        except TrainingStopped as stop:
            print(f"STOPPED: {stop}")
            return STOPPED
    peft_model.save_pretrained(a.adapter_out)
    if a.merge:
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(a.merged_out, safe_serialization=True)
        tok.save_pretrained(a.merged_out)
    if a.limit is None or a.record_dir:
        save_run(a.record_dir or runs.ROOT / "results" / "training" / "c", settings, losses, examples)
    print(f"trained {len(examples)} examples, {len(losses)} steps, loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
