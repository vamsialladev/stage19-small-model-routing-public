"""Arm C: LoRA fine-tuning of the small model on the training split (pre-registration 001, section 4).

Settings are the pre-registered ones: rank 16, alpha 32, dropout 0.05, every attention and MLP projection,
learning rate 2e-4, 2 epochs, sequence length 384, loss on the answer tokens only, seed 19. The prompt is the short
zero-shot prompt (`mode="short"`), the same one the fine-tuned model sees at inference.

Pure parts (building examples, batching, the schedule) are tested without torch; the loop itself is tested on a
tiny in-memory model in CI (tests marked `torch`).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from s19.arms.local import build_prompt
from s19.prompting import answer_json

IGNORE = -100
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class LoraSettings:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 2e-4
    epochs: int = 2
    max_len: int = 384
    seed: int = 19
    batch_size: int = 8  # not pre-registered: chosen for CPU memory; recorded in DECISIONS
    warmup_frac: float = 0.05  # not pre-registered; linear warm-up then linear decay


@dataclass(frozen=True)
class Example:
    id: str
    input_ids: list[int]
    labels: list[int]
    truncated: bool


def make_example(email: Mapping[str, Any], tokenize: Callable[[str], list[int]], end_id: int, max_len: int) -> Example:
    """Prompt tokens get label IGNORE; the answer and the end-of-turn token are learned. Too long: the prompt is
    cut from the left (the email's end and the answer are kept), and the example is marked truncated."""
    prompt = tokenize(build_prompt(email, "short"))
    answer = [*tokenize(answer_json(email["intent"], email["urgency"])), end_id]
    if len(answer) >= max_len:
        raise ValueError("max_len is shorter than the answer")
    over = len(prompt) + len(answer) - max_len
    truncated = over > 0
    if truncated:
        prompt = prompt[over:]
    return Example(email["id"], prompt + answer, [IGNORE] * len(prompt) + answer, truncated)


def make_examples(
    emails: Iterable[Mapping[str, Any]], tokenize: Callable[[str], list[int]], end_id: int, max_len: int
) -> list[Example]:
    out = []
    for e in emails:
        if e.get("split") not in (None, "train"):
            raise ValueError(f"{e['id']}: only the training split is used for training")
        out.append(make_example(e, tokenize, end_id, max_len))
    return out


def batches(examples: Sequence[Example], size: int, seed: int, epoch: int) -> list[list[Example]]:
    order = list(range(len(examples)))
    random.Random(seed * 1000 + epoch).shuffle(order)
    return [[examples[i] for i in order[k : k + size]] for k in range(0, len(order), size)]


def pad(batch: Sequence[Example], pad_id: int) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """Right padding. Returns input ids, attention mask, labels."""
    width = max(len(e.input_ids) for e in batch)
    ids, mask, labels = [], [], []
    for e in batch:
        n = width - len(e.input_ids)
        ids.append(e.input_ids + [pad_id] * n)
        mask.append([1] * len(e.input_ids) + [0] * n)
        labels.append(e.labels + [IGNORE] * n)
    return ids, mask, labels


def lr_at(step: int, total: int, s: LoraSettings) -> float:
    warm = max(1, round(total * s.warmup_frac))
    if step < warm:
        return s.lr * (step + 1) / warm
    return s.lr * max(0.0, (total - step) / max(1, total - warm))


@dataclass(frozen=True)
class Checkpointing:
    """Where and how often training saves its state (owner decision 2026-12-09: at least every 30 minutes).

    One file, replaced atomically (written beside it, then renamed), so a power cut while saving leaves the previous
    checkpoint intact. It holds the adapter weights, the optimizer, the step, the losses so far and both random
    states, so a resumed run continues exactly where the interrupted one stopped (tested)."""

    path: Path
    every_s: float = 1800.0
    clock: Callable[[], float] = time.monotonic


class TrainingStopped(Exception):
    """Training stopped early on request (`should_stop`) after saving a checkpoint; run again to resume."""

    def __init__(self, reason: str, step: int) -> None:
        super().__init__(f"stopped after step {step}: {reason} (checkpoint saved; run again to resume)")
        self.reason, self.step = reason, step


def run_fingerprint(settings: LoraSettings, examples: Sequence[Example]) -> str:
    """What a checkpoint must match to be resumed: the settings and the exact training examples, in order."""
    blob = json.dumps(
        {"settings": asdict(settings), "examples": [[e.id, e.input_ids, e.labels] for e in examples]},
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def train_lora(  # pragma: no cover - torch; exercised by tests/test_train_torch.py in CI and the Part 5 run
    model: Any,
    examples: Sequence[Example],
    *,
    pad_id: int,
    settings: LoraSettings = LoraSettings(),
    log: Callable[[dict[str, Any]], None] = lambda _r: None,
    target_modules: Sequence[str] = TARGET_MODULES,
    checkpoint: Checkpointing | None = None,
    should_stop: Callable[[], str | None] = lambda: None,
) -> tuple[Any, list[float]]:
    """Wrap `model` with LoRA and train it. Returns the PEFT model and the loss of every step.

    With `checkpoint`, an existing checkpoint for the same run is resumed, the state is saved at least every
    `every_s` seconds and at the end, and `should_stop()` is asked after every step: a reason saves a checkpoint
    and raises `TrainingStopped`."""
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(settings.seed)
    random.seed(settings.seed)
    config = LoraConfig(
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=list(target_modules),
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, config)
    peft_model.train()
    named = {n: p for n, p in peft_model.named_parameters() if p.requires_grad}
    params = list(named.values())
    optim = torch.optim.AdamW(params, lr=settings.lr, weight_decay=0.0)
    plan = [(ep, b) for ep in range(settings.epochs) for b in batches(examples, settings.batch_size, settings.seed, ep)]
    total = len(plan)
    fingerprint = run_fingerprint(settings, examples)
    losses: list[float] = []
    start = 0

    def save(step: int) -> None:
        if checkpoint is None:
            return
        state = {
            "fingerprint": fingerprint,
            "step": step,
            "losses": losses,
            "trainable": {n: p.detach().clone() for n, p in named.items()},
            "optim": optim.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "py_rng": random.getstate(),
        }
        checkpoint.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint.path.with_name(checkpoint.path.name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, checkpoint.path)
        log({"event": "checkpoint", "step": step, "of": total})

    if checkpoint is not None and checkpoint.path.exists():
        state = torch.load(checkpoint.path, weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError(f"{checkpoint.path} belongs to a different run (settings or examples changed)")
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(state["trainable"][n])
        optim.load_state_dict(state["optim"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(_as_random_state(state["py_rng"]))
        losses, start = list(state["losses"]), int(state["step"])
        log({"event": "resumed", "step": start, "of": total})

    last_save, saved = (checkpoint.clock() if checkpoint else 0.0), start
    device = params[0].device  # the GPU run moves the model first; the laptop's stays on the CPU
    for step in range(start, total):
        epoch, batch = plan[step]
        ids, mask, labels = (torch.tensor(x, device=device) for x in pad(batch, pad_id))
        for group in optim.param_groups:
            group["lr"] = lr_at(step, total, settings)
        out = peft_model(input_ids=ids, attention_mask=mask, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        optim.zero_grad(set_to_none=True)
        losses.append(out.loss.item())
        log({"epoch": epoch, "step": step, "of": total, "loss": losses[-1], "lr": optim.param_groups[0]["lr"]})
        reason = should_stop()
        if checkpoint is not None and (reason or checkpoint.clock() - last_save >= checkpoint.every_s):
            save(step + 1)
            last_save, saved = checkpoint.clock(), step + 1
        if reason:
            raise TrainingStopped(reason, step + 1)
    if checkpoint is not None and saved < total:
        save(total)
    peft_model.eval()
    return peft_model, losses


def deterministic_torch() -> None:  # pragma: no cover - torch; tests/test_train_torch.py runs it in CI
    """The GPU run's settings (owner decision 2026-12-10): deterministic kernels, TF32 off, so a re-run on the same
    GPU type gives the same adapter. CUBLAS_WORKSPACE_CONFIG must be set before CUDA starts; `pod_job.py` sets it
    in the training process's environment, and this sets it too in case it is called first."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _as_random_state(state: Any) -> tuple:
    """`random.setstate` needs tuples; a saved state may come back with lists inside."""
    version, internal, gauss = state
    return (version, tuple(internal), gauss)


def save_run(out_dir: Path | str, settings: LoraSettings, losses: Sequence[float], examples: Sequence[Example]) -> Path:
    """The training record that is committed (the adapter itself is git-ignored)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "settings": asdict(settings),
        "examples": len(examples),
        "truncated": sum(e.truncated for e in examples),
        "steps": len(losses),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "losses": [round(x, 5) for x in losses],
    }
    path = out / "training.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path
