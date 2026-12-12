"""The real transformers/peft code paths on a tiny in-memory Qwen3-shaped model (no download, no network).

Runs in CI (requirements-local.txt). Skipped where torch is not installed. Proves: the KV-cached session gives the
same log-probabilities as a full forward pass; LoRA trains only the adapter; the loss falls and the model learns
the training answers through constrained decoding; the merged model (arm D's input) matches the adapter model.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")

from s19.arms import local  # noqa: E402
from s19.data.generate import read_jsonl  # noqa: E402
from s19.prompting import answer_json, pick_examples  # noqa: E402
from s19.redact import redact_all  # noqa: E402
from s19.train import Checkpointing, LoraSettings, TrainingStopped, make_examples, train_lora  # noqa: E402

pytestmark = pytest.mark.torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN = read_jsonl(ROOT / "data" / "splits" / "train.jsonl")
SPECIALS = ["<|im_start|>", "<|im_end|>", "[PAD]"]


def pick(intent: str, urgency: str, n: int) -> list[dict]:
    return [e for e in TRAIN if e["intent"] == intent and e["urgency"] == urgency and not e["slices"]][:n]


EMAILS = pick("maintenance", "urgent", 8) + pick("billing", "low", 8)


@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    corpus = [local.build_prompt(e, "short") for e in EMAILS] + [answer_json(*p) for p in local.allowed_pairs()]
    t.train_from_iterator(corpus, trainer)
    t.add_special_tokens(SPECIALS)
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", eos_token="<|im_end|>")


def tiny_model(vocab: int, max_positions: int = 1024):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=max_positions,
        tie_word_embeddings=True,
        # The embeddings stay frozen under LoRA and the final norm fixes the hidden-state size, so at the default
        # 0.02 scale no logit can grow past about 1.3 and no adapter can reach a confident answer (first CI run:
        # loss 6.39 -> 5.21). A real pretrained model has trained embeddings; 0.2 gives the toy the same room.
        initializer_range=0.2,
    )
    return Qwen3ForCausalLM(config).float()


def test_special_tokens_are_single_tokens(tok):
    ids = tok("<|im_start|>user\nhi<|im_end|>", add_special_tokens=False)["input_ids"]
    assert ids[0] == tok.convert_tokens_to_ids("<|im_start|>") and ids[-1] == tok.convert_tokens_to_ids("<|im_end|>")


def test_the_kv_cached_session_matches_a_full_forward_pass(tok):
    model = tiny_model(len(tok))
    backend = local.HFBackend(model, tok)
    prompt = local.build_prompt(EMAILS[0], "short")
    extra = backend.tokenize('{"intent": "')
    session = backend.session(prompt)
    session.advance(extra[:2])
    session.advance(extra[2:])
    cands = list(range(10, 40))
    cached = session.logprobs(cands)
    with torch.inference_mode():
        full = model(input_ids=torch.tensor([backend.tokenize(prompt) + extra])).logits[0, -1].float()
    expected = torch.log_softmax(full, -1)[cands].tolist()
    assert cached == pytest.approx(expected, abs=1e-4)


def test_the_b5_prefix_cache_gives_the_same_answers_as_computing_every_prompt_in_full(tok):
    """The 5-shot speed-up: the shared examples are computed once. On a sample of real (redacted) validation
    emails, every answer is identical and every confidence equal to float precision; the cached prefix is never
    changed by a session; a prompt that does not start with the prefix is computed in full and counted."""
    model = tiny_model(len(tok), max_positions=8192)
    examples, _ = redact_all(pick_examples(TRAIN))
    sample, _ = redact_all(read_jsonl(ROOT / "data" / "splits" / "validation.jsonl")[:12])
    plain = local.HFBackend(model, tok)
    cached = local.HFBackend(model, tok)
    n = cached.set_prefix(local.shared_prefix("five", examples))
    assert n > 0 and cached.prefix_ids == plain.tokenize(local.shared_prefix("five", examples))
    prefix_before = [t.clone() for t in _cache_tensors(cached.prefix_cache)]

    full = local.run_local(plain, sample, arm="B5", mode="five", examples=examples)
    fast = local.run_local(cached, sample, arm="B5", mode="five", examples=examples)
    assert [(p.intent, p.urgency) for p in fast] == [(p.intent, p.urgency) for p in full]
    assert [p.confidence for p in fast] == pytest.approx([p.confidence for p in full], abs=1e-5)
    assert (cached.prefix_hits, cached.prefix_misses) == (len(sample), 0)
    assert all(torch.equal(a, b) for a, b in zip(prefix_before, _cache_tensors(cached.prefix_cache), strict=True))

    # A step's log-probabilities match too, not just the chosen answer.
    prompt = local.build_prompt(sample[0], "five", examples)
    cands = list(range(len(tok)))
    assert cached.session(prompt).logprobs(cands) == pytest.approx(plain.session(prompt).logprobs(cands), abs=1e-4)

    other = local.build_prompt(sample[0], "zero")  # does not start with the five-shot prefix
    assert cached.session(other).logprobs(cands) == pytest.approx(plain.session(other).logprobs(cands), abs=1e-4)
    assert cached.prefix_misses == 1


def test_an_interrupted_and_resumed_training_run_matches_an_uninterrupted_one(tok, tmp_path):
    """Checkpoint and resume (owner decision 2026-12-09, item 3). Dropout is on, so the random state must be
    restored too. Also: a checkpoint is refused for a different run; `every_s` controls how often it is saved."""
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    settings = LoraSettings(rank=4, alpha=8, dropout=0.1, lr=1e-2, epochs=3, batch_size=8, max_len=384)
    examples = make_examples(EMAILS, lambda t: list(tok(t, add_special_tokens=False)["input_ids"]), end_id, 384)

    def lora(m):
        return {n: p.detach().clone() for n, p in m.named_parameters() if "lora_" in n}

    whole, whole_losses = train_lora(tiny_model(len(tok)), examples, pad_id=tok.pad_token_id, settings=settings)
    assert len(whole_losses) == 6

    ckpt = Checkpointing(tmp_path / "c.pt", every_s=1e9)
    calls = iter(range(100))
    rows: list[dict] = []
    with pytest.raises(TrainingStopped) as stopped:
        train_lora(
            tiny_model(len(tok)),
            examples,
            pad_id=tok.pad_token_id,
            settings=settings,
            checkpoint=ckpt,
            should_stop=lambda: "on battery" if next(calls) == 2 else None,
            log=rows.append,
        )
    assert stopped.value.step == 3 and stopped.value.reason == "on battery" and ckpt.path.exists()
    assert [r["step"] for r in rows if r.get("event") == "checkpoint"] == [3]

    rows = []
    resumed, resumed_losses = train_lora(
        tiny_model(len(tok)), examples, pad_id=tok.pad_token_id, settings=settings, checkpoint=ckpt, log=rows.append
    )
    assert rows[0] == {"event": "resumed", "step": 3, "of": 6}
    assert [r["step"] for r in rows if "loss" in r] == [3, 4, 5]
    assert resumed_losses == pytest.approx(whole_losses, abs=1e-6)
    a, b = lora(whole), lora(resumed)
    assert a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)

    other = LoraSettings(rank=4, alpha=8, dropout=0.1, lr=5e-3, epochs=3, batch_size=8, max_len=384)
    with pytest.raises(ValueError, match="different run"):
        train_lora(tiny_model(len(tok)), examples, pad_id=tok.pad_token_id, settings=other, checkpoint=ckpt)

    ticks = iter(range(0, 1000, 10))  # the clock moves 10 s per reading: every step passes every_s=10
    rows = []
    every = Checkpointing(tmp_path / "e.pt", every_s=10, clock=lambda: next(ticks))
    train_lora(
        tiny_model(len(tok)), examples, pad_id=tok.pad_token_id, settings=settings, checkpoint=every, log=rows.append
    )
    assert [r["step"] for r in rows if r.get("event") == "checkpoint"] == [1, 2, 3, 4, 5, 6]


def _cache_tensors(cache) -> list:
    """Every tensor in a transformers cache object (layout differs between versions)."""
    found: list = []

    def walk(x, depth=0):
        if depth > 4:
            return
        if isinstance(x, torch.Tensor):
            found.append(x)
        elif isinstance(x, list | tuple):
            for y in x:
                walk(y, depth + 1)
        elif hasattr(x, "__dict__"):
            for y in vars(x).values():
                walk(y, depth + 1)

    walk(cache)
    assert found, "no tensors found in the cache"
    return found


def test_lora_trains_only_the_adapter_learns_the_answers_and_merges_cleanly(tok):
    model = tiny_model(len(tok))
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    settings = LoraSettings(rank=8, alpha=16, dropout=0.0, lr=1e-2, epochs=40, batch_size=8, max_len=384)
    examples = make_examples(EMAILS, lambda t: list(tok(t, add_special_tokens=False)["input_ids"]), end_id, 384)
    base_before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    rows: list[dict] = []
    peft_model, losses = train_lora(model, examples, pad_id=tok.pad_token_id, settings=settings, log=rows.append)

    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    base_after = peft_model.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight
    assert torch.equal(base_before, base_after)
    assert len(losses) == len(rows) == 40 * 2
    assert losses[-1] < 0.5 * losses[0]

    backend = local.HFBackend(peft_model, tok)
    preds = local.run_local(backend, EMAILS, arm="C", mode="short")
    correct = sum((p.intent, p.urgency) == (e["intent"], e["urgency"]) for p, e in zip(preds, EMAILS, strict=True))
    assert correct >= 14, f"learned {correct}/16 training answers"

    prompt = local.build_prompt(EMAILS[3], "short")
    cands = list(range(len(tok)))
    before = backend.session(prompt).logprobs(cands)
    merged = peft_model.merge_and_unload()
    after = local.HFBackend(merged, tok).session(prompt).logprobs(cands)
    assert after == pytest.approx(before, abs=1e-3)
