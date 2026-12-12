"""Write a tiny Qwen3-shaped model and tokenizer to a folder: the stand-in base model for the $0 pod checks.

    python scripts/make_tiny_model.py OUT_DIR

Used by the fake-pod rehearsal (tests/test_pod_rehearsal.py) and CI's pod-image check (.github/workflows/
pod-image.yml), so neither downloads the real 1.5 GB model. Random weights, a 600-token BPE vocabulary trained on a
few synthetic training emails' prompts: it trains and saves an adapter like the real model, and means nothing.
Same shapes as tests/test_train_torch.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPECIALS = ["<|im_start|>", "<|im_end|>", "[PAD]"]


def make(out: Path, emails: int = 16) -> Path:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from s19 import runs
    from s19.arms import local
    from s19.prompting import answer_json

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=SPECIALS, initial_alphabet=alphabet,
                                  show_progress=False)  # fmt: skip
    sample = runs.load_split("train")[:emails]
    t.train_from_iterator([local.build_prompt(e, "short") for e in sample]
                          + [answer_json(*p) for p in local.allowed_pairs()], trainer)  # fmt: skip
    t.add_special_tokens(SPECIALS)
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", eos_token="<|im_end|>")  # noqa: S106
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
                         tie_word_embeddings=True, initializer_range=0.2)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    Qwen3ForCausalLM(config).float().save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    return out


if __name__ == "__main__":
    print(f"tiny model written to {make(Path(sys.argv[1]))}")
