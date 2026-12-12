"""A stand-in `sentencepiece`, put on the path of llama.cpp's converter only (scripts/make_gguf.py).

Why: llama.cpp b13006's Qwen2/Qwen3 converter tries the sentencepiece vocab first and falls back to the GPT-2 (BPE)
vocab on FileNotFoundError, which it raises when there is no `tokenizer.model`. But it imports `sentencepiece`
*before* that check (conversion/base.py, `_create_vocab_sentencepiece`), so without the package the import fails
with ModuleNotFoundError and the fallback never runs. Qwen3 has no `tokenizer.model`, so its BPE vocab is the right
one. With this stand-in the import succeeds, the converter finds no `tokenizer.model`, and it uses BPE as intended.

Installing the real package would be a new download needing the owner's approval; this needs none. If anything
ever tries to use sentencepiece through this stand-in, it fails loudly instead of building a wrong vocabulary.
"""


class SentencePieceProcessor:
    def __init__(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError(
            "stand-in sentencepiece (scripts/gguf_shim): this model has a tokenizer.model, so the real package is "
            "needed; refused rather than building a wrong vocabulary"
        )
