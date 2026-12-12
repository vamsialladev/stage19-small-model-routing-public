"""Arms B, C and D: the small open model with constrained decoding.

The model may only produce one of the allowed answers: `answer_json(intent, urgency)` for every one of the 33
intent x urgency pairs, the same answer space the API arm's JSON schema allows. (The labelling guide uses only 24
of them; giving only the small model that hint would make the comparison unfair.)
The answers are tokenized and put in a trie. Decoding walks the trie: where only one token is allowed it is
appended without asking the model; where several are allowed the model's next-token log-probabilities over just
those tokens are renormalized and the most likely is taken. The confidence is the product of those renormalized
probabilities: the probability of the chosen path among allowed answers. The cascade uses it.

Backends implement `Backend`: Hugging Face transformers (B, C) and a llama.cpp server (D). Tests use a fake.
"""

from __future__ import annotations

import copy
import json
import math
import time
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Protocol

from s19.labels import INTENTS, URGENCIES, is_valid
from s19.prompting import INSTRUCTIONS, SHORT_INSTRUCTIONS, answer_json, chat_messages
from s19.types import Prediction


class Session(Protocol):
    def advance(self, tokens: Sequence[int]) -> None: ...

    def logprobs(self, candidates: Sequence[int]) -> list[float]: ...


class Backend(Protocol):
    name: str

    def tokenize(self, text: str) -> list[int]: ...

    def session(self, prompt: str) -> Session: ...


# --- prompts -------------------------------------------------------------------------------------------------

MODES = {"zero": (INSTRUCTIONS, 0), "five": (INSTRUCTIONS, 5), "short": (SHORT_INSTRUCTIONS, 0)}


def render_chatml(system: str, messages: Sequence[Mapping[str, str]]) -> str:
    """Qwen3's chat format with thinking off (what its template renders for `enable_thinking=False`)."""
    out = [f"<|im_start|>system\n{system}<|im_end|>\n"]
    out += [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(out)


def build_prompt(email: Mapping[str, Any], mode: str, examples: Sequence[Mapping[str, Any]] = ()) -> str:
    system, k = MODES[mode]
    if len(examples) < k:
        raise ValueError(f"mode {mode!r} needs {k} examples")
    return render_chatml(system, chat_messages(email, examples[:k]))


def shared_prefix(mode: str, examples: Sequence[Mapping[str, Any]] = ()) -> str:
    """The text every prompt of this mode starts with: the system turn and the example turns (B5: the 5 fixed
    examples, about 770 of its 830 tokens). Built from the same parts as `build_prompt`, so for every email
    `build_prompt(email, mode, examples).startswith(shared_prefix(mode, examples))`."""
    system, k = MODES[mode]
    if len(examples) < k:
        raise ValueError(f"mode {mode!r} needs {k} examples")
    probe = {"id": "-", "subject": "", "body": ""}
    turns = chat_messages(probe, examples[:k])[:-1]  # drop the email's own user turn
    return render_chatml(system, turns).removesuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n")


# --- the answer trie ------------------------------------------------------------------------------------------


@dataclass
class Node:
    children: dict[int, Node] = field(default_factory=dict)
    answer: tuple[str, str] | None = None


def allowed_pairs() -> list[tuple[str, str]]:
    return [(i, u) for i, u in product(INTENTS, URGENCIES) if is_valid(i, u)]


def build_trie(tokenize: Any, pairs: Iterable[tuple[str, str]] | None = None) -> Node:
    root = Node()
    for pair in pairs if pairs is not None else allowed_pairs():
        node = root
        for tok in tokenize(answer_json(*pair)):
            if node.answer is not None:
                raise ValueError("one answer's tokens are a prefix of another's")
            node = node.children.setdefault(tok, Node())
        if node.children or node.answer is not None:
            raise ValueError(f"answer {pair} is a prefix of another or a duplicate")
        node.answer = pair
    return root


def decode(session: Session, trie: Node) -> tuple[tuple[str, str], float, int]:
    """Walk the trie. Returns (answer, confidence, number of model queries)."""
    node, confidence, queries, pending = trie, 1.0, 0, []
    while node.answer is None:
        if len(node.children) == 1:
            ((tok, nxt),) = node.children.items()
        else:
            if pending:
                session.advance(pending)
                pending = []
            toks = list(node.children)
            lps = session.logprobs(toks)
            queries += 1
            top = max(lps)
            weights = [math.exp(lp - top) if lp > -math.inf else 0.0 for lp in lps]
            total = sum(weights)
            best = max(range(len(toks)), key=lambda j: (weights[j], -j))
            confidence *= weights[best] / total if total > 0 else 0.0
            tok, nxt = toks[best], node.children[toks[best]]
        pending.append(tok)
        node = nxt
    return node.answer, confidence, queries


def classify(
    backend: Backend, trie: Node, email: Mapping[str, Any], *, arm: str, mode: str, examples=(), clock=time.perf_counter
) -> Prediction:
    start = clock()
    session = backend.session(build_prompt(email, mode, examples))
    (intent, urgency), confidence, _ = decode(session, trie)
    return Prediction(email["id"], arm, intent, urgency, True, confidence, (clock() - start) * 1000)


def run_local(
    backend: Backend, emails: Iterable[Mapping[str, Any]], *, arm: str, mode: str, examples=()
) -> list[Prediction]:
    trie = build_trie(backend.tokenize)
    return [classify(backend, trie, e, arm=arm, mode=mode, examples=examples) for e in emails]


# --- llama.cpp server backend (arm D) ---------------------------------------------------------------------------

S19_LLAMA_PORT = 19080  # stage-prefixed port (parallel rule)
FLOOR_LOGPROB = -1e9  # an allowed token outside the server's top-n list counts as (almost) impossible


class LlamaServer:
    """A running `llama-server` (llama.cpp b13006) on 127.0.0.1. Prompts are sent as token ids so the trie and
    the prompt use the GGUF's own tokenizer; `cache_prompt` reuses the prompt between steps."""

    name = "llama.cpp"

    def __init__(self, url: str = f"http://127.0.0.1:{S19_LLAMA_PORT}", n_probs: int = 100, opener=None) -> None:
        if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("the llama.cpp server must be local: http://127.0.0.1:<port> (data stays in-house)")
        self.url = url.rstrip("/")
        self.n_probs = n_probs
        self._open = opener or urllib.request.urlopen

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(  # noqa: S310 - the URL is checked to be local http in __init__
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}, method="POST"
        )
        with self._open(req, timeout=120) as resp:
            return json.loads(resp.read())

    def tokenize(self, text: str) -> list[int]:
        toks = self._post("/tokenize", {"content": text, "add_special": False})["tokens"]
        return [t["id"] if isinstance(t, dict) else int(t) for t in toks]

    def session(self, prompt: str) -> _LlamaSession:
        return _LlamaSession(self, self.tokenize(prompt))


class _LlamaSession:
    def __init__(self, server: LlamaServer, ids: list[int]) -> None:
        self.server, self.ids = server, list(ids)

    def advance(self, tokens: Sequence[int]) -> None:
        self.ids.extend(tokens)

    def logprobs(self, candidates: Sequence[int]) -> list[float]:
        out = self.server._post(
            "/completion",
            {
                "prompt": self.ids,
                "n_predict": 1,
                "n_probs": self.server.n_probs,
                "post_sampling_probs": False,
                "cache_prompt": True,
                "temperature": 0,
            },
        )
        top = _top_logprobs(out)
        return [top.get(c, FLOOR_LOGPROB) for c in candidates]


def _top_logprobs(response: Mapping[str, Any]) -> dict[int, float]:
    """The first generated token's top-n list. Accepts the documented shape (a list of {id, logprob,
    top_logprobs}) and the older one ({probs: [{id, logprob}]})."""
    first = response["completion_probabilities"][0]
    entries = first.get("top_logprobs") or first.get("probs") or []
    return {int(e["id"]): float(e["logprob"]) for e in entries}


# --- Hugging Face backend (arms B and C) --------------------------------------------------------------------------


class HFBackend:  # pragma: no cover - exercised by the torch-marked tests in CI and by the Part 5 runs
    """transformers + torch on the CPU, float32, with the KV cache kept between steps.

    `set_prefix(text)` computes the KV cache of a text every prompt starts with once (B5: the system turn and the
    five examples); each session then starts from a copy of it and computes only its own tokens. A prompt whose
    token ids do not start with the prefix's ids is computed in full, and counted in `prefix_misses`."""

    name = "transformers"

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model, self.tok = model, tokenizer
        self.model.eval()
        self.prefix_ids: list[int] = []
        self.prefix_cache: Any = None
        self.prefix_hits = self.prefix_misses = 0

    def set_prefix(self, text: str) -> int:
        """Compute and keep the prefix's KV cache. Returns its length in tokens."""
        ids = self.tokenize(text)
        session = _HFSession(self.model, ids)
        self.prefix_ids, self.prefix_cache = ids, session.cache
        return len(ids)

    @classmethod
    def load(cls, path: str, adapter: str | None = None, threads: int | None = None) -> HFBackend:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        return cls(model, tok)

    def tokenize(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def session(self, prompt: str) -> _HFSession:
        ids = self.tokenize(prompt)
        n = len(self.prefix_ids)
        if n and len(ids) > n and ids[:n] == self.prefix_ids:
            self.prefix_hits += 1
            # A copy: a session's own tokens are appended to its cache, and the prefix must stay clean.
            return _HFSession(self.model, ids[n:], cache=copy.deepcopy(self.prefix_cache))
        if n:
            self.prefix_misses += 1
        return _HFSession(self.model, ids)


class _HFSession:  # pragma: no cover - see HFBackend
    def __init__(self, model: Any, ids: list[int], cache: Any = None) -> None:
        self.model, self.cache, self.last = model, cache, None
        self._feed(ids)

    def _feed(self, ids: Sequence[int]) -> None:
        import torch

        # `cache` is transformers 5.x's name (`past_key_values` is deprecated, removed in 5.40.0).
        with torch.inference_mode():
            out = self.model(input_ids=torch.tensor([list(ids)]), cache=self.cache, use_cache=True, logits_to_keep=1)
        self.cache, self.last = out.cache, out.logits[0, -1].float()

    def advance(self, tokens: Sequence[int]) -> None:
        self._feed(tokens)

    def logprobs(self, candidates: Sequence[int]) -> list[float]:
        import torch

        lp = torch.log_softmax(self.last, dim=-1)
        return [float(lp[c]) for c in candidates]
