# Architecture

Simulated client engagement for a fictional hotel group; synthetic data. Stage 19 is an experiment, not a service. It
classifies guest emails by intent and urgency in four ways, routes each email by confidence and by personal data, and
compares batch with real time. Everything below is built and tested unless it is marked **Roadmap**.

## Routing one email

```mermaid
flowchart TD
    E[Guest email] --> R[Redact personal data<br/>src/s19/redact.py]
    R --> S{Safety keyword rule<br/>routing/safety.py}
    S -- fires --> RU[safety_emergency, urgent<br/>destination: rule]
    S -- no --> D[Small model D: Qwen3-0.6B, LoRA, 4-bit<br/>llama.cpp on 127.0.0.1:19080<br/>label + confidence]
    D --> C{Confidence >= threshold?<br/>routing/cascade.py}
    C -- yes --> L[Local answer<br/>destination: local]
    C -- no --> P{Personal data?<br/>routing/sensitivity.py}
    P -- yes --> H[A person labels it<br/>destination: human<br/>never the API]
    P -- no --> U{Local pass says urgent?}
    U -- yes --> A[Claude Haiku 5.5, real time<br/>arms/api.py]
    U -- no --> B[Message Batches<br/>batch.py]
```

The order is fixed in `src/s19/routing/cascade.py`: the safety rule first (it only adds catches, never removes
them), then the small model if it is confident, then a person for an unsure email with personal data, then the API.
The frozen threshold is 0.0 (chosen on validation by the registered rule), so in the scored runs the small model
answered every email the rule did not catch. Batch serves the routing the decision rule recommends (API-only for
non-personal emails). An API-bound email is deferred to the batch only when the local pass says it is not urgent
(`batch.batch_ids`), so a wrong local label could defer an urgent email. On the held-out set none of the deferred
emails was urgent and 3 were normal (mark M7, line 3).

## The four arms

| Arm | What runs | Where | Code |
|---|---|---|---|
| A | Claude Haiku 5.5, prompted, JSON schema output | Anthropic API | `src/s19/arms/api.py` |
| B0 / B5 | Qwen3-0.6B, prompted, 0 or 5 examples | Laptop CPU (transformers) | `src/s19/arms/local.py`, `src/s19/prompting.py` |
| C | B with a LoRA adapter (trained on one rented L4 GPU) | Laptop CPU (transformers) | `src/s19/train.py`, `scripts/train_c.py` |
| D | C merged and quantized to Q4_K_M (397 MB) | Laptop CPU (llama.cpp server, loopback only) | `scripts/make_gguf.py`, `src/s19/arms/local.py` |

Every arm sees the same redacted text. The API arm refuses unredacted input, and the local arms use constrained
decoding, so an answer is always one of the 33 valid intent × urgency pairs, with a confidence.

## Components

| Component | Job | Code |
|---|---|---|
| Synthetic data | Two phrase banks; train 2,000, validation 500 (bank A); held-out 600 (300 bank A, 300 bank B), sealed by hash | `src/s19/data/generate.py`, `scripts/build_data.py`, `data/sealed.sha256` |
| Redaction | Names, email addresses, phone numbers, booking references, card numbers, addresses; a strict substring leak check last | `src/s19/redact.py` |
| Labels and metrics | Joint accuracy, urgent and safety recall, Wilson intervals | `src/s19/labels.py`, `src/s19/metrics.py` |
| Cost | Measured tokens × listed prices; host cost from stated scenarios | `src/s19/cost.py` |
| Runs and guards | Run records, the API spend cap, the held-out guard (one scoring per arm) | `src/s19/runs.py` |
| Freeze | Settings chosen on validation; SHA-256 of code and data in `results/frozen.json` | `scripts/freeze.py` |
| Answer hashes | Per-email held-out answers kept privately; hashes in `results/answers.sha256`; the scorer refuses a changed byte | `src/s19/answers.py`, `scripts/score_verified.py` |
| Scoring | Every registered mark as PASS, FAIL or NOT MEASURED | `scripts/score_final.py`, `scripts/score_m7.py` |
| GPU session | One pod, a watchdog on the laptop, results fetched and checked before teardown, proof of 0 pods | `scripts/pod.py`, `src/s19/pod/` |
| Laptop runner | Steps with saved state; pauses on battery, restarts latency runs | `scripts/overnight.py`, `src/s19/machine.py` |
| Results Explorer | Stored results only; every figure checked against its log row and stored file | `explorer/`, `src/s19/explorer.py` |

## Scaling path (Roadmap)

None of this is built; it is what the measured results suggest.

- **At the measured volumes the API alone is cheapest** ($0.17 per 1,000 emails against $1.33 for the cascade's CPU
  host in the base scenario; estimates). A small model pays only at several thousand emails a day, and only if its
  quality holds on new phrasing, which it did not.
- **The personal-data lane** is the reason to keep a local model. Before it carries traffic it needs training on
  varied, real-style phrasing and a new sealed test set.
- **Safety must not depend on model confidence.** The 0.9997-confidence miss says a second, independent safety check
  (for example a small dedicated classifier or wider rules) is needed before any local answer is trusted.
