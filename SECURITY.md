# Security

Simulated engagement, synthetic data. Report a problem to vamsialla.dev@gmail.com. Stage 19 is an experiment that
classifies guest emails. It is not deployed as a service; the only hosted piece is the read-only Results Explorer
(stored results, no model, no key).

## Rules in force

- Secrets only in `.env` (git- and docker-ignored), set with a hidden prompt; code reports only "set / missing". Both
  Stage 19 keys (the model API and the GPU host) were deleted after the last run (2026-12-12).
- gitleaks (pinned image `ghcr.io/gitleaks/gitleaks:v8.30.1`) before every commit, before every push and in CI.
- The sealed held-out set is never committed; CI fails if anything under `sealed/` is tracked. The pre-commit hook
  blocks any `sealed/` or `heldout/` path. Per-email held-out answers live in a private store; only their SHA-256
  hashes are here, and the scorer refuses a changed byte.
- Tests cannot reach the network (`tests/conftest.py`); one render test may use loopback only.
- Every API run has a hard dollar cap, checked before each call against a pessimistic estimate.

## Threat model

| Asset | Threat | Control | Status |
|---|---|---|---|
| Guests' personal data in emails | Sent to a third party | Emails with personal data never go to the API (mark M5); every email is redacted before any arm sees it; the API arm refuses unredacted input; the local model talks only to `127.0.0.1` | Built. Held-out: 0 of 327 personal-data emails to the API, 0 detector misses |
| The held-out set | Leaks into training or tuning, or is scored twice | Sealed by hash before training; guard in code: one scoring per arm, logged; settings frozen first | Built |
| Results | Edited after the fact | Pre-registration and amendments pinned by hash; frozen code and data hashed; answer files hashed; every Explorer figure checked against its record | Built |
| Spend | Runaway API or GPU cost | Script caps before every call; console limits; the GPU watchdog deletes the pod at its deadline; teardown proof | Built |
| Urgent and safety emails | Misrouted or delayed | Safety keyword rule first; urgent emails are not deferred to batch when the local pass marks them urgent | Built, **with a measured gap**: on real-style email the small model called a safety emergency a complaint at confidence 0.9997, and the rule did not fire |

## OWASP Top 10 for LLM Applications, 2026 edition

| Risk | Where it applies here | Control | Status |
|---|---|---|---|
| LLM01:2026 Prompt Injection | Guest emails can contain instructions | Email text is data: the local model can only emit one of 33 valid labels (constrained decoding); the API returns a fixed JSON schema; the model takes no action. Emails with planted instructions are part of the data (slice `injection`) | Built. Accuracy on the injection slice alone: not measured |
| LLM02:2026 Sensitive Information Disclosure | Names, phones, cards, addresses, booking references in emails | Redaction before any model; personal-data lane stays local or goes to a person; a strict substring leak check | Built; M5 PASS |
| LLM03:2026 Excessive Agency | None: the system only labels emails | No tools, no actions; routing is decided in code | Not applicable |
| LLM04:2026 Supply Chain | Python packages, model weights, llama.cpp | Pinned `~=` requirements; pip-audit and Dependabot; downloads checked by size and SHA-256 (`data/downloads.json`); licenses in `docs/licenses.md` | Built |
| LLM05:2026 Data and Model Poisoning | Training data | Training data is generated here from committed phrase banks; the adapter is checked by hash before use | Built |
| LLM06:2026 Unbounded Consumption | API and GPU spend | Caps before every call; batch reserves its worst case; GPU session deadline and watchdog | Built |
| LLM07:2026 Misinformation | A wrong label routes an email wrongly | Pre-registered marks; held-out and transfer sets; safety rule first | Built, with the measured gaps in the README |
| LLM08:2026 Hidden Context Exposure | Prompts | Prompts hold only labelling instructions and redacted examples; nothing secret | Built |
| LLM09:2026 Vector and Embedding Weaknesses | None: no retrieval or embeddings | Not applicable | Not applicable |
| LLM10:2026 Improper Output Handling | Model output | Output is parsed into a fixed label set; anything else counts as invalid; the Explorer shows stored text only | Built |
