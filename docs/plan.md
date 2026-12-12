# Stage 19 plan: small model, fine-tuning, smart routing and batch

> Simulated client engagement for a fictional hotel group (Beach Resort, Mountain Lodge). Synthetic data only.
> Written 2026-12-07 (UTC). Baselines: `docs/audit.md`. Pass marks: `docs/preregistration.md` (committed before any
> training or model call).

## Approval checklist

| Question | Answer | Where |
|---|---|---|
| Is every pass mark written down before training and before any model sees the held-out set? | Yes | `docs/preregistration.md`, committed in the first commit; its SHA-256 pinned in `prereg.sha256` |
| Is the held-out set sealed before training and scored once? | Yes: built and hashed in Part 2, git-ignored, scored once in Part 7 | Part 2, Part 7 |
| Is the threshold tuned on validation, never on held-out? | Yes; a test fails if the tuner can read a held-out file | Part 5 |
| Any money spent without your approval? | No. API calls (about $0.65 estimated) and any GPU wait for your "go" | "Spend" below |
| GPU needed? | Not planned: the small model trains on a CPU. A GPU estimate is ready in case the CPU is too slow | "Spend" below |
| Anything public? | No. Private repo, no deploy, no site edits; site material goes to `docs/pending-integration/` | Parts 1, 8 |
| Do personal-data emails ever reach the API? | No. Detected personal data keeps an email on the local model; unsure cases go to a person, not the API | Part 5 |
| Are open models and data license-checked first? | Yes. Qwen3-0.6B and Qwen3-1.7B are Apache-2.0 (Hugging Face metadata, read 2026-12-07); llama.cpp is MIT | `docs/licenses.md` |
| Laptop benchmarks only after you say "machine is free"? | Yes; every latency number is "provisional" until re-run with nothing else running | Parts 4, 6 |
| Separate API key for this stage? | Yes: you create it with its own console spend limit; I never read or print it | "What I need from you" |
| Other repos, site, Stage 16 touched? | No | "Parallel rules" in `STATUS.md` |
| Git author | GitHub noreply address | Part 1 |

## The task

One guest email in, two labels out:

- **intent** (11): `reservation_change`, `cancellation`, `billing`, `housekeeping`, `maintenance`, `amenity_request`,
  `information`, `complaint`, `lost_property`, `safety_emergency`, `other`.
- **urgency** (3): `urgent` (act within the hour: danger, a guest in the hotel blocked now, arrival today at risk),
  `normal` (same day), `low` (no time pressure: future information, post-stay feedback, lost-item follow-ups).

The labelling guide (`docs/labelling-guide.md`) fixes the rules, so every label follows from the generator's spec.

## Arms

| Arm | What | Runs where |
|---|---|---|
| A | Claude Haiku 5.5, few-shot prompt, structured JSON output, effort low, thinking off (Stage 12's settings) | Anthropic API |
| B0 / B5 | Qwen3-0.6B prompted, zero-shot and five-shot, constrained decoding (it can only emit a valid label) | Laptop CPU |
| C | Qwen3-0.6B + LoRA, fine-tuned on the training split, short zero-shot prompt | Laptop CPU |
| D | C merged and quantized: GGUF Q4_K_M (4-bit), with Q8_0 for comparison, on llama.cpp | Laptop CPU |
| Cascade | Best small arm first; below the confidence threshold, the email goes to A | Both |
| Batch | Non-urgent API escalations sent through the Message Batches API (50% price) vs real time | API |

Qwen3-1.7B is the fallback if 0.6B misses its marks after tuning. The confidence of a small-model answer is the
probability of its label path under constrained decoding.

## Parts (one PR each, merged on green)

1. **Scaffold** (no money): repo, CI (ruff, pytest with a coverage gate, pip-audit, gitleaks, lychee), audit, plan,
   pre-registration, licenses, STATUS.md.
2. **Data** (no money): seeded generator, two phrase banks (bank A for train/validation/held-out-A; bank B, written
   separately, only for held-out-B so the test includes unseen phrasing), synthetic personal data with known
   positions, hard slices (typos, Spanish/French, two topics, quoted threads, planted instructions). Held-out sealed
   (git-ignored, SHA-256 committed). Transfer set: Stage 2's 78 synthetic guest emails, labelled before any model run.
3. **Scoring and routing logic** (no money): metrics with 95% intervals, the cascade, the threshold tuner
   (validation only), the personal-data detector and the sensitivity router, the batch planner, the cost model
   (per email, per 1,000, per completed workflow with review time). All pure functions, tested with fakes.
4. **Arms** (no money until approved): API adapter with a fake client and spend cap; local scorer with
   constrained decoding; LoRA training loop proven on a tiny in-memory model in CI; GGUF export and quantization
   scripts. Real runs need model downloads (your OK) and "machine is free".
5. **Runs on validation** (needs API "go", downloads, "machine is free"): A, B0, B5 on validation; train C; build D;
   tune the threshold on validation; pick the cascade's small arm on validation.
6. **Batch** (needs API "go"): the same non-urgent set through the Batch API and in real time; cost and turnaround;
   batched local inference on the laptop.
7. **Held-out, once**: every arm and the cascade, frozen settings, three API runs; report against the marks.
8. **Write-up**: README, governance (OWASP LLM 2026, NIST AI RMF, ISO/IEC 42001-style record), decisions, video
   script, `docs/pending-integration/`.

## Spend (estimates; nothing is spent before your "go")

| Item | Calls | Estimate | Cap asked |
|---|---|---|---|
| API smoke test | 20 | $0.003 | |
| A on validation × 3 | 1,500 | $0.21 | |
| A on held-out × 3, transfer × 3 | 2,034 | $0.29 | |
| Batch run (non-urgent set, 50% price) and its real-time twin | 600 + 600 | $0.13 | |
| **API total** | | **about $0.65** | **$2.00** |
| GPU (only if CPU training is too slow; one L4 for about an hour, Stage 15's pod tooling) | | about $0.70 | asked separately |
| **Stage** | | | **$10 (your cap)** |

Per-call estimate: about 1,300 input tokens (instructions, six examples, the email) and 20 output tokens at Claude
Haiku 5.5's $0.10 / $0.50 per million = $0.00014. The smoke test replaces this guess with measured tokens before
anything larger runs.

## What I need from you (each with my recommendation)

1. **API "go" with a $2.00 API cap** inside the $10 stage cap. Recommended: yes, after the smoke test passes.
   (Owner decision 2026-12-08: approved with a **$0.50** cap; amendment 003.)
2. **A separate API key for this stage** with its own console spend limit (recommended $5), set by you in `.env` with
   `scripts/env_set_key.ps1` (hidden prompt). I check only "set / missing".
3. **Downloads:** Qwen3-0.6B (`model.safetensors` 1.50 GB plus tokenizer files 16 MB, Hugging Face, revision
   `c1899de`), Qwen3-1.7B only if needed (4.06 GB, revision `70d244c`), the llama.cpp Windows CPU release pinned at
   Stage 15's `b13006` (about 30 MB, GitHub), the llama.cpp source archive at the same tag (for
   `convert_hf_to_gguf.py` and its bundled `gguf-py`; added in Part 4, since the release has binaries only), Python
   packages from PyPI (torch CPU about 200 MB). Recommended: yes.
4. **"machine is free"** for CPU training (my estimate is 1 to 3 hours for 0.6B; a 20-step probe measures it first)
   and for the latency benchmarks.
5. **Personal-data rule:** a guest's name in a signature counts as personal data, so most real emails would stay
   local. Recommended: yes, count names; report the result at several shares of personal-data emails.
