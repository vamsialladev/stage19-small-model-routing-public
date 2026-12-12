# Estimate: remaining small-model steps (2026-12-08, at $0, nothing started)

> Simulated client engagement, synthetic data. Every time below is an **estimate**, not a measurement. Inputs that
> are measured are marked (measured); the rest are stated assumptions with a range.

## Inputs

| Input | Value | Source |
|---|---|---|
| Prompt tokens per email (Qwen3 tokenizer, redacted validation) | zero-shot 495, five-shot 828 (of which 769 are the same 5 examples for every email), short (arm C/D) 81 | measured: tokenizer only, no model run |
| Model queries per email (answer-trie branch points) | 2 | measured |
| Training tokens | 2,000 examples, 0 truncated; 193,950 tokens an epoch, 233,144 with padding (batch 8); 2 epochs = **466,288** padded tokens, 500 steps | measured |
| Model size | 0.60 B parameters; 0.44 B without the 0.16 B tied embedding | config |
| Laptop (quiet) effective fp32 speed `F` | **150 GFLOP/s** (range 100–250) for inference; **100** (60–150) for training | assumption: i5-1155G7, 4 cores AVX-512; about a third of peak |
| Laptop memory bandwidth `B` | about 40 GB/s (one decode step reads 2.4 GB of fp32 weights: about 60 ms) | assumption |
| Cross-check | busy laptop: B0 22 s an email (2 threads), torch tests 124 s vs 15–19 s in CI: a slow-down of about 7×. 22 s / 7 ≈ 3 s, which matches the 2.9 s formula below | measured on 2026-12-08 under load |
| RunPod L4 Secure Cloud | $0.69/h listed; boot 26–450 s; setup (git, clone, pip) ≤ 31 s; Qwen3-4B LoRA bf16 trained at 814 tokens/s | measured in Stage 15 (`stage15-model-customization/docs/spend.md`, verification rows 64–81) |

## Formulas

- Inference, per email: `t = T_prompt × 2 × 0.44 GFLOP / F + 2 queries × 60 ms`.
- Training: `t = 466,288 tokens × 4 × 0.60 GFLOP / F_train` (forward 2N, backward through frozen weights about 2N;
  the full 0.60 B counts because training computes logits at every position).

## Option 1: everything on the laptop ($0)

| Step | Formula | Estimate (range) |
|---|---|---|
| B0 on 500 validation | 495 × 0.88 / 150 = 2.9 s + 0.1 s = 3.0 s × 500 | **25 min** (15–37) |
| B5 on 500 validation, as built | 828 × 0.88 / 150 = 4.9 s + 0.1 s | **41 min** (25–62) |
| B5 with the shared-prefix cache (769 tokens computed once; a $0 code change, tested for equal log-probabilities) | 59 new tokens: 0.35 s + 0.1 s | **4 min** (3–7) |
| Train C (LoRA, fp32, 500 steps) | 466,288 × 2.4 / 100 = 11,200 s | **3.1 h** (2.1–5.2) |
| C on 500 validation | 81 × 0.88 / 150 = 0.5 s + 0.1 s | **5 min** (3–8) |
| Merge the adapter, build GGUF F16, Q4_K_M, Q8_0 | disk-bound; 2.4 GB in, 1.2 + 0.4 + 0.6 GB out | **10 min** (5–15) |
| D (Q4_K_M and Q8_0) on 500 validation, llama.cpp | about 0.3 s an email each | **6 min** (4–15) |
| Latency tests (C, D-Q4, D-Q8, one email at a time, 3 repeats) | (0.6 + 0.3 + 0.3) s × 500 × 3 = 30 min, plus loading and warm-up | **45 min** (30–60) |
| **Total** | sum of the rows | **5.3 h as built (3.5–8.5); 4.7 h with the prefix cache (3.1–7.6)** |

The cascade's latency also calls the API for the escalated emails (about $0.01–0.02; asked for separately).

## Option 2: zero-shot, five-shot and fine-tune on one RunPod L4 (Secure Cloud)

Same safeguards as Stage 15, copied into this repo with `s19-` names: a separate restricted Stage 19 RunPod key
(owner creates it), preflight showing 0 pods and 0 volumes, a watchdog and an in-pod deadline set before the
create, artifacts (predictions, adapter, training record) fetched and checked by SHA-256 before teardown, and
teardown proof (0 pods, 0 volumes). fp32 everywhere, so the results match the laptop's precision.

| Step on the pod | Estimate |
|---|---|
| Boot and reachability (Stage 15: 26–450 s) | 1–8 min |
| Setup: clone, pip, Qwen3-0.6B from Hugging Face with SHA-256 check | 3–5 min |
| B0 and B5 on 500 validation each (prefill well under 0.1 s an email on an L4) | 3–5 min |
| Train C (Stage 15's 814 tokens/s for 4B scaled by 6.7× fewer parameters: about 5,400 tokens/s in bf16; fp32 assumed 2–4× slower) | 5–15 min |
| C on 500 validation; fetch and check artifacts (adapter about 40 MB); teardown | 5 min |
| **Pod time** | **about 0.5 h expected; plan 1 h; in-pod deadline 1.5 h** |
| **Cost** at $0.69/h | **$0.35 expected, $0.69 planned, $1.04 at the deadline** |

The laptop still runs the merge, GGUF build, D on validation and all latency tests: about **1.0–1.25 h**. Before the
first session, $0 work here: copy Stage 15's pod tooling with `s19-` names and its tests (a new private-repo job, a
pinned image with `git`), and the owner creates the restricted Stage 19 RunPod key.

Risks: Stage 15 needed four probe sessions ($1.76) before its pod tooling worked (a hung create, a Cloudflare 403, an
image without git, a job past its deadline). Copying the working version avoids most of that, but a failed first
session is possible: contingency one more session at the deadline, $1.04. Worst case **$2.08**. It also needs a new
RunPod key and moves B0/B5's accuracy runs from "laptop CPU" (plan) to the GPU, which needs a recorded decision.
A GPU host for training does not change the deployment target: the CPU is still what is measured.

## Recommendation

**Option 1, the laptop, with the shared-prefix cache added first ($0).** About 4.7 h of quiet laptop time (training
3.1 h of it, which can run overnight as one block); no money, no new credentials, no teardown risk, and the plan's
"runs on the laptop CPU" stays true. Option 2 saves about 3.7 h of laptop time for about $0.35–0.69 (worst case
$2.08) and is the better choice only if the laptop cannot be quiet for one 3–4 h block.
