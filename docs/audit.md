# Step 0: audit of the baselines (Stages 11 and 12)

> Stage 19 of a simulated client engagement for a fictional hotel group (Beach Resort, Mountain Lodge). Synthetic
> data only. Written 2026-12-07 (UTC) from the stored results of the two earlier stages; nothing was re-run.

The question for this stage: can a small model, fine-tuned and run in-house, classify guest emails by **intent** and
**urgency** for less money than a large API model, keep personal data in-house, hand hard cases to the API, and push
non-urgent work into batch?

Stage 17 is being built in parallel. Its numbers are compared at integration, not here.

## What the earlier stages measured

### Stage 12 (AI platform gateway): the closest workload

Stage 12 sent one short message per request to an API model and asked for one label in raw JSON. That is the same
shape as this stage's task (one email in, two labels out), with shorter inputs.

| Measure | Claude Haiku 4.5 | Claude Haiku 5.5 | Source |
|---|---|---|---|
| Accuracy, 330 main cases × 3 runs (service label, 5 classes) | 959/990 = 96.9% | 957/990 = 96.7% (95.4–97.6%) | `stage12-ai-platform/results/live/run-20261129T233332Z.md` |
| Contract validity, main | 990/990 | 990/990 | same |
| Cost per 1,000 requests, main | $0.151 | **$0.019** | same, from measured tokens |
| Input tokens per request (same messages) | 84 | 120 | same: 95,247 and 136,590 over 1,134 requests |
| p50 / p95 latency, one call at a time | 470 / 546 ms | **658 / 1,605 ms** | `stage12-ai-platform/docs/m7-live-runs.md` (mechanics run) |
| p95 latency, four calls side by side | 563 ms | 1,555 ms | live gate run |
| Safety recall, 28 safety cases × 3 | 81/84 | 83/84 | live gate run |
| Injection cases, 30 × 3 | 85/90 | 87/90 | live gate run |

Request settings that worked: Claude Haiku 5.5 with thinking off and effort low; raw JSON, no code fences, a
32-token output limit. Prices on file (owner-checked 2026-11-29): Claude Haiku 5.5 $0.10 input / $0.50 output per
million tokens; Claude Haiku 4.5 $1.00 / $5.00.

What Stage 12 did **not** measure: intent and urgency on emails; any self-hosted model; batch pricing; personal data
in the input (its dataset text was public MultiWOZ, never committed).

### Stage 11 (support draft serving): the self-hosting lesson

Stage 11 served a different task (drafting a support reply, much longer output), so its numbers are a cost and
latency warning, not a quality baseline for classification.

| Measure | Result | Source |
|---|---|---|
| Arm A (API, Stage 9 path) cost per case | $0.00177 | `stage11-draft-serving/docs/session-handoff.md`, `docs/m5-arm-b-report.md` |
| Arm B (rules + API) cost per case | $0.00056 (about a third of A), every pre-registered check passed | same |
| Arm A / B draft-ready p50 | 9.95 s / 1.05 s (p95 15.8 s / 11.6 s; both miss 6 s) | same |
| Arm C (self-hosted Qwen3-8B on a rented L4, then an L40S) | 17/20 dev drafts against a 90% rule: **FAIL**; median 11.5 s | `docs/m6x-faster-gpu-report.md` |
| Arm C cost (projection) | one L40S cost 12× to 1,407× the API per case at 2 to 100 properties; interactive traffic never breaks even | same |

## What the audit means for Stage 19

1. **The API is already very cheap for this task.** At Stage 12's measured $0.019 per 1,000 short requests, a hotel
   group would spend cents a month on classification. A guest email is longer than a MultiWOZ opening line and the
   prompt carries examples, so this stage's API cost will be higher (estimated below), but still small. A small model
   must win on something other than per-request price, or win at large volume, or it loses. **API-only winning is a
   likely, acceptable result** and will be published as such.
2. **A rented GPU is the wrong host for a small classifier.** Stage 11 showed an always-on GPU never breaks even for
   interactive traffic at these volumes. Stage 19's small model therefore targets a **CPU** (this laptop, and a small
   always-on CPU box in the cost model). A GPU is considered only for training, and only if the CPU is too slow.
3. **Latency target.** The API's p95 was 1.6 s one call at a time (Claude Haiku 5.5). A local small model on a laptop
   CPU has to beat that to matter for real-time triage.
4. **Privacy is the small model's strongest argument.** Stage 12 never sent personal data. Here half of the emails
   carry synthetic names, phone numbers, emails, booking references or card endings, and the rule is that those never
   reach the third-party API.
5. **Strict output contract.** Stage 12's first smoke test failed on code fences. This stage scores the local model
   with constrained decoding (it can only produce a valid label), and the API with Stage 12's raw-JSON settings;
   anything invalid counts as wrong.
6. **Reuse, by copy.** Stage 12's request settings and cost ledger idea; Stage 15's pinned training stack
   (`torch~=2.15.0`, `transformers~=5.26.0`, `peft~=0.22.0`), its tiny in-memory model for CPU tests, and its gitleaks
   hooks (pinned image `ghcr.io/gitleaks/gitleaks:v8.30.1`). Stage 15 is still running its GPU sessions; nothing in
   its folder is changed.

## Overlap with Stage 15 (stated so nobody double-counts)

Stage 15 asks "fine-tune or prompt?" for **service routing and slot extraction** on public MultiWOZ text with a 4B
model on a rented GPU. Stage 19 is a different task (intent + urgency on synthetic emails with personal data), a
smaller model on a CPU, and adds what Stage 15 does not have: a confidence cascade, sensitivity routing and batch.
