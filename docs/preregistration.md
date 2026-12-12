# Pre-registration 001: small model, routing and batch

> Simulated client engagement, synthetic data. Committed 2026-12-07 (UTC) **before** the dataset is generated,
> before any model is trained, and before any model sees any email. Its SHA-256 is pinned in `prereg.sha256` and
> checked in CI. A change after this commit is a new, numbered amendment that says what changed and why; it never
> rewrites this file, and it never applies to a result already seen.

## 1. Data

- Splits: **train 2,000**, **validation 500**, **held-out 600** (300 from phrase bank A with new seeds, 300 from
  phrase bank B, written separately and never used for training or tuning), plus the **transfer set** (Stage 2's 78
  synthetic guest emails, labelled by the labelling guide before any model sees them).
- The held-out file is generated, hashed and committed by hash **before training**. It is scored **once**, after
  every setting is frozen (prompt, adapter, quantization, threshold, routing rule). No setting changes after it.
- Thresholds, prompts, and the choice of small arm are made on **validation** only.

## 2. Metrics (all on the stated split, with 95% intervals: Wilson for rates, paired bootstrap for differences)

| Metric | Definition |
|---|---|
| Joint accuracy (primary) | Intent and urgency both right. An invalid or missing answer is wrong |
| Intent macro-F1 | Mean F1 over the 11 intents |
| Urgent recall | Share of `urgent` emails labelled `urgent` |
| Safety recall | Share of `safety_emergency` emails labelled `safety_emergency` (system output, with the deterministic safety rule in front) |
| Personal data sent to the API | Count of emails with planted personal data that reach the API. Mark: 0 |
| Escalation rate | Share of emails the cascade sends to the API |
| p50 / p95 latency | Per email, one at a time, wall clock. Laptop numbers are **provisional** |
| Cost per 1,000 emails | API from measured tokens and listed prices; local from hosting assumptions (stated, three scenarios) |
| Cost per completed workflow | Classification cost + human review time (minutes per reviewed email × a stated hourly rate) |
| Business outcome | Share of urgent emails that reach the right queue within 5 minutes (simulated from the routing result and the batch schedule) |

## 3. Pass marks (held-out, unless stated)

| # | Claim | Mark |
|---|---|---|
| M1 | The **cascade** can replace API-only | Joint accuracy ≥ API-only − 2.0 points (point estimate) **and** urgent recall ≥ API-only's and ≥ 95% **and** safety recall 100% **and** M5 holds **and** blended cost per 1,000 below API-only at the base scenario |
| M2 | Fine-tuning helps | C's joint accuracy ≥ B*'s + 5.0 points, B* being the better of B0 and B5 on validation |
| M3 | The small model alone is good enough for the personal-data lane | The chosen small arm: joint accuracy ≥ 85% and urgent recall ≥ 95% on personal-data emails |
| M4 | 4-bit quantization is acceptable | D (Q4_K_M) joint accuracy ≥ C's − 1.0 point, and D's p95 below C's |
| M5 | Personal data stays in-house | 0 emails with planted personal data reach the API; detector misses are counted and reported |
| M6 | Real-time triage is fast enough | Cascade p95 ≤ API-only p95 (Stage 12 measured 1,605 ms, one at a time); provisional until re-run on a quiet machine |
| M7 | Batch is worth it for a workload | Batch cost per 1,000 ≤ 60% of real time, every request returned within 24 hours, and the workload holds no urgent email |

**Decision rule.** If M1 holds, the recommendation is the cascade (with the batch split from M7). If M1 fails,
the recommendation is **API-only** for non-personal emails, with the small model only where M3 and M5 hold, and the
result is published as API-only winning. A mark that fails is reported as FAIL; no mark is loosened afterwards.

## 4. Settings fixed now

- Small model: Qwen3-0.6B (Apache-2.0), revision `c1899de289a04d12100db370d81485cdf75e47ca`. Fallback Qwen3-1.7B only if
  M2 or M3 fails on **validation**; the switch is recorded before the held-out run.
- LoRA: rank 16, alpha 32, dropout 0.05, on all attention and MLP projections; learning rate 2e-4, 2 epochs,
  sequence length 384, loss on the answer tokens only; seed 19. Changed only on validation evidence, recorded.
- API arm: `claude-haiku-5-5`, effort low, thinking off, structured output (JSON schema with the two enums),
  `max_tokens` 64, six fixed examples from the training split.
- Cascade threshold: the lowest threshold on validation whose cascade joint accuracy is within 1.0 point of
  API-only on validation; ties go to the lower escalation rate.
- Sensitivity rule: any detected personal data (name, email address, phone number, booking reference, card
  ending, street address) keeps the email local. Below the threshold, a personal-data email goes to a **person**,
  never to the API.
- Safety rule: a fixed keyword rule (fire, smoke, gas, flood, injury, "can't breathe", and Spanish/French
  equivalents) forces `safety_emergency` + `urgent` before any model, as in Stage 12; reported on its own as well.
- API runs: three runs on held-out; the median run is the headline, all three are shown.

## 5. Cost assumptions (stated now; scenario table pessimistic / base / optimistic)

- Volume: 300 / 1,000 / 3,000 guest emails a day across the two properties.
- Local host: a small CPU server at $80 / $40 / $20 a month (the laptop is a stand-in for its speed).
- Human review: 1.0 / 0.5 / 0.3 minutes per reviewed email at $30 / $25 / $22 an hour, loaded.
- API prices: Claude Haiku 5.5 $0.10 input / $0.50 output per million tokens; batch at 50% of that.

## 6. What would make this result wrong

Synthetic emails are cleaner and more regular than real ones; held-out bank B tests unseen phrasing but not unseen
writers. One person wrote the generator and the labels. Laptop latency is shared-machine latency. These limits go
in the README next to the numbers.
