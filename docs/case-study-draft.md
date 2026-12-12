# Case study draft: small model, fine-tuning, routing and batch (Stage 19)

> **Draft, private.** The text for the portfolio case study, written before anything is public. It becomes the site
> page (`projects/small-model-routing.html`) only at the publishing step, after the latency re-run on a free machine.
> Every number below is in a scored report and in the Results Explorer with a Source button. Latency was measured on
> a free machine on 12 December (row 48); mark M6 stays provisional. Simulated client engagement, synthetic data.
> The published page is `projects/small-model-routing.html` on the site; this draft is kept as written.

## Headline

**The fine-tuned small model overfit: 100% on familiar phrasing, 80% on new phrasing, 47% on real-style email. The
decision rule says API-only, and the personal-data lane is not ready.**

## Video

AI-narrated walkthrough of the Results Explorer (about 90 seconds; script in `docs/VIDEO_SCRIPT.md`), with a
transcript below it on the page.

## A confident safety miss (shown first, before the numbers)

On the transfer set (real-style emails from Stage 2), a guest wrote "Staff member in my room": a safety emergency,
labelled urgent. The small model classified it as a complaint, normal urgency, **with a confidence of 0.9997**, and the
keyword safety rule did not catch it either. A confidence threshold cannot escalate a model that is sure and wrong.
This is the single most important result of the stage.

## The problem

A hotel group's front desk gets guest emails all day: a broken air conditioner, a late check-in, a billing question, a
smell of gas. Each needs an intent (what it is about) and an urgency (how soon someone must act). A large API model
does this well, but every email leaves the building, and emails often hold names, phone numbers and booking details.
The question: can a small open model, fine-tuned and run in-house on a CPU, do the same job cheaply, keep personal
data in-house, hand only the hard cases to the API, and push non-urgent work into batch?

## The approach

Four arms on the same emails, the same labels and the same redacted text:

| Arm | What it is |
|---|---|
| A | Claude Haiku 5.5, prompted |
| B | Qwen3-0.6B (Apache-2.0), prompted: B0 with no examples, B5 with five |
| C | The same model, LoRA fine-tuned (rank 16) on 2,000 synthetic emails, on one rented GPU |
| D | C quantized to 4-bit (Q4_K_M, 397 MB) and run on a CPU with llama.cpp |

Around them: a **confidence cascade** (unsure emails go to the API), **sensitivity routing** (an email with personal
data never goes to the third-party API), a **safety keyword rule** that always wins, and a **batch path** for work that
can wait.

**Pre-registered.** Seven pass marks (M1 to M7) and a decision rule were written and pinned by hash before any
training. The held-out set (600 emails: 300 in the training phrasing, "bank A", and 300 in phrasing the model never
saw, "bank B") was sealed by hash before training and scored once, after every setting was frozen on validation.

## Architecture

Mermaid diagram on the page: email → redaction → safety rule → personal-data detector → small model (D) with a
confidence score → (confident: local answer) / (unsure, no personal data: API) / (unsure, personal data: a person);
non-urgent API work → Message Batches.

## Results (held-out set, 600 emails, scored once)

| Arm | Joint accuracy (intent and urgency both right) |
|---|---|
| A, Claude Haiku 5.5 (median of three runs) | 91.7% |
| C, fine-tuned | 90.0% |
| D, 4-bit on CPU | 88.8% |
| B5, prompted with five examples | 30.5% |
| B0, prompted | 14.3% |

**The cascade** (threshold chosen on validation by the registered rule: 0.0, so the small model was never overruled):
88.2% joint, urgent recall 95.4% (API-only 94.3%), safety recall 27/27.

**Every mark, as registered:**

| Mark | Result |
|---|---|
| M1 the cascade matches API-only, costs less | **FAIL**: 3.5 points below API-only (limit 2.0); cost $1.33 vs $0.17 per 1,000 (estimate) |
| M2 fine-tuning beats prompting | PASS: +59.5 points over B5 |
| M3 the small model handles personal-data emails | PASS on held-out (296/327), **FAIL on real-style email** (20/48) |
| M4 4-bit keeps quality | **FAIL**: 1.2 points below C (limit 1.0) |
| M5 no personal data to the API | PASS: 0 of 327 |
| M6 the cascade is faster | PASS (provisional latency: shared laptop) |
| M7 batch is worth it | PASS: half the real-time price, 600 emails back in 138 s, no urgent email held back |

**The overfitting question:** C scored 100% on validation and on held-out bank A, 80.0% on bank B and 46.6% on the
transfer set. D: 99.6%, 99.3%, 78.3%, 44.8%. Training and validation came from the same phrase bank, so validation
could not see it; the sealed bank B and the transfer set could.

**Decision rule:** API-only for non-personal emails; the small model for the personal-data lane. The transfer-set M3
failure says that lane is not ready for real-style email.

## Trade-offs and what I learned

- **Validation from the same generator as training proves little.** A median 47% of each validation email's 8-word
  phrases also appeared in training. The registered held-out design (a second phrase bank, a transfer set) is what
  caught the overfitting.
- **A threshold rule can pick "never escalate".** On validation the small model was almost always right, so the rule
  chose 0.0. That was correct on validation and wrong on new phrasing.
- **Confidence is not correctness.** 0.9997 on a missed safety emergency.
- **The hook stayed strict.** Held-out answer files live in a private store; the public record holds their SHA-256
  hashes, and the scorer refuses a changed byte.

## Engineering

- Training on one rented L4 GPU: 2,000 examples, 500 steps, 210 seconds. The adapter was fetched and its hash checked
  before the pod was torn down, with proof of 0 pods and 0 volumes afterwards.
- A 4-bit model of 397 MB on a CPU.
- Every arm sees redacted text; the API refuses unredacted input; a spend cap is checked before every request.
- Tests with planted bugs for every guard (held-out guard, hash check, figure sources).
- API spend for the whole stage: $0.4404 of a $0.50 cap. GPU: $0.1838 (estimate).

## Business case (projection, not a measured saving)

From stated assumptions (pre-registration section 5) and measured tokens, cost per 1,000 emails:

| Scenario | API-only | Cascade (CPU host + API) |
|---|---|---|
| Pessimistic | $0.17 | $8.89 |
| Base | $0.17 | $1.33 |
| Optimistic | $0.17 | $0.22 |

At these volumes the API is cheaper in every scenario. The small model would pay for itself only at several thousand
emails a day, and only if its quality held, which it did not on new phrasing. The value of the small model here is
keeping personal data in-house, not saving money, and that lane needs more work first.

## What's next

1. Train on more varied phrasing (and real-style emails) and re-test on a new sealed set.
2. A safety check that does not rely on the model's confidence (the X04 lesson).
3. Re-run the personal-data lane on a span-labelled transfer set.
