# Amendment 005: how mark M7 (batch) is measured

- **Date:** 2026-12-12, written and pinned before the batch run exists (no batch answer has been seen).
- **Why:** the owner approved the Message Batches run on 2026-12-12 ("about $0.05, hard stop $0.08; API total must
  stay at or under $0.50"). Amendment 004 §3.4 had reported M7 as NOT MEASURED because no batch run was approved.
- **Registered mark (pre-registration section 3, unchanged):** "Batch cost per 1,000 ≤ 60% of real time, every
  request returned within 24 hours, and the workload holds no urgent email."

## 1. The run

- Arm `A-batch`, the 600 held-out emails, once (`--run heldout-batch --heldout-once`): the same frozen request as
  arm A (model, prompt, examples, redaction, schema, `max_tokens`, effort low, thinking off), sent through Message
  Batches at the batch price. The held-out guard allows `A-batch` one claim, and the frozen-settings check runs first.
- **Hard stop $0.08:** for this run only, `S19_API_CAP_USD` is set to the ledger total before the run plus $0.08,
  rounded down. The run reserves its pessimistic worst case (2 characters per token) before submitting and is refused
  if that would pass the cap. From the validation emails' lengths the worst case for 600 is about $0.064 (expected
  spend about $0.051 at the measured token counts). The stage API total stays at or under $0.50.

## 2. The three lines of M7

1. **Cost:** the batch run's measured cost per 1,000 emails (from the tokens of the 600 batch answers) is at most
   60% of the real-time cost per 1,000 of arm A's median held-out run (`heldout-2`, amendment 004), on the same 600
   emails.
2. **Returned within 24 hours:** the API's own `ended_at − created_at` is at most 86,400 s, and all 600 requests
   succeeded (none errored, expired or cancelled).
3. **No urgent email in the workload:** the workload is what the frozen planner (`src/s19/batch.py`, `batch_ids`,
   pinned in `results/frozen.json`) defers: emails routed to the API whose real-time local pass says `low` urgency
   and that the safety rule did not catch. It is applied to the routing the decision rule now recommends (M1 failed):
   **API-only for non-personal emails**, which is the cascade at threshold 1.01 (amendment 002's "always escalate"
   candidate: no local answer is confident enough, so every non-personal email the rule does not catch goes to the
   API; personal-data emails never go to the API). The local pass is D (Q4_K_M), the frozen small arm. The line holds
   if no deferred email is urgent in the gold labels.
   - Stated plainly: line 3 depends only on D's held-out answers, which were scored on 2026-12-12 (verification-log
     row 44). I have not computed line 3 before writing this. The rule is the planner written before any model ran;
     the only choice here is which routing it is applied to, and that choice follows the decision rule.
   - Also reported: the frozen cascade (threshold 0) sends no email to the API, so its batch workload is empty.

**M7 is PASS only if all three lines hold**, otherwise FAIL. Nothing about M7 changes M1 or the decision rule
(section 3): a batch split enters the recommendation only if M1 holds, and M1 failed.

## 3. Also reported (no mark)

The batch answers' joint accuracy beside the median real-time run's, and how often the two give the same label.

## 4. Scoring

`scripts/score_m7.py` reads answers only after `scripts/score_verified.py`'s check passes (every answer file matches
`results/answers.sha256`, which gains the batch files once, append-only), and writes `results/final/m7-report.json`
and `.md`. The held-out report written by the frozen scorer keeps "M7 NOT MEASURED" (that file is part of the
freeze); the M7 report supersedes that one line.
