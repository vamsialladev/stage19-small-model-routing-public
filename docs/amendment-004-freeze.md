# Amendment 004: the small arm, the freeze, and how the held-out and transfer sets are scored

> Committed 2026-12-12 (UTC), **before any arm has seen the held-out set** (`results/heldout-log.jsonl` does not
> exist) and before any arm has run on the transfer set. Pinned in `prereg.sha256`. Pre-registration 001 and
> amendments 001–003 are unchanged. Source: the owner's order of 2026-12-12 ("set the cascade confidence threshold
> on validation only, by the registered rule … then freeze the full config with hashes").
>
> **Seen before writing this:** every validation result (A 89.6%, B0 13.8%, B5 31.6%, C 100%, D-Q4 99.6%, D-Q8
> 100%), the provisional latency, and the finding that validation shares phrase bank A with training (verification
> log rows 40 and 42). The rules below therefore choose among arms whose validation scores were known. Each rule
> repeats a mark registered on 2026-12-07 instead of adding a new criterion.

## 1. Choices made on validation (pre-registration section 1: "made on validation only")

1. **B\*** (mark M2) is the better of B0 and B5 on validation joint accuracy: **B5** (31.6% vs 13.8%).
2. **The cascade's small arm** was not fixed by a rule. Rule, mirroring mark M4: the small arm is **D (Q4_K_M)** if,
   on validation, D's joint accuracy ≥ C's − 1.0 point **and** D's p95 latency (provisional bench, one email at a
   time) is below C's. Otherwise it is **C**. The person lane (mark M3) uses the same arm.
3. **Fallback to Qwen3-1.7B** (section 4) happens only if M2 or M3 fails on validation. Both are computed by
   `scripts/freeze.py` and written to `results/threshold.json` before the freeze.
4. **Threshold:** section 4's rule over amendment 002's candidates, computed by `cascade.tune_threshold` on the
   validation split, with the chosen small arm and API-only = arm A's validation run (`val-1`). Result and the
   full table go to `results/threshold.json`. **Expected consequence, stated before computing it:** API-only scores
   89.6% on validation and the small arms score 99.6–100%. So the lowest candidate, 0 (never escalate), very likely
   already meets the rule. A threshold of 0 sends nothing to the API or to a person; only the safety rule sits in
   front of the small model. That is the registered rule's outcome, and it is not adjusted.
5. **Not a registered arm:** D-Q8 (Q8_0). It stays a validation-only result and is not scored on the held-out set.

## 2. The freeze

`scripts/freeze.py` writes `results/frozen.json`: the base model revision and the SHA-256 of its weights, the
adapter files, the GGUF file, the llama.cpp build, the API settings (model, `max_tokens`, effort, thinking, the
six example IDs and the hash of their redacted text), the threshold, B\*, the small arm, the held-out seal, the
transfer file, and the SHA-256 of every code file that turns an email into a score (prompts, arms, redaction,
routing, metrics, cost, batch, the run and scoring scripts). `scripts/freeze.py --check` recomputes them. Every
held-out run refuses to start unless the check passes. CI checks the code hashes (the models are not in CI).
Nothing in `results/frozen.json` changes after the first held-out claim.

## 3. Scoring the held-out and transfer sets

1. **Held-out, once per arm:** B0, B5, C, D (Q4_K_M), and arm A three times (`heldout-1..3`; section 4: "three runs
   on held-out; the median run is the headline"). The owner's "once each" (2026-12-12) is read as one scoring of
   the set on the frozen config. The three API runs are the registered count, and the owner's $0.31 estimate is
   their cost. The cascade is computed from the stored answers: D for the local lane and the median A run for the
   API lane. With a threshold of 0 it uses no API answer.
2. **A claim that never finished.** The guard logs a claim before an arm runs. If the run is stopped (power rule)
   before it writes its score, nothing was seen, so the same run may be claimed again. A run that wrote its score
   can never be claimed again.
3. **Transfer set, once per local arm** (B0, B5, C, D), detector-only redaction (amendment 003 §5). **Arm A is not
   run on the transfer set:** its spans are still not labelled, so amendment 003's bar stands. The transfer
   comparison is therefore local arms only, and the cascade on the transfer set uses no API answer.
4. **Marks:** every line of section 3 (M1–M7) is reported as measured, **PASS** or **FAIL**, by
   `scripts/score_final.py`.
   - **M7** needs a Message Batches run that has not been approved. It is reported as **NOT MEASURED**, never as a
     pass.
   - **M6** and all latency stay **provisional** until a re-run started with `--machine-free` on the owner's
     "machine is free". M6 uses the per-email latency recorded by the held-out runs: the cascade's p95 against
     arm A's.
   - M1's cost line uses section 5's base scenario.
5. **The overfitting question** (no mark; reported): joint accuracy of C and D on validation vs held-out bank A vs
   held-out bank B vs transfer, with intervals. A drop from validation to bank B or transfer is the evidence on
   memorization.
