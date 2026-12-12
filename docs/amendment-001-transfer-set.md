# Amendment 001: transfer set size, and labelling-guide clarifications

> Committed 2026-12-07 (UTC), after the data was built and **before any model has seen any email**. Pinned in
> `prereg.sha256`. Pre-registration 001 is unchanged.

## What changes

1. **Transfer set size: 58 emails, not 78.** Pre-registration 001 (section 1) says "Stage 2's 78 synthetic guest
   emails". 78 was the line count of three files; 30 of Stage 2's eval cases point at the same inbox emails. The
   distinct emails are **58**: 30 inbox, 10 written inline in `eval/cases.jsonl`, 8 in `eval/heldout.jsonl`, 10 in
   `eval/visitor.jsonl`, taken from `vamsialladev/guest-request-agent` at commit `9d64447`.
   (`scripts/build_transfer.py`, `data/transfer/stage2.jsonl`). API cost estimates for the transfer set fall by about
   a quarter; nothing else changes.
2. **Labelling-guide clarifications, written before any model run** (`docs/labelling-guide.md`):
   - `safety_emergency` means danger to a **person**. Building damage with no danger to a person (a leak, a flooded
     bathroom) is `maintenance` + `urgent`. The pre-registered safety keyword rule still lists "flood", so its false
     alarms on such emails are measured and reported, not tuned away.
   - `amenity_request` + `normal` is an in-house guest's request for today or tomorrow.
   - For the transfer set, "within days" means 7 days or fewer from Stage 2's reference date (Monday 2026-11-02).
3. **A gap the transfer set shows:** the label set has no "new booking" intent. New-booking enquiries in the
   transfer set (E11, E19, H05) are labelled `information`. The generated data has none, so this is a known
   distribution shift, reported with the transfer result.

## What does not change

Every pass mark, metric, split size, seed and setting in pre-registration 001.
