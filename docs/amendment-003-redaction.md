# Amendment 003: redaction before any model, and the API cap

> Committed 2026-12-08 (UTC), with the redaction code, **before any model has been called or trained**. Pinned in
> `prereg.sha256`. Pre-registration 001 and amendments 001 and 002 are unchanged. Source: the owner's decisions of
> 2026-12-08 (items 1, 3 and 5).

## What changes

1. **Names in signatures are personal data** (owner decision). This confirms the detector's existing name rule.
2. **Every arm sees the same redacted text.** Before any model sees an email (arms A, B0, B5, C, D, and each
   model inside the cascade), every personal-data span the detector finds (name, email address, phone number,
   booking reference, card ending, street address) is replaced, in the subject and the body, by a typed
   placeholder: `[name]`, `[email]`, `[phone]`, `[booking ref]`, `[card]`, `[address]`. This covers the few-shot
   examples, the training split (arm C learns from what it will see), validation, held-out and the transfer set.
   No email is dropped: dropping the personal-data emails would change the mix and tilt the comparison.
3. **Fail closed.** Where the data records what was planted (train, validation, held-out), any planted span the
   detector missed, in full or in part, is also replaced, and counted as a detector miss. Misses are reported
   with mark M5, by type and by extent (full or partial), never with the personal text. If any planted text is
   still present afterwards (plain substring check), the run stops.
4. **The API refuses anything else.** The API arm rejects an email or example that is not marked as redacted, or
   in which the detector still finds personal data. Nothing is sent in that case.
5. **Transfer set:** it records which emails hold personal data but not the exact text, so its redaction cannot
   be checked. No API run on the transfer set until its spans are labelled (a new amendment). Local arms may run
   on it with detector-only redaction.
6. **Routing is unchanged.** The cascade decides on the original email: detected personal data keeps the email
   local, or sends it to a person below the threshold (pre-registration section 4, amendment 002). Redaction is
   an extra layer, not a reason to send personal-data emails to the API.
7. **API spend cap $0.50** (was $2.00 in the plan). Order: a 3-email smoke test, then the 500 validation emails
   (estimate about $0.08). If the estimated total ever passes $0.50, the run stops and the owner decides.
8. **Answer space:** both arms may answer any of the 33 intent x urgency pairs (owner agreed).

## Effect to expect, stated now

Placeholders remove some cues (a booking reference hints at a reservation question; a name in the subject hints at
a lost-property message). The effect is the same for every arm. Validation before any model:
283 of 500 emails are changed; 13 planted spans were missed by the detector (12 addresses where only the street was
found, not the town; 1 name), and are removed by the fail-closed step.
