# Amendment 002: how the cascade's routes are counted

> Committed 2026-12-07 (UTC), with the cascade code, **before any model has been called or trained**. Pinned in
> `prereg.sha256`. Pre-registration 001 and amendment 001 are unchanged.

Pre-registration 001 sends a personal-data email the small model is unsure about to a person, but does not say how
that counts in the cascade's joint accuracy (mark M1). Fixed now, before any number exists:

1. **Headline (M1):** an email routed to a person counts as **correct** (the reviewer is assumed to label it
   right), and its cost is the review time in the workflow cost (section 5's minutes and hourly rates).
2. **Lower bound, always shown beside it:** the same accuracy with every person-routed email counted **wrong**.
3. **Human share** (share of emails routed to a person) is always reported. If it is above 10% on held-out, the
   recommendation says so in its first line, because the saving then depends on staff time.
4. The safety rule's answers count like any other answer (right or wrong against the gold label), including its
   false alarms.
5. **Threshold candidates:** every distinct confidence the small model gives on validation, plus 0 (never
   escalate) and 1.01 (always escalate). The tuner refuses any record that is not from the validation split.

Code: `src/s19/routing/cascade.py` (`answers(..., human_correct=True/False)`, `tune_threshold`).
