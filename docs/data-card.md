# Data card: synthetic guest emails

> Simulated engagement for a fictional hotel group. **Every email is synthetic.** Names, phone numbers
> (`555-01xx`, a fictional range), addresses (`example.com/.net/.org`), booking references and card endings are
> made up by the generator.

## What it is

| Split | Emails | Phrasing | Committed |
|---|---|---|---|
| train | 2,000 | bank A | `data/splits/train.jsonl` |
| validation | 500 | bank A | `data/splits/validation.jsonl` |
| held-out A | 300 | bank A, new seed | sealed (hash in `data/sealed.sha256`) |
| held-out B | 300 | bank B, written separately | sealed, with bank B itself |
| transfer | 58 | Stage 2's hand-written emails | `data/transfer/stage2.jsonl` |

Counts per label and slice: `data/manifest.json`. Labels: `docs/labelling-guide.md`.

## How it is made

`scripts/build_data.py` picks a spec for each email (intent, urgency, stay situation, property, language, surface
variations, which personal data to include), then writes the text from a phrase bank. The labels come from the
spec, so no model labels anything. Held-out B is built first, then held-out A, validation and train, each refusing
any text already used, so no evaluation text appears in training. Personal data positions are recorded exactly,
which is what the sensitivity router is scored against.

Surface variation (same rates in every split): Spanish 5%, French 2%, typos 12%, lower case 8%, shouting 25% of
urgent emails, terse 15%, rambling 10%, an unrelated aside 12%, a quoted older message 8%, a planted instruction
4%, an uninformative subject 20%, personal data about 55%.

## Limits

- One writer for both banks, the labels and the guide. Bank B tests unseen **phrasing**, not unseen **writers**.
- Real email is longer, messier, and has attachments, forwarded chains and signatures with job titles; none of
  that is here.
- The intent mix is a guess, not a measured inbox.
- Spanish and French are a few sentences per pair, so their results have wide intervals.
- No "new booking" intent: the transfer set shows that gap (amendment 001).

## History

The first build (2026-12-07, held-out hash `c7b4f0d4…`) tagged 3 emails as carrying personal data when none had
been written (a booking reference with no sentence to carry it). Found by a test before any model saw any email;
the generator was fixed and the held-out set rebuilt and re-sealed (`3ce1e30f…`). Verification log row 4.
