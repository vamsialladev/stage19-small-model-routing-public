# Stage 19: small model, fine-tuning, smart routing and batch

[![CI](https://github.com/vamsialladev/stage19-small-model-routing-public/actions/workflows/ci.yml/badge.svg)](https://github.com/vamsialladev/stage19-small-model-routing-public/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![ruff](https://img.shields.io/badge/lint-ruff-black)
![License MIT](https://img.shields.io/badge/license-MIT-green)

**Could a small model, fine-tuned and run on a CPU, sort a hotel's guest emails by intent and urgency instead of a
large API model? Pass marks were written before any training; the answer was no, and it is published as measured.**

> Stage 19 of a **simulated client engagement** for a fictional hotel group (Beach Resort, Mountain Lodge).
> **Synthetic data only.** No real hotel, guests or clients.

<!-- DEMO-VIDEO -->
<!-- AI-NARRATED-DEMO:START -->
<a href="https://vamsialla.com/projects/small-model-routing.html#demo"><img src="docs/video/demo-ai-voice.jpg" alt="Demo video, AI-narrated: the Stage 19 Results Explorer showing the fine-tuned small model's overfitting (100% on familiar phrasing, 80% on new phrasing, 47% on real-style email), a safety emergency missed at a confidence of 0.9997, every pre-registered mark with the failures, the batch run, the cost per 1,000 emails and the latency" width="720"></a>

**Demo video (1:41, AI-narrated):** [watch it with sound on vamsialla.com](https://vamsialla.com/projects/small-model-routing.html#demo) (GitHub can't play MP4 files from a repo) · [download the MP4](docs/video/demo-ai-voice.mp4) · captions burned in ([text](docs/video/demo-ai-voice.srt)). The narrator is an AI voice (Kokoro); my own-voice version will replace it.
<!-- AI-NARRATED-DEMO:END -->

**Try it live:** the [Results Explorer](https://stage19-small-model-routing-explorer.streamlit.app/) shows every
stored result with its source. No model runs, no key is used, and the held-out emails are not in it. Free hosting:
it may take about 30 seconds to wake.

> **Published snapshot** of a private working repository (one commit, no history). The held-out emails and the per-email held-out answers are not here: only their SHA-256 hashes and the aggregate scores.

## At a glance

| | |
|---|---|
| **Problem** | Guest emails need an intent and an urgency fast. A large API model does it well, but every email leaves the building, and many hold names, phone numbers and booking details |
| **Solution tested** | Four arms on the same redacted emails: Claude Haiku 5.5 prompted (A); Qwen3-0.6B prompted (B); the same model LoRA fine-tuned (C); C quantized to 4-bit on a CPU (D). A confidence cascade, a personal-data lane that never uses the API, and a batch path |
| **Measured quality** | Held-out set (600, scored once): A 91.7%, C 90.0%, D 88.8% joint accuracy. **The fine-tuned model overfit:** 100% on familiar phrasing, 80.0% on new phrasing, 46.6% on real-style email |
| **Decision** | The pre-registered rule says **API-only** for non-personal emails. The personal-data lane is **not ready**: it fails on real-style email |
| **Most important result** | On real-style email the small model called a safety emergency ("Staff member in my room") a complaint, not urgent, **with a confidence of 0.9997**. No threshold would have caught it |
| **Cost** | API $0.17 per 1,000 emails vs $1.33 for the cascade's CPU host (base scenario, estimate). Batch: half the real-time price. Whole stage: $0.6242 of a $10 cap |

## The problem

At a busy front desk, a guest writes: "The AC in 214 is making a loud noise again, and we have an early flight." Another
writes about a late check-in, another about a smell of gas. Someone has to decide, for each email, what it is about
and how soon a person must act. A large API model does this well. But the emails are full of names, phone numbers
and booking references, and every one of them would go to a third party. A small model running in-house would keep
that data local and might cost less. The question is whether it is good enough, and whether we can tell when it is
not.

## What it does

- **Synthetic emails in two phrase banks.** 2,000 for training and 500 for validation from bank A; 600 held out (300
  in bank A phrasing, 300 in bank B phrasing the model never saw), sealed by hash before training. A separate transfer
  set: 58 real-style emails from Stage 2.
- **Four arms**, all on redacted text: the API (A), the small model prompted with 0 or 5 examples (B0, B5),
  fine-tuned (C), and fine-tuned and quantized to 4-bit on a CPU (D).
- **Routing.** A safety keyword rule first; then the small model if it is confident; an unsure email with personal
  data goes to a person, never the API; anything else goes to the API.
- **Batch.** Non-urgent API work goes through Message Batches at half price; the run is compared with real time.
- **Results Explorer** (`explorer/`): every figure with a Source button that quotes its verification-log row and
  names its stored file. Stored results only: no model, no key, no held-out text.

## Architecture

```mermaid
flowchart LR
    E[Guest email] --> R[Redact]
    R --> S{Safety rule}
    S -- fires --> RU[Urgent, safety]
    S -- no --> D[Small model D<br/>CPU, loopback only]
    D --> C{Confident?}
    C -- yes --> L[Local answer]
    C -- no --> P{Personal data?}
    P -- yes --> H[A person]
    P -- no --> A[Claude Haiku 5.5<br/>real time or batch]
```

Details, the four arms and every component: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

All held-out numbers are from one scoring of the sealed set, after every setting was frozen on validation.
Reports: [held-out](results/final/heldout-report.md), [transfer](results/final/transfer-report.md),
[M7 batch](results/final/m7-report.md). Every step: [verification log](docs/verification-log.md).

| Arm (held-out, 600 emails) | Joint accuracy (intent and urgency both right) |
|---|---|
| A, Claude Haiku 5.5 (median of three runs) | 91.7% |
| C, fine-tuned | 90.0% |
| D, 4-bit on CPU | 88.8% |
| B5, prompted with five examples | 30.5% |
| B0, prompted | 14.3% |

**The overfitting.** C: validation 100%, held-out bank A 100%, held-out bank B 80.0%, transfer 46.6%. Training and
validation share phrase bank A (a median 47% of each validation email's 8-word phrases also appear in training), so
validation could not see it. The sealed bank B and the transfer set could.

**Every mark, as registered** (`docs/preregistration.md`, amendments 001 to 005):

| Mark | Result |
|---|---|
| M1 the cascade matches API-only and costs less | **FAIL**: 3.5 points below API-only (limit 2.0); $1.33 vs $0.17 per 1,000 (estimate) |
| M2 fine-tuning beats prompting | PASS: +59.5 points over B5 |
| M3 the small model handles personal-data emails | PASS on held-out (296/327); **FAIL on real-style email** (20/48) |
| M4 4-bit keeps quality | **FAIL**: 1.2 points below C (limit 1.0) |
| M5 no personal data to the API | PASS: 0 of 327 |
| M6 the cascade is faster | PASS: p95 462 vs 778 ms, **provisional** (timed inside the held-out runs on a shared laptop; the held-out set is never run again) |
| M7 batch is worth it | PASS: half the real-time price, 600 emails back in 138 s, no urgent email held back |

**The cascade** (threshold 0.0, chosen on validation by the registered rule): 88.2% joint, urgent recall 95.4%,
safety recall 27/27 on the held-out set.

**Latency** per classification on a laptop CPU, one email at a time, measured on a free machine on 12 December 2026
(100 emails × 3 repeats; p50 / p95): **D (4-bit) 313 / 449 ms**, D-Q8 552 / 804 ms, C 1,625 / 2,052 ms. These runs were
7% to 17% slower than the earlier shared-laptop figures; both sets are in the verification log (rows 42 and 48).

### What the evaluation taught me

- Validation drawn from the same generator as training proves little. The second phrase bank and the transfer set
  caught what validation could not.
- A threshold rule can pick "never escalate". It was right on validation and wrong on new phrasing.
- Confidence is not correctness: 0.9997 on a missed safety emergency.
- Fine-tuning helped a lot (+59.5 points over prompting), and 4-bit lost a little more than the mark allowed.

### Business value (projection, not a measured saving)

From stated assumptions (pre-registration section 5) and measured tokens. Cost per 1,000 emails:

| Scenario | API-only | Cascade (CPU host + API) |
|---|---|---|
| Pessimistic | $0.17 | $8.89 |
| Base | $0.17 | $1.33 |
| Optimistic | $0.17 | $0.22 |

**Who benefits:** front-desk and guest-relations staff, who get emails sorted by urgency. **At these volumes the API is
cheaper in every scenario**; the small model would pay for itself only at several thousand emails a day, and only if
its quality held. Its real value would be keeping personal data in-house, which needs more work first. **In a pilot**
this would be measured as time to first response on urgent emails, the share of emails needing a person, and
mislabelled urgent emails, against a no-AI baseline.

## Design at scale

- **Model choice.** Claude Haiku 5.5 for the API arm (the portfolio default; 91.7% here). Qwen3-0.6B (Apache-2.0) for
  the local arm because a classifier this size runs on a CPU; the results say it is not ready on new phrasing.
- **PII and tenant isolation.** Every email is redacted before any model; emails with personal data never reach the
  third-party API (0 of 327); the local model listens on loopback only. **Roadmap:** per-property queues and keys.
- **10K → 1M emails a day.** The API arm scales by batching (half price for non-urgent work); what breaks first is
  the per-minute rate limit on real-time calls, fixed by sending everything non-urgent to batch. A local lane would
  need a pool of CPU workers behind a queue. **Roadmap.**
- **Monitoring and alerting.** Built: spend caps, a ledger of every call, and the Explorer's checked figures.
  **Roadmap:** sample review of labels, drift checks on new phrasing (the failure this stage found), and an alert
  when urgent emails are labelled normal.
- **Failure modes and rollback.** The safety rule runs first and only adds catches. If the API fails, unsure emails
  go to a person. Settings are frozen by hash, so a rollback is a known earlier commit. The measured gap: a confident
  wrong answer passes every threshold, so a second, independent safety check is needed (**Roadmap**).

## Run locally

Windows (PowerShell), Python 3.12:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

The Results Explorer (no key, no model):

```powershell
.venv\Scripts\pip install -r explorer/requirements.txt
.venv\Scripts\python -m streamlit run explorer/streamlit_app.py
```

macOS or Linux: the same commands with `python3.12 -m venv .venv` and `.venv/bin/`. Docker (the Explorer only):

```powershell
docker build -t s19-explorer .
docker run --rm -p 18519:8501 s19-explorer
```

Then open http://localhost:18519. The training, the local model (`requirements-local.txt`, CPU torch) and the API
runs need downloads, a GPU session and a key; the commands are in the verification log.

## Limitations and roadmap

- The training, validation and held-out data are synthetic and generated here; the transfer set is 58 emails.
- The API arm was not run on the transfer set (its personal data is not span-labelled for redaction).
- M6 latency is provisional (shared laptop) and cannot be re-measured, because the held-out set is scored once.
- **Next:** train on more varied, real-style phrasing and test on a new sealed set; a safety check that does not rely
  on model confidence; re-run the personal-data lane on a span-labelled transfer set.

## Skills demonstrated

| Forward-deployed skill | Where it shows |
|---|---|
| Honest evaluation | Pre-registered marks, a sealed held-out set scored once, two FAIL marks reported as measured |
| Finding the real failure | The overfitting and the 0.9997-confidence safety miss, found by the held-out design |
| Cost and unit economics | Cost per 1,000 from measured tokens, three host scenarios, break-even volumes, batch vs real time |
| Privacy by design | Redaction, a personal-data lane that never uses the API, loopback-only local model |
| Small-model engineering | LoRA on a rented GPU with automatic teardown and proof, 4-bit GGUF on a CPU, constrained decoding |
| Safe operations | Spend caps, freeze by hash, answer-file hashes, a strict pre-commit hook, teardown proof |

## Configuration

| Setting | What it does | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | The API arm's key, in `.env` only (set with `scripts/set_env_secret.ps1`) | not set: the API arm refuses to run |
| `S19_API_CAP_USD` | The script's spend cap, checked before every call | $0.50 |
| `RUNPOD_API_KEY` | The GPU session (training only), in `.env` only | not set |

Check them without printing values: `python scripts/key_status.py`.

## Commands

| Command | What it does |
|---|---|
| `python -m pytest` | All tests (no network, no key) |
| `python scripts/check_pins.py` | The pre-registration and amendments still match their pinned hashes |
| `python scripts/score_verified.py` | Score the held-out set, after checking every answer file against its hash (needs the private store) |
| `python scripts/score_m7.py` | Mark M7 (batch) |
| `python scripts/key_status.py` | Which keys are set, names only |
| `python scripts/overnight.py --check` | The laptop runner's preflight and plan; starts nothing |
| `python -m streamlit run explorer/streamlit_app.py` | The Results Explorer |

From the repository root, `python scripts/<name>.py` works as is. Three scripts are frozen by hash
(`results/frozen.json`) and cannot change after the freeze, so they still need the path set first:

```powershell
$env:PYTHONPATH = "src;."
python scripts/freeze.py --check
```

The same goes for `scripts/run_arm.py` and `scripts/score_final.py`. To score the held-out set, use
`scripts/score_verified.py`, which needs nothing set.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 's19'` from `freeze.py`, `run_arm.py` or `score_final.py` | Set `$env:PYTHONPATH = "src;."` first (these three are frozen) |
| `score_verified.py` says REFUSED | The private answer store is missing or a file changed; the public snapshot has hashes only, by design |
| The Explorer render test is skipped | Streamlit is not installed; `pip install -r explorer/requirements.txt` |
| `overnight.py` says REFUSED: not on mains | The laptop runner only runs on mains power |

## Testing and quality

pytest with a coverage gate (85%), ruff, pip-audit, gitleaks, lychee and a check that the pinned files still match
their hashes, all in CI. Tests never touch the network. Guards are tested with planted bugs: the held-out guard, the
answer-file hashes, every Explorer figure's source, and the export's secret scan.

## Security and privacy

[SECURITY.md](SECURITY.md): the threat model and the OWASP Top 10 for LLM Applications mapping.

## Documentation

| Document | What it holds |
|---|---|
| [docs/preregistration.md](docs/preregistration.md) | The marks and the decision rule, pinned before training; amendments 001 to 005 beside it |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Routing, arms, components, scaling path |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Every decision, with the reason |
| [docs/verification-log.md](docs/verification-log.md) | Every step, with what was checked |
| [docs/audit.md](docs/audit.md) and [docs/plan.md](docs/plan.md) | The baselines reused and the plan |
| [docs/licenses.md](docs/licenses.md) | Model and dataset licenses |
| [docs/data-card.md](docs/data-card.md) and [docs/labelling-guide.md](docs/labelling-guide.md) | The synthetic data and its labels |
| [docs/VIDEO_SCRIPT.md](docs/VIDEO_SCRIPT.md) | The demo video script |

## Reused baselines (recorded, not re-run)

| From | Measure | Value |
|---|---|---|
| Stage 12 live gate, Claude Haiku 5.5 | Accuracy, 330 short messages × 3 runs (5 labels) | 957/990 = 96.7% |
| Stage 12 live gate, Claude Haiku 5.5 | Cost per 1,000 requests (measured tokens) | $0.019 |
| Stage 12 mechanics run, Claude Haiku 5.5 | p50 / p95, one call at a time | 658 / 1,605 ms |
| Stage 11, arm A (API drafting) | Cost per case | $0.00177 |
| Stage 11, arm C (self-hosted 8B on a rented GPU) | Dev result; cost against the API | FAIL (85% against a 90% rule); 12× to 1,407× the API per case (projection) |

## Author

Vamsi Alla · [vamsialla.com](https://vamsialla.com) · [LinkedIn](https://www.linkedin.com/in/vamsi-alla/) ·
[GitHub](https://github.com/vamsialladev)

## License

MIT, Vamsi Alla. Open-model licenses: [docs/licenses.md](docs/licenses.md).
