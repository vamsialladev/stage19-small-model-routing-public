# Public snapshot plan (approved 2026-12-12; not yet done)

> Simulated client and synthetic data. The owner approved publishing on 2026-12-12, after the latency re-run on a
> free machine. Nothing is public yet. This plan says what would become public, what stays private, and the checks
> that must pass first. It costs $0: no model call, no key. Pattern from Stages 17 and 18.

## What "public snapshot" means here

A separate public repository, `stage19-small-model-routing-public`, made through one pull request from
`python scripts/export_public.py --out <empty folder>`: one commit, no history. This repository stays private.

| Item | Public? | How it appears |
|---|---|---|
| Code, tests, CI, docs, training and validation data, the transfer set | Yes | As committed |
| Held-out emails (600, sealed 2026-12-07) | **No** | SHA-256 only: `data/sealed.sha256` |
| Per-email held-out answers (every arm, the batch run) | **No** | SHA-256 only: `results/answers.sha256`; B0, B5 and C's are in the private store `stage19-heldout`, the rest stay in this private repository |
| Held-out and transfer scores | Yes | `results/final/*-report.md` and `.json` (aggregates) |
| Transfer-set answers | Yes | `results/runs/transfer*/` (the transfer emails are already public in this repository) |
| API ledger | Yes, without held-out email IDs | Amounts and token counts per call |
| Pinned and frozen files | Yes, byte for byte | `scripts/check_pins.py` and `scripts/freeze.py --check --code-only` pass in the snapshot (tested) |
| `STATUS.md` (working notes) | **No** | Left out |
| `.env`, models, adapters, GGUF files, `tools/` | **No** | Git-ignored; never committed |

## Checks before the export PR is merged

All $0. Each one's output goes in the export PR.

1. `python scripts/export_public.py --out <empty folder>` finishes: its scan finds no secret, local path, personal
   email, held-out email ID or link to this private repository (tests: `tests/test_export_public.py`).
2. gitleaks over the exported folder (the pinned image the hooks use).
3. In the exported folder: `python -m pytest` and `python scripts/check_pins.py` pass. The held-out scorer
   (`scripts/score_verified.py`) refuses there by design: the per-email held-out answers are not in the snapshot.
4. `s19.explorer.problems()` and `snapshot_problems()` are empty (in the tests).
5. A search of the exported folder for every held-out email ID returns nothing.

## Before the export (still to do)

- The latency re-run with `--machine-free` (owner's "machine is free"); the Explorer's latency figures and the
  video script updated from its records.
- `README.md` to the portfolio standard; `docs/DECISIONS.md` (the decisions now in `STATUS.md`, which the snapshot
  leaves out) and `docs/ARCHITECTURE.md` (Mermaid).
- The owner's deploy settings for the Results Explorer (Streamlit Community Cloud, from the public repository; main
  file `explorer/streamlit_app.py`; no secrets).
