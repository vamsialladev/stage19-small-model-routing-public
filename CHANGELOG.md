# Changelog

All notable changes. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions: semantic
versioning.

## [Unreleased]

### Added

- `docs/pending-integration/INTEGRATION_ITEMS.md`: the owner's finishing list, item by item. The Stage 17 gateway
  switch is recorded as not applicable (Stage 19 never used a gateway). Verification-log row 51: numbers checked (none
  changed), gitleaks clean on the full history of both repositories and the site.
- README "Try it live" link to the deployed Results Explorer
  (https://stage19-small-model-routing-explorer.streamlit.app/). The Links job also checks each `*.streamlit.app`
  link at the app's status API (200 while it exists and is public, 404 once deleted or private), since Community
  Cloud sends anonymous checkers to a sign-in page.
- Latency re-run on a free machine (`overnight.py --plan latency --machine-free`, new run names `lat-*-free`); the
  Explorer's latency figures now come from it (verification-log row 48). The shared-laptop records stay.
- Repository docs to the portfolio standard: README, `docs/DECISIONS.md`, `docs/ARCHITECTURE.md`, `SECURITY.md`
  (threat model and OWASP Top 10 for LLM Applications mapping; it had pointed to a file that did not exist), an
  Explorer `Dockerfile` and `.dockerignore` (keeps out the private held-out store), and a CI job that builds the
  image and checks it starts.
- Publishing pieces, private (nothing public yet): the Results Explorer (`explorer/streamlit_app.py`,
  `explorer/figures.toml`, `src/s19/explorer.py`; every figure checked against its verification-log row and stored
  file), `scripts/export_public.py` (public snapshot: hashes only for the held-out set and answers),
  `docs/case-study-draft.md`, `docs/VIDEO_SCRIPT.md`, `docs/PUBLIC_SNAPSHOT_PLAN.md`. README status updated to the
  scored results.
- Amendment 004 (pinned): the small arm, the freeze, and how the held-out and transfer sets are scored.
  `scripts/freeze.py` chooses on validation and writes `results/threshold.json` and `results/frozen.json`
  (`--check` recomputes every hash; CI checks the code hashes). Every held-out run refuses to start unless the check
  passes. `scripts/score_final.py` reports every registered mark as PASS, FAIL or NOT MEASURED, plus the
  overfitting table. `overnight.py --plan final` runs the held-out and transfer sets once, in its own state folder.
- Private store `vamsialladev/stage19-heldout` for B0, B5 and C's held-out answers; `results/answers.sha256` and
  `scripts/score_verified.py` (every answer file is checked before scoring). Amendment 005 (pinned) and
  `scripts/score_m7.py` for mark M7 (batch).
- M7 (batch) measured by amendment 005: `results/final/m7-report.md` (PASS), batch answers in
  `results/runs/heldout-batch/`.
- Final results (held-out and transfer, scored once on the frozen settings): `results/final/heldout-report.md`,
  `results/final/transfer-report.md`, every arm's answers in `results/runs/`, the claim log and the API ledger.

- Audit of the Stage 11 and 12 baselines, plan, pre-registration 001 (pinned by SHA-256 and checked in CI),
  license record, STATUS.md.
- CI: lint, format, pin check, tests with a coverage gate, dependency audit, gitleaks, offline link check.
- Synthetic guest-email data: labelling guide, seeded generator with two phrase banks, splits (2,000 / 500 / 600
  sealed), transfer set from Stage 2 (58 emails, hand-labelled), data card, amendment 001.
- Scoring and routing: metrics with intervals, safety keyword rule, personal-data detector, cascade, threshold
  tuner (validation only), batch planner, cost model with scenarios, amendment 002.
- Arms: shared prompts; the API arm (real time and Message Batches, spend cap, ledger); the small-model arms with
  constrained decoding and a confidence score (transformers and llama.cpp backends); LoRA training; GGUF build;
  held-out guard; `run_arm.py`, `train_c.py`, `make_gguf.py`, `key_status.py`, `env_set_key.ps1`.
- Redaction before any model, the same for every arm (amendment 003); the API arm refuses unredacted input.
- Overnight laptop run (`scripts/overnight.py`): preflight (mains power, CPU ≤ 25%, disk, download hashes),
  keep-awake, steps in the owner's order, resume, progress log; `bench_latency.py`; `extract_llama.py`.
- B5 shared-prefix cache (`HFBackend.set_prefix`, `--no-prefix-cache`), tested to give identical answers.
- Training checkpoints every 25 minutes with exact resume; training stops itself on battery.
- `.claude/hooks/shell_guard.py`: blocks sed, awk and heredocs in shell commands.
- Download record (`data/downloads.json`) and `scripts/verify_downloads.py`; request for the remaining PyPI
  packages (`docs/pypi-request.md`).
- First API results: smoke test and arm A on the 500 validation emails (`results/runs/`, spend ledger).
- The 25 PyPI files for the local model, verified and recorded; licenses recorded.
- GPU retrain tooling, copied from Stage 15 (`docs/gpu-plan.md`, owner approval 2026-12-10): `src/s19/pod/`
  (runpod checks and `runpodctl` wrapper, the in-pod wrapper and file server, httpx2 client, preflight, GPU ledger
  capped at $0.69), `scripts/pod.py` (watchdog before create, in-pod deadline, `up` pushes a `git archive` of a
  commit on main, reachability gate, logs every 5 min, adapter fetched and SHA-256-checked before teardown,
  teardown proof), `scripts/pod_job.py` (pinned model download with size and SHA-256 check, deterministic GPU
  training, adapter pack), `requirements-pod.txt` (hash-pinned), `get_runpodctl.py`, `set_env_secret.ps1`,
  `make_tiny_model.py`, `pod_image_check.sh`.
- `train_c.py`: `--device`, `--deterministic`, `--no-merge`, `--no-checkpoint`, `--record-dir`, `--log-path`
  (laptop defaults unchanged); `train_lora` follows the model's device.
- $0 rehearsal: 45 session tests on a fake `runpodctl` and an in-process fake pod; 5 real-process rehearsal tests
  (the real wrapper, server and job on 127.0.0.1, ubuntu CI); CI workflow `pod-image.yml` (pinned image, install
  line, `pip check`, 2 training steps on CPU).
- Pod: `kernels` 0.19.1 (Linux cp312 wheel, from PyPI, size and SHA-256 verified) and `tomlkit` 0.15.3 in
  `requirements-pod.txt`. The first image check found that transformers 5.26.0 will not load a model without them.
  `scripts/pip_check_gate.py` and `data/pod-pip-check-baseline.txt`: the pod accepts only the image's pinned
  `pip check` conflicts, and a planted new conflict fails in both the tests and the image check.

### Changed

- Overnight step 3 uses the adapter trained on the GPU pod (`scripts/use_gpu_adapter.py`: SHA-256 checked,
  unpacked as `adapters/c`, merged into `models/c-merged`) instead of laptop training.
- Overnight on battery: waits or suspends the running command, resumes on mains, and stops after more than
  10 minutes on battery; a latency run restarts from the beginning instead of pausing.

- The transformers session uses `cache` (the `past_key_values` argument is deprecated in transformers 5.x).
- API spend cap $0.50 (owner decision), enforced in code.

### Fixed

- Scripts run as `python scripts/<name>.py` without `PYTHONPATH` (owner report: `key_status.py` failed with
  "No module named 's19'"). Eight scripts set their own path; the three frozen ones (`freeze.py`, `run_arm.py`,
  `score_final.py`) cannot change after the freeze, and the README gives their command.
  `tests/test_script_paths.py` checks every script and runs `key_status.py` from outside the repository.
- Overnight runner: latency records are labelled "provisional (shared laptop)" unless the run is started with
  `--machine-free`. The label "machine is free (owner)" had been hard-coded. The three 2026-12-12 records are
  corrected, with the original text in `conditions_corrected`.

- GGUF build: llama.cpp b13006's converter imported `sentencepiece` before checking for `tokenizer.model`, so
  Qwen3 failed with ModuleNotFoundError. A stand-in `sentencepiece` on the converter's path (`scripts/gguf_shim/`)
  lets it reach its BPE fallback; using the stand-in raises.

- `pod.py down` no longer tears down a pod whose results archive is not on the laptop. It fetches the archive
  itself and refuses (exit 17) if it still cannot. `--force` and the watchdog fetch first, then tear down. The GPU
  session c-gpu-1 (2026-12-11) lost its per-step training log this way; its adapter was kept.

- CI: pip-audit failed on the runner's preinstalled setuptools; pip and setuptools are upgraded first.
- Generator: the personal-data tag now comes from what was written (3 emails were tagged wrongly in the first
  build; rebuilt and re-sealed before any model run).
