# Decisions

Simulated client engagement, synthetic data. The decisions that shaped the result come first, in full (context,
decision, trade-off, result). After them is every numbered decision from the working notes, in order. The working
notes (`STATUS.md`) stay in the private repository.

## The decisions that shaped the result

### A. Pre-register everything, seal the held-out set, score it once

- **Context.** A small fine-tuned model can look perfect on emails that resemble its training data. A comparison
  tuned after seeing the test set proves nothing.
- **Decision.** Seven pass marks (M1 to M7) and a decision rule were written and pinned by SHA-256 before any
  training (`docs/preregistration.md`, `prereg.sha256`). The 600 held-out emails were sealed by hash. Every setting
  was frozen on validation (`results/frozen.json`) before the held-out set was opened, and a guard in code allows one
  scoring per arm (three for the API arm).
- **Trade-off.** Nothing can be fixed after the result is known. Two marks failed and stay failed.
- **Result.** The held-out set caught what validation could not: the fine-tuned model overfit (decision 31 and the
  overfitting table).

### B. Two phrase banks and a transfer set

- **Context.** The synthetic generator writes emails from phrase templates. Training and validation both come from
  phrase bank A.
- **Decision.** Half the held-out set uses bank B (phrasing the model never saw). A separate transfer set of 58
  real-style emails from Stage 2 tests the model on a different writer.
- **Trade-off.** More data to build and label. The transfer set is small, and the API arm was not run on it, because
  its personal data is not span-labelled for redaction.
- **Result.** C scored 100% on bank A, 80.0% on bank B and 46.6% on the transfer set.

### C. Personal data never goes to the third-party API

- **Context.** Redaction lowers the risk but does not remove it.
- **Decision.** An email with personal data is answered by the local model or by a person, never by the API, even
  when the local model is unsure (decision 4; mark M5).
- **Trade-off.** Unsure personal-data emails cost staff time instead of an API call.
- **Result.** 0 of 327 personal-data emails reached the API (M5 PASS). On real-style email the personal-data lane
  failed its accuracy mark (transfer M3 FAIL, 20/48), so it is not ready.

### D. The threshold rule chose "never escalate", and that was kept

- **Context.** The cascade sends an email to the API when the local model's confidence is below a threshold, chosen
  on validation by a registered rule.
- **Decision.** The rule chose 0.0, because the small model was almost always right on validation. It was frozen as
  chosen (decision 33).
- **Trade-off.** Choosing a higher threshold after seeing the held-out set would have looked better but would have
  broken the pre-registration.
- **Result.** The cascade was 3.5 points below API-only (M1 FAIL). On real-style email the small model missed a safety
  emergency at a confidence of 0.9997, which no threshold would have escalated.

### E. The pre-commit hook stays strict; held-out answers live in a private store

- **Context.** The repository's hook blocks any `sealed/` or `heldout/` path. The per-email held-out answers had to
  be kept somewhere for scoring.
- **Decision.** Owner decision: do not loosen the hook. The answer files live in a separate private repository. This
  repository commits only their SHA-256 hashes (`results/answers.sha256`), and the scorer refuses a changed byte
  (decisions 35 and 36).
- **Trade-off.** One more repository to keep. The public snapshot cannot re-score the held-out set by design.
- **Result.** Re-scoring through the verified front door gives the committed reports, byte for byte (ignoring line
  endings). A planted change is caught.

### F. Latency is provisional until measured on a free machine

- **Context.** Other stages share the laptop. A timing taken while another job runs is not a fair number.
- **Decision.** Every latency record says "provisional (shared laptop)" unless the run was started with
  `--machine-free` after the owner said "machine is free" (decision 32). A latency run restarts on battery instead of
  pausing (decision 28).
- **Trade-off.** One extra run. M6, measured inside the held-out runs, stays provisional because the held-out set is
  never run again.
- **Result.** Re-run on a free machine on 12 December (verification-log row 48): D p50 313 ms, p95 449 ms per email.
  The free-machine runs were 7% to 17% slower than the shared-laptop ones, and I did not find why; both sets are kept
  as measured, and the published figures are the free-machine ones.

## Every numbered decision

| # | Decision | Why |
|---|---|---|
| 1 | Small model Qwen3-0.6B on CPU; Qwen3-1.7B fallback | Stage 11 showed a GPU host never pays off; a classifier this size runs on a CPU box |
| 2 | Constrained decoding for the local model | Always a valid label, and a confidence score for the cascade |
| 3 | Two phrase banks; held-out half from bank B | Tests unseen phrasing, so the fine-tuned model cannot win by memorising templates |
| 4 | Personal-data emails never go to the API, even when the small model is unsure: they go to a person | The brief says never the third-party API; redaction is not that |
| 5 | Batch targets the non-urgent API escalations, after a real-time local pass | Urgency must be known before work can wait; the local pass is cheap and fast |
| 6 | The small model may answer any of the 33 intent × urgency pairs, not just the 24 the guide uses | Same answer space as the API's JSON schema; giving only one arm the hint would bias the comparison |
| 7 | LoRA batch size 8 and a 5% linear warm-up (not pre-registered) | The pre-registration fixed rank, alpha, dropout, learning rate, epochs and length but not these; picked for CPU memory before any run, recorded here |
| 8 | Held-out guard in code: needs `results/frozen.json`, checks the seal first, one scoring per arm (three for the API), logged | Makes "scored once" something the code enforces, not a promise |
| 9 | The llama.cpp client only talks to `http://127.0.0.1` / `localhost` on port 19080; a needed token outside the server's top 100 counts as near-impossible | Personal data must stay on the machine; the floor is reported if it ever decides an answer |
| 10 | API spend cap checked before each request against a pessimistic estimate (2 characters per token); batches reserve their worst case until collected | The script stops itself before the cap; the console limit is the hard stop behind it |
| 11 | Downloaded only the files the owner named; asked about the 25 PyPI dependencies instead of reading "torch" broadly | The approval said "no other downloads" |
| 12 | Redaction replaces every occurrence on word boundaries, but the final leak check is a plain substring match | The final check should be the strictest; a test showed word boundaries let a span inside a longer word pass |
| 13 | Address misses reported as "partial" (street found, town missed) separately from full misses | For routing (M5) a partial find still keeps the email local; for redaction the town would have leaked without the fail-closed step |
| 14 | Arm A's prompt is not tuned on its validation errors | The pre-registration fixes A's settings; validation tunes only the threshold and the small-arm choice |
| 15 | ~~No full-suite local run for a records-only PR~~ Withdrawn: a test counted the download record and would have failed CI | A records change can still break a test, so the full suite runs locally before every push |
| 16 | B5's 5 examples are computed once and copied for each email, checked token by token; a prompt that does not start with them is computed in full and counted | Saves about 37 of B5's 41 estimated minutes; the token check means a tokenizer boundary can never give a wrong answer, only a slower one |
| 17 | Checkpoints every 25 minutes (the flag refuses above 30) | A save happens after the step that passes the interval, so 25 min keeps the real gap under 30 |
| 18 | The overnight run never calls the API (tested) and does not run the cascade | Cascade tuning needs B/C/D's validation predictions first, and any API spend past the cap needs the owner |
| 19 | The pod tooling is a copy of Stage 15's with the job cut to one task (`train`) | Stage 15 proved the pod-scoped self-delete; Stage 19 has one job and one approved GPU |
| 20 | The laptop's pod client is `httpx2`, already installed by the Anthropic SDK | No new download; same honest User-Agent |
| 21 | `code_archive` runs `git -c core.autocrlf=false archive` | Windows git gave CRLF files in a test; the pod must get the commit byte for byte |
| 22 | The wrapper starts nothing once the server has stopped the job | A deadline during setup would otherwise let the job start after the stop |
| 23 | `pod_job.py` writes UTC times with `time.gmtime()` | Stage 15's copy wrote local time with a "Z" |
| 24 | In-pod stop 5 min before the deadline and 2 min fetch wait; container disk 40 GB | A 1 h session with minutes of training; both inside the margin before the laptop watchdog |
| 25 | The pip-check baseline holds 6 lines: the image's 5 conflicts plus vllm's transformers range | That line follows from keeping transformers 5.26.0; the job never imports vllm. Every other line fails |
| 26 | `pod.py down` fetches the results itself, then refuses (pod kept) if the fetch still fails; `--force` and the watchdog fetch first, then tear down regardless | After the first session lost its training log. The watchdog's lead keeps its delete by the deadline, so the worst case stays $0.69 |
| 27 | The laptop uses the GPU adapter through `scripts/use_gpu_adapter.py`: hash checked, unpacked, merged on CPU for D | The training already exists, checked by hash; nothing is overwritten |
| 28 | On battery: wait or suspend, resume on mains, kill after more than 10 min in one stretch. Latency runs restart instead of pausing | A pause inside a timed request would corrupt latency |
| 29 | The second GPU session uses `--max-hours 0.9`, not 1 | After the first session, a 1 h worst case no longer fit the $0.69 GPU cap |
| 30 | The GGUF build uses a stand-in `sentencepiece` on the converter's path only | llama.cpp imports it before checking for `tokenizer.model`, which Qwen3 lacks; the stand-in raises if ever used |
| 31 | C's 100% on validation is reported with the overlap finding; C is not run on the transfer set or held-out to check it | Both are pre-registered test sets, scored once after the freeze; peeking would spoil them |
| 32 | Latency records say "provisional (shared laptop)" unless the run was started with `--machine-free` | A hard-coded label once claimed an owner statement never made for that run; the records were corrected, with the original text kept |
| 33 | Amendment 004: the small arm is D (Q4_K_M) by a rule that repeats M4; threshold 0.0 by the registered rule; three API runs on held-out; no API run on the transfer set | Every choice made on validation and pinned before the first held-out claim |
| 34 | A held-out claim may be retaken by the same run only if that run wrote nothing | An unfinished claim revealed nothing; a run that wrote anything is never claimed again (test) |
| 35 | The private answer store is cloned into `results/runs/heldout/` itself (git-ignored) | The held-out guard and the frozen scorer read that exact path |
| 36 | The hash check lives in new front doors (`scripts/score_verified.py`, `scripts/score_m7.py`); `score_final.py` stays as frozen | Editing a frozen file would break the frozen-settings check; the record covers all held-out and transfer answer files and is append-only |
| 37 | M7 (amendment 005): one batch run of the 600 held-out emails; the workload is the routing the decision rule recommends | The frozen cascade sends nothing to the API, so its workload would be empty and M7 would say nothing |
| 38 | Hard stop for the batch run: the cap set to the ledger total + $0.08 for that run only | The cap is checked against the batch's pessimistic reservation before anything is sent |
| 39 | Every Explorer figure names its verification-log row (quoted word for word) and a stored file and key, checked by code | A figure typed by hand could drift from its record; planted errors are caught by tests |
| 40 | The public export leaves out every per-email held-out answer file and the working notes, strips held-out IDs from the API ledger, and keeps pinned, frozen and hashed files byte for byte | No held-out text, hashes only; the snapshot still passes its pin and freeze checks |
| 41 | The test network guard allows loopback only for tests marked `loopback` | Windows asyncio builds its self-pipe from a loopback socket pair; every other test still fails on any connection |
| 42 | Scripts put the repository on their own path; the three frozen scripts keep the documented `PYTHONPATH` command | The owner hit "No module named 's19'"; frozen files cannot change after the freeze |
| 43 | The free-machine latency re-run uses new run names (`lat-*-free`) and its own state folder | The provisional records stay beside the new ones, as the owner asked |
