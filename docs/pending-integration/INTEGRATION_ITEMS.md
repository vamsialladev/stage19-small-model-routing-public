# Integration items (for the owner and the integration session)

> Stage 19, small model, fine-tuning, routing and batch. Simulated client engagement, synthetic data. Checked against
> the owner's finishing list on 2026-12-13. Each item says what was done, or why it does not apply.

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Re-run the provisional CPU/laptop latency with nothing else running | Done 2026-12-12 with `--machine-free`: D (4-bit) p50 313 / p95 449 ms, C 1,625 / 2,052 ms, D-Q8 552 / 804 ms. The shared-laptop figures stay in the log. **M6 stays provisional** (owner, 2026-12-13): it was timed during the held-out runs, and the pre-registration forbids re-running that set, so no other number replaces it | Verification-log rows 42 and 48; `results/latency/lat-*-free.json` |
| 2 | Switch from the Stage 12 gateway copy to the Stage 17 gateway, re-run the evals through it, compare routing cost | **Not applicable** (owner, 2026-12-13). Stage 19 calls the API through a frozen file (`src/s19/arms/api.py`) and never used the Stage 12 gateway; Stage 12 appears only as the audit's API baseline. Switching would need a new key, new spend and a second scoring of the held-out set, which the pre-registration forbids | `results/frozen.json`; `docs/audit.md`; verification-log row 51 |
| 3 | Case study, results table, "Hard calls" and video script match the final numbers | Done 2026-12-13. No figure changed. Added: a "Hard calls" section from decisions 31, 14, 37, 32 and 43; the M6 line; the second training session (byte-identical weights); the hosted Explorer URL in the video script | Site PR vamsialladev.github.io#69; verification-log row 51 |
| 4 | GPU/pod teardown proof and key retirement | Done. Last proof 2026-12-12 20:50:57 UTC: 0 pods, 0 network volumes. Both Stage 19 keys deleted in their consoles and removed from `.env`; `key_status.py` shows them missing | `results/gpu/teardown-proof.jsonl`; verification-log rows 36, 39 and 47 |
| 5 | Publish only if every check passes | Done. Gitleaks on the full history: private repo 37 commits, public repo 7, site 169 with text changes (9 more change only binary files or nothing), no leaks. Public repo public; case study live with "Builds on stage 11 / stage 12" and "Next: stage 20"; the Stage 11 page links to Stage 19 | Verification-log row 51 |
