# GPU plan: retrain arm C on one RunPod L4 (Stage 19, Part 6)

> Simulated client engagement, synthetic data. Written 2026-12-10 after the third mains loss ended laptop training
> (verification row 31). Owner decision 2026-12-10: retrain all 500 steps on a GPU; keep the CPU checkpoint
> (step 323) and the three mains-loss events in the record. Nothing here is spent until the owner approves.

## Approval checklist

| # | Question | Recommended |
|---|---|---|
| 1 | One L4 Secure Cloud session, at most 1 h and at most $0.69 (the cap you proposed)? | Yes |
| 2 | Stage 15's pinned image (`vllm/vllm-openai@sha256:20fdb089…`, torch 2.14.0+cu130, transformers 5.22.2), with transformers 5.26.0, peft 0.22.0 and accelerate 1.16.0 installed in the pod from PyPI with `--require-hashes`, using the SHA-256 already in `data/downloads.json`? | Yes: same library versions as the laptop runs; torch stays 2.14 (recorded) |
| 3 | The pod downloads Qwen3-0.6B from the official Qwen Hugging Face repo at the pinned revision `c1899de`, and refuses to train unless every file's size and SHA-256 match `data/downloads.json`? | Yes: same files, same source; pushing 1.5 GB from the laptop is slower and less reliable |
| 4 | The code reaches the pod as a `git archive` of one commit on `main`, pushed over the token-protected port (this repo stays private; no GitHub token in the pod)? | Yes |
| 5 | A $0 CI job that pulls the pinned image and checks the pod's install and 2 tiny training steps on CPU before any real pod? | Yes: it is the only way to test the in-pod install for $0 |

## What runs on the GPU, and what does not

- **On the pod:** only the arm C training: the same settings (`src/s19/train.py`: LoRA, lr 2e-4, 2 epochs,
  sequence 384, answer-only loss, seed 19), the same 2,000 redacted training emails (amendment 003), fp32, all 500
  steps from step 0. Deterministic mode (`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
  TF32 off), so a re-run on an L4 gives the same adapter.
- **Not on the pod:** C on the 500 validation emails, the 4-bit build + arm D, and the latency tests. They stay on
  the laptop, the deployment target, and start only after the owner confirms the charger is fixed.
- **Kept in the record:** the CPU checkpoint at step 323 (`adapters/c-train/checkpoint.pt`, git-ignored, not
  deleted) and the three mains-loss events (verification row 31). A GPU run does not continue a CPU checkpoint:
  the numbers would differ slightly, so all 500 steps run on the GPU.

## Tooling: copied from Stage 15, not rewritten

Copied (renamed `s15` → `s19`, names prefixed `s19-`): `src/s15/pod/{runpod,http,job,steps,preflight}.py`,
`scripts/pod.py`, `scripts/pod_job.py`, `scripts/get_runpodctl.py` (pinned `runpodctl` v3.1.1, SHA-256 checked),
`scripts/set_env_secret.ps1`, and their tests. The proven safeguards come with them:

| Safeguard | From Stage 15 |
|---|---|
| Laptop watchdog started **before** the pod is created; it deletes the pod at the deadline | ADR 0009, probe-2 |
| In-pod deadline 5 min before the watchdog's: the pod deletes itself | ADR 0015; worked live (probe-2, session 3) |
| Reachability gate: no work is counted until the pod answers through RunPod's proxy | probe-3 fix (`httpx` client) |
| Logs saved every few minutes while waiting, not only at the end | after session 3 lost its logs |
| Adapter fetched and its SHA-256 checked **before** teardown | sessions 1, 2a, 2b |
| Teardown proof: 0 pods, 0 network volumes | every session |
| Keep-awake on the laptop for the whole session; warning on battery | after session 3 (laptop slept) |
| `up` pushes every input itself and refuses to wait for an input it did not push | after `m4s3r` (inputs never pushed) |
| Spend ledger: refuses to create a pod whose worst case passes the cap | `s15.ledger` |

Changed for Stage 19 (small): the job installs pinned wheels instead of cloning a public repo; it trains instead of
serving; `train_c.py` gets `--device cuda` and the deterministic settings; the cap is Stage 19's ($0.69 GPU).

## $0 rehearsal before any real pod

1. **Fake-pod rehearsal of the full flow.** Built as tests, not a `pod.py rehearse` command (as first written
   here), so CI runs it on every change:
   - `tests/test_pod_rehearsal.py` (ubuntu CI; needs bash and pkill): the fake `runpodctl` starts the real pod
     entrypoint, wrapper and file server as local processes on 127.0.0.1 (ports 19081-19085); the real `pod.py`
     pushes the real code archive; the pod runs the real install line and the real job on the tiny model on CPU;
     the adapter is fetched and its SHA-256 checked; down; proof 0/0. Failure paths: in-pod deadline, pod
     unreachable, code never arrives, code that does not match. Each must end with the fake pod's processes killed.
   - `tests/test_pod_session.py` (every platform): 45 tests on the fake clock, including watchdog-before-create
     and the whole flow end to end on an in-process fake pod.
2. **Image check in CI** (approval item 5): pull the pinned image, run the job's install step with
   `--require-hashes`, import, and train 2 steps of the tiny model on CPU.
3. Full local suite, CI green, merged; then `pod.py preflight` (names only: key set, token set, `runpodctl` hash).

## Estimate (L4 Secure Cloud, $0.69/h listed in Stage 15; re-checked by `preflight` before create)

Training compute: `466,288 padded tokens × 2.4 GFLOP a token (4 × 0.60 B parameters) = 1.12 PFLOP`.

Speed: Stage 15 measured Qwen3-4B LoRA in bf16 on an L4 at 814 tokens/s, `814 × 4 × 4.0 B = 13 TFLOP/s` effective.
A 0.6 B model in fp32 uses the GPU less well: assumed **5 TFLOP/s** (range 1.5–8).

| Part | Formula / source | Minutes |
|---|---|---|
| Create → booted | Stage 15: 26–450 s | 0.5–7.5 |
| Reachable through the proxy | Stage 15: 6–22 s after boot | 0.5 |
| Push code archive, pip install (5 pinned wheels: + kernels, tomlkit, approved 2026-12-10) | Stage 15 setup ≤ 31 s | 1 |
| Model download 1.5 GB + hash check | at 25–100 MB/s | 0.5–1 |
| Training, 500 steps | `1.12 PFLOP / 5 TFLOP/s = 224 s` (8 → 2.3 min; 1.5 → 12.4 min) | **3.7** (2.3–12.4) |
| Save, fetch the adapter (about 40 MB), SHA-256 | | 1 |
| Teardown and proof | Stage 15 | 1 |
| **Total** | | **about 10 min expected, 8–25 min** |

| Case | Hours × $0.69 | Cost |
|---|---|---|
| Expected | 0.17 h (10 min) | **$0.12** |
| Slow (25 min) | 0.42 h | $0.29 |
| In-pod deadline (55 min) | 0.92 h | $0.63 |
| Worst case: watchdog deadline (60 min), the cap | 1.0 h | **$0.69** |

Container disk only, no volume (Stage 15's storage line was $0.043 for a whole day). If the price `preflight`
reads is above $0.69/h, it stops and asks. After the session, RunPod's Billing Explorer is the record.

Spend after the session: worst case $0.0852 API + $0.69 GPU = $0.7752 of the $10 stage cap.

## Risks

| Risk | Guard |
|---|---|
| The pinned wheels do not install on the image | CI image check (item 5) before any pod; it caught `kernels` missing (2026-12-10, fixed). The pod stops before the job on any `pip check` conflict outside `data/pod-pip-check-baseline.txt` |
| Hugging Face download fails or a file differs | the job refuses to train; about $0.02 lost |
| The laptop loses mains during the session | keep-awake holds on battery (1 h is well inside the battery); the watchdog and the in-pod deadline still end the pod |
| The laptop sleeps or shuts down | the in-pod deadline deletes the pod at 55 min (Stage 15 session 3: billed to the deadline, not beyond) |
| Proxy returns 403 | Stage 15's `httpx` client; the reachability gate stops the session early |
| A GPU adapter scores differently from what a CPU run would have | recorded as a decision; C's score is what it is |

## The RunPod key (owner)

1. Open `https://console.runpod.io/user/credentials`, tab **API Keys**, **Create API Key**.
2. Name it `s19-pods`.
3. Permissions: choose **Restricted**. Set **Serverless endpoints** to **None** and the AI API to **None**. Give
   Pods (the GraphQL/REST API) **Read/Write**: creating, listing and deleting pods needs write access. RunPod's
   API-key page (read 2026-12-10) only describes per-endpoint limits for Serverless; if the dialog offers no Pods
   setting under Restricted, use **All** for this key, and the limits come from elsewhere: a separate key, used only
   by `runpodctl` through its environment, never printed, and disabled or deleted after the session.
4. Copy the key (RunPod shows it once), then, once the $0 tooling PR is merged (it adds the script), in
   PowerShell in this repo:
   `powershell -ExecutionPolicy Bypass -File scripts\set_env_secret.ps1 -Name RUNPOD_API_KEY` (hidden prompt),
   then the same with `-Name S19_POD_TOKEN -Generate` (a random token for the pod's port; nothing to paste).
5. Tell me "stage19 runpod key set". After Stage 19's GPU work: toggle the key off in the console, or delete it
   (trash icon, then **Revoke Key**); `set_env_secret.ps1 -Name RUNPOD_API_KEY -Off` removes it from `.env`.

RunPod keys have no spend limit of their own: the cap comes from the ledger (refuses before create), the in-pod
deadline and the laptop watchdog.
