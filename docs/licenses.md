# Licenses of everything used

> Checked before use. Every item must allow use in a public portfolio. Simulated engagement, synthetic data.

| Item | License | Portfolio use | Checked how, when |
|---|---|---|---|
| Qwen3-0.6B, revision `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | Yes (keep the license and notice with any copy of the weights; weights are never committed here) | Hugging Face API `cardData.license` and tag `license:apache-2.0`, not gated, 2026-12-07 |
| Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (fallback only) | Apache-2.0 | Yes, same terms | Same, 2026-12-07 |
| llama.cpp, release `b13006` (Stage 15's pin): source archive and Windows CPU build | MIT; the build also bundles the LLVM OpenMP runtime (Apache-2.0 with LLVM exception) | Yes | `LICENSE` files inside both downloaded archives, read 2026-12-08 |
| PyTorch 2.15.0 (wheel downloaded 2026-12-08) | Apache-2.0 AND BSD-2/3-Clause AND MIT and other permissive terms (PyPI license expression) | Yes | PyPI metadata, read 2026-12-08 |
| Transformers 5.26.0, PEFT 0.22.0, Accelerate 1.16.0, safetensors 0.8.0, tokenizers 0.23.3, huggingface_hub 2.6.0, hf_xet 1.8.2, kernels 0.19.1 | Apache-2.0 | Yes | PyPI metadata, read 2026-12-08 before install. kernels 0.19.1 Linux cp312 wheel for the GPU pod: same release, Apache-2.0 (PyPI metadata read 2026-12-10) |
| numpy 2.5.5, networkx 3.7, sympy 1.14.0, mpmath 1.3.0, click 8.5.1, fsspec 2026.9.0, jinja2 3.1.6, markupsafe 3.0.4, psutil 7.2.2 | BSD (numpy also 0BSD, MIT, Zlib, CC0-1.0 for bundled parts) | Yes | PyPI metadata, read 2026-12-08 |
| pyyaml 6.0.4, setuptools 84.2.1, tomlkit 0.15.3, typer 0.29.3, annotated_doc 0.0.7; shellingham 1.5.4 | MIT; ISC | Yes | PyPI metadata, read 2026-12-08 |
| regex 2026.12.6 | Apache-2.0 AND CNRI-Python (permissive) | Yes | PyPI metadata, read 2026-12-08 |
| tqdm 4.70.1 | MPL-2.0 AND MIT | Yes: MPL-2.0 is file-level; obligations apply only to changed tqdm files, and none are changed or shipped | PyPI metadata, read 2026-12-08 |
| Anthropic Python SDK | MIT | Yes | Package metadata |
| httpx2 2.18.0 (installed with the Anthropic SDK; the laptop's client to the pod) | BSD-3-Clause | Yes | Package metadata, read 2026-12-10 |
| `runpodctl` v3.1.1, Windows build (GPU session only; Stage 15's pin) | GPL-3.0 | Yes: run as a separate tool, never committed, changed or redistributed (`tools/bin/` is git-ignored) | Release page and repo license, as Stage 15 recorded; pins copied 2026-12-10 |
| Pod image `vllm/vllm-openai` v0.34.0 by digest (Stage 15's pin) | vLLM Apache-2.0; the image's CUDA libraries are under NVIDIA's CUDA license (redistributable in containers) | Yes: run on the rented pod only, never pulled into or shipped from this repo | vLLM repo license and image notices, as Stage 15 recorded; pin copied 2026-12-10 |
| Dataset (guest emails) | Generated in this repo, MIT | Yes | Written here; no outside text |
| Transfer set: 58 synthetic emails (amendment 001; the plan said 78) from `vamsialladev/guest-request-agent` (Stage 2, the owner's own repo) | MIT (Vamsi Alla) | Yes | That repo's `LICENSE` |

No outside dataset is used. A fine-tuned adapter is a derivative of Qwen3-0.6B: if it is ever published, it carries
Apache-2.0 and the base model's notice.
