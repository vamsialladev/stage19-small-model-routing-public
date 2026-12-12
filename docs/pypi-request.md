# Request: PyPI packages for the local model (waiting for the owner)

The approved downloads (2026-12-08) name the torch wheel only. Torch alone cannot run the model: the code also needs
`transformers`, `peft`, `accelerate`, `safetensors` and `tokenizers` (pinned in `requirements-local.txt`, the same
pins as Stage 15) and their dependencies. None of them is on this laptop or in its package cache. This is the full
set the resolver picks for Python 3.12 on Windows, minus what is already installed. Nothing here is downloaded
until the owner approves.

Source: PyPI only (`files.pythonhosted.org`). Each file is checked against PyPI's SHA-256 below and recorded in
`data/downloads.json` before use, like the approved files.

| File | Bytes | SHA-256 (PyPI) |
|---|---:|---|
| accelerate-1.16.0-py3-none-any.whl | 389,390 | `180885b6d7b05a19dc2dd6f722c5ce930f615e81e9e5f79d3ca910ddb9e6859e` |
| annotated_doc-0.0.7-py3-none-any.whl | 5,286 | `6bc31bbbec6dfaaedc1676dbc11dbda96fe22a2b5c400e9ebad113fec44a9dc6` |
| click-8.5.1-py3-none-any.whl | 126,163 | `8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37` |
| fsspec-2026.9.0-py3-none-any.whl | 221,738 | `8dd6e646e99ea382bd85f97a45e6b526a442d79423a7dc673f1e2756d05fcb5f` |
| hf_xet-1.8.2-cp38-abi3-win_amd64.whl | 4,147,924 | `314b8ad7f03acfa754cbe42f4e3776da9b5f5e53ee833a5de529ed098cceaaa2` |
| huggingface_hub-2.6.0-py3-none-any.whl | 867,114 | `d3b9bd106a477dc45cff89c2dff8877ea5bb6938c0b8427dba02a8a7f6fcbe79` |
| jinja2-3.1.6-py3-none-any.whl | 134,899 | `85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67` |
| kernels-0.19.1-cp310-abi3-win_amd64.whl | 2,605,090 | `35e90d2dc1d78d67d2caf1e14aa6b3c41b6c3c6bcc3be8f5d1884785fc50bbd5` |
| markupsafe-3.0.4-cp312-cp312-win_amd64.whl | 14,303 | `11935df9bf455ed0c04eb87bcd720f02b1fe5e02128a9430f23aed6f93336fc7` |
| mpmath-1.3.0-py3-none-any.whl | 536,198 | `a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c` |
| networkx-3.7-py3-none-any.whl | 2,142,205 | `e3fd2c13a7814cee3746340d8d7f8598a67f16a58bf47fb7f8793fab6efca1b0` |
| numpy-2.5.5-cp312-cp312-win_amd64.whl | 12,580,189 | `919eb420662b0b4ba34889df503f3d5329775b0c1d5f7e5f5af4fba8315b1e30` |
| peft-0.22.0-py3-none-any.whl | 886,740 | `397f09710e3e1b6ad730211468839aa271732b51a50e99d4f44f2a6e8d9a9f0b` |
| psutil-7.2.2-cp37-abi3-win_amd64.whl | 137,737 | `eb7e81434c8d223ec4a219b5fc1c47d0417b12be7ea866e24fb5ad6e84b3d988` |
| pyyaml-6.0.4-cp312-cp312-win_amd64.whl | 154,452 | `131d11bd9b60d705a6388366d77ed67850995a4d2be85fe149785a257c17e531` |
| regex-2026.12.6-cp312-cp312-win_amd64.whl | 284,352 | `f8b14dbb0cb271b4cd6dbfbbec7bfe2d2961d7469b82fedc4e93e2a7a4763e52` |
| safetensors-0.8.0-cp310-abi3-win_amd64.whl | 355,540 | `096ec1a98435df7beb08853bb5aa9081a84f23d0adc67ed1a0a10550f608373f` |
| setuptools-84.2.1-py3-none-any.whl | 876,263 | `ca140b45d5325a9478f880e351484f62fef15f336462e449ca0c03c873d589c2` |
| shellingham-1.5.4-py2.py3-none-any.whl | 9,755 | `7ecfff8f2fd72616f7481040475a65b2bf8af90a56c89140852d1120324e8686` |
| sympy-1.14.0-py3-none-any.whl | 6,299,353 | `e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5` |
| tokenizers-0.23.3-cp310-abi3-win_amd64.whl | 2,872,101 | `1f0823bb00c5fdc98e487354d54dd55a03848d61a1a0bf29a68c77f24f3b26c3` |
| tomlkit-0.15.3-py3-none-any.whl | 55,467 | `a83ce6de3b648e68dd9b50aabadad749ba823eb58b1d026f3c0a283c4767a9c1` |
| tqdm-4.70.1-py3-none-any.whl | 80,199 | `c293e525e6fef9c20e8728fd4612df02a0aa31bb5fe91ecd93e123b1b7bffa73` |
| transformers-5.26.0-py3-none-any.whl | 13,964,094 | `2d004b7a9b721d2ce91cacdedc938215cdf5627a1cb4bf86a0e9c3d314a62dd1` |
| typer-0.29.3-py3-none-any.whl | 121,082 | `1fd37275046faecc86caa2e0e313978c10db71533fc0fe1a48f4e03a60efc23c` |
| **25 files** | **49,867,634** | |

The llama.cpp GGUF converter (`convert_hf_to_gguf.py`) uses numpy, torch and its bundled `gguf-py`; it needs nothing
beyond this list. Licenses: not yet checked package by package; each is read from PyPI and recorded in
`docs/licenses.md` before install, and anything not allowed in a public portfolio is reported instead of installed.
