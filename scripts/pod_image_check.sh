#!/usr/bin/env bash
# Runs INSIDE the pinned pod image, in CI only (.github/workflows/pod-image.yml; owner approval item 5, 2026-12-10).
# $0: no GPU, no RunPod. Checks, before any paid pod, what the pod needs from its image:
#   1. the pod's own install line (the one in s19.pod.job's wrapper): pinned wheels, --require-hashes, --no-deps,
#      followed by scripts/pip_check_gate.py;
#   2. the gate itself, on the image's real `pip check` after our install: only the conflicts pinned in
#      data/pod-pip-check-baseline.txt (owner decision 2026-12-10, second message);
#   3. a planted bug: the same output plus one new conflict must FAIL the gate;
#   4. the real scripts/pod_job.py + scripts/train_c.py, deterministic, on a tiny stand-in model on CPU: 2 steps.
# Usage (CI): docker run --rm -v "$PWD:/repo:ro" --entrypoint bash IMAGE /repo/scripts/pod_image_check.sh
set -euo pipefail
cp -r /repo /work
cd /work
echo "== image as pulled"
python3 -c "import sys, torch, transformers; print(sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__)"
echo "== pip check as pulled (for the record; the baseline pins these)"
python3 -m pip check || true
echo "== the pod's install line"
wrapper=$(python3 -c "import sys; sys.path.insert(0, 'src'); from s19.pod import job; print(job.script('0' * 64, 'train'))")
line=$(printf '%s\n' "$wrapper" | grep -m1 'pip install')
echo "$line"
case "$line" in *"--no-deps --require-hashes -r requirements-pod.txt"*) ;; *) echo "the wrapper's install line changed"; exit 1 ;; esac
case "$wrapper" in *'$PY scripts/pip_check_gate.py'*) ;; *) echo "the wrapper no longer runs the pip check gate"; exit 1 ;; esac
python3 -m pip install -q --no-deps --require-hashes -r requirements-pod.txt
echo "== the gate on the image's real pip check, after our install"
python3 scripts/pip_check_gate.py
echo "== planted bug: one new conflict must fail the gate"
python3 -m pip check > /tmp/pip-check.txt || true
echo "planted-pkg 1.0 has requirement not-there>=9, but you have not-there 1.0." >> /tmp/pip-check.txt
if python3 scripts/pip_check_gate.py --output /tmp/pip-check.txt; then
  echo "POD IMAGE CHECK FAILED: the planted conflict passed the gate"; exit 1
fi
echo "planted conflict caught"
python3 -c "import importlib.metadata as m, kernels, torch; print({p: m.version(p) for p in ('torch', 'transformers', 'peft', 'accelerate', 'kernels', 'tomlkit', 'huggingface_hub')})"
echo "== the real job on a tiny model, CPU, deterministic"
python3 scripts/make_tiny_model.py /tmp/tiny
S19_MODEL_DIR=/tmp/tiny PYTHONPATH=/work/src python3 scripts/pod_job.py --work /tmp/w --out /tmp/o --device cpu --limit 8
python3 - <<'PY'
import json
d = json.load(open("/tmp/o/training/c/training.json"))
s = json.load(open("/tmp/o/summary.json"))
assert d["examples"] == 8 and d["steps"] == 2, d
assert [x["step"] for x in s["steps"]] == ["model", "train", "pack"] and len(s["adapters"]["c.tgz"]["sha256"]) == 64, s
print("trained", d["steps"], "steps, loss", d["first_loss"], "->", d["last_loss"], "; adapter", s["adapters"]["c.tgz"])
PY
echo "POD IMAGE CHECK PASSED"
