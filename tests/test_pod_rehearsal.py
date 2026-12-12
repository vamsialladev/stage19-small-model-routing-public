"""The $0 fake-pod rehearsal with real processes (docs/gpu-plan.md, "$0 rehearsal", owner approval 2026-12-10).

The real `scripts/pod.py` drives the fake `runpodctl` (tests/fake_runpodctl.py), whose `pod create` starts the real
pod entrypoint: the bootstrap, the wrapper script and the file server from `s19.pod.job`, as a local process group
on 127.0.0.1 (ports 19081-19085). The laptop's HTTP client is the real one. The pod gets the real code archive
(`git archive` of HEAD), runs the real install line (`pip install --no-deps --require-hashes -r
requirements-pod.txt`, then `pip check` through `scripts/pip_check_gate.py`; the CI runner already has these
versions, or pip fetches the pinned wheel and checks its hash),
the real `scripts/pod_job.py` and `scripts/train_c.py` on a tiny model on CPU, packs the adapter, and the laptop
fetches it and checks its SHA-256 before the teardown. Then the failure paths: the in-pod deadline, an unreachable
pod, a code archive that never arrives, a code archive that does not match. Every case must end with the fake pod's
processes killed and a clean proof (0 pods, 0 volumes).

What this cannot show: RunPod's proxy, the real image (CI's pod-image job checks that), a GPU, the pod's own
self-delete (proven in Stage 15, row 41). Needs bash, pkill, tar and sha256sum: runs in CI (ubuntu), skipped on
Windows.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FAKE = Path(__file__).with_name("fake_runpodctl.py")
TOKEN = "r" * 48
KEY = "rpa_FAKEKEY0123456789abcdef"  # the fake value test_pod_session.py uses (a higher-entropy one tripped gitleaks)
_CONNECT = socket.socket.connect  # before conftest's network guard: the rehearsal may reach 127.0.0.1 only
_CREATE = socket.create_connection

pytestmark = [
    pytest.mark.torch,
    pytest.mark.skipif(
        sys.platform == "win32" or not all(shutil.which(t) for t in ("bash", "pkill", "tar", "sha256sum")),
        reason="real-process rehearsal: runs in CI (ubuntu)",
    ),
]


def _local_only(sock: socket.socket, address, *a, **k):
    if address[0] not in ("127.0.0.1", "localhost"):
        raise RuntimeError("network use in a test")
    return _CONNECT(sock, address, *a, **k)


def _create_local_only(address, *a, **k):
    if address[0] not in ("127.0.0.1", "localhost"):
        raise RuntimeError("network use in a test")
    return _CREATE(address, *a, **k)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("peft")
    from scripts import make_tiny_model

    return make_tiny_model.make(tmp_path_factory.mktemp("tiny") / "model")


@pytest.fixture
def rehearsal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_model: Path):
    from s19.pod import runpod as rp
    from scripts import pod

    monkeypatch.setattr(socket.socket, "connect", _local_only)
    monkeypatch.setattr(socket, "create_connection", _create_local_only)
    monkeypatch.setattr(pod, "keep_awake", lambda on, display=False: None)
    monkeypatch.setattr(pod, "on_battery", lambda: None)
    monkeypatch.setattr(pod, "commit_on_main", lambda root, commit: True)  # a PR's merge commit is not on main yet
    real_archive = pod.code_archive
    monkeypatch.setattr(pod, "code_archive", lambda root, commit, dest: real_archive(ROOT, commit, dest))
    monkeypatch.setattr(pod, "_start_watchdog", lambda c, s: _write_started(pod, c, s))
    state = tmp_path / "state.json"
    monkeypatch.setenv("FAKE_RUNPOD_STATE", str(state))
    gpus = [{"id": "NVIDIA L4", "secureCloud": True, "securePricePerHr": 0.69}]

    def make(port: int, **local: object) -> tuple:
        state.write_text(json.dumps({"gpus": gpus, "pods": [], "volumes": [], "create_cloud": "SECURE",
                                     "local_pod": {"dir": str(tmp_path / "pods"), "py": sys.executable,
                                                   "port": port, "model_dir": str(tiny_model), **local}}),
                         encoding="utf-8")  # fmt: skip
        ctx = pod.Context(tmp_path / "laptop", rp.Ctl([sys.executable, str(FAKE)], KEY, [TOKEN]),
                          {"RUNPOD_API_KEY": KEY, "S19_POD_TOKEN": TOKEN},
                          base_url=lambda pod_id: f"http://127.0.0.1:{port}",
                          job_args=("--device", "cpu", "--limit", "16"))  # fmt: skip
        return ctx, lambda: json.loads(state.read_text(encoding="utf-8"))

    yield pod, make
    # whatever happened, no local pod survives the test
    if state.exists():
        for pid in json.loads(state.read_text(encoding="utf-8")).get("local_pids", []):
            try:
                os.killpg(pid, 9)
            except ProcessLookupError:
                pass


def _write_started(pod, ctx, session: str) -> None:
    log = pod._watchdog_log(ctx, session)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"{ctx.stamp()} {session} watchdog started (pid 0; rehearsal)\n")


def _head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True,
                          text=True).stdout.strip()  # fmt: skip


def _alive(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _assert_torn_down(pod, ctx, read_state, session: str, pids: list[int]) -> dict:
    assert read_state()["pods"] == []
    for _ in range(50):
        if not any(_alive(p) for p in pids):
            break
        time.sleep(0.1)
    assert not any(_alive(p) for p in pids), "the fake pod's processes survived the teardown"
    proof = json.loads((ctx.gpu_dir / "teardown-proof.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert proof["clean"] and proof["pods"] == [] and proof["network_volumes"] == 0
    record = json.loads((ctx.gpu_dir / f"{session}.json").read_text(encoding="utf-8"))
    assert record["ended_utc"] and record["estimated_cost_usd"] < 0.69
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in ctx.root.rglob("*") if p.is_file()
                     and p.suffix != ".tgz")  # fmt: skip
    assert TOKEN not in text and KEY not in text
    return record


def _up(pod, ctx, read_state, session: str) -> tuple[int, list[int]]:
    code = pod.main(["up", "--session", session, "--max-hours", "1", "--commit", _head()], ctx)
    pids = read_state().get("local_pids", [])
    assert len(pids) == 1  # exactly one local pod was started
    return code, pids


def test_rehearsal_full_flow(rehearsal, capsys) -> None:
    pod, make = rehearsal
    ctx, read_state = make(19081)
    code, pids = _up(pod, ctx, read_state, "rh-ok")
    assert code == 0, capsys.readouterr().out
    assert pod.main(["wait", "--session", "rh-ok", "--every-s", "2", "--timeout-s", "600"], ctx) == 0, (
        capsys.readouterr().out
    )
    assert pod.main(["fetch", "--session", "rh-ok"], ctx) == 0
    assert pod.main(["down", "--session", "rh-ok"], ctx) == 0
    record = _assert_torn_down(pod, ctx, read_state, "rh-ok", pids)
    adapter = ctx.root / pod.ADAPTER_DIR / "rh-ok" / "c.tgz"
    assert hashlib.sha256(adapter.read_bytes()).hexdigest() == record["adapter_fetched"]["sha256"]
    training = json.loads((ctx.gpu_dir / "rh-ok" / "results" / "training" / "c" / "training.json").read_text())
    assert training["examples"] == 16 and training["steps"] == 4  # 16 emails, batch 8, 2 epochs
    summary = json.loads((ctx.gpu_dir / "rh-ok" / "summary.json").read_text())
    assert [s["step"] for s in summary["steps"]] == ["model", "train", "pack"]
    setup = (ctx.gpu_dir / "rh-ok" / "setup.log").read_text()
    assert f"code archive SHA-256 {record['code']['sha256']} checked" in setup
    out = capsys.readouterr().out
    assert "pushed code.tgz" in out and "matches" in out and "0 pods, 0 network volumes" in out


def test_rehearsal_in_pod_deadline(rehearsal, capsys) -> None:
    pod, make = rehearsal
    from s19.pod import job

    ctx, read_state = make(19082, deadline_in_s=job.STOP_BEFORE_S + 8)  # the server stops the job 8 s in
    code, pids = _up(pod, ctx, read_state, "rh-deadline")
    assert code == 0
    assert pod.main(["wait", "--session", "rh-deadline", "--every-s", "2", "--timeout-s", "600"], ctx) == 1
    _assert_torn_down(pod, ctx, read_state, "rh-deadline", pids)
    summary = json.loads((ctx.gpu_dir / "rh-deadline" / "results" / "summary.json").read_text())
    assert summary["stopped"]["reason"].startswith("in-pod deadline: job stopped 5 min before")
    assert "job stopped; final summary and results.tgz ready" in (ctx.gpu_dir / "rh-deadline" / "selfdelete.log"
                                                                  ).read_text()  # fmt: skip
    assert "phase deadline" in capsys.readouterr().out


def test_rehearsal_unreachable_pod(rehearsal, monkeypatch, capsys) -> None:
    pod, make = rehearsal
    monkeypatch.setattr(pod, "BOOT_WITHIN_S", 4)
    monkeypatch.setattr(pod, "REACH_AFTER_BOOT_S", 4)
    monkeypatch.setattr(pod, "UP_POLL_S", 1)
    ctx, read_state = make(19083)
    ctx.base_url = lambda pod_id: "http://127.0.0.1:19089"  # nothing listens there: the proxy never answers
    code, pids = _up(pod, ctx, read_state, "rh-unreachable")
    assert code == pod.UP_CODE_NOT_PUSHED
    _assert_torn_down(pod, ctx, read_state, "rh-unreachable", pids)
    assert "UNREACHABLE" in capsys.readouterr().out


def test_rehearsal_code_never_arrives(rehearsal, monkeypatch, capsys) -> None:
    pod, make = rehearsal
    from s19.pod.http import Reply

    monkeypatch.setattr(pod, "_push_one", lambda ctx, record, name, body: Reply(201, b""))  # says yes, sends nothing
    ctx, read_state = make(19084, code_wait_s=3)
    code, pids = _up(pod, ctx, read_state, "rh-missing")
    assert code == 0
    assert pod.main(["wait", "--session", "rh-missing", "--every-s", "2", "--timeout-s", "300"], ctx) == 1
    _assert_torn_down(pod, ctx, read_state, "rh-missing", pids)
    assert "CODE_MISSING_OR_NOT_THE_PUSHED_ARCHIVE (got '')" in (ctx.gpu_dir / "rh-missing" / "setup.log").read_text()
    assert not (ctx.root / pod.ADAPTER_DIR / "rh-missing").exists()


def test_rehearsal_code_that_does_not_match(rehearsal, monkeypatch, capsys) -> None:
    pod, make = rehearsal
    real = pod._push_one
    monkeypatch.setattr(pod, "_push_one", lambda ctx, record, name, body: real(ctx, record, name, body + b"x"))
    ctx, read_state = make(19085, code_wait_s=30)
    code, pids = _up(pod, ctx, read_state, "rh-mismatch")
    assert code == 0
    assert pod.main(["wait", "--session", "rh-mismatch", "--every-s", "2", "--timeout-s", "300"], ctx) == 1
    record = _assert_torn_down(pod, ctx, read_state, "rh-mismatch", pids)
    setup = (ctx.gpu_dir / "rh-mismatch" / "setup.log").read_text()
    assert "CODE_MISSING_OR_NOT_THE_PUSHED_ARCHIVE (got '" in setup and record["code"]["sha256"] not in setup
    assert not (ctx.gpu_dir / "rh-mismatch" / "pip.log").exists()  # nothing installed, nothing run
