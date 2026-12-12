"""Pure parts of the GPU tooling (copied from Stage 15's tests, adapted): prices, cap, Secure Cloud evidence, the
in-pod wrapper and server, preflight, the pinned runpodctl, the pod's pinned wheels. No network, no account, $0."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from s19.pod import job, preflight
from s19.pod import runpod as rp
from s19.pod.ledger import CAPS_USD, CapError, Ledger

ROOT = Path(__file__).resolve().parents[1]

CODE = "c" * 64
TOKEN = "k" * 48
DEADLINE = 1_796_000_000
POSIX = shutil.which("bash") is not None and sys.platform != "win32"


# ---------- ledger and runpod ----------


def test_the_gpu_cap_is_the_owners_and_cannot_be_raised(tmp_path: Path) -> None:
    assert CAPS_USD == {"gpu": 0.69}
    led = Ledger(tmp_path / "l.jsonl")
    assert led.remaining("gpu") == 690_000
    with pytest.raises(CapError, match="not one the owner set"):
        Ledger(tmp_path / "l.jsonl", {"gpu": 5.0})
    with pytest.raises(CapError, match="no cap"):
        led.remaining("api")
    with pytest.raises(CapError, match="pass the cap"):
        led.reserve("gpu", 0.70)
    held = led.reserve("gpu", 0.69)
    entry = led.settle("gpu", held, 0.12, step="c-gpu-1")
    assert entry.micros == 120_000 and led.remaining("gpu") == 570_000


def test_price_comes_from_the_secure_listing_of_the_approved_gpu_only() -> None:
    gpus = [{"id": "NVIDIA L4", "secureCloud": True, "securePricePerHr": 0.69, "communityPrice": 0.4}]
    assert rp.find_price(gpus, "NVIDIA L4") == 0.69
    assert rp.find_price({"gpus": gpus}, "NVIDIA L4") == 0.69
    with pytest.raises(rp.Refused, match="Secure Cloud right now"):
        rp.find_price([{"id": "NVIDIA L4", "secureCloud": False, "securePricePerHr": 0.69}], "NVIDIA L4")
    with pytest.raises(rp.Refused, match="no Secure Cloud price"):
        rp.find_price([{"id": "NVIDIA L4", "communityPrice": 0.2}], "NVIDIA L4")
    with pytest.raises(rp.Refused, match="not in the GPU listing"):
        rp.find_price([], "NVIDIA L4")
    with pytest.raises(rp.Refused, match="approved GPU"):
        rp.find_price(gpus, "NVIDIA GeForce RTX 4090")  # Stage 15 allowed three; the owner approved an L4


def test_cap_counts_spend_and_open_sessions_and_one_hour_at_most(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.jsonl")
    assert rp.check_cap(led, 0.0, 0.69, 1) == 0.69
    with pytest.raises(rp.Refused, match="cap"):
        rp.check_cap(led, 0.0, 0.70, 1)  # the listed price went up: stop and ask
    led.settle("gpu", led.reserve("gpu", 0.10), 0.10, step="s")
    with pytest.raises(rp.Refused, match="cap"):
        rp.check_cap(led, 0.0, 0.69, 1)
    assert rp.check_cap(led, 0.0, 0.69, 0.5) == 0.345
    with pytest.raises(rp.Refused):
        rp.check_cap(led, 0.0, 0.10, 1.5)  # longer than the owner's 1 h
    with pytest.raises(rp.Refused):
        rp.check_cap(led, 0.0, 0.0, 1)
    assert (
        rp.open_worst_case([{"worst_case_usd": 0.3, "ended_utc": None}, {"worst_case_usd": 5, "ended_utc": "x"}]) == 0.3
    )


def test_secure_evidence() -> None:
    assert rp.secure_evidence({"cloudType": "SECURE", "costPerHr": 9}, 0.69) == "cloudType SECURE"
    assert "equals" in rp.secure_evidence({"costPerHr": 0.69}, 0.69)
    for pod in ({"cloudType": "COMMUNITY"}, {"costPerHr": 0.2}, {}):
        with pytest.raises(rp.Refused):
            rp.secure_evidence(pod, 0.69)


def test_create_args_are_secure_pinned_keyless_and_volumeless() -> None:
    env = job.pod_env(CODE, "train", TOKEN, DEADLINE)
    args = rp.create_args("c-gpu-1", "NVIDIA L4", "img@sha256:" + "0" * 64, "13.0", job.docker_args(), env)
    assert args[args.index("--cloud-type") + 1] == "SECURE"
    assert args[args.index("--name") + 1] == "s19-c-gpu-1"
    assert args[args.index("--gpu-count") + 1] == "1" and args[args.index("--container-disk-in-gb") + 1] == "40"
    assert not any("volume" in a for a in args)
    with pytest.raises(rp.Refused, match="digest"):
        rp.create_args("p", "NVIDIA L4", "img:latest", "13.0", "{}", env)
    with pytest.raises(rp.Refused, match="RunPod key"):
        rp.create_args("p", "NVIDIA L4", "img@sha256:" + "0" * 64, "13.0", "{}", {"RUNPOD_API_KEY": "x"})
    with pytest.raises(rp.Refused, match="approved GPU"):
        rp.create_args("p", "NVIDIA A100 80GB PCIe", "img@sha256:" + "0" * 64, "13.0", "{}", env)
    with pytest.raises(rp.Refused):
        rp.create_args("bad name!", "NVIDIA L4", "img@sha256:" + "0" * 64, "13.0", "{}", env)


def test_session_cost_and_crash_loop_and_proof() -> None:
    assert rp.session_cost(0.69, "2026-12-10T10:00:00+00:00", "2026-12-10T11:00:00+00:00") == 0.69
    assert rp.session_cost(0.69, "2026-12-10T10:00:00+00:00", "2026-12-10T10:10:00+00:00") == 0.115
    assert not rp.crash_looping([10, 40, 70, 100])
    assert not rp.crash_looping([300, 10, 40])
    assert rp.crash_looping([300, 10, 400, 20])
    assert rp.proof([], [], "t")["clean"]
    assert not rp.proof([{"id": "x", "env": {"A": "secret"}}], [], "t")["clean"]
    assert "env" not in rp.proof([{"id": "x", "env": {"A": "secret"}}], [], "t")["pods"][0]
    assert not rp.proof([], [{"id": "v"}], "t")["clean"]


def test_ctl_refuses_without_a_key_and_masks_errors() -> None:
    with pytest.raises(rp.Refused):
        rp.Ctl(["x"], "")
    ctl = rp.Ctl([sys.executable, "-c", "import os,sys; sys.stderr.write(os.environ['RUNPOD_API_KEY']); sys.exit(3)"],
                 "rpa_SECRETSECRET")  # fmt: skip
    with pytest.raises(rp.Refused) as exc:
        ctl.run(["pod", "list"], {**os.environ, "RUNPOD_OTHER": "leak"})
    assert "rpa_SECRETSECRET" not in str(exc.value) and "[masked]" in str(exc.value)


def test_ctl_passes_only_its_own_runpod_variable() -> None:
    code = "import os,json; print(json.dumps(sorted(k for k in os.environ if k.upper().startswith('RUNPOD'))))"
    ctl = rp.Ctl([sys.executable, "-c", code], "rpa_K")
    base = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH")}
    assert ctl.run(["x"], {"RUNPOD_OTHER": "1", **base}) == ["RUNPOD_API_KEY"]


# ---------- the in-pod wrapper ----------


def test_wrapper_checks_the_pushed_code_then_installs_hash_pinned_wheels() -> None:
    s = job.script(CODE, "train")
    assert f'"$got" = "{CODE}"' in s and "sha256sum $D/in/code.tgz" in s
    assert "git clone" not in s and "git " not in s  # private repo: nothing is cloned
    pip = next(line for line in s.splitlines() if "pip install" in line)
    assert "--require-hashes" in pip and "--no-deps" in pip and "-r requirements-pod.txt" in pip
    gate = "&& $PY scripts/pip_check_gate.py"  # chained to the install: either failing gives code 97
    assert s.index("sha256sum") < s.index("tar -xzf") < s.index("pip install") < s.index(gate)
    assert s.index(gate) < s.index("scripts/pod_job.py")
    assert "pip check" not in s.replace("# pip check: only baseline conflicts", "")  # never a bare `pip check`
    with pytest.raises(ValueError):
        job.script("abc", "train")
    with pytest.raises(ValueError):
        job.script(CODE, "serve")
    with pytest.raises(ValueError):
        job.script(CODE, "train", ["--limit", "16; rm -rf /"])
    assert "--device cpu --limit 16" in job.script(CODE, "train", ["--device", "cpu", "--limit", "16"])


def stop_guarded_lines(s: str) -> list[str]:
    return [line for line in s.splitlines() if line.lstrip().startswith(("st() ", "[ -e $D/stopped ] || tar"))]


def test_wrapper_leaves_status_and_archive_to_the_server_after_a_stop() -> None:
    """Stage 15 owner decision G (b): once the server stopped the job, the dying job must not overwrite its summary
    archive or say "failed" over the server's "deadline"."""
    lines = stop_guarded_lines(job.script(CODE, "train"))
    assert len(lines) == 2 and all("[ -e $D/stopped ] ||" in line for line in lines)
    assert 'BASE / "stopped"' in job.SERVER and 'BASE / "out"' in job.SERVER  # the same places as the wrapper


@pytest.mark.skipif(not POSIX, reason="runs in CI (ubuntu)")
def test_wrapper_stop_guard_in_bash(tmp_path: Path) -> None:
    (tmp_path / "serve").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x.json").write_text("{}")
    head = f"D={tmp_path}; S=$D/serve; code=1\n" + "\n".join(stop_guarded_lines(job.script(CODE, "train")))
    run = ["bash", "-c", head + "\nst 'failed 1'\n"]
    subprocess.run(run, check=True, capture_output=True)
    assert (tmp_path / "serve" / "status").read_text().startswith("phase failed 1")
    assert (tmp_path / "serve" / "results.tgz").exists()
    (tmp_path / "serve" / "status").write_text("phase deadline; stopped by the server\n")
    (tmp_path / "serve" / "results.tgz").write_bytes(b"server's archive")
    (tmp_path / "stopped").touch()
    subprocess.run(run, check=True, capture_output=True)
    assert (tmp_path / "serve" / "status").read_text().startswith("phase deadline")
    assert (tmp_path / "serve" / "results.tgz").read_bytes() == b"server's archive"


@pytest.mark.skipif(not POSIX, reason="bash -n runs in CI (ubuntu)")
def test_wrapper_script_is_valid_bash() -> None:
    done = subprocess.run(["bash", "-n"], input=job.script(CODE, "train"), text=True, capture_output=True, check=False)
    assert done.returncode == 0, done.stderr


def test_pod_env_has_no_key_and_decodes() -> None:
    env = job.pod_env(CODE, "train", TOKEN, DEADLINE)
    assert set(env) == {"S19_POD_SH", "S19_POD_SRV", "S19_POD_TOKEN", "S19_DEADLINE_EPOCH"}
    assert env["S19_DEADLINE_EPOCH"] == str(DEADLINE)
    assert base64.b64decode(env["S19_POD_SH"]).decode() == job.script(CODE, "train")
    compile(base64.b64decode(env["S19_POD_SRV"]).decode(), "server", "exec")
    assert TOKEN not in job.docker_args()
    with pytest.raises(ValueError):
        job.pod_env(CODE, "train", "short", DEADLINE)
    with pytest.raises(ValueError, match="deadline"):
        job.pod_env(CODE, "train", TOKEN, 0)


def test_phase_redact_and_error_lines() -> None:
    assert job.phase("phase done; 2026") == "done"
    assert job.phase("phase failed 97; 2026") == "failed"
    assert job.phase("phase nonsense; x") == ""
    text = f"key {TOKEN} api_key=abc123 hf_abcdefghijk rpa_ABCDEFGHIJK sk-ant-abcdefghijkl"
    red = job.redact(text, [TOKEN])
    assert not any(s in red for s in (TOKEN, "abc123", "hf_abcdefghijk", "rpa_ABC", "sk-ant-abc"))
    assert job.error_lines("ok\nTraceback x\nfine\nJOB_EXIT 1") == ["Traceback x", "JOB_EXIT 1"]
    assert job.error_lines("CODE_MISSING_OR_NOT_THE_PUSHED_ARCHIVE") == ["CODE_MISSING_OR_NOT_THE_PUSHED_ARCHIVE"]


# ---------- the in-pod server ----------


class FakeSocket:
    def __init__(self, data: bytes) -> None:
        self._in = io.BytesIO(data)
        self.out = io.BytesIO()

    def makefile(self, mode: str, *args: object, **kwargs: object) -> io.BytesIO:
        return self._in

    def sendall(self, data: bytes) -> None:
        self.out.write(data)


def server_namespace() -> dict:
    source = job.SERVER.rsplit("\nmain()", 1)[0]  # everything but starting the server
    assert "serve_forever" in source and not source.rstrip().endswith("main()")
    ns: dict[str, object] = {}
    exec(compile(source, "server", "exec"), ns)  # noqa: S102 - our own server source, under test
    return ns


def server_handler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("S19_POD_TOKEN", TOKEN)
    monkeypatch.setenv("S19_POD_DIR", str(tmp_path))
    (tmp_path / "serve").mkdir(exist_ok=True)
    (tmp_path / "serve" / "status").write_text("phase done; x", encoding="utf-8")
    ns = server_namespace()

    def request(raw: bytes) -> bytes:
        sock = FakeSocket(raw)
        ns["Handler"](sock, ("127.0.0.1", 1), None)
        return sock.out.getvalue()

    request.ns = ns  # type: ignore[attr-defined]
    return request


class FakeDelete:
    """Stands in for RunPod's API inside the pod: answers each DELETE with the next status."""

    def __init__(self, *codes: int) -> None:
        self.codes = list(codes)
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, req, timeout):
        import urllib.error

        self.calls.append((req.get_method(), req.full_url, req.headers.get("Authorization")))
        code = self.codes.pop(0)
        if code >= 400:
            raise urllib.error.HTTPError(req.full_url, code, "no", {}, None)
        return _Ctx(type("Resp", (), {"status": code})())


class _Ctx:
    def __init__(self, resp) -> None:
        self.resp = resp

    def __enter__(self):
        return self.resp

    def __exit__(self, *a) -> bool:
        return False


def test_self_delete_uses_the_pods_own_key_and_logs_no_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ns = server_handler(tmp_path, monkeypatch).ns
    monkeypatch.setenv("RUNPOD_POD_ID", "pod123")
    monkeypatch.setenv("RUNPOD_API_KEY", "podscopedKEY999")
    killed: list[list[str]] = []
    ns["RUN"] = lambda argv, check: killed.append(argv)
    fake = FakeDelete(404, 204)  # first address unknown, the second deletes
    ns["OPEN"] = fake
    assert ns["self_delete"]("in-pod deadline reached") is True
    assert [c[1] for c in fake.calls] == [
        "https://api.runpod.io/v2/pods/pod123",
        "https://rest.runpod.io/v1/pods/pod123",
    ]
    assert all(c[0] == "DELETE" and c[2] == "Bearer podscopedKEY999" for c in fake.calls)
    assert any("scripts/pod_job.py" in a for a in killed) and any("scripts/train_c.py" in a for a in killed)
    log = (tmp_path / "serve" / "selfdelete.log").read_text(encoding="utf-8")
    assert "-> 404" in log and "-> 204" in log and "podscopedKEY999" not in log
    assert (tmp_path / "serve" / "status").read_text(encoding="utf-8").startswith("phase deadline")


def test_self_delete_without_a_pod_key_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ns = server_handler(tmp_path, monkeypatch).ns
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    ns["RUN"] = lambda argv, check: None
    ns["OPEN"] = FakeDelete()
    assert ns["self_delete"]("x") is False
    assert "cannot delete itself" in (tmp_path / "serve" / "selfdelete.log").read_text(encoding="utf-8")
    monkeypatch.setenv("RUNPOD_POD_ID", "p")
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    ns["OPEN"] = FakeDelete(403, 403)
    assert ns["self_delete"]("x") is False
    assert (tmp_path / "serve" / "selfdelete.log").read_text(encoding="utf-8").count("-> 403") == 2


def deadline_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, summary: str | None):
    (tmp_path / "out").mkdir()
    if summary is not None:
        (tmp_path / "out" / "summary.json").write_text(summary, encoding="utf-8")
    request = server_handler(tmp_path, monkeypatch)
    ns = request.ns
    ran: list[list[str]] = []
    ns["RUN"] = lambda argv, check: ran.append(argv)
    fired: list[str] = []
    ns["self_delete"] = fired.append
    return request, ns, ran, fired


def test_in_pod_deadline_stops_the_job_saves_the_summary_then_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    assert job.STOP_BEFORE_S == 300 and job.FETCH_WAIT_S == 120  # the declared times: both inside the 5 min margin
    _, ns, ran, fired = deadline_server(tmp_path, monkeypatch, '{"task": "train", "steps": [{"step": "model"}]}')
    assert ns["STOP_BEFORE"] == 300 and ns["FETCH_WAIT"] == 120
    ns["FETCH_WAIT"] = 0.2  # nobody fetches in this test
    monkeypatch.setenv("S19_DEADLINE_EPOCH", str(time.time() + 300 - 1))  # T-5 min has just passed
    thread = ns["start_deadline"]()
    thread.join(timeout=5)
    assert fired == ["in-pod deadline reached, results not fetched"]
    assert (tmp_path / "stopped").exists()
    final = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert final["task"] == "train" and final["steps"] == [{"step": "model"}]  # the job's own record is kept
    assert final["stopped"]["reason"].startswith("in-pod deadline: job stopped 5 min before")
    assert any(a[:2] == ["pkill", "-TERM"] and "scripts/train_c.py" in a for a in ran)
    pack = [a for a in ran if a[0] == "tar"]
    assert pack == [["tar", "-C", str(tmp_path / "out"), "--exclude=./adapters", "-czf",
                     str(tmp_path / "serve" / "results.tgz"), "."]]  # fmt: skip
    assert ran.index(pack[0]) > max(i for i, a in enumerate(ran) if a[0] == "pkill")
    assert (tmp_path / "serve" / "status").read_text(encoding="utf-8").startswith("phase deadline")
    monkeypatch.setenv("S19_DEADLINE_EPOCH", "0")
    assert ns["start_deadline"]() is None


def test_in_pod_deadline_deletes_early_once_the_results_are_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    request, ns, _, fired = deadline_server(tmp_path, monkeypatch, None)
    ns["RUN"] = lambda argv, check: (
        (tmp_path / "serve" / "results.tgz").write_bytes(b"tgz") if argv[0] == "tar" else None
    )
    auth = f"Authorization: Bearer {TOKEN}\r\n"
    assert b" 200 " in request(f"GET /results.tgz HTTP/1.1\r\n{auth}\r\n".encode())
    assert not ns["FETCHED"].is_set()  # a fetch before the stop does not count
    ns["FETCH_WAIT"] = 30
    monkeypatch.setenv("S19_DEADLINE_EPOCH", str(time.time() + 300 - 1))
    started = time.monotonic()
    thread = ns["start_deadline"]()
    for _ in range(100):
        if ns["STOPPING"].is_set() and (tmp_path / "serve" / "results.tgz").exists():
            break
        time.sleep(0.02)
    assert b"tgz" in request(f"GET /results.tgz HTTP/1.1\r\n{auth}\r\n".encode())
    thread.join(timeout=5)
    assert fired == ["results fetched after the stop"] and time.monotonic() - started < 10
    final = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert final["note"] == "the job wrote no summary" and "stopped" in final


def test_file_server_needs_the_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = server_handler(tmp_path, monkeypatch)
    assert b" 401 " in request(b"GET /status HTTP/1.1\r\nHost: x\r\n\r\n")
    assert b" 401 " in request(b"GET /status HTTP/1.1\r\nAuthorization: Bearer wrong\r\n\r\n")
    ok = request(f"GET /status HTTP/1.1\r\nAuthorization: Bearer {TOKEN}\r\n\r\n".encode())
    assert b" 200 " in ok and ok.endswith(b"phase done; x")
    assert b" 404 " in request(f"GET /etc/passwd HTTP/1.1\r\nAuthorization: Bearer {TOKEN}\r\n\r\n".encode())
    # Stage 15's laptop-triggered self-delete test is not copied: that route is proven (Stage 15 row 41), not offered
    assert b" 501 " in request(f"POST /selfdelete HTTP/1.1\r\nAuthorization: Bearer {TOKEN}\r\n\r\n".encode())


def test_file_server_serves_the_adapter_on_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "out" / "adapters").mkdir(parents=True)
    (tmp_path / "out" / "adapters" / "c.tgz").write_bytes(b"adapter-bytes")
    request = server_handler(tmp_path, monkeypatch)
    auth = f"Authorization: Bearer {TOKEN}\r\n"
    got = request(f"GET /adapters/c.tgz HTTP/1.1\r\n{auth}\r\n".encode())
    assert b" 200 " in got and got.endswith(b"adapter-bytes") and b"application/gzip" in got
    assert b" 401 " in request(b"GET /adapters/c.tgz HTTP/1.1\r\n\r\n")
    for bad in ("/adapters/../status", "/adapters/c13.tgz", "/adapters/c.tgz.part", "/adapters/"):
        assert b" 404 " in request(f"GET {bad} HTTP/1.1\r\n{auth}\r\n".encode()), bad
    assert "tar -C $D/out --exclude=./adapters -czf $S/results.tgz ." in job.script(CODE, "train")


def test_file_server_upload_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = server_handler(tmp_path, monkeypatch)
    auth = f"Authorization: Bearer {TOKEN}\r\n"
    put = f"PUT /in/code.tgz HTTP/1.1\r\n{auth}Content-Length: 3\r\n\r\nabc".encode()
    assert b" 201 " in request(put)
    assert (tmp_path / "in" / "code.tgz").read_bytes() == b"abc"
    assert b" 401 " in request(b"PUT /in/x.tgz HTTP/1.1\r\nContent-Length: 1\r\n\r\nx")
    assert b" 400 " in request(f"PUT /in/../x HTTP/1.1\r\n{auth}Content-Length: 1\r\n\r\nx".encode())
    assert b" 400 " in request(f"PUT /in/Bad HTTP/1.1\r\n{auth}Content-Length: 1\r\n\r\nx".encode())
    assert b" 400 " in request(f"PUT /in/short.tgz HTTP/1.1\r\n{auth}Content-Length: 9\r\n\r\nab".encode())
    assert not (tmp_path / "in" / "short.tgz").exists()


# ---------- preflight, runpodctl, secrets, pinned wheels ----------


def test_env_file_reading_and_preflight_prints_no_value(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text('# c\nRUNPOD_API_KEY="rpa_abc"\n\nS19_POD_TOKEN=' + TOKEN + "\n", encoding="utf-8")
    values = preflight.read_env_file(env)
    assert values == {"RUNPOD_API_KEY": "rpa_abc", "S19_POD_TOKEN": TOKEN}
    lines, ready = preflight.check(values, env_ignored=True, ctl_ok=True)
    assert ready and lines[-1] == "READY"
    assert not any("rpa_abc" in ln or TOKEN in ln for ln in lines)
    assert not preflight.check(values, env_ignored=False, ctl_ok=True)[1]
    assert not preflight.check(values, env_ignored=True, ctl_ok=False)[1]
    assert not preflight.check({"RUNPOD_API_KEY": "x", "S19_POD_TOKEN": "short"}, True, True)[1]
    assert not preflight.check({}, True, True)[1]
    assert preflight.read_env_file(tmp_path / "missing") == {}


def test_this_repo_ignores_env_and_session_folders() -> None:
    assert preflight.env_is_ignored(ROOT)
    for path in ("results/gpu/c-gpu-1/code.tgz", "adapters/c-gpu/c-gpu-1/c.tgz", "tools/bin/runpodctl.exe"):
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, check=False).returncode == 0, path
    for path in ("results/gpu/c-gpu-1.json", "results/gpu/ledger.jsonl", "results/gpu/teardown-proof.jsonl"):
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, check=False).returncode == 1, path


def test_runpodctl_install_checks_both_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import get_runpodctl

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("runpodctl.exe", b"binary")
    data = buf.getvalue()
    with pytest.raises(SystemExit, match="pinned"):
        get_runpodctl.install(data, tmp_path)
    monkeypatch.setattr(get_runpodctl, "RUNPODCTL_ZIP_SHA256", hashlib.sha256(data).hexdigest())
    with pytest.raises(SystemExit, match="Stage 15 recorded"):
        get_runpodctl.install(data, tmp_path)  # the zip matches, the binary inside does not
    assert not (tmp_path / "runpodctl.exe").exists()
    monkeypatch.setattr(get_runpodctl, "RUNPODCTL_EXE_SHA256", hashlib.sha256(b"binary").hexdigest())
    get_runpodctl.install(data, tmp_path)
    assert preflight.runpodctl_ok(tmp_path / "runpodctl.exe", tmp_path / "runpodctl.exe.sha256")
    (tmp_path / "runpodctl.exe").write_bytes(b"swapped")
    assert not preflight.runpodctl_ok(tmp_path / "runpodctl.exe", tmp_path / "runpodctl.exe.sha256")


def test_runpodctl_pins_are_stage_15s() -> None:
    assert rp.RUNPODCTL_VERSION == "v3.1.1" and rp.RUNPODCTL_URL.startswith("https://github.com/runpod/runpodctl/")
    s15 = ROOT.parent / "stage15-model-customization" / "src" / "s15" / "pod" / "runpod.py"
    if s15.exists():  # on the laptop: the same zip pin as Stage 15 (read only)
        assert rp.RUNPODCTL_ZIP_SHA256 in s15.read_text(encoding="utf-8")


def test_set_env_secret_generate_then_off(tmp_path: Path) -> None:
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell not installed")
    script = ROOT / "scripts" / "set_env_secret.ps1"
    env = tmp_path / ".env"
    env.write_text("OTHER=1\n", encoding="utf-8")
    base = [shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    on = subprocess.run([*base, "-Name", "S19_POD_TOKEN", "-Generate", "-EnvFile", str(env)],
                        capture_output=True, text=True, check=True)  # fmt: skip
    assert on.stdout.strip() == "set S19_POD_TOKEN in .env"
    value = preflight.read_env_file(env)["S19_POD_TOKEN"]
    assert len(value) == 48 and value not in on.stdout
    off = subprocess.run([*base, "-Name", "S19_POD_TOKEN", "-Off", "-EnvFile", str(env)],
                         capture_output=True, text=True, check=True)  # fmt: skip
    assert off.stdout.strip() == "removed S19_POD_TOKEN from .env"
    assert preflight.read_env_file(env) == {"OTHER": "1"}


def test_pod_wheels_are_the_approved_downloads() -> None:
    """Owner approval item 2: the pod installs the laptop's versions, each with the SHA-256 in data/downloads.json."""
    recorded = {Path(f["path"]).name: f["sha256"] for f in json.loads((ROOT / "data" / "downloads.json").read_text(
        encoding="utf-8"))["files"]}  # fmt: skip
    pins = re.findall(r"^([a-z_-]+)==([\d.]+) --hash=sha256:([0-9a-f]{64})$",
                      (ROOT / "requirements-pod.txt").read_text(encoding="utf-8"), re.M)  # fmt: skip
    assert [p[0] for p in pins] == ["transformers", "peft", "accelerate", "kernels", "tomlkit"]
    local = (ROOT / "requirements-local.txt").read_text(encoding="utf-8")
    for name, version, digest in pins:
        pod_wheel = f"{name}-{version}-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
        wheel = pod_wheel if name == "kernels" else f"{name}-{version}-py3-none-any.whl"
        assert recorded[wheel] == digest, wheel
        if name in ("kernels", "tomlkit"):  # transformers' own dependencies: the laptop has them through it
            assert importlib.metadata.version(name) == version
        else:
            assert f"{name}~={version}" in local


def test_pip_check_gate_passes_only_the_pinned_baseline() -> None:
    """Owner decision 2026-12-10: the image's 5 conflicts (+ the expected vllm/transformers line) are pinned; any
    other `pip check` line fails. The planted bug is a seventh, new conflict."""
    from scripts import pip_check_gate as gate

    baseline = (ROOT / "data" / "pod-pip-check-baseline.txt").read_text(encoding="utf-8")
    pinned = gate.lines(baseline)
    assert len(pinned) == 6 and sum(s.startswith("vllm 0.34.0") for s in pinned) == 4
    assert any("transformers<5.23.0" in s for s in pinned) and any(s.startswith("torch 2.14.0") for s in pinned)
    image_after_install = "\n".join(reversed(pinned)) + "\n"
    assert gate.new_conflicts(image_after_install, baseline) == []
    assert gate.new_conflicts("No broken requirements found.\n", baseline) == []
    assert gate.new_conflicts("", baseline) == []
    planted = "planted-pkg 1.0 has requirement not-there>=9, but you have not-there 1.0."
    assert gate.new_conflicts(image_after_install + planted + "\n", baseline) == [planted]
    missing = "transformers 5.26.0 requires kernels, which is not installed."  # the first CI run's real finding
    assert gate.new_conflicts(image_after_install + missing, baseline) == [missing]
    near_miss = pinned[0].replace("1.40.0", "1.39.0")  # a changed version is a new line, not the pinned one
    assert gate.new_conflicts(near_miss, baseline) == [near_miss]


def test_pip_check_gate_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import pip_check_gate as gate

    baseline = ROOT / "data" / "pod-pip-check-baseline.txt"
    out = tmp_path / "pip-check.txt"
    out.write_text("\n".join(gate.lines(baseline.read_text(encoding="utf-8"))), encoding="utf-8")
    assert gate.main(["--output", str(out)]) == 0
    assert "PIP_CHECK_GATE PASSED" in capsys.readouterr().out
    out.write_text(out.read_text(encoding="utf-8") + "\nplanted 1.0 has requirement x>=2, but you have x 1.\n",
                   encoding="utf-8")  # fmt: skip
    assert gate.main(["--output", str(out)]) == 1
    assert "PIP_CHECK_GATE FAILED: 1 conflict(s)" in capsys.readouterr().out
    assert gate.main([]) == 0  # this machine's real `pip check` is clean
