"""GPU session tooling against a fake runpodctl and an in-process fake pod (no network, no account, $0): cap, Secure
Cloud, watchdog, code push, reachability gate, logs, adapter fetch + SHA-256 before teardown, teardown proof.
Copied from Stage 15's tests/test_pod_session.py and adapted to Stage 19's one job (docs/gpu-plan.md)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import s19
from s19.pod import http as podhttp
from s19.pod import job
from s19.pod import runpod as rp
from s19.pod.http import Reply
from s19.pod.ledger import LEDGER_RELPATH, Ledger
from scripts import pod

FAKE = Path(__file__).with_name("fake_runpodctl.py")
KEY = "rpa_FAKEKEY0123456789abcdef"
TOKEN = "t" * 48
COMMIT = "a" * 40
GPUS = [{"id": "NVIDIA L4", "secureCloud": True, "securePricePerHr": 0.69}]
CODE = b"code archive bytes " * 300
SESSION = "c-gpu-1"


class Clock:
    def __init__(self) -> None:
        self.t = datetime(2026, 12, 10, 22, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += timedelta(seconds=s)


def ok(body: bytes = b"", status: int = 200) -> Reply:
    return Reply(status, body, "fake")


def tgz(members: dict[str, bytes], link: str | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if link:
            info = tarfile.TarInfo(link)
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tar.addfile(info)
    return buf.getvalue()


RESULTS = {"training/c/training.json": b'{"steps": 500}', "training/train-c-log.jsonl": b'{"step": 1}\n'}


def answering(method, url, token, body, timeout):
    """A pod that is up: answers status, takes the code, serves its results archive."""
    if method == "PUT":
        return ok(status=201)
    return ok(tgz(RESULTS)) if url.endswith("/results.tgz") else ok(b"phase setup; now")


def no_results(method, url, token, body, timeout):
    """A pod that is up but has no results archive (the job has not packed it, or it is gone)."""
    return ok(b"", 404) if url.endswith("/results.tgz") else answering(method, url, token, body, timeout)


@pytest.fixture(autouse=True)
def no_power_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never ask Windows to hold the laptop awake, nor read its battery."""
    monkeypatch.setattr(pod, "keep_awake", lambda on, display=False: None)
    monkeypatch.setattr(pod, "on_battery", lambda: None)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"gpus": GPUS, "pods": [], "volumes": [], "create_cloud": None}), encoding="utf-8")
    monkeypatch.setenv("FAKE_RUNPOD_STATE", str(state))
    monkeypatch.setattr(pod, "commit_on_main", lambda root, commit: True)

    def fake_archive(root: Path, commit: str, dest: Path) -> dict:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(CODE)
        return {"commit": commit, "sha256": hashlib.sha256(CODE).hexdigest(), "bytes": len(CODE)}

    monkeypatch.setattr(pod, "code_archive", fake_archive)
    clock = Clock()
    root = tmp_path / "repo"
    root.mkdir()
    ctx = pod.Context(
        root,
        rp.Ctl([sys.executable, str(FAKE)], KEY, [TOKEN]),
        {"RUNPOD_API_KEY": KEY, "S19_POD_TOKEN": TOKEN},
        now=clock.now,
        sleep=clock.sleep,
        http=answering,
    )

    def read_state() -> dict:
        return json.loads(state.read_text(encoding="utf-8"))

    def set_state(**kw: object) -> None:
        s = read_state()
        s.update(kw)
        state.write_text(json.dumps(s), encoding="utf-8")

    return ctx, clock, read_state, set_state


def up(ctx: pod.Context, *extra: str, session: str = SESSION) -> int:
    argv = ["up", "--session", session, "--max-hours", "1", "--commit", COMMIT, "--no-watchdog"]
    return pod.main([*argv, *extra], ctx)


def record_of(ctx: pod.Context, session: str = SESSION) -> dict:
    return json.loads((ctx.gpu_dir / f"{session}.json").read_text(encoding="utf-8"))


def last_proof(ctx: pod.Context) -> dict:
    return json.loads((ctx.gpu_dir / "teardown-proof.jsonl").read_text(encoding="utf-8").splitlines()[-1])


def all_written_text(root: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in root.rglob("*") if p.is_file())


# ---------- up and down ----------


def test_session_up_then_down_leaves_proof_ledger_and_no_secret(world, capsys) -> None:
    ctx, clock, read_state, _ = world
    assert up(ctx) == 0
    record = record_of(ctx)
    assert record["worst_case_usd"] == 0.69 and record["cloud_type_requested"] == "SECURE"
    assert record["gpu"] == "NVIDIA L4" and record["image"] == pod.IMAGE and "@sha256:" in record["image"]
    assert record["code"]["sha256"] == hashlib.sha256(CODE).hexdigest() and record["code_pushed_utc"]
    assert "equals the listed Secure Cloud price" in record["secure_evidence"]
    assert "env" not in record["pod"]  # the pod's JSON carries its environment: never stored
    assert all(c["key_present"] for c in read_state()["calls"])
    create = next(c["argv"] for c in read_state()["calls"] if c["argv"][:2] == ["pod", "create"])
    assert KEY not in " ".join(create)
    env = json.loads(create[create.index("--env") + 1])
    assert job.script(record["code"]["sha256"], "train") in __import__("base64").b64decode(env["S19_POD_SH"]).decode()
    clock.sleep(1800)
    assert pod.main(["down", "--session", SESSION], ctx) == 0
    assert read_state()["pods"] == []
    entries = Ledger(ctx.root / LEDGER_RELPATH).entries()
    assert [(e.kind, e.step, e.micros) for e in entries] == [("gpu", SESSION, 345000)]  # 0.5 h x $0.69
    proof = last_proof(ctx)
    assert proof["clean"] and proof["pods"] == [] and proof["network_volumes"] == 0
    out = capsys.readouterr().out
    assert KEY not in out and TOKEN not in out
    assert KEY not in all_written_text(ctx.root) and TOKEN not in all_written_text(ctx.root)


def test_pod_reporting_another_cloud_is_deleted_at_once(world) -> None:
    ctx, _, read_state, set_state = world
    set_state(create_cloud="COMMUNITY")
    assert up(ctx) == 2
    assert read_state()["pods"] == []
    record = record_of(ctx)
    assert record["ended_utc"] and "not SECURE" in record["note"]
    assert [e.step for e in Ledger(ctx.root / LEDGER_RELPATH).entries()] == [SESSION]  # recorded, even when tiny


def test_pod_without_secure_evidence_is_deleted(world) -> None:
    ctx, _, read_state, set_state = world
    set_state(create_price=0.22)  # no cloudType and a price that is not the Secure listing
    assert up(ctx) == 2
    assert read_state()["pods"] == []


def test_failed_create_deletes_any_pod_it_left(world) -> None:
    ctx, _, read_state, set_state = world
    set_state(fail_create="after")
    assert up(ctx) == 2
    assert read_state()["pods"] == [] and record_of(ctx)["ended_utc"]


def test_failed_create_error_text_is_masked(world, capsys) -> None:
    ctx, _, _, set_state = world
    set_state(fail_create="before")
    assert up(ctx) == 2
    out = capsys.readouterr().out
    assert "[masked]" in out and KEY not in out


def test_second_pod_refused_and_names_written_once(world) -> None:
    ctx, _, _, _ = world
    assert up(ctx) == 0
    assert up(ctx, session="c-gpu-2") == 2  # one Stage 19 pod at a time
    assert pod.main(["down", "--session", SESSION], ctx) == 0
    assert up(ctx) == 2  # the same session name again


def test_cap_refuses_a_session_that_could_pass_it(world, capsys) -> None:
    ctx, _, read_state, _ = world
    led = Ledger(ctx.root / LEDGER_RELPATH)
    led.settle("gpu", led.reserve("gpu", 0.10), 0.10, step="earlier")
    assert up(ctx) == 2  # $0.10 spent + $0.69 worst case > $0.69
    assert "worst case $0.6900 > what is left of the GPU cap ($0.5900)" in capsys.readouterr().out
    assert ["pod", "create"] not in [c["argv"][:2] for c in read_state()["calls"]]
    assert pod.main(["estimate", "--hours", "0.5"], ctx) == 0
    assert "NVIDIA L4 Secure Cloud $0.69/h; 0.5 h worst case $0.3" in capsys.readouterr().out


def test_open_sessions_count_against_the_cap(world) -> None:
    ctx, _, _, _ = world
    ctx.gpu_dir.mkdir(parents=True)
    (ctx.gpu_dir / "other.json").write_text(json.dumps({"session": "other", "worst_case_usd": 0.30,
                                                        "ended_utc": None}), encoding="utf-8")  # fmt: skip
    assert up(ctx) == 2


def test_commit_must_be_on_main(world, monkeypatch) -> None:
    ctx, _, read_state, _ = world
    monkeypatch.setattr(pod, "commit_on_main", lambda root, commit: False)
    assert up(ctx) == 2
    assert read_state().get("calls", []) == []  # refused before any runpodctl call


def test_code_archive_is_git_archive_of_tracked_files_only(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / ".gitignore").write_text(".env\n", encoding="utf-8")
    (repo / "a.py").write_text("print(1)\n", encoding="utf-8")
    (repo / ".env").write_text("RUNPOD_API_KEY=secret\n", encoding="utf-8")
    subprocess.run([*git, "add", ".gitignore", "a.py"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    (repo / "a.py").write_text("print(2)\n", encoding="utf-8")  # uncommitted: not in the archive
    info = pod.code_archive(repo, commit, tmp_path / "out" / "code.tgz")
    data = (tmp_path / "out" / "code.tgz").read_bytes()
    assert info["sha256"] == hashlib.sha256(data).hexdigest() and info["bytes"] == len(data)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        names = tar.getnames()
        assert sorted(names) == [".gitignore", "a.py"]
        assert tar.extractfile("a.py").read() == b"print(1)\n"


# ---------- the watchdog ----------


def write_started(ctx: pod.Context, session: str) -> None:
    with pod._watchdog_log(ctx, session).open("a", encoding="utf-8") as f:
        f.write(f"2026-12-10T22:00:00+00:00 {session} watchdog started (pid 1; deadline x)\n")


def test_watchdog_starts_before_the_create(world, monkeypatch) -> None:
    ctx, _, read_state, _ = world
    seen: list[list[str]] = []

    def start(c: pod.Context, s: str) -> None:
        seen.append([x["argv"][1] for x in read_state().get("calls", [])])
        write_started(c, s)

    monkeypatch.setattr(pod, "_start_watchdog", start)
    argv = ["up", "--session", SESSION, "--max-hours", "1", "--commit", COMMIT]
    assert pod.main(argv, ctx) == 0
    assert len(seen) == 1 and "create" not in seen[0]
    assert record_of(ctx)["deadline_utc"]


def test_up_creates_nothing_until_the_watchdog_says_started(world, monkeypatch, capsys) -> None:
    ctx, clock, read_state, _ = world
    monkeypatch.setattr(pod, "_start_watchdog", lambda c, s: None)  # a watchdog that never comes up
    t0 = clock.t
    assert pod.main(["up", "--session", SESSION, "--max-hours", "1", "--commit", COMMIT], ctx) == 2
    assert "no 'started' line" in capsys.readouterr().out
    assert "create" not in [x["argv"][1] for x in read_state().get("calls", [])] and read_state()["pods"] == []
    assert (clock.t - t0).total_seconds() == pod.WATCHDOG_START_S
    record = record_of(ctx)
    assert record["ended_utc"] and "refused before the create" in record["note"] and record["pod"] is None
    assert rp.open_worst_case([record]) == 0


def test_up_ignores_an_old_started_line(world, monkeypatch, capsys) -> None:
    ctx, _, read_state, _ = world
    ctx.gpu_dir.mkdir(parents=True, exist_ok=True)
    write_started(ctx, SESSION)  # left by an earlier watchdog: must not count
    monkeypatch.setattr(pod, "_start_watchdog", lambda c, s: None)
    argv = ["up", "--session", SESSION, "--max-hours", "1", "--commit", COMMIT]
    assert pod.main(argv, ctx) == 2 and read_state()["pods"] == []
    (ctx.gpu_dir / f"{SESSION}.json").unlink()  # test only: sessions are written once
    monkeypatch.setattr(pod, "_start_watchdog", write_started)
    assert pod.main(argv, ctx) == 0
    assert f"watchdog: 2026-12-10T22:00:00+00:00 {SESSION} watchdog started" in capsys.readouterr().out


def test_watchdog_deletes_the_pod_at_the_deadline_and_writes_started_first(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    capsys.readouterr()
    assert pod.main(["watchdog", "--session", SESSION], ctx) == 0  # runs to the 1 h deadline on the fake clock
    lines = capsys.readouterr().out.splitlines()
    assert f" {SESSION} watchdog started (pid " in lines[0]
    assert sum(f" {SESSION} watchdog alive" in x for x in lines) == 1
    assert any(f"deadline reached: fetching what the pod still has, then deleting {SESSION}" in x for x in lines)
    assert read_state()["pods"] == [] and record_of(ctx)["ended_utc"] and last_proof(ctx)["clean"]
    record = record_of(ctx)
    assert record["results_fetched"]["files"] == 2  # fetched first, then deleted
    assert datetime.fromisoformat(record["ended_utc"]) <= datetime.fromisoformat(record["deadline_utc"])
    ctx.gpu_dir.joinpath(f"{SESSION}.watchdog.log").write_text(lines[0] + "\n", encoding="utf-8")
    assert pod._watchdog_started(ctx, SESSION, 0) == lines[0]  # the gate reads exactly what the watchdog writes


def test_watchdog_deletes_at_its_deadline_even_with_no_results_and_says_so(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    timeouts: list[float] = []

    def http(method, url, token, body, timeout):
        timeouts.append(timeout)
        return no_results(method, url, token, body, timeout)

    ctx.http = http
    assert pod.main(["watchdog", "--session", SESSION], ctx) == 0
    out = capsys.readouterr().out
    assert "WITHOUT its results archive (forced)" in out and read_state()["pods"] == [] and last_proof(ctx)["clean"]
    assert "results_fetched" not in record_of(ctx)
    assert max(timeouts) <= pod.FORCED_FETCH_TIMEOUT_S  # short tries: the delete still lands by the deadline
    assert 2 * pod.FORCED_FETCH_TIMEOUT_S + 30 < pod.WATCHDOG_FETCH_LEAD_S


# ---------- down requires the results (Stage 19, 2026-12-11, after c-gpu-1) ----------


def test_planted_bug_the_c_gpu_1_slip_wait_then_down_without_fetch_still_gets_the_results(world, capsys) -> None:
    """The planted bug is the real slip: `wait` ends with the job done, the operator skips `fetch` and runs `down`.
    `down` must fetch the results itself before deleting anything."""
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    served: list[str] = []
    ctx.http = adapter_pod([b"phase done; now"], packed(), served)
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "60"], ctx) == 0
    assert "results.tgz" not in served and read_state()["pods"]  # wait never fetches the results on success
    assert pod.main(["down", "--session", SESSION], ctx) == 0  # no `fetch` run: the slip
    assert served.index("results.tgz") < len(served) and read_state()["pods"] == []
    assert (ctx.gpu_dir / SESSION / "results" / "training" / "c" / "training.json").exists()
    assert record_of(ctx)["results_fetched"]["files"] == 1


def test_down_refuses_and_keeps_the_pod_when_the_results_cannot_be_fetched(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    ctx.http = no_results
    assert pod.main(["down", "--session", SESSION], ctx) == pod.DOWN_NO_RESULTS
    out = capsys.readouterr().out
    assert "REFUSED: the results of c-gpu-1 are not on the laptop, so the pod stays up" in out and "--force" in out
    assert read_state()["pods"] and not record_of(ctx).get("ended_utc")  # nothing deleted, no cost settled
    assert Ledger(ctx.root / LEDGER_RELPATH).entries() == []
    ctx.http = answering  # the archive appears: `fetch`, then `down` goes ahead
    assert pod.main(["fetch", "--session", SESSION], ctx) == 0
    assert pod.main(["down", "--session", SESSION], ctx) == 0 and read_state()["pods"] == []


def test_a_broken_results_archive_does_not_count_as_fetched(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0

    def broken(method, url, token, body, timeout):
        return (
            ok(b"not a tar archive") if url.endswith("/results.tgz") else answering(method, url, token, body, timeout)
        )

    ctx.http = broken
    assert pod.main(["down", "--session", SESSION], ctx) == pod.DOWN_NO_RESULTS
    assert read_state()["pods"] and "results_fetched" not in record_of(ctx)


def test_down_force_still_tries_to_fetch_first_then_tears_down(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    asked: list[str] = []

    def http(method, url, token, body, timeout):
        asked.append(url.rsplit("/", 1)[-1])
        return no_results(method, url, token, body, timeout)

    ctx.http = http
    assert pod.main(["down", "--session", SESSION, "--force"], ctx) == 0
    assert "results.tgz" in asked and "WITHOUT its results archive (forced)" in capsys.readouterr().out
    assert read_state()["pods"] == [] and last_proof(ctx)["clean"]
    ctx2_asked = len(asked)
    assert pod.main(["down", "--session", SESSION], ctx) == 0  # already down: just the proof, no refusal
    assert len(asked) == ctx2_asked


def test_down_with_results_already_fetched_does_not_fetch_again(world) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    assert pod.main(["fetch", "--session", SESSION], ctx) == 0
    asked: list[str] = []

    def http(method, url, token, body, timeout):
        asked.append(url.rsplit("/", 1)[-1])
        return no_results(method, url, token, body, timeout)

    ctx.http = http
    assert pod.main(["down", "--session", SESSION], ctx) == 0
    assert "results.tgz" not in asked and read_state()["pods"] == []


def test_watchdog_exits_when_the_session_is_already_down(world) -> None:
    ctx, _, _, _ = world
    assert up(ctx) == 0
    assert pod.main(["down", "--session", SESSION], ctx) == 0
    before = len(Ledger(ctx.root / LEDGER_RELPATH).entries())
    assert pod.main(["watchdog", "--session", SESSION], ctx) == 0
    assert len(Ledger(ctx.root / LEDGER_RELPATH).entries()) == before


def test_up_gives_the_pod_a_deadline_before_the_watchdog(world) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    record = record_of(ctx)
    in_pod = datetime.fromisoformat(record["in_pod_deadline_utc"])
    laptop = datetime.fromisoformat(record["deadline_utc"])
    assert laptop - in_pod == timedelta(minutes=pod.IN_POD_MARGIN_MIN)
    create = next(c["argv"] for c in read_state()["calls"] if c["argv"][:2] == ["pod", "create"])
    pod_env = json.loads(create[create.index("--env") + 1])
    assert pod_env["S19_DEADLINE_EPOCH"] == str(int(in_pod.timestamp()))
    assert not any(k.startswith("RUNPOD") for k in pod_env)
    argv = ["up", "--session", "short", "--max-hours", "0.2", "--commit", COMMIT, "--no-watchdog"]
    assert pod.main(argv, ctx) == 2  # 12 minutes leaves no room for the job before the in-pod stop
    argv = ["up", "--session", "long", "--max-hours", "1.5", "--commit", COMMIT, "--no-watchdog"]
    assert pod.main(argv, ctx) == 2  # longer than the owner's 1 h


def test_proof_fails_while_anything_is_left(world) -> None:
    ctx, _, _, set_state = world
    set_state(pods=[{"id": "x", "name": "someone-else"}])
    assert pod.main(["proof"], ctx) == 8
    set_state(pods=[], volumes=[{"id": "v"}])
    assert pod.main(["proof"], ctx) == 8
    set_state(volumes=[])
    assert pod.main(["proof"], ctx) == 0


# ---------- `up` pushes the code itself ----------


def test_up_waits_for_the_pod_then_pushes_the_code(world, capsys) -> None:
    ctx, clock, read_state, _ = world
    start = clock.now()
    sent: list[tuple[str, str, bytes | None]] = []

    def http(method, url, token, body, timeout):
        sent.append((method, url.rsplit("/", 1)[-1], body))
        assert token == TOKEN
        if (clock.now() - start).total_seconds() < 95:
            return None  # still booting
        return answering(method, url, token, body, timeout)

    ctx.http = http
    assert up(ctx) == 0
    assert (clock.now() - start).total_seconds() >= 95
    puts = [s for s in sent if s[0] == "PUT"]
    assert puts == [("PUT", "code.tgz", CODE)]
    out = capsys.readouterr().out
    assert "pushed code.tgz" in out and TOKEN not in out
    assert read_state()["pods"]  # up leaves the pod running for `wait`


def test_up_tears_down_when_the_push_keeps_failing(world, capsys) -> None:
    ctx, _, read_state, _ = world
    calls: list[tuple[str, str]] = []

    def http(method, url, token, body, timeout):
        calls.append((method, url.rsplit("/", 1)[-1]))
        return ok(b"", 500) if method == "PUT" else ok(b"phase setup; now")

    ctx.http = http
    assert up(ctx) == pod.UP_CODE_NOT_PUSHED
    out = capsys.readouterr().out
    assert f"(try {pod.PUSH_TRIES} of {pod.PUSH_TRIES})" in out and "CODE NOT PUSHED" in out
    assert [c for c in calls if c[0] == "PUT"] == [("PUT", "code.tgz")] * pod.PUSH_TRIES
    assert read_state()["pods"] == [] and ("GET", "setup.log") in calls  # logs saved, then torn down
    assert last_proof(ctx)["clean"]


def test_up_tears_down_when_the_pod_never_answers(world, capsys) -> None:
    ctx, clock, read_state, _ = world
    ctx.http = lambda method, url, token, body, timeout: None
    start = clock.now()
    assert up(ctx) == pod.UP_CODE_NOT_PUSHED
    assert (clock.now() - start).total_seconds() >= pod.BOOT_WITHIN_S + pod.REACH_AFTER_BOOT_S
    assert "CODE NOT PUSHED: the pod did not answer" in capsys.readouterr().out
    assert read_state()["pods"] == [] and record_of(ctx)["reachability"]["reached"] is False


def test_up_refuses_to_push_an_archive_that_changed_on_the_laptop(world, capsys) -> None:
    ctx, _, read_state, _ = world
    sent: list[str] = []

    def http(method, url, token, body, timeout):
        if method == "PUT":
            sent.append(url)
            return ok(status=201)
        (ctx.gpu_dir / SESSION / job.CODE_NAME).write_bytes(b"changed")  # between `git archive` and the push
        return ok(b"phase setup; now")

    ctx.http = http
    assert up(ctx) == pod.UP_CODE_NOT_PUSHED
    assert sent == [] and read_state()["pods"] == []
    assert "archive changed on the laptop" in capsys.readouterr().out


# ---------- wait: the reachability gate, logs, failures ----------


def test_client_sends_an_honest_user_agent_and_the_token_only_in_its_header() -> None:
    import httpx2

    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(403, headers={"server": "cloudflare"}, content=b"blocked")

    reply = podhttp.request("GET", "https://pod1-8000.proxy.runpod.net/status", TOKEN,
                            transport=httpx2.MockTransport(handler))  # fmt: skip
    assert reply == Reply(403, b"blocked", "cloudflare")
    ua = seen[0].headers["user-agent"]
    assert ua == f"stage19-small-model-routing/{s19.__version__}" == podhttp.USER_AGENT
    assert "Mozilla" not in ua and "python-urllib" not in ua.lower()
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}" and TOKEN not in str(seen[0].url)

    def down(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    assert podhttp.request("GET", "https://x/status", TOKEN, transport=httpx2.MockTransport(down)) is None


def test_wait_saves_redacted_logs_and_stops_when_done(world) -> None:
    ctx, _, _, _ = world
    assert up(ctx) == 0
    seen = []

    def http(method, url, token, body, timeout):
        seen.append((method, token))
        name = url.rsplit("/", 1)[-1]
        text = {"status": "phase done; now", "job.log": f"ok\nToken={TOKEN}\nJOB_EXIT 0"}.get(name, "facts")
        return ok(text.encode())

    ctx.http = http
    assert pod.main(["wait", "--session", SESSION, "--every-s", "1", "--timeout-s", "5"], ctx) == 0
    saved = (ctx.gpu_dir / SESSION / "job.log").read_text(encoding="utf-8")
    assert TOKEN not in saved and "[masked]" in saved
    assert all(s == ("GET", TOKEN) for s in seen)
    assert record_of(ctx)["reachability"]["reached"] is True


def test_reachability_gate_tears_down_when_the_proxy_answers_403(world, capsys) -> None:
    """Stage 15 probe-2 billed 45 minutes against a 403; the gate stops 5 minutes after boot and tears down."""
    ctx, clock, read_state, _ = world
    assert up(ctx) == 0
    start = clock.now()
    ctx.http = lambda method, url, token, body, timeout: Reply(403, b"", "cloudflare")
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "3600"], ctx) == 10
    assert read_state()["pods"] == []
    elapsed = (clock.now() - start).total_seconds()
    assert pod.REACH_AFTER_BOOT_S - 60 <= elapsed <= pod.REACH_AFTER_BOOT_S + 30  # fake pod booted 60 s before
    record = record_of(ctx)
    assert (
        record["reachability"]["reached"] is False and "HTTP 403 (cloudflare)" in record["reachability"]["last_answer"]
    )
    assert record["ended_utc"] and last_proof(ctx)["clean"]
    assert "UNREACHABLE" in capsys.readouterr().out


def test_reachability_gate_when_the_container_never_starts(world) -> None:
    ctx, _, read_state, set_state = world
    assert up(ctx) == 0
    set_state(uptime=0)
    ctx.http = lambda method, url, token, body, timeout: None
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "3600"], ctx) == 11
    assert read_state()["pods"] == []


def test_a_hanging_create_is_refused_cleaned_up_and_prints_no_token(world, capsys) -> None:
    ctx, _, read_state, set_state = world
    ctx.ctl.timeout_s = 10  # Stage 15 row 83: 3 s was too short on a loaded laptop; the fake hangs for 30 s
    set_state(fail_create="hang")
    assert up(ctx) == 2
    out = capsys.readouterr().out
    assert "did not answer within 10 s" in out and TOKEN not in out and KEY not in out
    set_state(fail_create=None)
    assert read_state()["pods"] == []
    record = record_of(ctx)
    assert record["ended_utc"] and [p["name"] for p in record["deleted_at_down"]] == [f"s19-{SESSION}"]
    assert TOKEN not in all_written_text(ctx.root)


def test_wait_stops_on_a_crash_loop(world) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    uptimes = iter([300, 20, 400, 10, 500])
    ctx.ctl.get = lambda pod_id, env: {"uptimeSeconds": next(uptimes)}
    ctx.http = lambda method, url, token, body, timeout: ok(b"phase job; now")
    assert pod.main(["wait", "--session", SESSION, "--every-s", "1", "--timeout-s", "10"], ctx) == 9
    assert read_state()["pods"] == []


def test_failed_phase_saves_logs_and_results_then_tears_down(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    pages = {"status": b"phase failed 97; now", "pip.log": f"ERROR: hash mismatch Token={TOKEN}\nPIP_FAILED\n".encode(),
             "info.txt": b"facts", "results.tgz": tgz({"summary.json": b"{}"})}  # fmt: skip
    order: list[str] = []

    def http(method, url, token, body, timeout):
        order.append(url.rsplit("/", 1)[-1])
        page = pages.get(url.rsplit("/", 1)[-1])
        return ok(page) if page is not None else ok(b"", 404)

    ctx.http = http
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "3600"], ctx) == 1
    logs = ctx.gpu_dir / SESSION
    pip = (logs / "pip.log").read_text(encoding="utf-8")
    assert TOKEN not in pip and "[masked]" in pip and "PIP_FAILED" in pip
    assert (logs / "results" / "summary.json").exists()
    assert order.index("pip.log") < order.index("results.tgz")  # logs first, then results, then teardown
    assert read_state()["pods"] == [] and last_proof(ctx)["clean"]
    out = capsys.readouterr().out
    assert "PIP_FAILED" in out and TOKEN not in out


def test_teardown_runs_even_when_saving_logs_fails(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0

    def http(method, url, token, body, timeout):
        if url.endswith("/status"):
            return ok(b"phase failed 97; now")
        raise OSError("disk full")

    ctx.http = http
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "3600"], ctx) == 1
    assert read_state()["pods"] == []
    out = capsys.readouterr().out
    assert "saving the logs failed (OSError)" in out and "no results archive fetched" in out


def test_wait_timeout_tears_down(world) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    ctx.http = lambda method, url, token, body, timeout: ok(b"phase job; now")
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "120"], ctx) == 12
    assert read_state()["pods"] == []


def job_pages(clock: Clock, served: list[str]):
    def http(method, url, token, body, timeout):
        name = url.rsplit("/", 1)[-1]
        served.append(name)
        if name == "status":
            return ok(b"phase job; now")
        if name == "job.log":
            return ok(f"step at {clock.now().isoformat()} Token={TOKEN}\n".encode())
        return ok(b"", 404)

    return http


def test_wait_saves_masked_logs_every_five_minutes(world, capsys) -> None:
    ctx, clock, read_state, _ = world
    assert up(ctx) == 0
    assert pod.LOGS_EVERY_S == 300 and "summary.json" in pod.POD_LOGS
    served: list[str] = []
    ctx.http = job_pages(clock, served)
    start = clock.now()
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "1200"], ctx) == 12
    assert served.count("job.log") == 5  # at 0, 5, 10 and 15 minutes, then the one before the teardown
    out = capsys.readouterr().out
    assert out.count("logs saved") == 5 and TOKEN not in out
    saved = (ctx.gpu_dir / SESSION / "job.log").read_text(encoding="utf-8")
    assert TOKEN not in saved and saved.startswith(f"step at {(start + timedelta(seconds=1200)).isoformat()}")
    assert read_state()["pods"] == []


def test_pod_not_found_counts_as_gone_and_the_teardown_is_proved(world, capsys) -> None:
    """Stage 15 probe-3b: the pod deleted itself (in-pod deadline) and `wait` crashed. Now: gone, logs kept, proof."""
    ctx, clock, _, set_state = world
    assert up(ctx) == 0
    served: list[str] = []
    ctx.http = job_pages(clock, served)
    real_get, calls = ctx.ctl.get, {"n": 0}

    def get(pod_id, env):
        calls["n"] += 1
        if calls["n"] == 25:
            set_state(pods=[])
        return real_get(pod_id, env)

    ctx.ctl.get = get
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "3600"], ctx) == pod.WAIT_GONE
    out = capsys.readouterr().out
    assert "the pod is gone" in out and "not found" in out and TOKEN not in out
    record = record_of(ctx)
    assert record["gone_at_wait_utc"] and record["ended_utc"] and record["estimated_cost_usd"] > 0
    assert last_proof(ctx)["clean"] and "0 pods, 0 network volumes" in out


def test_a_runpodctl_error_that_lasts_is_tried_again_then_saved_and_torn_down(world, capsys) -> None:
    ctx, clock, read_state, _ = world
    assert up(ctx) == 0
    served: list[str] = []
    ctx.http = job_pages(clock, served)
    tries = {"n": 0}

    def get(pod_id, env):
        tries["n"] += 1
        raise rp.Refused("runpodctl pod get did not answer within 180 s")

    ctx.ctl.get = get
    t0 = clock.t
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "600"], ctx) == pod.WAIT_CTL_ERROR
    out = capsys.readouterr().out
    assert tries["n"] == pod.CTL_TRIES == 3 and (clock.t - t0).total_seconds() == 2 * pod.CTL_RETRY_S
    assert "(try 3 of 3)" in out and "the pod is gone" not in out and "job.log" in served
    assert read_state()["pods"] == [] and last_proof(ctx)["clean"]


def test_a_runpodctl_error_that_passes_is_retried_and_wait_goes_on(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    ctx.http = lambda method, url, token, body, timeout: ok(b"phase done; now")
    real_get, tries = ctx.ctl.get, {"n": 0}

    def get(pod_id, env):
        tries["n"] += 1
        if tries["n"] == 1:
            raise OSError("the network went away")
        return real_get(pod_id, env)

    ctx.ctl.get = get
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "600"], ctx) == 0
    assert "runpodctl pod get failed (try 1 of 3): OSError: the network went away" in capsys.readouterr().out
    assert read_state()["pods"]


def test_a_teardown_that_keeps_failing_is_never_silent(world, capsys) -> None:
    ctx, clock, read_state, _ = world
    assert up(ctx) == 0
    ctx.http = job_pages(clock, [])

    def fail(*a, **k):
        raise rp.Refused("runpodctl pod list did not answer within 180 s")

    ctx.ctl.get = fail
    ctx.ctl.pods = fail
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "600"], ctx) == 2
    out = capsys.readouterr().out
    assert f"REFUSED: TEARDOWN NOT PROVEN for {SESSION}" in out and f"pod.py down --session {SESSION}" in out
    assert "runpodctl teardown failed (try 3 of 3)" in out and read_state()["pods"]


def test_wait_holds_the_laptop_and_screen_awake_and_warns_on_battery(world, monkeypatch, capsys) -> None:
    ctx, _, _, _ = world
    assert up(ctx) == 0
    calls: list[tuple[bool, bool]] = []
    monkeypatch.setattr(pod, "keep_awake", lambda on, display=False: calls.append((on, display)))
    monkeypatch.setattr(pod, "on_battery", lambda: True)
    ctx.http = lambda method, url, token, body, timeout: ok(b"phase done; now")
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "600"], ctx) == 0
    assert calls == [(True, True), (False, False)]
    assert "WARNING: the laptop is on battery" in capsys.readouterr().out
    calls.clear()

    def boom(pod_id, env):
        raise KeyboardInterrupt

    ctx.ctl.get = boom
    with pytest.raises(KeyboardInterrupt):
        pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "600"], ctx)
    assert calls == [(True, True), (False, False)]


def test_up_warns_on_battery(world, monkeypatch, capsys) -> None:
    ctx, _, _, _ = world
    monkeypatch.setattr(pod, "on_battery", lambda: True)
    assert up(ctx) == 0
    assert "WARNING: the laptop is on battery" in capsys.readouterr().out


def test_down_survives_the_pod_deleting_itself_meanwhile(world, capsys) -> None:
    ctx, _, read_state, set_state = world
    assert up(ctx) == 0

    def delete(pod_id, env):
        set_state(pods=[])
        raise rp.Refused(f"runpodctl pod delete exit 1: Error: pod {pod_id} not found")

    ctx.ctl.delete = delete
    assert pod.main(["down", "--session", SESSION], ctx) == 0
    assert read_state()["pods"] == [] and "went by itself" in capsys.readouterr().out


def test_safe_extract_refuses_escapes_and_links(tmp_path: Path) -> None:
    assert pod.safe_extract(tgz({"./summary.json": b"{}", "training/c/training.json": b""}), tmp_path / "a") == [
        "./summary.json",
        "training/c/training.json",
    ]
    with pytest.raises(rp.Refused, match="outside"):
        pod.safe_extract(tgz({"../evil": b"x"}), tmp_path / "b")
    with pytest.raises(rp.Refused, match="plain file"):
        pod.safe_extract(tgz({}, link="link"), tmp_path / "c")


# ---------- the adapter: fetched and checked before any teardown ----------

ADAPTER = b"lora-adapter-bytes" * 500


def packed(body: bytes = ADAPTER) -> dict:
    return {"c.tgz": {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}}


def adapter_pod(status: list[bytes], pack: dict, served: list[str], body: bytes = ADAPTER):
    polls = {"n": 0}

    def http(method, url, token, b, timeout):
        name = url.rsplit("/", 1)[-1]
        served.append(name)
        if name == "status":
            polls["n"] += 1
            return ok(status[min(polls["n"], len(status)) - 1])
        if name == "summary.json":
            return ok(json.dumps({"task": "train", "adapters": pack}).encode())
        if name == "c.tgz" and name in pack:
            return ok(body)
        if name == "results.tgz":
            return ok(tgz({"training/c/training.json": b'{"steps": 500}'}))
        return ok(b"", 404)

    return http


def test_wait_fetches_the_adapter_as_soon_as_it_is_packed(world, capsys) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    pack: dict = {}
    served: list[str] = []
    inner = adapter_pod([b"phase job; now"] * 4 + [b"phase done; now"], pack, served)

    def http(method, url, token, b, timeout):
        if served.count("status") == 2:
            pack.update(packed())
        return inner(method, url, token, b, timeout)

    ctx.http = http
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "3600"], ctx) == 0
    assert served.count("c.tgz") == 1
    digest = hashlib.sha256(ADAPTER).hexdigest()
    assert (ctx.root / pod.ADAPTER_DIR / SESSION / "c.tgz").read_bytes() == ADAPTER
    recorded = json.loads((ctx.root / pod.ADAPTER_RECORD).read_text(encoding="utf-8"))
    assert recorded == {SESSION: {"name": "c.tgz", "sha256": digest, "bytes": len(ADAPTER), "commit": COMMIT}}
    assert record_of(ctx)["adapter_fetched"]["sha256"] == digest
    assert read_state()["pods"]  # a finished job is torn down by hand, after the results
    out = capsys.readouterr().out
    assert "matches" in out and "WARNING" not in out and TOKEN not in out
    assert pod.main(["fetch", "--session", SESSION], ctx) == 0
    assert (ctx.gpu_dir / SESSION / "results" / "training" / "c" / "training.json").exists()
    assert pod.main(["down", "--session", SESSION], ctx) == 0
    assert read_state()["pods"] == [] and served.count("c.tgz") == 1  # not fetched again


def test_an_adapter_that_does_not_match_is_never_kept(world, capsys) -> None:
    ctx, _, _, _ = world
    assert up(ctx) == 0
    served: list[str] = []
    ctx.http = adapter_pod([b"phase done; now"], packed(), served, body=ADAPTER[:-1] + b"X")
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "60"], ctx) == 0
    assert not (ctx.root / pod.ADAPTER_DIR / SESSION / "c.tgz").exists()
    assert not (ctx.root / pod.ADAPTER_RECORD).exists()
    out = capsys.readouterr().out
    assert "not the bytes the pod reported" in out and "WARNING: the adapter is not on the laptop yet" in out
    ctx.http = adapter_pod([b"phase done; now"], {"c.tgz": {"sha256": "short", "bytes": 1}}, served)
    assert pod.main(["down", "--session", SESSION], ctx) == 0  # down tries once more; still no valid entry
    assert "has no SHA-256" in capsys.readouterr().out and not (ctx.root / pod.ADAPTER_RECORD).exists()


def test_a_failed_session_fetches_its_adapter_before_the_teardown(world) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    served: list[str] = []
    ctx.http = adapter_pod([b"phase deadline; in-pod deadline"], packed(), served)
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "600"], ctx) == 1
    assert served.index("job.log") < served.index("c.tgz") < served.index("results.tgz")
    assert (ctx.root / pod.ADAPTER_DIR / SESSION / "c.tgz").read_bytes() == ADAPTER
    assert read_state()["pods"] == []


def test_down_fetches_an_adapter_still_on_the_pod_first(world) -> None:
    ctx, _, read_state, _ = world
    assert up(ctx) == 0
    served: list[str] = []
    ctx.http = adapter_pod([b"phase done; now"], packed(), served)
    assert pod.main(["down", "--session", SESSION], ctx) == 0
    assert served.count("c.tgz") == 1 and read_state()["pods"] == []
    assert (ctx.root / pod.ADAPTER_DIR / SESSION / "c.tgz").exists()


# ---------- the whole flow on the fake pod, no manual step ----------


class FakePod:
    """The pod's side, in process and on the test clock: silent until booted; then setup until the code arrives
    (checked against the SHA-256 in its environment, as the wrapper does), the job, the adapter packed, done."""

    def __init__(self, clock: Clock, code_sha256: str, boot_s: float = 90, train_s: float = 600) -> None:
        self.clock, self.code_sha256, self.boot_s, self.train_s = clock, code_sha256, boot_s, train_s
        self.t0 = clock.now()
        self.phase, self.job_started = "setup", None
        self.calls: list[tuple[str, str]] = []
        self.adapters: dict = {}

    def http(self, method, url, token, body, timeout):
        name = url.rsplit("/", 1)[-1]
        self.calls.append((method, name))
        assert token == TOKEN
        if (self.clock.now() - self.t0).total_seconds() < self.boot_s:
            return None
        if method == "PUT":
            if name == "code.tgz":
                if hashlib.sha256(body).hexdigest() == self.code_sha256:
                    self.phase, self.job_started = "job", self.clock.now()
                else:
                    self.phase = "failed 98"
            return ok(status=201)
        if self.phase == "job" and (self.clock.now() - self.job_started).total_seconds() >= self.train_s:
            self.adapters, self.phase = packed(), "done"
        if name == "status":
            return ok(f"phase {self.phase}; now".encode())
        if name == "summary.json":
            return ok(json.dumps({"task": "train", "adapters": self.adapters}).encode())
        if name == "c.tgz":
            return ok(ADAPTER if self.adapters else b"")
        if name == "results.tgz":
            return ok(tgz({"training/c/training.json": b'{"steps": 500}'}) if self.phase == "done" else b"")
        if name in pod.POD_LOGS:
            return ok(f"{name} at {self.clock.now().isoformat()}\n".encode())
        return ok(b"", 404)


def test_rehearsal_end_to_end_with_no_manual_step(world, monkeypatch, capsys) -> None:
    ctx, clock, read_state, _ = world
    fake = FakePod(clock, hashlib.sha256(CODE).hexdigest())
    ctx.http = fake.http
    order: list[str] = []
    monkeypatch.setattr(pod, "_start_watchdog", lambda c, s: (order.append("watchdog"), write_started(c, s)))
    start = clock.now()
    assert pod.main(["up", "--session", SESSION, "--max-hours", "1", "--commit", COMMIT], ctx) == 0
    order += [c["argv"][1] for c in read_state()["calls"] if c["argv"][:2] == ["pod", "create"]]
    assert order == ["watchdog", "create"]
    assert ("PUT", "code.tgz") in fake.calls and fake.phase == "job"
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "3600"], ctx) == 0
    assert (ctx.root / pod.ADAPTER_DIR / SESSION / "c.tgz").read_bytes() == ADAPTER
    assert pod.main(["fetch", "--session", SESSION], ctx) == 0
    assert pod.main(["down", "--session", SESSION], ctx) == 0
    record = record_of(ctx)
    assert record["adapter_fetched"] and record["reachability"]["reached"] and record["ended_utc"]
    assert read_state()["pods"] == [] and last_proof(ctx)["clean"]
    minutes = (clock.now() - start).total_seconds() / 60
    assert minutes < 15 and record["estimated_cost_usd"] < 0.69 * 15 / 60 + 0.01
    out = capsys.readouterr().out
    assert TOKEN not in out and KEY not in out
    assert TOKEN not in all_written_text(ctx.root) and KEY not in all_written_text(ctx.root)


def test_rehearsal_a_corrupted_push_fails_the_job_and_tears_down(world, capsys) -> None:
    ctx, clock, read_state, _ = world
    fake = FakePod(clock, "0" * 64)  # the pod expects another archive: the wrapper's check fails (exit 98)
    ctx.http = fake.http
    assert up(ctx) == 0
    assert pod.main(["wait", "--session", SESSION, "--every-s", "30", "--timeout-s", "3600"], ctx) == 1
    assert read_state()["pods"] == [] and last_proof(ctx)["clean"]
    assert not (ctx.root / pod.ADAPTER_DIR / SESSION / "c.tgz").exists()
