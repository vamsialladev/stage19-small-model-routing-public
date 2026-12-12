"""GPU session on RunPod Secure Cloud: one pod, inside the cap, watched, deleted with proof. Copied from Stage 15's
`scripts/pod.py` (ADR 0009 there) and cut down to Stage 19's one job (docs/gpu-plan.md): retrain arm C.

    .venv\\Scripts\\python.exe scripts\\pod.py preflight
    .venv\\Scripts\\python.exe scripts\\pod.py estimate --hours 1
    .venv\\Scripts\\python.exe scripts\\pod.py up --session c-gpu-1 --max-hours 1
    .venv\\Scripts\\python.exe scripts\\pod.py wait --session c-gpu-1
    .venv\\Scripts\\python.exe scripts\\pod.py fetch --session c-gpu-1
    .venv\\Scripts\\python.exe scripts\\pod.py down --session c-gpu-1
    .venv\\Scripts\\python.exe scripts\\pod.py proof

`up` refuses unless the preflight is READY; the commit is on `origin/main`; no other Stage 19 pod exists; and the GPU
spend so far, plus sessions still up, plus this session's worst case (listed Secure Cloud price x maximum hours) fits
the $0.69 cap. It packs the commit with `git archive` (this repo is private: the pod clones nothing) and puts the
archive's SHA-256 in the pod's environment. It starts a detached watchdog that keeps the laptop awake and deletes
the pod at the deadline whatever happens, and creates nothing until the watchdog says "started". After the create it
checks the pod is Secure Cloud (deleting it if it cannot show that), waits for the pod to answer and pushes the code
archive itself; if it cannot, it saves the logs, tears down and proves it. `wait` watches the job, saves masked logs
every 5 minutes, fetches the adapter as soon as it is packed (checked against its SHA-256 before any teardown), and
tears down on any failure. `down` refuses while the results archive is not on the laptop (it tries to fetch it
first; `--force` tears down anyway after the same try; the watchdog fetches first too, starting 3 minutes before
its deadline); then it deletes by id and by name, writes the session's estimated cost to the GPU ledger
and saves a teardown proof (`pod list --all` and `network-volume list`: both must be empty).

Keys come from `.env` and reach `runpodctl` through its environment only; raw `runpodctl` output is never printed or
stored. No GPU session runs until the owner approves it and sets the RunPod key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s19.pod import http as podhttp  # noqa: E402
from s19.pod import job, preflight  # noqa: E402
from s19.pod import runpod as rp  # noqa: E402
from s19.pod.ledger import LEDGER_RELPATH, CapError, Ledger  # noqa: E402

EXE = ROOT / "tools" / "bin" / "runpodctl.exe"
# Stage 15's image, pinned by digest (owner approval item 2, 2026-12-10): torch 2.14.0+cu130, transformers 5.22.2
IMAGE = "vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"  # tag v0.34.0
MIN_CUDA = "13.0"  # the image needs CUDA >= 13.0 (Stage 11 D-016)
TASK = "train"
# The trained adapter: fetched as soon as the pod packs it, checked against the SHA-256 the pod reports, kept in the
# git-ignored folder below (`adapters/` in .gitignore), its SHA-256 recorded in the committed file below.
ADAPTER_NAME = "c.tgz"
ADAPTER_DIR = Path("adapters") / "c-gpu"
ADAPTER_RECORD = Path("results") / "gpu" / "adapters.json"
IN_POD_MARGIN_MIN = 5  # the pod deletes itself this long before the laptop watchdog would (Stage 15 ADR 0015)
REACH_AFTER_BOOT_S = 300  # reachability gate: an answer through the proxy within 5 min of boot
BOOT_WITHIN_S = 900  # a container that has not started 15 min after the create is torn down too
WATCHDOG_START_S = 30  # `up` creates no pod until the watchdog has written its "started" line (Stage 15 decision J)
WATCHDOG_ALIVE_EVERY_S = 1800
# Stage 19 (2026-12-11, after c-gpu-1 was torn down without its results.tgz): the watchdog starts its last fetch
# this long before its deadline, with the short timeout below, so the delete still happens by the deadline and the
# session stays inside its worst case. Adapter (summary 30 s + body 60 s) + results 60 s = 150 s < 180 s.
WATCHDOG_FETCH_LEAD_S = 180
FORCED_FETCH_TIMEOUT_S = 60
DOWN_NO_RESULTS = 17  # exit code: `down` refused; the results archive is not on the laptop (fetch, or --force)


def proxy_url(pod_id: str) -> str:
    return f"https://{pod_id}-{rp.PORT}.proxy.runpod.net"


@dataclass
class Context:
    root: Path
    ctl: rp.Ctl
    values: dict[str, str]
    now: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    # (method, url, file token, body, timeout) -> Reply, or None when nothing answered; httpx2 (s19.pod.http)
    http: Callable[[str, str, str, bytes | None, float], podhttp.Reply | None] = podhttp.request
    sleep: Callable[[float], None] = time.sleep
    base_url: Callable[[str], str] = proxy_url  # the local rehearsal points this at 127.0.0.1
    job_args: tuple[str, ...] = ()  # the local rehearsal only: ("--device", "cpu", "--limit", "16")

    @property
    def gpu_dir(self) -> Path:
        return self.root / "results" / "gpu"

    def record_path(self, session: str) -> Path:
        rp.check_session_name(session)
        return self.gpu_dir / f"{session}.json"

    def stamp(self) -> str:
        return self.now().isoformat(timespec="seconds")

    def ledger(self) -> Ledger:
        return Ledger(self.root / LEDGER_RELPATH)

    def env(self) -> dict[str, str]:
        return dict(os.environ)

    def token(self) -> str:
        return self.values["S19_POD_TOKEN"]

    def secrets(self) -> list[str]:
        return [self.values.get("S19_POD_TOKEN", ""), self.values.get("RUNPOD_API_KEY", "")]


def real_context() -> Context:
    values = preflight.read_env_file(ROOT / ".env")
    lines, ready = preflight.check(
        values, preflight.env_is_ignored(ROOT), preflight.runpodctl_ok(EXE, EXE.with_suffix(".exe.sha256"))
    )
    if not ready:
        raise rp.Refused("preflight is NOT READY:\n  " + "\n  ".join(lines))
    return Context(ROOT, rp.Ctl([str(EXE)], values["RUNPOD_API_KEY"], [values["S19_POD_TOKEN"]]), values)


def _write(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _records(ctx: Context) -> list[dict[str, Any]]:
    if not ctx.gpu_dir.exists():
        return []
    return [r for r in (_read(p) for p in sorted(ctx.gpu_dir.glob("*.json"))) if "session" in r]


def commit_on_main(root: Path, commit: str) -> bool:
    done = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "origin/main"], cwd=root, check=False, capture_output=True
    )
    return done.returncode == 0


def code_archive(root: Path, commit: str, dest: Path) -> dict[str, Any]:
    """`git archive` of one commit (tracked files only: no .env, no models, nothing git-ignored), byte for byte as
    committed. Without `core.autocrlf=false`, Windows git writes CRLF line endings into the archive (found by
    tests/test_pod_session.py in a repo without this repo's `eol=lf` attributes)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=tar.gz", "-o", str(dest), commit],
                   cwd=root, check=True, capture_output=True)  # fmt: skip
    return {"commit": commit, "sha256": _sha256(dest), "bytes": dest.stat().st_size}


# ---------- commands ----------


def cmd_estimate(args: argparse.Namespace, ctx: Context) -> int:
    price = rp.find_price(ctx.ctl.gpus(ctx.env()), args.gpu)
    worst = rp.check_cap(ctx.ledger(), rp.open_worst_case(_records(ctx)), price, args.hours)
    print(f"{args.gpu} Secure Cloud ${price:.2f}/h; {args.hours} h worst case ${worst:.2f}")
    return 0


def cmd_up(args: argparse.Namespace, ctx: Context) -> int:
    _warn_if_on_battery()
    if not commit_on_main(ctx.root, args.commit):
        raise rp.Refused(f"commit {args.commit[:12]} is not on origin/main: only merged code goes to a pod")
    path = ctx.record_path(args.session)
    if path.exists():
        raise rp.Refused(f"{path.name} exists: sessions are written once")
    env = ctx.env()
    mine = rp.ours(ctx.ctl.pods(env))
    if mine:
        raise rp.Refused(f"a Stage 19 pod already exists ({[rp.safe(p) for p in mine]}): tear it down first")
    price = rp.find_price(ctx.ctl.gpus(env), args.gpu)
    worst = rp.check_cap(ctx.ledger(), rp.open_worst_case(_records(ctx)), price, args.max_hours)
    if args.max_hours * 60 <= 2 * IN_POD_MARGIN_MIN + job.STOP_BEFORE_S / 60:
        raise rp.Refused("--max-hours leaves no time for the job before the in-pod stop")
    archive = ctx.gpu_dir / args.session / job.CODE_NAME  # git-ignored (results/gpu/*/)
    code = code_archive(ctx.root, args.commit, archive)  # before anything is created
    started = ctx.stamp()
    in_pod = datetime.fromisoformat(started) + timedelta(hours=args.max_hours, minutes=-IN_POD_MARGIN_MIN)
    pod_env = job.pod_env(code["sha256"], TASK, ctx.token(), int(in_pod.timestamp()), ctx.job_args)
    command = rp.create_args(args.session, args.gpu, IMAGE, MIN_CUDA, job.docker_args(), pod_env)
    record: dict[str, Any] = {
        "session": args.session, "task": TASK, "commit": args.commit, "code": code, "image": IMAGE,
        "gpu": args.gpu, "cloud_type_requested": "SECURE", "price_per_h_listed": price, "max_hours": args.max_hours,
        "worst_case_usd": worst, "create_started_utc": started, "pod": None, "ended_utc": None,
        "in_pod_deadline_utc": in_pod.isoformat(timespec="seconds"),
        "deadline_utc": (datetime.fromisoformat(started) + timedelta(hours=args.max_hours)).isoformat(
            timespec="seconds"),
    }  # fmt: skip
    _write(path, record)
    if args.watchdog:  # before the create: a create that hangs is still deleted (by name) at the deadline
        log = _watchdog_log(ctx, args.session)
        offset = log.stat().st_size if log.exists() else 0
        _start_watchdog(ctx, args.session)
        line = _watchdog_started(ctx, args.session, offset)
        if not line:  # nothing created yet: refuse, and close the record so a late watchdog exits at once
            record["ended_utc"] = ctx.stamp()
            record["note"] = f"refused before the create: no watchdog 'started' line within {WATCHDOG_START_S} s"
            _write(path, record)
            raise rp.Refused(f"the watchdog wrote no 'started' line in {log.name} within {WATCHDOG_START_S} s; "
                             "no pod was created")  # fmt: skip
        print(f"watchdog: {line}")
    try:
        pod = ctx.ctl.run(command, env)
    except rp.Refused:
        # a create can fail or hang after the pod exists: find it by name, delete it, prove it
        record["note"] = "create failed; any pod found by name was deleted"
        _write(path, record)
        _down(ctx, args.session)
        raise
    record["pod"] = rp.safe(pod if isinstance(pod, dict) else {})
    record["base_url"] = ctx.base_url(str(record["pod"].get("id", "")))
    _write(path, record)
    try:
        detail = ctx.ctl.get(record["pod"]["id"], env) if record["pod"].get("id") else {}
        record["secure_evidence"] = rp.secure_evidence({**record["pod"], **rp.safe(detail)}, price)
    except rp.Refused as exc:
        record["note"] = f"deleted at once: {exc}"
        _write(path, record)
        _down(ctx, args.session)
        raise
    _write(path, record)
    print(f"up {args.session}: pod {record['pod'].get('id')} ({args.gpu}, Secure Cloud, ${price:.2f}/h)")
    print(f"in-pod deadline {record['in_pod_deadline_utc']}; laptop watchdog {record['deadline_utc']}; "
          f"worst case ${worst:.2f}", flush=True)  # fmt: skip
    return _push_code_when_up(ctx, args.session, record, archive)


# `up` pushes the code itself (Stage 15 owner decision M: no manual step between `up` and `wait`).
UP_POLL_S = 10
PUSH_TRIES = 3
UP_CODE_NOT_PUSHED = 16  # exit code: `up` could not push the code; logs saved, torn down with proof


def _push_one(ctx: Context, record: Mapping[str, Any], name: str, body: bytes) -> podhttp.Reply | None:
    return ctx.http("PUT", f"{record['base_url']}/in/{name}", ctx.token(), body, 900)


def _push_code_when_up(ctx: Context, session: str, record: dict[str, Any], archive: Path) -> int:
    """Waits until the pod answers, then pushes the code archive (checked again just before sending), tried
    PUSH_TRIES times. If the pod never answers or the push keeps failing: logs saved, torn down with proof."""
    created = datetime.fromisoformat(record["create_started_utc"])
    while True:
        reply = ctx.http("GET", f"{record['base_url']}/status", ctx.token(), None, 30)
        if reply is not None and reply.status == 200:
            break
        if ctx.now() - created > timedelta(seconds=BOOT_WITHIN_S + REACH_AFTER_BOOT_S):
            print(f"CODE NOT PUSHED: the pod did not answer within {BOOT_WITHIN_S + REACH_AFTER_BOOT_S} s of the "
                  "create", flush=True)  # fmt: skip
            return _unreachable(ctx, session, record, "no answer before the code could be pushed", _code(reply),
                                UP_CODE_NOT_PUSHED)  # fmt: skip
        ctx.sleep(UP_POLL_S)
    body = archive.read_bytes()
    if hashlib.sha256(body).hexdigest() != record["code"]["sha256"]:
        print("CODE NOT PUSHED: the archive changed on the laptop since `up` made it; tearing down", flush=True)
        return _save_fetch_down(ctx, session, record, UP_CODE_NOT_PUSHED)
    reply = None
    for attempt in range(1, PUSH_TRIES + 1):
        reply = _push_one(ctx, record, job.CODE_NAME, body)
        if reply is not None and reply.status == 201:
            break
        print(f"{ctx.stamp()} push {job.CODE_NAME} answered {_code(reply)} (try {attempt} of {PUSH_TRIES})", flush=True)
        if attempt < PUSH_TRIES:
            ctx.sleep(CTL_RETRY_S)
    if reply is None or reply.status != 201:
        print(f"CODE NOT PUSHED: failed {PUSH_TRIES} times; saving logs, then tearing down", flush=True)
        return _save_fetch_down(ctx, session, record, UP_CODE_NOT_PUSHED)
    record["code_pushed_utc"] = ctx.stamp()
    _write(ctx.record_path(session), record)
    print(f"{ctx.stamp()} pushed {job.CODE_NAME} ({len(body)} bytes, SHA-256 {record['code']['sha256'][:12]}); "
          f"now run: pod.py wait --session {session}", flush=True)  # fmt: skip
    return 0


def _watchdog_log(ctx: Context, session: str) -> Path:
    return ctx.gpu_dir / f"{session}.watchdog.log"


def _watchdog_started(ctx: Context, session: str, offset: int) -> str:
    """The watchdog's "started" line written after `offset` in its log, waiting up to WATCHDOG_START_S; else ""."""
    log, marker, waited = _watchdog_log(ctx, session), f" {session} watchdog started", 0.0
    while True:
        if log.exists():
            with log.open("rb") as f:
                f.seek(offset)
                for line in f.read().decode("utf-8", "replace").splitlines():
                    if marker in line:
                        return line.strip()
        if waited >= WATCHDOG_START_S:
            return ""
        ctx.sleep(1)
        waited += 1


def _start_watchdog(ctx: Context, session: str) -> None:  # pragma: no cover - starts a real detached process
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_BREAKAWAY_FROM_JOB
    log = _watchdog_log(ctx, session).open("a", encoding="utf-8")
    command = [sys.executable, str(Path(__file__).resolve()), "watchdog", "--session", session]
    try:
        subprocess.Popen(command, cwd=ctx.root, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         creationflags=flags)  # fmt: skip
    except OSError:  # the job object does not allow breakaway: still detached, but tied to the job
        subprocess.Popen(command, cwd=ctx.root, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         creationflags=flags & ~getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0))  # fmt: skip


def keep_awake(on: bool, display: bool = False) -> None:  # pragma: no cover - Windows only
    """Hold the laptop awake while a pod bills (Stage 11 D-023). Windows only; elsewhere nothing happens.
    `display` also keeps the screen on, so an idle screen-off does not start Modern Standby (Stage 15, session 3)."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required, es_display_required = 0x80000000, 0x00000001, 0x00000002
        flags = (es_system_required | (es_display_required if display else 0)) if on else 0
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | flags)


def on_battery() -> bool | None:  # pragma: no cover - Windows only
    """True on battery, False on mains power, None when unknown. Uses `s19.machine` (the overnight run's reader)."""
    if sys.platform != "win32":
        return None
    from s19 import machine

    return not machine.read_power().ac_online


def _warn_if_on_battery() -> None:
    """Stage 15 lost a session when the laptop, on battery, went to standby; this laptop lost mains three times on
    2026-12-09/10 (verification row 31). The watchdog and the in-pod deadline still guard; this says so loudly."""
    if on_battery():
        print("WARNING: the laptop is on battery. Keep-awake holds, but Windows can still hibernate on an empty "
              "battery; the in-pod deadline would then end the pod. Plug it in.", flush=True)  # fmt: skip


def cmd_watchdog(args: argparse.Namespace, ctx: Context) -> int:
    path = ctx.record_path(args.session)
    deadline = datetime.fromisoformat(_read(path)["deadline_utc"])
    # first, and flushed: `up` creates no pod until it reads this line
    print(f"{ctx.stamp()} {args.session} watchdog started (pid {os.getpid()}; deadline {deadline.isoformat()})",
          flush=True)  # fmt: skip
    keep_awake(True)
    try:
        last_alive = ctx.now()
        fetch_from = deadline - timedelta(seconds=WATCHDOG_FETCH_LEAD_S)
        while ctx.now() < fetch_from:
            if _read(path).get("ended_utc"):
                print(f"{ctx.stamp()} {args.session} already down; watchdog exits", flush=True)
                return 0
            if (ctx.now() - last_alive).total_seconds() >= WATCHDOG_ALIVE_EVERY_S:
                print(f"{ctx.stamp()} {args.session} watchdog alive", flush=True)
                last_alive = ctx.now()
            ctx.sleep(30)
        if _read(path).get("ended_utc"):
            print(f"{ctx.stamp()} {args.session} already down; watchdog exits", flush=True)
            return 0
        print(f"{ctx.stamp()} deadline reached: fetching what the pod still has, then deleting {args.session}",
              flush=True)  # fmt: skip
        return _forced_down(ctx, args.session, FORCED_FETCH_TIMEOUT_S, save_logs=False)
    finally:
        keep_awake(False)


def _code(reply: podhttp.Reply | None) -> str:
    return "nothing (no connection)" if reply is None else f"HTTP {reply.status} ({reply.server or 'no server name'})"


def _get(ctx: Context, url: str, timeout: float = 30) -> bytes | None:
    """The body of a 200 answer, else None (any other status or no connection)."""
    reply = ctx.http("GET", url, ctx.token(), None, timeout)
    return reply.body if reply is not None and reply.status == 200 else None


POD_LOGS = ("info.txt", "setup.log", "pip.log", "job.log", "summary.json", "selfdelete.log")
LOGS_EVERY_S = 300  # `wait` keeps a masked copy at most 5 minutes old, in case the pod goes
WAIT_GONE = 13  # exit code: the pod disappeared while `wait` watched it (the in-pod deadline deleted it)
CTL_TRIES = 3
CTL_RETRY_S = 30
WAIT_CTL_ERROR = 14  # exit code: runpodctl kept failing; logs and results saved, torn down with proof


def _pod_gone(exc: Exception) -> bool:
    """runpodctl's answer for a pod that no longer exists (Stage 15 probe-3b: `pod get exit 1: ... not found`)."""
    return isinstance(exc, rp.Refused) and "not found" in str(exc).lower()


def _ctl_retry(ctx: Context, what: str, call: Callable[[], Any]) -> Any:
    """Runs a runpodctl call. Any error but "pod not found" is reported and tried again, CTL_RETRY_S apart,
    CTL_TRIES times in all; the last error is raised. "Not found" is raised at once."""
    for attempt in range(1, CTL_TRIES + 1):
        try:
            return call()
        except Exception as exc:
            if _pod_gone(exc):
                raise
            said = job.redact(f"{type(exc).__name__}: {str(exc)[:200]}", ctx.secrets())
            print(f"{ctx.stamp()} runpodctl {what} failed (try {attempt} of {CTL_TRIES}): {said}", flush=True)
            if attempt == CTL_TRIES:
                raise
            ctx.sleep(CTL_RETRY_S)
    raise AssertionError("unreachable")  # pragma: no cover


def _down_retrying(ctx: Context, session: str) -> int:
    """`down` with retries. If it still fails, says so loudly and refuses: never a silent exit."""
    try:
        return int(_ctl_retry(ctx, "teardown", lambda: _down(ctx, session)))
    except Exception as exc:  # noqa: BLE001 (any failure here must end in the loud refusal below)
        record = _read(ctx.record_path(session))
        raise rp.Refused(
            f"TEARDOWN NOT PROVEN for {session} ({type(exc).__name__}). Still guarding: the in-pod deadline "
            f"{record.get('in_pod_deadline_utc')} and the laptop watchdog {record.get('deadline_utc')}. Run "
            f"`pod.py down --session {session}`, then `pod.py proof`"
        ) from None


def _save_logs(ctx: Context, session: str, record: Mapping[str, Any], quiet: bool = False) -> list[str]:
    """Saves the job's logs, masked, into the git-ignored `results/gpu/<session>/`. Never raises: a failure here is
    reported and the teardown that follows still runs. `quiet`: the 5-minute copy, one line."""
    saved: list[str] = []
    try:
        logs = ctx.gpu_dir / session
        for name in POD_LOGS:
            data = _get(ctx, f"{record['base_url']}/{name}")
            if data:
                logs.mkdir(parents=True, exist_ok=True)
                (logs / name).write_text(job.redact(data.decode("utf-8", "replace"), ctx.secrets()), encoding="utf-8",
                                         newline="\n")  # fmt: skip
                saved.append(name)
        print(f"logs saved ({', '.join(saved) or 'none answered'}) in results/gpu/{session}/", flush=True)
        if quiet:
            return saved
        for name in ("setup.log", "pip.log", "job.log"):
            text = (logs / name).read_text(encoding="utf-8") if name in saved else ""
            for line in job.error_lines(text):
                print(f"  {name}:", line[:300])
    except Exception as exc:  # noqa: BLE001 (never let log saving block a teardown)
        print(f"saving the logs failed ({type(exc).__name__}); the teardown goes ahead", flush=True)
    return saved


def _adapter_record(ctx: Context) -> dict[str, Any]:
    path = ctx.root / ADAPTER_RECORD
    return _read(path) if path.exists() else {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_adapter(ctx: Context, session: str, record: dict[str, Any], timeout: float = 900) -> bool:
    """The adapter, once the pod reports it packed (in its live summary.json), comes to the laptop before any
    teardown, checked against the SHA-256 and size the pod reports, and is recorded by session. Never raises: a
    failure is reported, tried again at the next poll, and the teardown still runs. True once it is here."""
    if (record.get("adapter_fetched") or {}).get("sha256"):
        return True
    try:
        raw = _get(ctx, f"{record['base_url']}/summary.json")
        meta = ((json.loads(raw).get("adapters") or {}) if raw else {}).get(ADAPTER_NAME)
        if not meta:
            return False
        digest, size = str(meta.get("sha256", "")), int(meta.get("bytes", -1))
        if len(digest) != 64:
            print(f"adapter entry for {ADAPTER_NAME} has no SHA-256; ignored", flush=True)
            return False
        body = _get(ctx, f"{record['base_url']}/adapters/{ADAPTER_NAME}", timeout=timeout)
        if body is None or len(body) != size or hashlib.sha256(body).hexdigest() != digest:
            print(f"adapter {ADAPTER_NAME}: not fetched or not the bytes the pod reported "
                  f"({0 if body is None else len(body)} of {size} bytes); tried again", flush=True)  # fmt: skip
            return False
        dest = ctx.root / ADAPTER_DIR / session / ADAPTER_NAME
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".part")
        part.write_bytes(body)
        part.replace(dest)
        known = _adapter_record(ctx)
        known[session] = {"name": ADAPTER_NAME, "sha256": digest, "bytes": size, "commit": record.get("commit")}
        _write(ctx.root / ADAPTER_RECORD, known)
        record["adapter_fetched"] = {"sha256": digest, "bytes": size, "at_utc": ctx.stamp()}
        _write(ctx.record_path(session), record)
        where = f"{(ADAPTER_DIR / session).as_posix()}/, recorded in {ADAPTER_RECORD.as_posix()}"
        print(f"adapter {ADAPTER_NAME}: {size / 1e6:.1f} MB fetched, SHA-256 {digest[:12]} matches; kept in {where}",
              flush=True)  # fmt: skip
        return True
    except Exception as exc:  # noqa: BLE001 (never let a fetch block a teardown)
        print(f"fetching the adapter failed ({type(exc).__name__}); the teardown goes ahead", flush=True)
        return False


def _save_fetch_down(ctx: Context, session: str, record: dict[str, Any], code: int) -> int:
    """Every way out of `wait` except success: keep what the pod can still give, then tear down whatever happens."""
    try:
        _save_logs(ctx, session, record)
        _fetch_adapter(ctx, session, record)
        _try_fetch(ctx, session, record)
    finally:
        _down_retrying(ctx, session)
    return code


def _unreachable(ctx: Context, session: str, record: dict[str, Any], reason: str, last: str, code: int) -> int:
    """The reachability gate's abort path: record why, tear down at once (with proof), report."""
    record["reachability"] = {"reached": False, "at_utc": ctx.stamp(), "reason": reason, "last_answer": last}
    _write(ctx.record_path(session), record)
    print(f"UNREACHABLE: {reason}; last answer {last}. Tearing down now.", flush=True)
    return _save_fetch_down(ctx, session, record, code)


def cmd_wait(args: argparse.Namespace, ctx: Context) -> int:
    """Watches the session; warns on battery and holds the laptop and its screen awake, released on every way out."""
    _warn_if_on_battery()
    keep_awake(True, display=True)
    try:
        return _wait(args, ctx)
    finally:
        keep_awake(False)


def _wait(args: argparse.Namespace, ctx: Context) -> int:
    path = ctx.record_path(args.session)
    record = _read(path)
    uptimes: list[int] = []
    state = ""
    created = datetime.fromisoformat(record["create_started_utc"])
    booted: datetime | None = None
    reached = False
    last_saved: datetime | None = None
    for _ in range(max(1, int(args.timeout_s / args.every_s))):
        try:
            pod = _ctl_retry(ctx, "pod get", lambda: ctx.ctl.get(record["pod"]["id"], ctx.env()))
        except Exception as exc:  # noqa: BLE001 (any runpodctl error, not only Refused)
            if not _pod_gone(exc):  # a timeout or network error, tried CTL_TRIES times: never read as gone
                print(f"runpodctl kept failing ({CTL_TRIES} tries): saving logs and results, then tearing down",
                      flush=True)  # fmt: skip
                return _save_fetch_down(ctx, args.session, record, WAIT_CTL_ERROR)
            when = last_saved.isoformat(timespec="seconds") if last_saved else "never"
            print(f"the pod is gone ({str(exc)[:160]}); logs last saved {when}. Proving the teardown.", flush=True)
            record["gone_at_wait_utc"] = ctx.stamp()
            _write(path, record)
            proof = _down(ctx, args.session)
            return WAIT_GONE if proof == 0 else proof
        uptimes.append(int(pod.get("uptimeSeconds") or 0))
        if rp.crash_looping(uptimes):
            print(f"crash loop: the container's uptime reset twice ({uptimes[-6:]}); tearing down now")
            return _save_fetch_down(ctx, args.session, record, 9)
        if booted is None and uptimes[-1] > 0:
            booted = ctx.now() - timedelta(seconds=uptimes[-1])
        reply = ctx.http("GET", f"{record['base_url']}/status", ctx.token(), None, 30)
        if reply is not None and reply.status == 200:
            if not reached:
                reached = True
                record["reachability"] = {"reached": True, "at_utc": ctx.stamp(), "after_boot_s":
                                          round((ctx.now() - (booted or created)).total_seconds())}  # fmt: skip
                _write(path, record)
            state = job.phase(reply.body.decode("utf-8", "replace"))
        else:
            state = ""
            if booted is not None and ctx.now() - booted > timedelta(seconds=REACH_AFTER_BOOT_S):
                return _unreachable(ctx, args.session, record, f"no answer through the proxy within "
                                    f"{REACH_AFTER_BOOT_S} s of boot", _code(reply), 10)  # fmt: skip
            if booted is None and ctx.now() - created > timedelta(seconds=BOOT_WITHIN_S):
                return _unreachable(ctx, args.session, record, f"the container did not start within "
                                    f"{BOOT_WITHIN_S} s of the create", _code(reply), 11)  # fmt: skip
        shown = state or ("no answer yet: " + _code(reply))
        print(f"{ctx.stamp()} uptime {uptimes[-1]} s; phase {shown}", flush=True)
        if reached and state not in ("failed", "deadline"):  # those two fetch on their way out, below
            _fetch_adapter(ctx, args.session, record)  # as soon as it is packed
        if (
            reached
            and state not in ("done", "failed", "deadline")
            and (last_saved is None or ctx.now() - last_saved >= timedelta(seconds=LOGS_EVERY_S))
        ):
            _save_logs(ctx, args.session, record, quiet=True)
            last_saved = ctx.now()
        if state == "done":
            _save_logs(ctx, args.session, record)
            if not _fetch_adapter(ctx, args.session, record):
                print("WARNING: the adapter is not on the laptop yet; `down` tries once more first", flush=True)
            return 0
        if state in ("failed", "deadline"):
            print(f"the job reports phase {state}: saving logs and results, then tearing down", flush=True)
            return _save_fetch_down(ctx, args.session, record, 1)
        ctx.sleep(args.every_s)
    print(f"wait timed out after {args.timeout_s:g} s: saving logs and results, then tearing down", flush=True)
    return _save_fetch_down(ctx, args.session, record, 12)


def safe_extract(archive: bytes, dest: Path) -> list[str]:
    """Extract a results archive: regular files and folders only, nothing outside `dest`."""
    import io

    dest.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            if not (m.isfile() or m.isdir()):
                raise rp.Refused(f"archive member {m.name!r} is not a plain file or folder")
            target = (dest / m.name).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise rp.Refused(f"archive member {m.name!r} points outside the destination")
            if m.isfile():
                names.append(m.name)
        tar.extractall(dest, members=members, filter="data")
    return sorted(names)


def _fetch(ctx: Context, session: str, record: dict[str, Any], timeout: float = 600) -> list[str]:
    """The pod's `results.tgz` (training record, per-step loss log), unpacked safely; recorded in the session's
    record as `results_fetched`, which `down` requires (Stage 19, after c-gpu-1). Raises when it is not there."""
    data = _get(ctx, f"{record['base_url']}/results.tgz", timeout=timeout)
    if not data:
        raise rp.Refused("no results archive yet")
    dest = ctx.gpu_dir / session / "results"  # git-ignored; the training record is copied out by hand, reviewed
    names = safe_extract(data, dest)  # raises on a broken or unsafe archive: then nothing counts as fetched
    fetched = {"at_utc": ctx.stamp(), "files": len(names), "sha256": hashlib.sha256(data).hexdigest(),
               "bytes": len(data)}  # fmt: skip
    record["results_fetched"] = fetched
    stored = _read(ctx.record_path(session))
    stored["results_fetched"] = fetched
    _write(ctx.record_path(session), stored)
    print(f"fetched {len(names)} files into {dest.relative_to(ctx.root).as_posix()}")
    return names


def _try_fetch(ctx: Context, session: str, record: dict[str, Any], timeout: float = 600) -> bool:
    """`_fetch` that never raises: True once the results are on the laptop."""
    if record.get("results_fetched"):
        return True
    try:
        _fetch(ctx, session, record, timeout)
        return True
    except Exception as exc:  # noqa: BLE001 (a failed fetch is reported; the caller decides)
        print(f"no results archive fetched ({type(exc).__name__}: {str(exc)[:120]})", flush=True)
        return False


def cmd_fetch(args: argparse.Namespace, ctx: Context) -> int:
    _fetch(ctx, args.session, _read(ctx.record_path(args.session)))
    return 0


def _finish(ctx: Context, session: str) -> float:
    path = ctx.record_path(session)
    record = _read(path)
    record["ended_utc"] = ctx.stamp()
    cost = rp.session_cost(record["price_per_h_listed"], record["create_started_utc"], record["ended_utc"])
    record["estimated_cost_usd"] = cost
    ledger = ctx.ledger()
    try:
        reserved = ledger.reserve("gpu", max(cost, 1e-6))
    except CapError:
        reserved = 0  # already over the cap: recorded anyway (the ledger never hides spend)
    ledger.settle("gpu", reserved, cost, step=session, note=f"{record['gpu']} {record['price_per_h_listed']}/h")
    _write(path, record)
    return cost


def _down(ctx: Context, session: str) -> int:
    path = ctx.record_path(session)
    record = _read(path)
    if record.get("ended_utc"):
        print(f"{session} is already down ({record['ended_utc']})")
        return cmd_proof(argparse.Namespace(), ctx)
    env = ctx.env()
    pod_id = (record.get("pod") or {}).get("id")
    deleted = []
    for p in ctx.ctl.pods(env):  # by id and by name, so nothing of this session survives
        if (pod_id and p.get("id") == pod_id) or p.get("name") == f"{rp.NAME_PREFIX}{session}":
            try:
                ctx.ctl.delete(p["id"], env)
            except rp.Refused as exc:
                if not _pod_gone(exc):
                    raise
                print(f"pod {p.get('id')} went by itself while `down` ran (in-pod delete); the proof decides")
                continue
            deleted.append(rp.safe(p))
    record["deleted_at_down"] = deleted
    _write(path, record)
    cost = _finish(ctx, session)
    print(f"down {session}: deleted {len(deleted)} pod(s); estimated ${cost:.4f}")
    return cmd_proof(argparse.Namespace(), ctx)


def _forced_down(ctx: Context, session: str, timeout: float, save_logs: bool = True) -> int:
    """The forced way out (`down --force`, the watchdog's deadline): still fetch first, the adapter and then the
    results, each tried once with `timeout`; then tear down whatever happened."""
    record = _read(ctx.record_path(session))
    try:
        if record.get("base_url"):
            if save_logs:
                _save_logs(ctx, session, record)
            _fetch_adapter(ctx, session, record, timeout)
            if not _try_fetch(ctx, session, record, timeout):
                print(f"tearing down {session} WITHOUT its results archive (forced)", flush=True)
    finally:
        code = _down_retrying(ctx, session)
    return code


def cmd_down(args: argparse.Namespace, ctx: Context) -> int:
    """The manual teardown. Stage 19 (2026-12-11, after c-gpu-1 lost its training log): it refuses while the
    results archive is not on the laptop. It first tries once more for the adapter and the results itself; if the
    results still cannot be fetched it tears nothing down and exits DOWN_NO_RESULTS (the in-pod deadline and the
    watchdog still guard the cost). `--force` tears down anyway, after the same fetch attempt."""
    record = _read(ctx.record_path(args.session))
    if record.get("ended_utc") or not record.get("base_url"):
        return _down(ctx, args.session)  # already down, or the pod never answered: nothing to fetch
    if args.force:
        return _forced_down(ctx, args.session, 600)
    if not record.get("adapter_fetched"):
        _fetch_adapter(ctx, args.session, record)
    if not _try_fetch(ctx, args.session, record):
        print(f"REFUSED: the results of {args.session} are not on the laptop, so the pod stays up (its in-pod "
              f"deadline {record.get('in_pod_deadline_utc')} and the watchdog {record.get('deadline_utc')} still "
              f"guard the cost). Run `pod.py fetch --session {args.session}`, then `down` again; or `pod.py down "
              f"--session {args.session} --force`, which still tries to fetch first.", flush=True)  # fmt: skip
        return DOWN_NO_RESULTS
    return _down(ctx, args.session)


def cmd_proof(_args: argparse.Namespace, ctx: Context) -> int:
    env = ctx.env()
    record = rp.proof(ctx.ctl.pods(env), ctx.ctl.volumes(env), ctx.stamp())
    ctx.gpu_dir.mkdir(parents=True, exist_ok=True)
    with (ctx.gpu_dir / "teardown-proof.jsonl").open("a", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(record, sort_keys=True) + "\n")
    print(f"proof {record['at_utc']}: {len(record['pods'])} pods, {record['network_volumes']} network volumes")
    return 0 if record["clean"] else 8


def cmd_preflight(_args: argparse.Namespace, _ctx: Context | None = None) -> int:
    values = preflight.read_env_file(ROOT / ".env")
    lines, ready = preflight.check(
        values, preflight.env_is_ignored(ROOT), preflight.runpodctl_ok(EXE, EXE.with_suffix(".exe.sha256"))
    )
    print("\n".join(lines))
    return 0 if ready else 1


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    s = sub.add_parser("estimate")
    s.add_argument("--hours", type=float, required=True)
    s.add_argument("--gpu", choices=rp.GPU_IDS, default=rp.GPU_IDS[0])
    s = sub.add_parser("up")
    s.add_argument("--session", required=True)
    s.add_argument("--max-hours", type=float, required=True)
    s.add_argument("--gpu", choices=rp.GPU_IDS, default=rp.GPU_IDS[0])
    s.add_argument("--commit", help="defaults to origin/main")
    s.add_argument("--no-watchdog", dest="watchdog", action="store_false", help="tests only")
    for name in ("watchdog", "fetch"):
        sub.add_parser(name).add_argument("--session", required=True)
    s = sub.add_parser("down")
    s.add_argument("--session", required=True)
    s.add_argument("--force", action="store_true",
                   help="tear down even if the results cannot be fetched (still tries to fetch first)")  # fmt: skip
    s = sub.add_parser("wait")
    s.add_argument("--session", required=True)
    s.add_argument("--timeout-s", type=float, default=3600)
    s.add_argument("--every-s", type=float, default=30)
    sub.add_parser("proof")
    return p


HANDLERS: dict[str, Callable[[argparse.Namespace, Context], int]] = {
    "estimate": cmd_estimate, "up": cmd_up, "down": cmd_down, "watchdog": cmd_watchdog, "wait": cmd_wait,
    "fetch": cmd_fetch, "proof": cmd_proof,
}  # fmt: skip


def main(argv: list[str] | None = None, ctx: Context | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.cmd == "preflight":
            return cmd_preflight(args)
        ctx = ctx or real_context()
        if args.cmd == "up" and not args.commit:
            done = subprocess.run(["git", "rev-parse", "origin/main"], cwd=ctx.root, capture_output=True, text=True,
                                  check=True)  # fmt: skip
            args.commit = done.stdout.strip()
        return HANDLERS[args.cmd](args, ctx)
    except rp.Refused as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
