"""The overnight laptop run (owner decision 2026-12-09), started only after the owner says "machine is free".

    python scripts/overnight.py --check     # preflight and the plan only; starts nothing
    python scripts/overnight.py             # runs the steps in order, or resumes after an interruption

Order (owner, item 4): 1 zero-shot (B0) -> 2 five-shot (B5: a 20-email check that the prefix cache gives the same
answers, then 500 validation) -> 3 fine-tune (since 2026-12-11: the adapter trained on the GPU pod, checked and
merged by scripts/use_gpu_adapter.py; then C on validation) -> 4 the 4-bit build
(GGUF Q4_K_M and Q8_0) and D on validation -> 5 latency tests (C, D-Q4, D-Q8). Nothing is skipped: any failure
stops the run and is reported. No API call is made anywhere in this run.

Safety (item 3):
- Refuses to start on battery, above 25% CPU (measured over 30 s before anything starts), with under 10 GB free
  disk, or if any downloaded file fails its SHA-256 check.
- Holds a Windows keep-awake request for the whole run and always releases it.
- On battery (owner decision 2026-12-11): pause, resume on mains, stop after more than 10 minutes on battery.
  Before a command, it waits. During a command, the command's process is suspended and resumed; after 10 minutes
  it is killed and starts over on the next run. A latency run is never paused: it is stopped at once and re-run
  from the start on mains, so no pause sits inside a timed request.
- results/overnight/progress.log gets one line per event (UTC); each command's output goes to
  results/overnight/<command>.out; results/overnight/state.json records what is done, so a re-run continues.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

for _path in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "src"):
    if str(_path) not in sys.path:  # runs as `python scripts/overnight.py`, no PYTHONPATH needed
        sys.path.insert(0, str(_path))

from s19 import machine, runs  # noqa: E402
from s19.arms import local  # noqa: E402
from scripts import make_gguf, verify_downloads  # noqa: E402

THREADS = 4  # the laptop's physical cores
MIN_FREE_GB = 10.0
B5_CHECK_N = 20
B5_CONFIDENCE_TOLERANCE = 1e-4
STOPPED = 3  # train_c.py's exit code for "stopped after a checkpoint; run again to resume"
GGUF = {"q4": "models/gguf/c-q4_k_m.gguf", "q8": "models/gguf/c-q8_0.gguf"}
COMPARE_B5 = "@compare-b5"
# Owner decision 2026-12-10: after the third loss of mains power, C is trained on one RunPod L4 instead of here.
# Step 3 uses that session's adapter (scripts/use_gpu_adapter.py); the laptop's train-c (stopped at step 323) is out.
GPU_SESSION = "c-gpu-1"
# Owner decision 2026-12-11: pause on battery, resume on mains, stop after more than 10 minutes on battery.
MAX_BATTERY_S = 600
POWER_POLL_S = 15
RESTART = 4  # the supervisor stopped a latency run at once on battery: it re-runs from the start on mains
LATENCY_SCRIPT = "scripts/bench_latency.py"  # a pause would sit inside a timed request: restart, never pause


@dataclass(frozen=True)
class Cmd:
    key: str  # unique; the state file and the output file use it
    argv: tuple[str, ...]  # a script under scripts/ and its arguments, or COMPARE_B5
    server: str | None = None  # "q4" / "q8": runs while llama-server holds that model


@dataclass(frozen=True)
class Step:
    name: str
    what: str
    cmds: tuple[Cmd, ...]


PROVISIONAL = "provisional (shared laptop)"  # the label unless the owner said "machine is free" for this run


def plan(threads: int = THREADS, conditions: str = PROVISIONAL) -> list[Step]:
    t = ("--threads", str(threads))
    val = ("--split", "validation")

    def arm(arm: str, run: str, *extra: str) -> tuple[str, ...]:
        return ("scripts/run_arm.py", "--arm", arm, *val, "--run", run, *extra)

    def bench(arm: str, run: str, *extra: str) -> tuple[str, ...]:
        return ("scripts/bench_latency.py", "--arm", arm, "--run", run, *t, "--conditions", conditions, *extra)

    lim = ("--limit", str(B5_CHECK_N))
    return [
        Step("1-zero-shot", "B0 on the 500 validation emails", (Cmd("b0", arm("B0", "val", *t)),)),
        Step(
            "2-five-shot",
            f"B5: the prefix cache checked against full prompts on {B5_CHECK_N} emails, then the 500",
            (
                Cmd("b5-check-full", arm("B5", "b5check-full", *lim, "--no-prefix-cache", *t)),
                Cmd("b5-check-cache", arm("B5", "b5check-cache", *lim, *t)),
                Cmd("b5-check-compare", (COMPARE_B5,)),
                Cmd("b5", arm("B5", "val", *t)),
            ),
        ),
        Step(
            "3-fine-tune",
            f"C from the GPU retrain (pod session {GPU_SESSION}: adapter SHA-256 checked, unpacked, merged for D), "
            "then C on the 500",
            (
                Cmd("c-adapter", ("scripts/use_gpu_adapter.py", "--session", GPU_SESSION)),
                Cmd("c", arm("C", "val", "--adapter", "adapters/c", *t)),
            ),
        ),
        Step(
            "4-quantize",
            "merged C -> GGUF F16 -> Q4_K_M and Q8_0; D on the 500 with each",
            (
                Cmd("extract-llama", ("scripts/extract_llama.py",)),
                Cmd("gguf", ("scripts/make_gguf.py",)),
                Cmd("d-q4", arm("D", "val-q4"), server="q4"),
                Cmd("d-q8", arm("D", "val-q8"), server="q8"),
            ),
        ),
        Step(
            "5-latency",
            "one email at a time: 100 emails x 3 repeats after 5 warm-up, for C, D-Q4, D-Q8",
            (
                Cmd("lat-c", bench("C", "lat-c", "--adapter", "adapters/c")),
                Cmd("lat-q4", bench("D", "lat-q4"), server="q4"),
                Cmd("lat-q8", bench("D", "lat-q8"), server="q8"),
            ),
        ),
    ]


FINAL_OUT = "results/final-run"  # the held-out plan keeps its own state and logs
LATENCY_OUT = "results/latency-run"  # the free-machine latency re-run keeps its own state and logs
LATENCY_SUFFIX = "-free"  # new run names: the provisional records (lat-c, lat-q4, lat-q8) stay as they are


def latency_plan(threads: int = THREADS, conditions: str = PROVISIONAL) -> list[Step]:
    """Owner order 2026-12-12 ("machine is free"): step 5 again, the same commands, under new run names
    (lat-c-free, ...), so the provisional records are kept beside the new ones."""
    step = plan(threads, conditions)[-1]
    cmds = tuple(
        Cmd(c.key + LATENCY_SUFFIX, tuple(a + LATENCY_SUFFIX if a == c.key else a for a in c.argv), c.server)
        for c in step.cmds
    )
    return [Step("5-latency" + LATENCY_SUFFIX, step.what + " (re-run on a free machine)", cmds)]


def final_plan(threads: int = THREADS) -> list[Step]:
    """Amendment 004 §3: the frozen config checked, then the held-out set and the transfer set once per arm, then
    the marks. Arm A on held-out three times (registered); never on the transfer set (amendment 003 §5)."""
    t = ("--threads", str(threads))
    once = ("--heldout-once",)

    def arm(arm: str, split: str, run: str, *extra: str) -> tuple[str, ...]:
        return ("scripts/run_arm.py", "--arm", arm, "--split", split, "--run", run, *extra)

    c = ("--adapter", "adapters/c")
    return [
        Step("6-freeze-check", "every frozen hash checked", (Cmd("freeze-check", ("scripts/freeze.py", "--check")),)),
        Step(
            "7-heldout",
            "the 600 held-out emails, once per arm: A three times (API), then B0, B5, C, D-Q4",
            (
                Cmd("ha1", arm("A", "heldout", "heldout-1", *once)),
                Cmd("ha2", arm("A", "heldout", "heldout-2", *once)),
                Cmd("ha3", arm("A", "heldout", "heldout-3", *once)),
                Cmd("hb0", arm("B0", "heldout", "heldout", *once, *t)),
                Cmd("hb5", arm("B5", "heldout", "heldout", *once, *t)),
                Cmd("hc", arm("C", "heldout", "heldout", *once, *c, *t)),
                Cmd("hd", arm("D", "heldout", "heldout-q4", *once), server="q4"),
            ),
        ),
        Step(
            "8-transfer",
            "the 58 transfer emails, once per local arm (no API: amendment 003 section 5)",
            (
                Cmd("tb0", arm("B0", "transfer", "transfer", *t)),
                Cmd("tb5", arm("B5", "transfer", "transfer", *t)),
                Cmd("tc", arm("C", "transfer", "transfer", *c, *t)),
                Cmd("td", arm("D", "transfer", "transfer-q4"), server="q4"),
            ),
        ),
        Step("9-score", "every registered mark, PASS / FAIL", (Cmd("score", ("scripts/score_verified.py",)),)),
    ]


# --- the B5 cache check -----------------------------------------------------------------------------------------


def compare_b5(root: Path) -> dict[str, Any]:
    """The 20-email check on the real model: same answers with and without the prefix cache, confidences equal
    within 1e-4. Written to results/overnight/b5-check.json."""
    full = runs.read_predictions(root / "results/runs/b5check-full/B5-validation.jsonl")
    fast = runs.read_predictions(root / "results/runs/b5check-cache/B5-validation.jsonl")
    pairs = list(zip(full, fast, strict=True))
    same_ids = all(a.id == b.id for a, b in pairs)
    differ = [a.id for a, b in pairs if (a.intent, a.urgency) != (b.intent, b.urgency)]
    diff = max((abs(a.confidence - b.confidence) for a, b in pairs), default=0.0)
    lat = [(a.latency_ms, b.latency_ms) for a, b in pairs]
    record = {
        "emails": len(pairs),
        "same_emails_in_order": same_ids,
        "answers_differ": differ,
        "max_confidence_difference": diff,
        "tolerance": B5_CONFIDENCE_TOLERANCE,
        "mean_ms_full": sum(x for x, _ in lat) / len(lat) if lat else None,
        "mean_ms_cache": sum(y for _, y in lat) / len(lat) if lat else None,
    }
    record["ok"] = bool(pairs) and same_ids and not differ and diff <= B5_CONFIDENCE_TOLERANCE
    out = root / "results/overnight/b5-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


# --- llama-server ---------------------------------------------------------------------------------------------


@contextmanager
def llama_server(
    model: Path,
    *,
    root: Path,
    threads: int,
    log_path: Path,
    timeout_s: float = 180.0,
    popen: Callable[..., Any] = subprocess.Popen,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[None]:
    """llama-server (b13006) on 127.0.0.1:19080 with `model`, until the block ends; always stopped after."""
    url = f"http://127.0.0.1:{local.S19_LLAMA_PORT}/health"

    def healthy() -> bool:
        try:
            with opener(url, timeout=5) as resp:  # a fixed local http URL
                return resp.status == 200
        except (urllib.error.URLError, OSError):
            return False

    if healthy():
        raise RuntimeError(f"port {local.S19_LLAMA_PORT} already answers; another server is running")
    exe = make_gguf.exe(root / "tools" / "bin", "llama-server")
    cmd = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(local.S19_LLAMA_PORT)]
    cmd += ["-t", str(threads), "-c", "2048", "-np", "1"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        proc = popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=root)
        try:
            deadline = clock() + timeout_s
            while not healthy():
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with code {proc.returncode} before it was ready")
                if clock() > deadline:
                    raise TimeoutError(f"llama-server not ready after {timeout_s:.0f} s")
                sleep(1.0)
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


# --- the runner -----------------------------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Overnight:
    def __init__(
        self,
        root: Path,
        *,
        run_cmd: Callable[[Sequence[str], Path], int],
        power: Callable[[], machine.Power],
        server: Callable[[Path, Path], AbstractContextManager[None]],
        now: Callable[[], str] = utc_now,
        clock: Callable[[], float] = time.monotonic,
        echo: Callable[[str], None] = print,
        sleep: Callable[[float], None] = time.sleep,
        out: str = "results/overnight",
    ) -> None:
        self.root, self.run_cmd, self.power, self.server = root, run_cmd, power, server
        self.now, self.clock, self.echo, self.sleep = now, clock, echo, sleep
        self.out = root / out
        self.state_path = self.out / "state.json"
        self.state: dict[str, Any] = (
            json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {}
        )

    def log(self, message: str) -> None:
        line = f"{self.now()} {message}"
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / "progress.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        self.echo(line)

    def _save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _exec(self, cmd: Cmd) -> int:
        if cmd.argv == (COMPARE_B5,):
            record = compare_b5(self.root)
            self.log(
                f"  b5 check: {record['emails']} emails, answers differ {len(record['answers_differ'])}, "
                f"max confidence difference {record['max_confidence_difference']:.2e} -> "
                f"{'OK' if record['ok'] else 'NOT THE SAME'}"
            )
            return 0 if record["ok"] else 1
        out = self.out / f"{cmd.key}.out"
        if cmd.server is None:
            return self.run_cmd(cmd.argv, out)
        with self.server(self.root / GGUF[cmd.server], self.out / f"server-{cmd.key}.log"):
            return self.run_cmd(cmd.argv, out)

    def wait_for_mains(self, before: str) -> bool:
        """Owner decision 2026-12-11: on battery, wait (paused) for mains; give up after MAX_BATTERY_S."""
        if self.power().ac_online is not False:
            return True
        self.log(f"PAUSED before {before}: the laptop is on battery; waiting up to {MAX_BATTERY_S // 60} min for mains")
        waited = 0
        while waited < MAX_BATTERY_S:
            self.sleep(POWER_POLL_S)
            waited += POWER_POLL_S
            if self.power().ac_online is not False:
                self.log(f"RESUMED before {before}: mains power back after {waited} s on battery")
                return True
        self.log(f"STOPPED before {before}: on battery for more than {MAX_BATTERY_S // 60} min. Plug in and run again "
                 "to resume.")  # fmt: skip
        return False

    def _exec_restarting(self, cmd: Cmd) -> int:
        """A latency run stopped on battery (RESTART) runs again from the start once mains is back."""
        while True:
            code = self._exec(cmd)
            if code != RESTART:
                return code
            self.log(f"  {cmd.key}: stopped on battery before it finished; its partial timings are discarded")
            if not self.wait_for_mains(cmd.key):
                return STOPPED
            self.log(f"  {cmd.key}: restart from the beginning")

    def run(self, steps: Sequence[Step]) -> int:
        self.log("run start" if not self.state else "run resumed (done: " + ", ".join(self.state) + ")")
        for step in steps:
            if all(self.state.get(c.key, {}).get("status") == "done" for c in step.cmds):
                continue
            self.log(f"step {step.name}: {step.what}")
            for cmd in step.cmds:
                if self.state.get(cmd.key, {}).get("status") == "done":
                    continue
                if not self.wait_for_mains(cmd.key):
                    return STOPPED
                self.log(f"  {cmd.key}: start")
                start = self.clock()
                try:
                    code = self._exec_restarting(cmd)
                    error = ""
                except Exception as exc:  # noqa: BLE001 - any failure stops the run and is reported
                    code, error = 1, f"{type(exc).__name__}: {exc}"
                seconds = round(self.clock() - start, 1)
                if code == 0:
                    self.state[cmd.key] = {"status": "done", "seconds": seconds, "finished": self.now()}
                    self._save()
                    self.log(f"  {cmd.key}: done in {seconds / 60:.1f} min")
                    continue
                self.state[cmd.key] = {"status": "stopped" if code == STOPPED else "failed", "exit": code}
                self._save()
                if code == STOPPED:
                    self.log(f"STOPPED in {cmd.key} after a checkpoint; run again to resume from it.")
                    return STOPPED
                detail = error or f"exit code {code}; output in {(self.out / cmd.key).relative_to(self.root)}.out"
                self.log(f"FAILED in {step.name}, {cmd.key}: {detail}. Run stopped; later steps not started.")
                return 1
            self.log(f"step {step.name}: done")
        self.log("run complete: every step done")
        return 0


# --- preflight and main ---------------------------------------------------------------------------------------


def preflight(
    root: Path,
    *,
    power: machine.Power,
    cpu_percent: float,
    free_gb: float,
    downloads_ok: bool,
) -> list[str]:
    reasons = machine.preflight(power, cpu_percent)
    if free_gb < MIN_FREE_GB:
        reasons.append(f"only {free_gb:.1f} GB free on disk; need {MIN_FREE_GB:.0f} GB")
    if not downloads_ok:
        reasons.append("a downloaded file failed its size or SHA-256 check (scripts/verify_downloads.py --check)")
    if not (root / "models" / "qwen3-0.6b" / "config.json").exists():
        reasons.append("the base model is missing: models/qwen3-0.6b")
    return reasons


def supervise(
    child: Any,
    power: Callable[[], machine.Power],
    sleep: Callable[[float], None],
    log: Callable[[str], None],
    *,
    name: str,
    restart_on_battery: bool = False,
) -> int:
    """Waits for a running command while watching the power (owner decision 2026-12-11).

    On battery the command is suspended (its process is frozen: no CPU, its place kept) and resumed when mains is
    back. More than MAX_BATTERY_S on battery in one stretch: killed, STOPPED (running the script again starts it
    over). A latency run (`restart_on_battery`) is killed at once and RESTART returned: a pause would land inside a
    timed request. `child`: poll() -> exit code or None, suspend(), resume(), kill()."""
    battery_s, paused = 0, False
    while True:
        code = child.poll()
        if code is not None:
            return int(code)
        if power().ac_online is False:
            if restart_on_battery:
                child.kill()
                log(f"  {name}: on battery: stopped at once (a latency run is never paused)")
                return RESTART
            if not paused:
                child.suspend()
                paused = True
                log(f"  {name}: PAUSED: the laptop is on battery; the command is suspended")
            elif battery_s > MAX_BATTERY_S:
                child.kill()
                log(f"  {name}: STOPPED: on battery for more than {MAX_BATTERY_S // 60} min; killed. Plug in and "
                    "run again: it starts over.")  # fmt: skip
                return STOPPED
            battery_s += POWER_POLL_S
        elif paused:
            child.resume()
            log(f"  {name}: RESUMED: mains power back after about {battery_s} s on battery")
            battery_s, paused = 0, False
        sleep(POWER_POLL_S)


class Child:  # pragma: no cover - a real process (psutil 7.2, BSD-3, already installed with accelerate and peft)
    def __init__(self, popen: subprocess.Popen[bytes]) -> None:
        import psutil

        self.popen, self.proc = popen, psutil.Process(popen.pid)

    def poll(self) -> int | None:
        return self.popen.poll()

    def suspend(self) -> None:
        self.proc.suspend()

    def resume(self) -> None:
        self.proc.resume()

    def kill(self) -> None:
        self.popen.kill()
        self.popen.wait()


def run_python(
    root: Path, power: Callable[[], machine.Power], log: Callable[[str], None]
) -> Callable[[Sequence[str], Path], int]:  # pragma: no cover - real processes
    def run(argv: Sequence[str], out: Path) -> int:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)])}
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as f:
            f.write(f"\n=== {utc_now()} {' '.join(argv)}\n")
            f.flush()
            popen = subprocess.Popen([sys.executable, *argv], cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
            return supervise(Child(popen), power, time.sleep, log, name=out.stem,
                             restart_on_battery=argv[0] == LATENCY_SCRIPT)  # fmt: skip

    return run


def conditions_label(machine_free: bool, now: datetime) -> str:
    """What the latency records say about the laptop. 2026-12-12: the label was hard-coded as "machine is free
    (owner)" and stamped on a run the owner had not declared free (another session shared the laptop)."""
    return f"{'machine is free (owner)' if machine_free else PROVISIONAL}, {now:%Y-%m-%d}"


def main(argv: list[str], root: Path = runs.ROOT) -> int:  # pragma: no cover - the real laptop run
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="preflight and the plan only; start nothing")
    p.add_argument("--threads", type=int, default=THREADS)
    p.add_argument("--cpu-sample-s", type=float, default=30.0)
    p.add_argument(
        "--machine-free",
        action="store_true",
        help='only when the owner said "machine is free" for this run; otherwise latency is provisional',
    )
    p.add_argument(
        "--plan",
        choices=["validation", "final", "latency"],
        default="validation",
        help="validation: steps 1-5 (results/overnight); final: held-out and transfer, once (results/final-run); "
        "latency: step 5 again under new run names, only with --machine-free (results/latency-run)",
    )
    a = p.parse_args(argv)
    if a.plan == "latency" and not a.machine_free:
        print('REFUSED: --plan latency needs --machine-free (the owner said "machine is free" for this run)')
        return 2
    if a.plan == "latency":
        steps, out = latency_plan(a.threads, conditions_label(True, datetime.now(UTC))), LATENCY_OUT
    elif a.plan == "final":
        steps, out = final_plan(a.threads), FINAL_OUT
    else:
        steps, out = plan(a.threads, conditions_label(a.machine_free, datetime.now(UTC))), "results/overnight"
    for step in steps:
        print(f"{step.name}: {step.what}")
        for c in step.cmds:
            print(f"    {c.key}: {' '.join(c.argv)}" + (f"  [llama-server: {GGUF[c.server]}]" if c.server else ""))
    print(f"measuring CPU for {a.cpu_sample_s:.0f} s ...")
    power, cpu = machine.read_power(), machine.measure_cpu(a.cpu_sample_s)
    free_gb = shutil.disk_usage(root).free / 1e9
    downloads_ok = verify_downloads.main(["--check"], root=root) == 0
    reasons = preflight(root, power=power, cpu_percent=cpu, free_gb=free_gb, downloads_ok=downloads_ok)
    print(
        f"preflight: mains {power.ac_online}, battery {power.battery_percent}%, CPU {cpu:.0f}%, {free_gb:.0f} GB free"
    )
    if reasons:
        print("REFUSED: " + "; ".join(reasons))
        return 2
    if a.check:
        print("preflight OK; nothing started (--check)")
        return 0
    runner: Overnight | None = None

    def log(message: str) -> None:
        if runner is not None:
            runner.log(message)

    runner = Overnight(
        root,
        run_cmd=run_python(root, machine.read_power, log),
        power=machine.read_power,
        server=lambda model, log: llama_server(model, root=root, threads=a.threads, log_path=log),
        out=out,
    )
    runner.log(f"preflight OK: CPU {cpu:.0f}% over {a.cpu_sample_s:.0f} s, mains power, {free_gb:.0f} GB free")
    with machine.keep_awake():
        runner.log("keep-awake requested")
        code = runner.run(steps)
    runner.log("keep-awake released")
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
