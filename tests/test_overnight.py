"""The overnight runner (owner decision 2026-12-09, items 3 and 4) and the latency test, with fakes: no model, no
server, no subprocess."""

from __future__ import annotations

import io
import json
import subprocess
import urllib.error
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from s19 import machine, runs
from s19.data.generate import read_jsonl
from s19.types import Prediction
from scripts import bench_latency, overnight
from tests.fakes import CharBackend

ROOT = Path(__file__).resolve().parents[1]
ON = machine.Power(True, 90, True)
OFF = machine.Power(False, 90, True)
ALL_KEYS = [c.key for s in overnight.plan() for c in s.cmds]


def test_latency_is_labelled_provisional_unless_the_owner_said_the_machine_is_free():
    """2026-12-12: the label was hard-coded as "machine is free (owner)" on a run the owner had not declared free."""
    when = datetime(2026, 12, 12, tzinfo=UTC)
    assert overnight.conditions_label(False, when) == "provisional (shared laptop), 2026-12-12"
    assert overnight.conditions_label(True, when) == "machine is free (owner), 2026-12-12"
    lat = [c.argv for s in overnight.plan() for c in s.cmds if c.argv[0] == overnight.LATENCY_SCRIPT]
    assert len(lat) == 3 and all(a[a.index("--conditions") + 1] == overnight.PROVISIONAL for a in lat)


def test_the_plan_is_the_owners_order_and_never_calls_the_api():
    steps = overnight.plan()
    assert [s.name for s in steps] == ["1-zero-shot", "2-five-shot", "3-fine-tune", "4-quantize", "5-latency"]
    assert ALL_KEYS == [
        "b0",
        "b5-check-full",
        "b5-check-cache",
        "b5-check-compare",
        "b5",
        "c-adapter",
        "c",
        "extract-llama",
        "gguf",
        "d-q4",
        "d-q8",
        "lat-c",
        "lat-q4",
        "lat-q8",
    ]
    argvs = [c.argv for s in steps for c in s.cmds]
    for argv in argvs:
        if "--arm" in argv:
            assert argv[argv.index("--arm") + 1] in ("B0", "B5", "C", "D")  # never A or A-batch
        assert "heldout" not in argv and "--heldout-once" not in argv
    by_key = {c.key: c for s in steps for c in s.cmds}
    assert "--no-prefix-cache" in by_key["b5-check-full"].argv and "--no-prefix-cache" not in by_key["b5"].argv
    assert by_key["b5-check-cache"].argv[by_key["b5-check-cache"].argv.index("--limit") + 1] == "20"
    assert {k: c.server for k, c in by_key.items() if c.server} == {
        "d-q4": "q4",
        "d-q8": "q8",
        "lat-q4": "q4",
        "lat-q8": "q8",
    }
    assert all(Path(ROOT, a[0]).exists() for a in argvs if a[0] != overnight.COMPARE_B5)


def test_the_final_plan_checks_the_freeze_first_and_scores_each_set_once():
    steps = overnight.final_plan()
    cmds = [c for s in steps for c in s.cmds]
    assert cmds[0].argv == ("scripts/freeze.py", "--check") and cmds[-1].argv == ("scripts/score_verified.py",)
    held = [c.argv for c in cmds if "heldout" in c.argv]
    assert all("--heldout-once" in a for a in held)
    arms = [a[a.index("--arm") + 1] for a in held]
    assert arms == ["A", "A", "A", "B0", "B5", "C", "D"]  # A three times (registered), each local arm once
    runs_ = [(a[a.index("--arm") + 1], a[a.index("--run") + 1]) for a in held]
    assert len(set(runs_)) == len(runs_)
    transfer = [c.argv for c in cmds if "transfer" in c.argv]
    assert [a[a.index("--arm") + 1] for a in transfer] == ["B0", "B5", "C", "D"]  # never A (amendment 003)
    assert {c.key: c.server for c in cmds if c.server} == {"hd": "q4", "td": "q4"}  # D is Q4_K_M only
    assert all(Path(ROOT, c.argv[0]).exists() for c in cmds)


def test_the_final_plan_keeps_its_own_state(tmp_path):
    fake = Fake()
    r = overnight.Overnight(tmp_path, run_cmd=fake.run_cmd, power=fake.power, server=fake.server, now=lambda: "T",
                            echo=lambda s: None, sleep=fake.sleep, out=overnight.FINAL_OUT)  # fmt: skip
    assert r.run(overnight.final_plan()) == 0
    assert (tmp_path / overnight.FINAL_OUT / "state.json").is_file()
    assert not (tmp_path / "results" / "overnight").exists()


def test_the_latency_plan_reruns_step_5_under_new_names():
    label = overnight.conditions_label(True, datetime(2026, 12, 12, tzinfo=UTC))
    (step,) = overnight.latency_plan(conditions=label)
    old = overnight.plan(conditions=label)[-1]
    assert [c.key for c in step.cmds] == ["lat-c-free", "lat-q4-free", "lat-q8-free"]
    assert [c.server for c in step.cmds] == [c.server for c in old.cmds]
    for new, before in zip(step.cmds, old.cmds, strict=True):
        assert new.argv[new.argv.index("--run") + 1] == before.key + "-free"  # the old records stay
        assert new.argv[0] == overnight.LATENCY_SCRIPT  # restarts on battery, never pauses mid-request
        assert "machine is free (owner), 2026-12-12" in new.argv


def test_the_latency_plan_refuses_without_machine_free(capsys):
    assert overnight.main(["--plan", "latency", "--check"]) == 2
    assert "needs --machine-free" in capsys.readouterr().out


def test_the_latency_plan_keeps_its_own_state(tmp_path):
    fake = Fake()
    r = overnight.Overnight(tmp_path, run_cmd=fake.run_cmd, power=fake.power, server=fake.server, now=lambda: "T",
                            echo=lambda s: None, sleep=fake.sleep, out=overnight.LATENCY_OUT)  # fmt: skip
    assert r.run(overnight.latency_plan()) == 0
    assert (tmp_path / overnight.LATENCY_OUT / "state.json").is_file()
    assert not (tmp_path / "results" / "overnight").exists()


class Fake:
    def __init__(self, codes=None, power=ON, raise_in=None):
        self.codes, self.power_state, self.raise_in = codes or {}, power, raise_in
        self.ran: list[str] = []
        self.servers: list[tuple[str, str]] = []

    def run_cmd(self, argv, out):
        key = out.stem
        self.ran.append(key)
        if key == self.raise_in:
            raise OSError("disk full")
        code = self.codes.get(key, 0)
        return code.pop(0) if isinstance(code, list) else code

    @contextmanager
    def server(self, model, log):
        self.servers.append((model.name, "start"))
        yield
        self.servers.append((model.name, "stop"))

    def power(self):
        """A list is a sequence of readings (the last one repeats); anything else is fixed."""
        if isinstance(self.power_state, list):
            return self.power_state.pop(0) if len(self.power_state) > 1 else self.power_state[0]
        return self.power_state

    slept = 0.0

    def sleep(self, s):
        self.slept += s


def runner(tmp_path, fake, monkeypatch=None):
    if monkeypatch:
        monkeypatch.setattr(overnight, "compare_b5", lambda root: {**ok_check(), "ok": True})
    return overnight.Overnight(
        tmp_path,
        run_cmd=fake.run_cmd,
        power=fake.power,
        server=fake.server,
        now=lambda: "T",
        echo=lambda s: None,
        sleep=fake.sleep,
    )


def ok_check():
    return {"emails": 20, "answers_differ": [], "max_confidence_difference": 0.0, "ok": True}


def state(tmp_path):
    return json.loads((tmp_path / "results/overnight/state.json").read_text(encoding="utf-8"))


def test_runs_every_step_in_order_with_the_server_around_d(tmp_path, monkeypatch):
    fake = Fake()
    assert runner(tmp_path, fake, monkeypatch).run(overnight.plan()) == 0
    assert fake.ran == [k for k in ALL_KEYS if k != "b5-check-compare"]
    assert fake.servers == [(n, x) for n in ("c-q4_k_m.gguf", "c-q8_0.gguf") * 2 for x in ("start", "stop")]
    assert all(v["status"] == "done" for v in state(tmp_path).values()) and len(state(tmp_path)) == len(ALL_KEYS)
    log = (tmp_path / "results/overnight/progress.log").read_text(encoding="utf-8")
    assert log.splitlines()[0] == "T run start" and log.splitlines()[-1] == "T run complete: every step done"


def test_a_failure_stops_the_run_and_a_rerun_starts_at_the_failed_command(tmp_path, monkeypatch):
    fake = Fake(codes={"c": 1})
    assert runner(tmp_path, fake, monkeypatch).run(overnight.plan()) == 1
    assert fake.ran[-1] == "c" and "gguf" not in fake.ran
    assert state(tmp_path)["c"] == {"status": "failed", "exit": 1}
    log = (tmp_path / "results/overnight/progress.log").read_text(encoding="utf-8")
    assert "FAILED in 3-fine-tune, c: exit code 1" in log and "later steps not started" in log

    fake = Fake()
    assert runner(tmp_path, fake, monkeypatch).run(overnight.plan()) == 0
    assert fake.ran[0] == "c" and "train-c" not in fake.ran and "b0" not in fake.ran


def test_an_exception_is_a_failure_with_its_message(tmp_path, monkeypatch):
    fake = Fake(raise_in="gguf")
    assert runner(tmp_path, fake, monkeypatch).run(overnight.plan()) == 1
    assert "OSError: disk full" in (tmp_path / "results/overnight/progress.log").read_text(encoding="utf-8")


def test_a_command_stopped_on_battery_stops_the_run_and_a_rerun_starts_it_over(tmp_path, monkeypatch):
    fake = Fake(codes={"c": overnight.STOPPED})
    assert runner(tmp_path, fake, monkeypatch).run(overnight.plan()) == overnight.STOPPED
    assert state(tmp_path)["c"]["status"] == "stopped" and "extract-llama" not in fake.ran
    fake = Fake()
    runner(tmp_path, fake, monkeypatch).run(overnight.plan())
    assert fake.ran[0] == "c"


def test_step_3_uses_the_gpu_adapter_not_laptop_training():
    by_key = {c.key: c for s in overnight.plan() for c in s.cmds}
    assert by_key["c-adapter"].argv == ("scripts/use_gpu_adapter.py", "--session", "c-gpu-1")
    assert "train-c" not in by_key and not any("train_c.py" in c.argv[0] for c in by_key.values())
    order = list(by_key)
    assert order.index("c-adapter") < order.index("c") < order.index("gguf")  # gguf reads the merged model


def test_on_battery_for_more_than_10_minutes_nothing_starts(tmp_path, monkeypatch):
    fake = Fake(power=OFF)
    assert runner(tmp_path, fake, monkeypatch).run(overnight.plan()) == overnight.STOPPED
    log = (tmp_path / "results/overnight/progress.log").read_text("utf-8")
    assert fake.ran == [] and fake.slept == overnight.MAX_BATTERY_S
    assert "PAUSED before b0: the laptop is on battery" in log and "on battery for more than 10 min" in log


def test_on_battery_the_run_waits_and_resumes_when_mains_is_back(tmp_path, monkeypatch):
    fake = Fake(power=[OFF, OFF, OFF, ON])
    assert runner(tmp_path, fake, monkeypatch).run(overnight.plan()) == 0
    log = (tmp_path / "results/overnight/progress.log").read_text("utf-8")
    assert "RESUMED before b0: mains power back after 45 s on battery" in log and fake.slept == 45
    assert fake.ran[0] == "b0"


def test_a_latency_run_stopped_on_battery_restarts_from_the_beginning_on_mains(tmp_path, monkeypatch):
    fake = Fake(codes={"lat-c": [overnight.RESTART, 0]})
    assert runner(tmp_path, fake, monkeypatch).run(overnight.plan()) == 0
    assert fake.ran.count("lat-c") == 2
    log = (tmp_path / "results/overnight/progress.log").read_text("utf-8")
    assert "lat-c: stopped on battery before it finished; its partial timings are discarded" in log
    assert "lat-c: restart from the beginning" in log


class FakeChild:
    def __init__(self, runs_for: int, code: int = 0) -> None:
        self.left, self.code = runs_for, code
        self.events: list[str] = []
        self.suspended = False

    def poll(self):
        if self.left <= 0:
            return self.code
        if not self.suspended:
            self.left -= 1
        return None

    def suspend(self):
        self.suspended = True
        self.events.append("suspend")

    def resume(self):
        self.suspended = False
        self.events.append("resume")

    def kill(self):
        self.events.append("kill")


def supervise(child, readings, *, restart=False):
    fake, lines = Fake(power=list(readings)), []
    code = overnight.supervise(child, fake.power, fake.sleep, lines.append, name="c", restart_on_battery=restart)
    return code, lines, fake.slept


def test_supervise_suspends_on_battery_and_resumes_on_mains():
    child = FakeChild(runs_for=3)
    code, lines, _ = supervise(child, [ON, OFF, OFF, ON])
    assert code == 0 and child.events == ["suspend", "resume"]
    assert "c: PAUSED: the laptop is on battery; the command is suspended" in lines[0]
    assert "RESUMED: mains power back after about 30 s on battery" in lines[1]


def test_supervise_kills_after_more_than_10_minutes_on_battery():
    child = FakeChild(runs_for=10_000)
    code, lines, slept = supervise(child, [ON, OFF])
    assert code == overnight.STOPPED and child.events == ["suspend", "kill"]
    assert "on battery for more than 10 min; killed" in lines[-1]
    assert overnight.MAX_BATTERY_S < slept <= overnight.MAX_BATTERY_S + 3 * overnight.POWER_POLL_S


def test_supervise_never_pauses_a_latency_run():
    child = FakeChild(runs_for=10)
    code, lines, _ = supervise(child, [ON, OFF, ON], restart=True)
    assert code == overnight.RESTART and child.events == ["kill"] and "never paused" in lines[0]


def test_supervise_passes_the_exit_code_through():
    assert supervise(FakeChild(runs_for=2, code=7), [ON])[0] == 7


def test_a_failed_b5_cache_check_stops_before_the_500(tmp_path, monkeypatch):
    fake = Fake()
    r = runner(tmp_path, fake)
    monkeypatch.setattr(overnight, "compare_b5", lambda root: {**ok_check(), "answers_differ": ["x"], "ok": False})
    assert r.run(overnight.plan()) == 1
    assert fake.ran == ["b0", "b5-check-full", "b5-check-cache"]


def write_preds(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    runs.write_predictions([Prediction(i, "B5", it, u, True, c, ms) for i, it, u, c, ms in rows], path)


def test_compare_b5_needs_the_same_answers_and_confidences_within_tolerance(tmp_path):
    full = tmp_path / "results/runs/b5check-full/B5-validation.jsonl"
    fast = tmp_path / "results/runs/b5check-cache/B5-validation.jsonl"
    write_preds(full, [("e1", "billing", "low", 0.9, 4000.0), ("e2", "other", "low", 0.5, 4200.0)])
    write_preds(fast, [("e1", "billing", "low", 0.90001, 400.0), ("e2", "other", "low", 0.5, 420.0)])
    rec = overnight.compare_b5(tmp_path)
    assert rec["ok"] and rec["mean_ms_full"] == 4100.0 and rec["mean_ms_cache"] == 410.0
    assert json.loads((tmp_path / "results/overnight/b5-check.json").read_text(encoding="utf-8"))["ok"]

    write_preds(fast, [("e1", "billing", "low", 0.9, 400.0), ("e2", "other", "normal", 0.5, 420.0)])
    assert overnight.compare_b5(tmp_path)["answers_differ"] == ["e2"]
    write_preds(fast, [("e1", "billing", "low", 0.91, 400.0), ("e2", "other", "low", 0.5, 420.0)])
    assert not overnight.compare_b5(tmp_path)["ok"]
    write_preds(fast, [("e2", "other", "low", 0.5, 420.0), ("e1", "billing", "low", 0.9, 400.0)])
    assert not overnight.compare_b5(tmp_path)["ok"]


def test_preflight_adds_disk_downloads_and_the_model(tmp_path):
    assert overnight.preflight(tmp_path, power=ON, cpu_percent=5, free_gb=50, downloads_ok=True) == [
        "the base model is missing: models/qwen3-0.6b"
    ]
    (tmp_path / "models/qwen3-0.6b").mkdir(parents=True)
    (tmp_path / "models/qwen3-0.6b/config.json").write_text("{}", encoding="utf-8")
    assert overnight.preflight(tmp_path, power=ON, cpu_percent=5, free_gb=50, downloads_ok=True) == []
    reasons = overnight.preflight(tmp_path, power=OFF, cpu_percent=40, free_gb=3, downloads_ok=False)
    assert len(reasons) == 4


# --- llama-server context ---------------------------------------------------------------------------------------


class FakeProc:
    def __init__(self, exits_early=False):
        self.returncode = 1 if exits_early else None
        self.terminated = self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        if timeout is not None and not self.killed and self.returncode == "hang":
            raise subprocess.TimeoutExpired("x", timeout)
        return 0

    def kill(self):
        self.killed = True


class Resp(io.BytesIO):
    status = 200


def opener_after(n_fail):
    calls = {"n": 0}

    def opener(url, timeout):
        calls["n"] += 1
        assert url == "http://127.0.0.1:19080/health"
        if calls["n"] <= n_fail:
            raise urllib.error.URLError("refused")
        return Resp()

    return opener


def test_llama_server_starts_waits_for_health_and_always_stops(tmp_path):
    procs, cmds = [], []

    def popen(cmd, **kw):
        cmds.append(cmd)
        procs.append(FakeProc())
        return procs[-1]

    kw = dict(root=tmp_path, threads=4, log_path=tmp_path / "s.log", popen=popen, sleep=lambda s: None)
    with overnight.llama_server(tmp_path / "m.gguf", opener=opener_after(3), **kw):
        pass
    assert procs[0].terminated and "--host" in cmds[0] and cmds[0][cmds[0].index("--port") + 1] == "19080"
    assert cmds[0][cmds[0].index("-t") + 1] == "4"

    with pytest.raises(KeyError), overnight.llama_server(tmp_path / "m.gguf", opener=opener_after(1), **kw):
        raise KeyError("the run failed")
    assert procs[1].terminated

    with pytest.raises(RuntimeError, match="already answers"):
        with overnight.llama_server(tmp_path / "m.gguf", opener=opener_after(0), **kw):
            pass

    ticks = iter(range(0, 10000, 100))
    with pytest.raises(TimeoutError):
        with overnight.llama_server(
            tmp_path / "m.gguf", opener=opener_after(10**6), clock=lambda: next(ticks), timeout_s=150, **kw
        ):
            pass
    assert procs[-1].terminated


def test_llama_server_that_exits_early_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="exited"):
        with overnight.llama_server(
            tmp_path / "m.gguf",
            root=tmp_path,
            threads=4,
            log_path=tmp_path / "s.log",
            popen=lambda cmd, **kw: FakeProc(exits_early=True),
            opener=opener_after(10**6),
            sleep=lambda s: None,
        ):
            pass


# --- bench_latency ----------------------------------------------------------------------------------------------


def test_latency_summary():
    rec = bench_latency.summarize(
        [[100, 200, 300], [110, 210, 900]], [[("a", "b")] * 3, [("a", "b")] * 2 + [("x", "y")]]
    )
    assert rec["repeats"][0] == {"n": 3, "p50": 200, "p95": 300, "mean": 200}
    assert rec["all"]["n"] == 6 and rec["all"]["p95"] == 900 and rec["answers_changed_between_repeats"] == 1


def test_bench_latency_writes_a_record_without_email_text(tmp_path):
    val = read_jsonl(ROOT / "data/splits/validation.jsonl")
    (tmp_path / "data/splits").mkdir(parents=True)
    (tmp_path / "data/splits/validation.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in val[:10]), encoding="utf-8"
    )
    backend = CharBackend(lambda p: '{"intent": "billing", "urgency": "low"}')
    argv = ["--arm", "C", "--adapter", "a", "--run", "lat-t", "--n", "4", "--repeats", "2", "--warmup", "1"]
    assert bench_latency.main(argv, root=tmp_path, backend=backend, conditions={"cpu_before": 7.0}) == 0
    rec = json.loads((tmp_path / "results/latency/lat-t.json").read_text(encoding="utf-8"))
    assert rec["emails"] == 4 and rec["warmup"] == 1 and rec["all"]["n"] == 8 and rec["cpu_before"] == 7.0
    assert rec["answers_changed_between_repeats"] == 0 and rec["conditions"].startswith("provisional")
    text = json.dumps(rec)
    assert not any(e["body"][:30] in text for e in val[:10])


@pytest.mark.parametrize("argv", [["--arm", "C", "--run", "x"], ["--arm", "D", "--run", "x", "--n", "0"]])
def test_bench_latency_argument_rules(argv):
    with pytest.raises(SystemExit):
        bench_latency.parse(argv)
