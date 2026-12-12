"""Laptop safety for the overnight run (owner decision 2026-12-09, item 3), and unpacking the llama.cpp archives."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

import pytest

from s19 import machine
from scripts import extract_llama


def test_power_status_fields():
    assert machine.parse_power_status(1, 8, 97) == machine.Power(True, 97, True)
    assert machine.parse_power_status(0, 0, 40) == machine.Power(False, 40, True)
    assert machine.parse_power_status(255, 128, 255) == machine.Power(None, None, False)


def test_cpu_busy_share_counts_idle_inside_kernel_time():
    # 1,000 ticks pass: kernel 600 (of which idle 500), user 400 -> busy 500 of 1,000.
    assert machine.busy_percent((0, 0, 0), (500, 600, 400)) == 50.0
    assert machine.busy_percent((10, 20, 30), (10, 20, 30)) == 0.0
    assert machine.measure_cpu(5, read=iter([(0, 0, 0), (900, 1000, 0)]).__next__, sleep=lambda s: None) == 10.0


@pytest.mark.parametrize(
    ("power", "cpu", "expected"),
    [
        (machine.Power(True, 90, True), 12.0, []),
        (machine.Power(True, 90, True), 25.0, []),  # at the limit is allowed; above is not
        (machine.Power(True, 90, True), 25.1, ["CPU"]),
        (machine.Power(False, 90, True), 5.0, ["on battery"]),
        (machine.Power(None, None, True), 5.0, ["unknown"]),
        (machine.Power(False, 50, True), 80.0, ["on battery", "CPU"]),
    ],
)
def test_preflight_refuses_battery_or_a_busy_machine(power, cpu, expected):
    reasons = machine.preflight(power, cpu)
    assert len(reasons) == len(expected) and all(w in r for w, r in zip(expected, reasons, strict=True))


def test_battery_stop_reason():
    assert machine.battery_stop_reason(lambda: machine.Power(True, 80, True)) is None
    assert machine.battery_stop_reason(lambda: machine.Power(None, None, True)) is None
    assert "battery" in machine.battery_stop_reason(lambda: machine.Power(False, 80, True))


def test_keep_awake_asks_windows_and_always_clears_the_request():
    calls: list[int] = []
    with machine.keep_awake(lambda f: calls.append(f) or 1):
        assert calls == [machine.ES_CONTINUOUS | machine.ES_SYSTEM_REQUIRED]
    assert calls[-1] == machine.ES_CONTINUOUS
    calls.clear()
    with pytest.raises(KeyError), machine.keep_awake(lambda f: calls.append(f) or 1):
        raise KeyError("a step failed")
    assert calls[-1] == machine.ES_CONTINUOUS
    with pytest.raises(RuntimeError, match="refused"), machine.keep_awake(lambda f: 0):
        pass


# --- extract_llama -----------------------------------------------------------------------------------------------


def make_zip(path, members: dict[str, bytes]) -> dict:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())
    return {"bytes": len(buf.getvalue()), "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}


def test_extract_checks_the_hash_strips_the_top_folder_and_is_a_no_op_the_second_time(tmp_path):
    archive = tmp_path / "dl" / "src.zip"
    record = make_zip(archive, {"llama.cpp-b13006/a.py": b"x", "llama.cpp-b13006/sub/b.txt": b"y"})
    dest = tmp_path / "out"
    assert extract_llama.extract(archive, dest, "llama.cpp-b13006/", record) == "unpacked 2 files"
    assert (dest / "a.py").read_bytes() == b"x" and (dest / "sub" / "b.txt").read_bytes() == b"y"
    assert json.loads((dest / extract_llama.MARKER).read_text(encoding="utf-8"))["sha256"] == record["sha256"]
    assert extract_llama.extract(archive, dest, "llama.cpp-b13006/", record) == "already unpacked"


def test_extract_refuses_a_wrong_hash_a_used_folder_and_unsafe_paths(tmp_path):
    archive = tmp_path / "a.zip"
    record = make_zip(archive, {"bin/x.exe": b"x"})
    with pytest.raises(ValueError, match="SHA-256"):
        extract_llama.extract(archive, tmp_path / "o1", "", {**record, "sha256": "0" * 64})
    assert not (tmp_path / "o1").exists()
    used = tmp_path / "o2"
    used.mkdir()
    (used / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        extract_llama.extract(archive, used, "", record)
    for name in ("../evil.txt", "/abs.txt", "C:/win.txt"):
        bad = tmp_path / f"bad{abs(hash(name))}.zip"
        rec = make_zip(bad, {name: b"x"})
        with pytest.raises(ValueError, match="unsafe"):
            extract_llama.extract(bad, tmp_path / f"o{abs(hash(name))}", "", rec)
    stray = tmp_path / "stray.zip"
    rec = make_zip(stray, {"other/x": b"x"})
    with pytest.raises(ValueError, match="outside"):
        extract_llama.extract(stray, tmp_path / "o3", "llama.cpp-b13006/", rec)


def test_extract_main_uses_the_recorded_archives(tmp_path):
    files = []
    for rel, (_folder, strip) in extract_llama.ARCHIVES.items():
        rec = make_zip(tmp_path / rel, {f"{strip}f.txt": b"z"})
        files.append({"path": rel, **rec})
    manifest = tmp_path / "downloads.json"
    manifest.write_text(json.dumps({"files": files}), encoding="utf-8")
    assert extract_llama.main([], root=tmp_path, manifest=manifest) == 0
    assert all((tmp_path / folder / "f.txt").exists() for folder, _ in extract_llama.ARCHIVES.values())
