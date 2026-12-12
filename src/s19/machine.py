"""Laptop safety for the overnight run (owner decision 2026-12-09, item 3).

- `keep_awake()`: asks Windows to keep the system awake while the run holds it (`SetThreadExecutionState` with
  `ES_CONTINUOUS | ES_SYSTEM_REQUIRED`; the display may still turn off) and clears the request at the end, even on
  an error. Closing the lid can still sleep the laptop, depending on its lid setting.
- `read_power()`: mains power or battery (`GetSystemPowerStatus`).
- `measure_cpu()`: how busy the whole machine is over a few seconds (`GetSystemTimes`).
- `preflight()`: the reasons to refuse a start: not on mains power, or CPU above the limit (25%).

The Windows calls go through small readers that tests replace; the logic is pure and tested on any OS.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
MAX_CPU_PERCENT = 25.0


@dataclass(frozen=True)
class Power:
    ac_online: bool | None  # None: Windows does not know
    battery_percent: int | None
    has_battery: bool


def parse_power_status(ac_line: int, battery_flag: int, battery_percent: int) -> Power:
    """SYSTEM_POWER_STATUS fields: ACLineStatus 0 offline / 1 online / 255 unknown; BatteryFlag 128 = no battery;
    BatteryLifePercent 255 = unknown."""
    return Power(
        ac_online={0: False, 1: True}.get(ac_line),
        battery_percent=None if battery_percent == 255 else battery_percent,
        has_battery=not battery_flag & 128,
    )


def busy_percent(before: tuple[int, int, int], after: tuple[int, int, int]) -> float:
    """CPU busy share between two (idle, kernel, user) readings. Windows counts idle time inside kernel time."""
    idle = after[0] - before[0]
    total = (after[1] - before[1]) + (after[2] - before[2])
    return 0.0 if total <= 0 else max(0.0, min(100.0, 100.0 * (total - idle) / total))


def preflight(power: Power, cpu_percent: float, max_cpu: float = MAX_CPU_PERCENT) -> list[str]:
    """Reasons to refuse starting; empty means go."""
    reasons = []
    if power.ac_online is not True:
        state = "on battery" if power.ac_online is False else "power source unknown"
        reasons.append(f"not on mains power ({state}); plug the laptop in")
    if cpu_percent > max_cpu:
        reasons.append(f"CPU {cpu_percent:.0f}% busy, above the {max_cpu:.0f}% limit; something else is running")
    return reasons


def measure_cpu(
    seconds: float = 30.0,
    read: Callable[[], tuple[int, int, int]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    read = read or read_cpu_times
    before = read()
    sleep(seconds)
    return busy_percent(before, read())


def battery_stop_reason(read: Callable[[], Power] | None = None) -> str | None:
    """For training's `should_stop`: a reason once the laptop runs on battery, else None."""
    return "the laptop switched to battery" if (read or read_power)().ac_online is False else None


@contextmanager
def keep_awake(set_state: Callable[[int], int] | None = None) -> Iterator[None]:
    set_state = set_state or _set_thread_execution_state
    if set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) == 0:
        raise RuntimeError("Windows refused the keep-awake request (SetThreadExecutionState returned 0)")
    try:
        yield
    finally:
        set_state(ES_CONTINUOUS)


# --- Windows readers ------------------------------------------------------------------------------------------


def _windows() -> object:  # pragma: no cover - Windows only
    if sys.platform != "win32":
        raise OSError("this needs Windows (the overnight run's laptop)")
    import ctypes

    return ctypes


def _set_thread_execution_state(flags: int) -> int:  # pragma: no cover - Windows only
    ctypes = _windows()
    fn = ctypes.windll.kernel32.SetThreadExecutionState  # type: ignore[attr-defined]
    fn.restype, fn.argtypes = ctypes.c_uint32, [ctypes.c_uint32]  # type: ignore[attr-defined]
    return int(fn(flags))


def read_power() -> Power:  # pragma: no cover - Windows only
    ctypes = _windows()

    class SystemPowerStatus(ctypes.Structure):  # type: ignore[attr-defined,name-defined,misc]
        _fields_ = (
            ("ACLineStatus", ctypes.c_ubyte),  # type: ignore[attr-defined]
            ("BatteryFlag", ctypes.c_ubyte),  # type: ignore[attr-defined]
            ("BatteryLifePercent", ctypes.c_ubyte),  # type: ignore[attr-defined]
            ("SystemStatusFlag", ctypes.c_ubyte),  # type: ignore[attr-defined]
            ("BatteryLifeTime", ctypes.c_uint32),  # type: ignore[attr-defined]
            ("BatteryFullLifeTime", ctypes.c_uint32),  # type: ignore[attr-defined]
        )

    status = SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):  # type: ignore[attr-defined]
        return Power(None, None, True)
    return parse_power_status(status.ACLineStatus, status.BatteryFlag, status.BatteryLifePercent)


def read_cpu_times() -> tuple[int, int, int]:  # pragma: no cover - Windows only
    ctypes = _windows()
    idle, kernel, user = (ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong())  # type: ignore[attr-defined]
    if not ctypes.windll.kernel32.GetSystemTimes(  # type: ignore[attr-defined]
        ctypes.byref(idle),
        ctypes.byref(kernel),
        ctypes.byref(user),  # type: ignore[attr-defined]
    ):
        raise OSError("GetSystemTimes failed")
    return idle.value, kernel.value, user.value
