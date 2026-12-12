"""RunPod session checks and a thin `runpodctl` wrapper. Copied from Stage 15 (`s15.pod.runpod`, ADR 0009 there).

Rules: Secure Cloud only, one NVIDIA L4 (the owner approved an L4, 2026-12-10), no network volume, container disk
only, at most 1 h, every session inside the GPU cap (`s19.pod.ledger`, $0.69), every pod deleted at the end with
proof. The RunPod key goes to `runpodctl` through its environment only; `runpodctl`'s raw output is never printed or
stored (a pod's JSON can carry its environment): only `SAFE_FIELDS` are kept, and error text is masked and cut to
one line.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import pairwise
from typing import Any

from s19.pod.ledger import Ledger, to_micros

RUNPODCTL_VERSION = "v3.1.1"  # the release Stage 11 checked and Stage 15 used
RUNPODCTL_ZIP = "runpodctl-windows-amd64.zip"
RUNPODCTL_ZIP_SHA256 = "e15e62443c2270fdef4bd593f7b4303534aa4f0fdeaa411e58670423d85f740e"
RUNPODCTL_EXE_SHA256 = "93cb20d09eaca3755114dda88181a8d872d2580cef0120fc388988f9ca9c1ae1"  # in that zip (Stage 15)
RUNPODCTL_URL = f"https://github.com/runpod/runpodctl/releases/download/{RUNPODCTL_VERSION}/{RUNPODCTL_ZIP}"

NAME_PREFIX = "s19-"
GPU_IDS = ("NVIDIA L4",)  # the approved GPU only, as `runpodctl gpu list` names it
PORT = 8000
CONTAINER_DISK_GB = 40  # image + 1.5 GB fp32 weights + the code + room; no volume of any kind
MAX_SESSION_HOURS = 1.0  # the owner's cap (2026-12-10)
SAFE_FIELDS = ("id", "name", "desiredStatus", "costPerHr", "cloudType", "gpuCount", "imageName", "machineId")


class Refused(Exception):
    pass


# ---------- pure checks (unit-tested) ----------


def check_session_name(session: str) -> None:
    if not session or len(session) > 40 or not all(c.isalnum() or c == "-" for c in session):
        raise Refused("a session name is 1-40 letters, digits or hyphens")


def open_worst_case(records: Sequence[Mapping[str, Any]]) -> float:
    """Worst case of sessions that are up (no end time yet): they are not in the ledger until `down`."""
    return round(sum(float(r.get("worst_case_usd", 0)) for r in records if not r.get("ended_utc")), 6)


def check_cap(ledger: Ledger, open_worst_usd: float, price_per_h: float, max_hours: float) -> float:
    """This session's worst case (price x maximum hours); refuses past what is left of the GPU cap."""
    if price_per_h <= 0 or not 0 < max_hours <= MAX_SESSION_HOURS:
        raise Refused(f"a session needs a positive price and 0 < hours <= {MAX_SESSION_HOURS}")
    worst = round(price_per_h * max_hours, 4)
    left = ledger.remaining("gpu") - to_micros(open_worst_usd)
    if to_micros(worst) > left:
        raise Refused(f"worst case ${worst:.4f} > what is left of the GPU cap (${left / 1e6:.4f})")
    return worst


def session_cost(price_per_h: float, started_utc: str, ended_utc: str) -> float:
    """Per-second billing, rounded up: an estimate; RunPod's billing page is the record."""
    seconds = (datetime.fromisoformat(ended_utc) - datetime.fromisoformat(started_utc)).total_seconds()
    return math.ceil(max(seconds, 0.0) * price_per_h / 3600 * 10_000) / 10_000


def find_price(gpus: Any, gpu_id: str) -> float:
    """Secure Cloud price per hour for one GPU from `runpodctl gpu list -o json`; refuses if it can't tell."""
    if gpu_id not in GPU_IDS:
        raise Refused(f"{gpu_id} is not the approved GPU {GPU_IDS}")
    items = gpus if isinstance(gpus, list) else (gpus or {}).get("gpus") or (gpus or {}).get("data") or []
    for g in items:
        if gpu_id in (g.get("id"), g.get("gpuId"), g.get("displayName")):
            if g.get("secureCloud") is False:
                raise Refused(f"{gpu_id} is not offered on Secure Cloud right now")
            for key in ("securePricePerHr", "securePrice", "secureCloudPrice"):  # v3.1.1 uses the first
                value = g.get(key)
                if isinstance(value, int | float) and value > 0:
                    return float(value)
            raise Refused(f"{gpu_id} has no Secure Cloud price in the listing")
    raise Refused(f"{gpu_id} is not in the GPU listing")


def secure_evidence(pod: Mapping[str, Any], listed_secure_price: float) -> str:
    """How we know the pod is Secure Cloud, or Refused. Stage 11's pods never reported `cloudType`, so a missing field
    is accepted only when the pod's own hourly price equals the listed Secure Cloud price."""
    cloud = pod.get("cloudType")
    if cloud is not None:
        if str(cloud).upper() != "SECURE":
            raise Refused(f"the pod reports cloudType {cloud}, not SECURE")
        return "cloudType SECURE"
    price = pod.get("costPerHr")
    if isinstance(price, int | float) and math.isclose(float(price), listed_secure_price, abs_tol=0.005):
        return f"cloudType not reported; costPerHr {price} equals the listed Secure Cloud price"
    raise Refused("cannot show the pod is Secure Cloud (no cloudType, price differs from the Secure listing)")


def crash_looping(uptimes: Sequence[int]) -> bool:
    """True once the container's uptime has gone back down twice: it is restarting, not working (Stage 11 D-016)."""
    return sum(1 for a, b in pairwise(uptimes) if b < a) >= 2


def safe(pod: Mapping[str, Any]) -> dict[str, Any]:
    return {k: pod[k] for k in SAFE_FIELDS if k in pod}


def ours(pods: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [p for p in pods if str(p.get("name", "")).startswith(NAME_PREFIX)]


def create_args(
    session: str, gpu_id: str, image: str, min_cuda: str, docker_args: str, env: Mapping[str, str]
) -> list[str]:
    """`pod create` arguments. The env JSON holds only the pod's own job settings and file token, never a RunPod key."""
    check_session_name(session)
    if gpu_id not in GPU_IDS:
        raise Refused(f"{gpu_id} is not the approved GPU {GPU_IDS}")
    if "@sha256:" not in image:
        raise Refused("the image must be pinned by digest")
    if any(k.upper().startswith("RUNPOD") for k in env):
        raise Refused("a RunPod key never goes into the pod")
    # no --wait-for: on 2026-12-05 it hung past its own 20 m (Stage 15); `pod.py wait` polls instead
    return [
        "pod", "create",
        "--name", f"{NAME_PREFIX}{session}",
        "--cloud-type", "SECURE",
        "--compute-type", "GPU",
        "--gpu-id", gpu_id,
        "--gpu-count", "1",
        "--min-cuda-version", min_cuda,
        "--image", image,
        "--container-disk-in-gb", str(CONTAINER_DISK_GB),
        "--ports", f"{PORT}/http",
        "--ssh=false",
        "--env", json.dumps(dict(env), sort_keys=True),
        "--docker-args", docker_args,
        "-o", "json",
    ]  # fmt: skip


def proof(pods: Sequence[Mapping[str, Any]], volumes: Sequence[Any], at_utc: str) -> dict[str, Any]:
    """Teardown proof: every pod on the account (not only ours) and the number of network volumes."""
    return {"at_utc": at_utc, "pods": [safe(p) for p in pods], "network_volumes": len(volumes),
            "clean": not pods and not volumes}  # fmt: skip


# ---------- runpodctl ----------


def _as_list(data: Any, key: str) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return list(data.get(key) or [])
    return []


class Ctl:
    """Runs `runpodctl` with the key in its environment only. `command` is the executable (a fake one in tests)."""

    def __init__(self, command: Sequence[str], api_key: str, secrets: Sequence[str] = (), timeout_s: float = 180):
        if not api_key:
            raise Refused("no RunPod key")
        self.command = list(command)
        self._key = api_key
        self._secrets = [s for s in (api_key, *secrets) if s]
        self.timeout_s = timeout_s

    def _mask(self, text: str) -> str:
        for s in self._secrets:
            text = text.replace(s, "[masked]")
        return text

    def run(self, args: Sequence[str], base_env: Mapping[str, str]) -> Any:
        env = {k: v for k, v in base_env.items() if not k.upper().startswith("RUNPOD")} | {"RUNPOD_API_KEY": self._key}
        try:
            done = subprocess.run(
                [*self.command, *args], capture_output=True, text=True, env=env, check=False, timeout=self.timeout_s
            )
        except subprocess.TimeoutExpired:
            # never `from exc`: its text holds the whole command line, and `pod create` carries the file token
            raise Refused(f"runpodctl {' '.join(args[:2])} did not answer within {self.timeout_s:g} s") from None
        if done.returncode != 0:
            first = (done.stderr or done.stdout or "").strip().splitlines()[:1]
            raise Refused(
                f"runpodctl {' '.join(args[:2])} exit {done.returncode}: {self._mask(first[0] if first else '')[:200]}"
            )
        out = done.stdout.strip()
        try:
            return json.loads(out) if out else None
        except json.JSONDecodeError as exc:
            raise Refused(f"runpodctl {' '.join(args[:2])} printed something that is not JSON") from exc

    def gpus(self, env: Mapping[str, str]) -> Any:
        return self.run(["gpu", "list", "-o", "json"], env)

    def pods(self, env: Mapping[str, str]) -> list[dict[str, Any]]:
        return _as_list(self.run(["pod", "list", "--all", "-o", "json"], env), "pods")

    def volumes(self, env: Mapping[str, str]) -> list[dict[str, Any]]:
        return _as_list(self.run(["network-volume", "list", "-o", "json"], env), "networkVolumes")

    def get(self, pod_id: str, env: Mapping[str, str]) -> dict[str, Any]:
        data = self.run(["pod", "get", pod_id, "-o", "json"], env)
        return data if isinstance(data, dict) else {}

    def delete(self, pod_id: str, env: Mapping[str, str]) -> None:
        self.run(["pod", "delete", pod_id], env)
