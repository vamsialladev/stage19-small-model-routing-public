"""A stand-in for `runpodctl` (tests only): keeps pods in a JSON state file named by FAKE_RUNPOD_STATE.

Copied from Stage 15. State keys: gpus, pods, volumes, next_id, create_cloud (None = field not reported, as Stage 11
saw), create_price, fail_create ("before" = no pod made, "after" = pod made then an error, "hang" = pod made, never
returns), calls (every argv, and whether a key came in).
A created pod's JSON carries its `env`, as a real one can: the tooling must never store or print it.

Stage 19 adds `local_pod` (the real-process rehearsal, tests/test_pod_rehearsal.py): `pod create` then really starts
the pod's entrypoint (`bash -c` the bootstrap from `--docker-args`, with the pod's `--env`) as a local process group
on 127.0.0.1, and `pod delete` kills that group. Keys: dir, py, port, model_dir, and optionally deadline_in_s (moves
the in-pod deadline close) and code_wait_s.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def start_local(local: dict, pod_id: str, env: dict, docker_args: dict) -> dict:
    folder = Path(local["dir"]) / pod_id
    folder.mkdir(parents=True, exist_ok=True)
    run_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", str(folder)), **env,
               "S19_POD_DIR": str(folder), "S19_PY": local["py"], "S19_POD_HOST": "127.0.0.1",
               "S19_POD_PORT": str(local["port"]), "S19_MODEL_DIR": local["model_dir"],
               "PIP_DISABLE_PIP_VERSION_CHECK": "1"}  # fmt: skip
    if local.get("deadline_in_s"):
        run_env["S19_DEADLINE_EPOCH"] = str(int(time.time() + local["deadline_in_s"]))
    if local.get("code_wait_s"):
        run_env["S19_CODE_WAIT_S"] = str(local["code_wait_s"])
    log = (folder / "entrypoint.out").open("ab")
    proc = subprocess.Popen([*docker_args["entrypoint"], *docker_args["cmd"]], env=run_env, stdout=log,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
    return {"pid": proc.pid, "started": time.time()}


def main(argv: list[str]) -> int:
    path = Path(os.environ["FAKE_RUNPOD_STATE"])
    state = json.loads(path.read_text(encoding="utf-8"))
    state.setdefault("calls", []).append({"argv": argv, "key_present": bool(os.environ.get("RUNPOD_API_KEY"))})
    out: object = None
    code = 0
    if argv[:2] == ["gpu", "list"]:
        out = state["gpus"]
    elif argv[:2] == ["pod", "list"]:
        out = state["pods"]
    elif argv[:2] == ["network-volume", "list"]:
        out = state.get("volumes", [])
    elif argv[:2] == ["pod", "get"]:
        pod = next((p for p in state["pods"] if p["id"] == argv[2]), None)
        if pod and "local" in pod:
            out = dict(pod, uptimeSeconds=int(time.time() - pod["local"]["started"]) + 1)
        elif pod:
            out = dict(pod, uptimeSeconds=state.get("uptime", 60))
        else:  # what the real one said in probe-3b once the pod had deleted itself
            code = 1
            sys.stderr.write(f"Error: pod {argv[2]} not found\n")
    elif argv[:2] == ["pod", "delete"]:
        for p in state["pods"]:
            if p["id"] == argv[2] and "local" in p:
                try:
                    os.killpg(p["local"]["pid"], signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        state["pods"] = [p for p in state["pods"] if p["id"] != argv[2]]
        out = {"deleted": argv[2]}
    elif argv[:2] == ["pod", "create"]:
        if state.get("fail_create") == "before":
            code = 1
            sys.stderr.write(f"create failed for key {os.environ.get('RUNPOD_API_KEY')}\n")
        else:
            name = argv[argv.index("--name") + 1]
            env = json.loads(argv[argv.index("--env") + 1])
            pod_id = f"pod{state.get('next_id', 1)}"
            pod = {"id": pod_id, "name": name, "desiredStatus": "RUNNING",
                   "costPerHr": state.get("create_price", 0.69), "gpuCount": 1, "env": env,
                   "imageName": argv[argv.index("--image") + 1]}  # fmt: skip
            if state.get("create_cloud") is not None:
                pod["cloudType"] = state["create_cloud"]
            if state.get("local_pod"):
                docker_args = json.loads(argv[argv.index("--docker-args") + 1])
                pod["local"] = start_local(state["local_pod"], pod_id, env, docker_args)
                state.setdefault("local_pids", []).append(pod["local"]["pid"])  # kept after the delete
            state["next_id"] = state.get("next_id", 1) + 1
            state["pods"].append(pod)
            if state.get("fail_create") == "after":
                code = 1
                sys.stderr.write("wait timed out\n")
            elif state.get("fail_create") == "hang":  # 2026-12-05: create made the pod, then never returned
                path.write_text(json.dumps(state), encoding="utf-8")
                time.sleep(30)
            else:
                out = pod
    else:
        code = 2
        sys.stderr.write(f"unknown command {argv}\n")
    path.write_text(json.dumps(state), encoding="utf-8")
    if out is not None:
        print(json.dumps(out))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
