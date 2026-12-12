"""The in-pod wrapper: a self-diagnosing job whose results come back over one port. Copied from Stage 15
(`s15.pod.job`, ADR 0009 and 0015 there); what changed for Stage 19 (docs/gpu-plan.md) is marked "Stage 19".

The pod's entrypoint is replaced by a bash script that:

1. writes host facts to `info.txt` (GPU, driver, CUDA, torch, transformers, memory, disk);
2. Stage 19: this repo is private, so nothing is cloned. It waits for the code archive (`git archive` of one commit
   on `main`), which the laptop pushes as `PUT /in/code.tgz`, refuses unless its SHA-256 equals `S19_CODE_SHA256`,
   unpacks it, then installs `requirements-pod.txt` with `--require-hashes --no-deps` (the same wheels and SHA-256
   as `data/downloads.json`) and runs `pip check` through `scripts/pip_check_gate.py`, which fails on any conflict
   not pinned in `data/pod-pip-check-baseline.txt` (the image ships some of its own; output in `pip.log`);
3. runs `scripts/pod_job.py`, which downloads the pinned base model and checks every file, trains arm C, and packs
   the adapter;
4. packs `out/` into `results.tgz`, without `out/adapters/`: the adapter is served on its own as
   `GET /adapters/c.tgz` as soon as it is packed, and the laptop fetches it and checks its SHA-256 before any
   teardown;
5. serves `status`, `info.txt`, `setup.log`, `pip.log`, `job.log`, `summary.json` and `results.tgz` on port 8000 to
   requests that carry `Authorization: Bearer <S19_POD_TOKEN>` only (anything else gets 401). The server stays up
   after the job ends, so nothing is lost before the laptop fetches it and deletes the pod. It accepts
   `PUT /in/<name>` with the same token (the code archive).

No RunPod key of ours, no GitHub token and no API key reach the pod. The script and server travel base64-encoded in
the pod's environment.

In-pod deadline: the server holds a deadline (`S19_DEADLINE_EPOCH`, 5 minutes before the laptop watchdog's). At
`STOP_BEFORE_S` before it, the server stops the job, finalises `summary.json`, packs `results.tgz` and waits up to
`FETCH_WAIT_S` for the laptop to fetch it; then it deletes its own pod through RunPod's API with the pod-scoped key
RunPod sets inside every pod (`RUNPOD_API_KEY`, `RUNPOD_POD_ID`), so the pod stops billing even if the laptop is off.
Stage 15 proved that key may delete its own pod (verification row 41 there).
"""

from __future__ import annotations

import base64
import json
import re

POD_DIR = "/s19"
TASKS = ("train",)
FILES = ("status", "info.txt", "setup.log", "pip.log", "job.log", "results.tgz", "selfdelete.log", "summary.json")
CODE_NAME = "code.tgz"
CODE_WAIT_S = 900  # the laptop pushes the code as soon as the pod answers; 15 minutes is plenty
# Stage 15's in-pod stop (ADR 0018 there) was 8 min before the deadline for multi-hour jobs. A 1 h session that
# trains for minutes needs less: 3 min to stop and pack, then up to 2 min for the fetch, all before the deadline.
STOP_BEFORE_S = 300
FETCH_WAIT_S = 120
PHASES = ("info", "setup", "job", "pack", "done", "failed", "deadline")
# RunPod's terminate call (docs.runpod.io/api-reference-v2/pods/terminate-a-pod), then the older REST address
SELF_DELETE_URLS = ("https://api.runpod.io/v2/pods/{}", "https://rest.runpod.io/v1/pods/{}")
ARG_TOKEN = re.compile(r"[A-Za-z0-9_.=-]{1,64}")

# Served on port 8000 inside the pod. Standard library only; the token is compared in constant time.
SERVER = (
    r"""
import hmac, json, os, http.server, pathlib, re, subprocess, threading, time, urllib.error, urllib.request
TOKEN = ("Bearer " + os.environ["S19_POD_TOKEN"]).encode()
BASE = pathlib.Path(os.environ.get("S19_POD_DIR", "/s19"))
ROOT = pathlib.Path(os.environ.get("S19_SERVE_DIR", str(BASE / "serve")))
INBOX = pathlib.Path(os.environ.get("S19_IN_DIR", str(BASE / "in")))
OUT = pathlib.Path(os.environ.get("S19_OUT_DIR", str(BASE / "out")))
STOP_MARK = pathlib.Path(os.environ.get("S19_STOP_MARK", str(BASE / "stopped")))
FILES = {"/status", "/info.txt", "/setup.log", "/pip.log", "/job.log", "/results.tgz", "/selfdelete.log",
         "/summary.json"}
NAME = re.compile(r"/in/([a-z0-9][a-z0-9_.-]{0,80})")
ADAPTER = re.compile(r"/adapters/(c\.tgz)")  # out/adapters/: fetched on its own, not in results.tgz
MAX_UPLOAD = 400_000_000
URLS = __URLS__
STOP_BEFORE = __STOP_BEFORE__
FETCH_WAIT = __FETCH_WAIT__
STOPPING = threading.Event()
FETCHED = threading.Event()
OPEN = urllib.request.urlopen
RUN = subprocess.run
KILL = ("scripts/pod_job.py", "scripts/train_c.py")
def note(line):
    with (ROOT / "selfdelete.log").open("a") as fh:
        fh.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + line + "\n")
def kill_job():
    for pattern in KILL:
        try:
            RUN(["pkill", "-TERM", "-f", pattern], check=False)
        except OSError:
            note("pkill is not available: " + pattern + " not stopped")
def self_delete(reason):
    note(reason)
    (ROOT / "status").write_text("phase deadline; " + reason + "\n")
    kill_job()
    pod, key = os.environ.get("RUNPOD_POD_ID", ""), os.environ.get("RUNPOD_API_KEY", "")
    if not pod or not key:
        note("no RUNPOD_POD_ID or pod-scoped RUNPOD_API_KEY in the pod: cannot delete itself")
        return False
    for url in URLS:
        host = url.split("/")[2]
        note("DELETE " + host + " ...")
        req = urllib.request.Request(url.format(pod), method="DELETE", headers={"Authorization": "Bearer " + key})
        try:
            with OPEN(req, timeout=30) as resp:
                code = str(resp.status)
        except urllib.error.HTTPError as exc:
            code = str(exc.code)
        except Exception as exc:
            code = type(exc).__name__
        note("DELETE " + host + " -> " + code)
        if code in ("200", "202", "204"):
            return True
    return False
def stop_job(reason):
    STOPPING.set()
    STOP_MARK.touch()  # from here the wrapper leaves the status and the archive to this server
    note(reason)
    (ROOT / "status").write_text("phase deadline; " + reason + "\n")
    kill_job()
    summary = OUT / "summary.json"
    try:
        data = json.loads(summary.read_text()) if summary.exists() else {"note": "the job wrote no summary"}
    except ValueError:
        data = {"note": "the job's summary could not be read"}
    data["stopped"] = {"reason": reason, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    OUT.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    RUN(["tar", "-C", str(OUT), "--exclude=./adapters", "-czf", str(ROOT / "results.tgz"), "."], check=False)
    note("job stopped; final summary and results.tgz ready; waiting up to " + str(FETCH_WAIT) + " s for the fetch")
def start_deadline():
    deadline = float(os.environ.get("S19_DEADLINE_EPOCH", "0"))
    if deadline <= 0:
        note("no deadline set")
        return None
    def run():
        time.sleep(max(0.0, deadline - STOP_BEFORE - time.time()))
        stop_job("in-pod deadline: job stopped " + str(STOP_BEFORE // 60) + " min before it")
        fetched = FETCHED.wait(timeout=FETCH_WAIT)
        self_delete("results fetched after the stop" if fetched else "in-pod deadline reached, results not fetched")
    t = threading.Thread(target=run, daemon=True); t.start(); return t
class Handler(http.server.BaseHTTPRequestHandler):
    def _authorised(self):
        if hmac.compare_digest(self.headers.get("Authorization", "").encode(), TOKEN):
            return True
        self.send_response(401); self.end_headers(); return False
    def do_PUT(self):
        if not self._authorised():
            return
        m = NAME.fullmatch(self.path.split("?")[0])
        size = int(self.headers.get("Content-Length", "-1"))
        if not m or ".." in m.group(1) or not 0 < size <= MAX_UPLOAD:
            self.send_response(400); self.end_headers(); return
        INBOX.mkdir(parents=True, exist_ok=True)
        part = INBOX / (m.group(1) + ".part")
        with part.open("wb") as fh:
            left = size
            while left:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                fh.write(chunk); left -= len(chunk)
        if left:
            part.unlink(); self.send_response(400); self.end_headers(); return
        part.replace(INBOX / m.group(1))
        self.send_response(201); self.end_headers()
    def do_GET(self):
        if not self._authorised():
            return
        name = self.path.split("?")[0]
        adapter = ADAPTER.fullmatch(name)
        if adapter:
            path = OUT / "adapters" / adapter.group(1)
        elif name not in FILES:
            self.send_response(404); self.end_headers(); return
        else:
            path = (OUT if name == "/summary.json" else ROOT) / name.lstrip("/")  # the summary is live, in out/
        data = path.read_bytes() if path.exists() else b""
        if name.endswith(".log"):
            data = data[-2_000_000:]
        self.send_response(200)
        kind = "application/gzip" if name.endswith(".tgz") else "text/plain; charset=utf-8"
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        if name == "/results.tgz" and STOPPING.is_set() and data:
            FETCHED.set()  # the laptop has the results: the pod need not wait for the rest of its grace time
    def log_message(self, *args):
        pass
def main():
    start_deadline()
    host = os.environ.get("S19_POD_HOST", "0.0.0.0")
    port = int(os.environ.get("S19_POD_PORT", "8000"))
    http.server.ThreadingHTTPServer((host, port), Handler).serve_forever()
main()
""".replace("__URLS__", repr(SELF_DELETE_URLS))
    .replace("__STOP_BEFORE__", str(STOP_BEFORE_S))
    .replace("__FETCH_WAIT__", str(FETCH_WAIT_S))
)


def check_args(args: list[str] | tuple[str, ...]) -> list[str]:
    """Extra job arguments travel in the pod's environment: plain tokens only."""
    for a in args:
        if not ARG_TOKEN.fullmatch(a):
            raise ValueError(f"job argument {a!r} is not a plain token")
    return list(args)


def script(code_sha256: str, task: str, args: list[str] | tuple[str, ...] = ()) -> str:
    """The pod's bash script. `S19_POD_DIR`, `S19_PY` and `S19_CODE_WAIT_S` exist for the local rehearsal (a
    temporary folder, this machine's Python, a short wait); a real pod never has them: /s19, the image's python3,
    CODE_WAIT_S."""
    if not re.fullmatch(r"[0-9a-f]{64}", code_sha256):
        raise ValueError("the code archive's SHA-256 must be 64 hex characters")
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; one of {TASKS}")
    extra = " ".join(check_args(args))
    return f"""set -u
D=${{S19_POD_DIR:-{POD_DIR}}}; S=$D/serve; PY=${{S19_PY:-python3}}; mkdir -p $S $D/out $D/work $D/in
st() {{ [ -e $D/stopped ] || echo "phase $1; $(date -u +%FT%TZ)" > $S/status; }}  # after a stop the server owns it
st info
{{
  echo "== $(date -u +%FT%TZ)"
  echo "== nvidia-smi"; nvidia-smi 2>&1
  echo "== driver"; cat /proc/driver/nvidia/version 2>&1
  echo "== python"; $PY --version 2>&1
  echo "== torch"; $PY -c "import torch; print(torch.__version__, 'cuda', torch.version.cuda, \\
torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print('free,total', torch.cuda.mem_get_info())" 2>&1
  echo "== transformers"; $PY -c "import transformers; print(transformers.__version__)" 2>&1
  echo "== memory"; free -m 2>&1
  echo "== disk"; df -h / 2>&1
  echo "== cpus"; nproc 2>&1
}} > $S/info.txt 2>&1
(
  st setup
  W=${{S19_CODE_WAIT_S:-{CODE_WAIT_S}}}
  echo "== waiting for {CODE_NAME} (up to $W s)" >> $S/setup.log
  waited=0
  while [ ! -e $D/in/{CODE_NAME} ] && [ $waited -lt $W ]; do sleep 1; waited=$((waited + 1)); done
  got=$( [ -e $D/in/{CODE_NAME} ] && sha256sum $D/in/{CODE_NAME} | cut -d' ' -f1 )
  if [ "$got" = "{code_sha256}" ] && mkdir -p $D/repo && tar -xzf $D/in/{CODE_NAME} -C $D/repo --no-same-owner \\
     >> $S/setup.log 2>&1 && cd $D/repo; then
    echo "== code archive SHA-256 {code_sha256} checked and unpacked" >> $S/setup.log
    if [ -e $D/stopped ]; then
      code=96; echo "STOPPED_BEFORE_THE_JOB: the in-pod deadline came during setup" >> $S/setup.log
    elif $PY -m pip install -q --no-deps --require-hashes -r requirements-pod.txt > $S/pip.log 2>&1 \\
       && $PY scripts/pip_check_gate.py >> $S/pip.log 2>&1; then  # pip check: only baseline conflicts
      st job
      if [ -e $D/stopped ]; then  # the deadline came while pip ran: the server has stopped; start nothing
        code=96; echo "STOPPED_BEFORE_THE_JOB: the in-pod deadline came during setup" >> $S/setup.log
      else
        PYTHONPATH=$D/repo/src $PY scripts/pod_job.py --work $D/work --out $D/out {extra} > $S/job.log 2>&1
        code=$?
        echo "JOB_EXIT $code $(date -u +%FT%TZ)" >> $S/job.log
      fi
    else
      code=97; echo "PIP_FAILED" >> $S/pip.log
    fi
  else
    code=98; echo "CODE_MISSING_OR_NOT_THE_PUSHED_ARCHIVE (got '$got')" >> $S/setup.log
    echo "CODE_MISSING_OR_NOT_THE_PUSHED_ARCHIVE" > $S/job.log
  fi
  st pack
  [ -e $D/stopped ] || tar -C $D/out --exclude=./adapters -czf $S/results.tgz . 2>> $S/job.log
  if [ "$code" -eq 0 ]; then st done; else st "failed $code"; fi
) &
exec $PY -c "import base64, os; exec(base64.b64decode(os.environ['S19_POD_SRV']))"
"""


BOOTSTRAP = 'echo "$S19_POD_SH" | base64 -d > /tmp/s19.sh && exec bash /tmp/s19.sh'


def docker_args() -> str:
    """runpodctl's JSON form replaces the image's entrypoint with bash. No secret in it."""
    return json.dumps({"entrypoint": ["/bin/bash", "-c"], "cmd": [BOOTSTRAP]})


def pod_env(
    code_sha256: str, task: str, token: str, deadline_epoch: int, args: list[str] | tuple[str, ...] = ()
) -> dict[str, str]:
    """The pod's environment. Never a RunPod key of ours: RunPod sets the pod's own pod-scoped key itself."""
    if len(token) < 32:
        raise ValueError("the pod's file token must be at least 32 characters")
    if deadline_epoch <= 0:
        raise ValueError("every pod gets an in-pod deadline")
    return {
        "S19_POD_SH": base64.b64encode(script(code_sha256, task, args).encode()).decode(),
        "S19_POD_SRV": base64.b64encode(SERVER.encode()).decode(),
        "S19_POD_TOKEN": token,
        "S19_DEADLINE_EPOCH": str(int(deadline_epoch)),
    }


def phase(status: str) -> str:
    """'info', 'setup', 'job', 'pack', 'done', 'failed', 'deadline' or '' from the wrapper's status line."""
    m = re.search(r"phase (\w+)", status)
    return m.group(1) if m and m.group(1) in PHASES else ""


_PATTERNS = (
    re.compile(r"rpa_[A-Za-z0-9]{8,}"),
    re.compile(r"hf_[A-Za-z0-9]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{10,}"),
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password)(['\"]?\s*[:=]\s*['\"]?)[^\s,'\"}]+"),
)


def redact(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "[masked]")
    for i, p in enumerate(_PATTERNS):
        text = p.sub(r"\1\2[masked]" if i == 3 else "[masked]", text)
    return text


def error_lines(log: str, limit: int = 12) -> list[str]:
    keys = ("error", "traceback", "exception", "job_exit", "_failed", "fatal:", "killed", "out of memory", "refused",
            "code_missing")  # fmt: skip
    return [ln.strip() for ln in log.splitlines() if any(k in ln.lower() for k in keys)][-limit:]
