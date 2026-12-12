"""The PreToolUse hook that refuses sed, awk and heredocs in shell commands (owner decision 2026-12-09, item 2)."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude" / "hooks" / "shell_guard.py"
spec = importlib.util.spec_from_file_location("shell_guard", HOOK)
assert spec and spec.loader
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


@pytest.mark.parametrize(
    "command",
    [
        "sed -n 1,5p README.md",
        "cat f | sed 's/a/b/'",
        "/usr/bin/sed -i s/a/b/ f",
        "sed.exe -n 1p f",
        "awk '{print $1}' f",
        "ls | gawk 1",
        "cat > f.txt <<EOF\nx\nEOF",
        "python - <<'EOF'\np='STATUS.md'\nEOF",  # the shape of the 2026-12-08 slip (verification log row 24)
        "git commit -F- <<< msg",
        "printf x && cat <<-END\nEND",
    ],
)
def test_refused(command: str) -> None:
    code, message = guard.check({"tool_name": "Bash", "tool_input": {"command": command}})
    assert code == 2 and "file tools only" in message


@pytest.mark.parametrize(
    "command",
    [
        "git status --short",
        "grep -n used scripts/run_arm.py",  # "used", "based", "parsed": the word, not the letters
        "echo based parsed closed caused",
        "ls sedimentary awkward hawk",
        "python -m pytest -q tests/test_arms.py",
        "git -c credential.helper= push",
        "echo a < in.txt > out.txt",
    ],
)
def test_allowed(command: str) -> None:
    assert guard.check({"tool_name": "Bash", "tool_input": {"command": command}}) == (0, "")


def test_names_what_it_found_and_covers_powershell_only_besides_bash() -> None:
    code, message = guard.check({"tool_name": "PowerShell", "tool_input": {"command": "sed x | awk y"}})
    assert code == 2 and "sed, awk" in message
    assert guard.check({"tool_name": "Write", "tool_input": {"content": "sed <<"}}) == (0, "")
    assert guard.check({"tool_name": "Bash"}) == (0, "")


def test_main_reads_the_hook_json_and_exits_2_to_block() -> None:
    err = io.StringIO()
    payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": "sed -n 1p f"}})
    assert guard.main(io.StringIO(payload), err) == 2 and "sed" in err.getvalue()
    err = io.StringIO()
    assert guard.main(io.StringIO('{"tool_name": "Bash", "tool_input": {"command": "ls"}}'), err) == 0
    assert err.getvalue() == ""
    assert guard.main(io.StringIO("not json"), io.StringIO()) == 0  # a non-blocking error, never a crash


def test_as_claude_code_runs_it_a_separate_process_with_json_on_stdin() -> None:
    def run(command: str) -> subprocess.CompletedProcess[str]:
        payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})
        return subprocess.run([sys.executable, str(HOOK)], input=payload, capture_output=True, text=True, check=False)

    blocked = run("cat <<EOF > x\nEOF")
    assert blocked.returncode == 2 and "heredoc" in blocked.stderr
    assert run("git log --oneline -3").returncode == 0


def test_settings_wire_the_hook_before_every_shell_call() -> None:
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    entries = settings["hooks"]["PreToolUse"]
    shell = [e for e in entries if set(e["matcher"].split("|")) >= {"Bash", "PowerShell"}]
    assert len(shell) == 1
    commands = [h["command"] for h in shell[0]["hooks"] if h["type"] == "command"]
    assert commands == ['python "$CLAUDE_PROJECT_DIR/.claude/hooks/shell_guard.py"']
