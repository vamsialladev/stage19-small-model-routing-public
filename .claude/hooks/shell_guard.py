"""PreToolUse hook (owner decision, 2026-12-09, item 2): refuse shell commands that use sed, awk or a heredoc.

Copied from Stage 15 (`stage15-model-customization/.claude/hooks/shell_guard.py`). The owner's rule is "file
tools only": files are read and changed with the editor tools, never through sed, awk or a heredoc (`<<`), even
read-only or empty. On 2026-12-08 I wrote STATUS.md through a Python heredoc in this repo (verification log row 24);
this hook makes that impossible. Claude Code runs it before every Bash and PowerShell call (`.claude/settings.json`)
with the call as JSON on stdin; exit code 2 blocks the call and stderr says why.

Strict on purpose: the words are matched anywhere in the command, quoted or not (`grep sed` is refused too), and any
`<<` is refused (a here-string `<<<` and a shift such as `1 << 20` in inline code as well). Standard library only.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, TextIO

BLOCKED = (
    ("sed", re.compile(r"(?<![\w-])sed(?![\w-])")),
    ("awk", re.compile(r"(?<![\w-])[gmn]?awk(?![\w-])")),
    ("a heredoc (<<)", re.compile(r"<<")),
)
TOOLS = ("Bash", "PowerShell")


def reasons(command: str) -> list[str]:
    """What in this command breaks the rule; empty when nothing does."""
    return [name for name, pattern in BLOCKED if pattern.search(command)]


def check(payload: dict[str, Any]) -> tuple[int, str]:
    """(exit code, message) for one PreToolUse call."""
    if payload.get("tool_name") not in TOOLS:
        return 0, ""
    command = str((payload.get("tool_input") or {}).get("command", ""))
    found = reasons(command)
    if not found:
        return 0, ""
    return 2, (
        f"Blocked by .claude/hooks/shell_guard.py: the command uses {', '.join(found)}. "
        "Owner rule for this repo: file tools only (Read, Edit, Write, Grep, Glob); no sed, awk or heredocs, "
        "even read-only or empty. Use the file tools instead."
    )


def main(stdin: TextIO = sys.stdin, stderr: TextIO = sys.stderr) -> int:
    try:
        payload = json.load(stdin)
    except ValueError:
        stderr.write("shell_guard: the hook input was not JSON; nothing checked\n")
        return 0  # a non-blocking error: the call goes on, and the message shows the hook did not run
    code, message = check(payload if isinstance(payload, dict) else {})
    if message:
        stderr.write(message + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
