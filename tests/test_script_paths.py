"""Every script runs as `python scripts/<name>.py` without PYTHONPATH, except the frozen three, which the README
documents. Owner report 2026-12-12: key_status.py failed with "No module named 's19'" unless PYTHONPATH was set."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.py"))


def frozen_scripts() -> set[str]:
    frozen = json.loads((ROOT / "results" / "frozen.json").read_text(encoding="utf-8"))
    return {entry["file"] for entry in frozen["code"] if entry["file"].startswith("scripts/")}


def first_local_import(tree: ast.Module) -> int | None:
    """Line of the first top-level import of s19 or scripts, or None."""
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in ("s19", "scripts"):
            return node.lineno
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] in ("s19", "scripts") for a in node.names):
            return node.lineno
    return None


def bootstrap_line(tree: ast.Module) -> int | None:
    """Line of the first top-level statement that calls sys.path.insert, or None."""
    for node in tree.body:
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "insert"
                and ast.unparse(sub.func.value) == "sys.path"
            ):
                return node.lineno
    return None


def missing_bootstrap(paths: list[Path], exempt: set[str]) -> list[str]:
    """Scripts that import s19 or scripts at the top without first putting the repository on sys.path."""
    out = []
    for path in paths:
        rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        first = first_local_import(tree)
        if first is None or rel in exempt:
            continue
        boot = bootstrap_line(tree)
        if boot is None or boot > first:
            out.append(rel)
    return out


def test_every_unfrozen_script_sets_its_own_path():
    assert missing_bootstrap(SCRIPTS, frozen_scripts()) == []


def test_the_frozen_three_are_documented_in_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert frozen_scripts() == {"scripts/freeze.py", "scripts/run_arm.py", "scripts/score_final.py"}
    assert '$env:PYTHONPATH = "src;."' in readme
    assert all(Path(name).name in readme for name in frozen_scripts())


def test_planted_script_without_the_bootstrap_is_caught(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import sys\nfrom s19 import env\n", encoding="utf-8")
    late = tmp_path / "late.py"
    late.write_text("import sys\nfrom s19 import env\nsys.path.insert(0, 'src')\n", encoding="utf-8")
    assert missing_bootstrap([bad, late], set()) == ["bad.py", "late.py"]


@pytest.mark.parametrize("script", ["key_status.py"])
def test_key_status_runs_without_pythonpath(script, tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ANTHROPIC_API_KEY", "S19_API_CAP_USD")}
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script)],
        cwd=tmp_path,  # not the repository root, so nothing finds s19 by accident
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert "No module named" not in done.stderr, done.stderr
    assert done.returncode in (0, 1), done.stderr
    lines = done.stdout.splitlines()
    assert lines[0] in ("ANTHROPIC_API_KEY: set", "ANTHROPIC_API_KEY: missing")  # a name and a state, never a value
    assert lines[1].startswith("S19_API_CAP_USD: $")
