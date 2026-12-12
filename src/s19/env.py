"""Settings from the environment, with an optional `.env` file. Values are never printed or logged.

Order: a variable already in the environment wins over `.env`. Only "set" or "missing" is ever reported.
"""

from __future__ import annotations

import os
from pathlib import Path

KEY_NAME = "ANTHROPIC_API_KEY"
CAP_NAME = "S19_API_CAP_USD"
DEFAULT_CAP_USD = 0.50
# The owner approved $0.50 of API spend (2026-12-08). A higher cap needs a new approval and a code change here.
APPROVED_CEILING_USD = 0.50


def load_dotenv(path: Path | str = ".env") -> list[str]:
    """Read KEY=VALUE lines into os.environ (no override). Returns the names it set, never the values."""
    p = Path(path)
    if not p.is_file():
        return []
    names = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and value and name not in os.environ:
            os.environ[name] = value
            names.append(name)
    return names


def status(name: str) -> str:
    return "set" if os.environ.get(name) else "missing"


def api_cap_usd() -> float:
    raw = os.environ.get(CAP_NAME, "")
    try:
        cap = float(raw) if raw else DEFAULT_CAP_USD
    except ValueError as err:
        raise ValueError(f"{CAP_NAME} must be a number of US dollars") from err
    if cap < 0:
        raise ValueError(f"{CAP_NAME} must not be negative")
    if cap > APPROVED_CEILING_USD:
        raise ValueError(f"{CAP_NAME} ${cap:.2f} is above the approved ${APPROVED_CEILING_USD:.2f}; ask the owner")
    return cap
