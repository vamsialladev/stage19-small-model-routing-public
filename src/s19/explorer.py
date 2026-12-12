"""Stored results for the Stage 19 Results Explorer (`explorer/streamlit_app.py`). Reads committed files only.

Every figure in `explorer/figures.toml` names its source: a numbered row of `docs/verification-log.md`, a quote that
must appear word for word in that row, and the stored file (and key) it reads. `problems()` proves that:

- the quote is in the row, and the row is dated;
- the value shown matches the stored value as rounded on screen, and every number in the label, value and note is in
  the quote or the stored value;
- every PASS, FAIL or NOT MEASURED is the stored report's own result for that mark (`mark_field`), never typed in;
- every figure read from a latency record still marked provisional says PROVISIONAL.

`snapshot_problems()` proves the app's data holds no held-out email ID and cites no sealed or secret source. Nothing
here calls a model, reads a key, opens a network connection or writes a file.

Simulated client engagement for a fictional hotel group; synthetic data.
"""

from __future__ import annotations

import json
import re
import statistics
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "explorer" / "figures.toml"
APP = ROOT / "explorer" / "streamlit_app.py"
LOG = "docs/verification-log.md"

GROUPS = ("headline", "marks", "arms", "cascade", "batch", "cost", "latency", "process")
VERDICTS = ("PASS", "FAIL", "NOT MEASURED", "REPORTED", "PROVISIONAL")
JUDGED = ("PASS", "FAIL", "NOT MEASURED")
OPERATIONS = ("mean", "all", "max", "min", "sum")

NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Sources a figure may never cite: the sealed held-out text, the private answer store, local-only files and secrets.
FORBIDDEN = re.compile(r"(^|/)sealed/|heldout\.jsonl|bank_b|results/runs/heldout/|\.env\b|ANTHROPIC_API_KEY|RUNPOD")
# A held-out email ID: never in the app's data, which holds aggregates only.
HELDOUT_ID = re.compile(r"heldout-[ab]-\d{5}", re.IGNORECASE)


@dataclass(frozen=True)
class Figure:
    id: str
    group: str
    section: str
    label: str
    value: str
    verdict: str
    row: int
    quote: str
    file: str
    field: str
    select: str = ""
    scale: float = 1.0
    mark_field: str = ""
    note: str = ""


def load(path: Path = FIGURES) -> list[Figure]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [Figure(**entry) for entry in data["figure"]]


# Names that hold digits but are not results: a model, a quantization, an earlier stage.
NAMES = ("Claude Haiku 5.5", "Qwen3-0.6B", "4-bit", "Stage 2")


def tokens(text: str) -> set[str]:
    """The numbers in a text, without commas or a percent sign: "1,000 emails" and "88%" give {"1000"} and {"88"}.
    The digits inside the names in NAMES are not numbers."""
    for name in NAMES:
        text = text.replace(name, " ")
    return {token.rstrip("%").replace(",", "") for token in NUMBER.findall(text)}


def plain(text: str) -> str:
    """Markdown emphasis and code marks removed, so a quote reads as the row reads on screen."""
    return text.replace("**", "").replace("`", "")


def _text(rel: str, root: Path = ROOT) -> str:
    return (root / rel).read_text(encoding="utf-8")


def log_row(number: int, root: Path = ROOT) -> str:
    """One row of the verification log, by its number, without emphasis or code marks."""
    for line in _text(LOG, root).splitlines():
        if line.startswith(f"| {number} |"):
            return plain(line)
    raise KeyError(f"verification log has no row {number}")


def row_date(number: int, root: Path = ROOT) -> str:
    cells = [cell.strip() for cell in log_row(number, root).split("|")]
    return cells[2] if len(cells) > 2 and DATE.fullmatch(cells[2]) else ""


def _data(rel: str, root: Path = ROOT) -> Any:
    text = _text(rel, root)
    if rel.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _dig(value: Any, key: str) -> Any:
    for part in key.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def _scaled(value: Any, scale: float) -> Any:
    if scale != 1.0 and isinstance(value, int | float) and not isinstance(value, bool):
        return value * scale
    return value


def stored(figure: Figure, root: Path = ROOT) -> Any:
    """The value a figure reads. `select` picks the entry with that `id` from a list file. A field "op:key" reads `key`
    in every entry of a list and combines the values (mean, all, max, min, sum); otherwise `field` is a dotted key."""
    data = _data(figure.file, root)
    if figure.select:
        data = next(item for item in data if item.get("id") == figure.select)
    op, _, key = figure.field.rpartition(":")
    if op:
        if op not in OPERATIONS:
            raise ValueError(f"unknown operation {op!r}")
        values = [_dig(item, key) for item in data if _has(item, key)]
        if op == "all":
            return [_scaled(v, figure.scale) for v in values]
        combine = {"mean": statistics.fmean, "max": max, "min": min, "sum": sum}[op]
        return _scaled(combine(float(v) for v in values), figure.scale)
    return _scaled(_dig(data, figure.field), figure.scale)


def _has(item: Any, key: str) -> bool:
    try:
        _dig(item, key)
    except (KeyError, IndexError, TypeError):
        return False
    return True


def _decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def _number_shown(value: str, number: float) -> set[str]:
    """The tokens of `value` that show `number`, rounded as shown (as a percent too, if the value has one)."""
    shown = set()
    for token in tokens(value):
        if abs(round(number, _decimals(token)) - float(token)) < 1e-9:
            shown.add(token)
        elif "%" in value and abs(round(number * 100, _decimals(token)) - float(token)) < 1e-9:
            shown.add(token)
    return shown


def shown_tokens(value: str, data: Any) -> set[str] | None:
    """The tokens of `value` that show the stored data; None if the value does not show all of it."""
    if isinstance(data, list):
        found: set[str] = set()
        for item in data:
            part = shown_tokens(value, item)
            if part is None:
                return None
            found |= part
        return found
    if isinstance(data, str):
        return tokens(data) if data in value else None
    if isinstance(data, bool) or not isinstance(data, int | float):
        return None
    return _number_shown(value, float(data)) or None


def provisional(figure: Figure, root: Path = ROOT) -> bool:
    """True if the stored file is a latency record still marked provisional (no "machine is free" re-run yet)."""
    data = _data(figure.file, root)
    return isinstance(data, dict) and "provisional" in str(data.get("conditions", ""))


def problems(figures: list[Figure], root: Path = ROOT) -> list[str]:
    """Everything wrong with the figures; an empty list means every figure traces to its source."""
    found: list[str] = []
    seen: set[str] = set()
    for f in figures:
        where = f"{f.id}:"
        if f.id in seen:
            found.append(f"{where} duplicate id")
        seen.add(f.id)
        if f.group not in GROUPS:
            found.append(f"{where} unknown group {f.group!r}")
        if f.verdict not in VERDICTS:
            found.append(f"{where} unknown verdict {f.verdict!r}")
        try:
            text = log_row(f.row, root)
        except KeyError as err:
            found.append(f"{where} {err.args[0]}")
            continue
        if not f.quote or plain(f.quote) not in text:
            found.append(f"{where} quote not found in log row {f.row}")
        if not row_date(f.row, root):
            found.append(f"{where} log row {f.row} has no date")
        if FORBIDDEN.search(f.file.replace("\\", "/")) or not (root / f.file).is_file():
            found.append(f"{where} file {f.file!r} is missing or may not be cited")
            continue
        allowed = tokens(f.quote)
        try:
            data = stored(f, root)
        except (KeyError, IndexError, TypeError, ValueError, StopIteration, statistics.StatisticsError):
            found.append(f"{where} {f.field!r} cannot be read from {f.file}")
            continue
        shown = shown_tokens(f.value, data)
        if shown is None:
            found.append(f"{where} value {f.value!r} does not show {f.field} = {data!r} from {f.file}")
        else:
            allowed |= shown
        stray = (tokens(f.value) | tokens(f.label) | tokens(f.note)) - allowed
        if stray:
            found.append(f"{where} numbers not in its source: {sorted(stray)}")
        if f.verdict in JUDGED:
            if not f.mark_field:
                found.append(f"{where} a {f.verdict} needs mark_field: the report's own result")
            else:
                try:
                    result = _dig(_data(f.file, root), f.mark_field)
                except (KeyError, IndexError, TypeError):
                    found.append(f"{where} {f.mark_field!r} cannot be read from {f.file}")
                    continue
                if result != f.verdict:
                    found.append(f"{where} says {f.verdict} but {f.file} records {result}")
        elif f.mark_field:
            found.append(f"{where} mark_field is only for PASS, FAIL or NOT MEASURED")
        if provisional(f, root) and f.verdict != "PROVISIONAL":
            found.append(f"{where} reads a provisional latency record, so it must say PROVISIONAL")
    for section, members in sections(figures).items():
        allowed = set()
        for f in members:
            allowed |= tokens(f.quote) | tokens(f.value)
        stray = tokens(section) - allowed
        if stray:
            found.append(f"section {section!r}: numbers not in its figures' sources: {sorted(stray)}")
    return found


def snapshot_problems(root: Path = ROOT) -> list[str]:
    """Sealed or private data in the app's data: a held-out email ID, or a sealed, private or secret source."""
    found: list[str] = []
    for path in (root / "explorer" / "figures.toml", root / "explorer" / "streamlit_app.py"):
        name = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        for match in sorted(set(HELDOUT_ID.findall(text))):
            found.append(f"{name}: held-out email id {match!r}")
        if FORBIDDEN.search(text.replace("\\", "/")):
            found.append(f"{name}: names a sealed, private or secret source")
    return found


def sections(figures: list[Figure], group: str | None = None) -> dict[str, list[Figure]]:
    """Figures by section, in file order."""
    out: dict[str, list[Figure]] = {}
    for f in figures:
        if group is None or f.group == group:
            out.setdefault(f.section, []).append(f)
    return out


def by_id(figures: list[Figure]) -> dict[str, Figure]:
    return {f.id: f for f in figures}


def where(figure: Figure, root: Path = ROOT) -> str:
    """Where a figure comes from, in words: the log row and its date, and the stored file and key."""
    place = f"`{LOG}`, row {figure.row} ({row_date(figure.row, root)}); stored file `{figure.file}`"
    if figure.select:
        place += f", entry `{figure.select}`"
    return place + f", key `{figure.field}`"
