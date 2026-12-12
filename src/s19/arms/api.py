"""Arm A: Claude Haiku 5.5 with the few-shot prompt, structured JSON output, effort low, thinking off.

Real time (one request per email) and Message Batches (50% price, results within 24 hours). Every call is checked
against a spend cap first and written to a ledger (ids, token counts and dollars only, never email text or keys).
The client is injected, so tests use a fake and never touch the network.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from s19 import env
from s19.cost import HAIKU_5_5, Prices, api_cost
from s19.labels import INTENTS, URGENCIES
from s19.prompting import INSTRUCTIONS, chat_messages, parse_answer
from s19.redact import check_safe_for_api
from s19.types import Prediction

try:  # the API extra is optional for the rest of the package
    from anthropic import APIError
except ImportError:  # pragma: no cover - CI and local runs install requirements-api.txt
    APIError = ()  # type: ignore[assignment,misc]

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 64
CHARS_PER_TOKEN_WORST = 2  # pessimistic: real English text is about 4 characters per token
MAX_CONSECUTIVE_ERRORS = 5

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "urgency": {"type": "string", "enum": list(URGENCIES)},
    },
    "required": ["intent", "urgency"],
    "additionalProperties": False,
}


class CapReached(RuntimeError):
    """The next request could take spend past the cap. Nothing was sent."""


class Ledger:
    """Append-only JSONL of spend. `spent()` includes open batch reservations, so the cap holds across runs."""

    def __init__(self, path: Path | str, cap_usd: float) -> None:
        self.path = Path(path)
        self.cap_usd = cap_usd

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def spent(self) -> float:
        return sum(float(e.get("usd", 0.0)) for e in self.entries())

    def check(self, worst_usd: float) -> None:
        spent = self.spent()
        if spent + worst_usd > self.cap_usd:
            raise CapReached(
                f"cap ${self.cap_usd:.2f}: spent ${spent:.4f}, next request could cost up to ${worst_usd:.4f}"
            )

    def record(self, **entry: Any) -> None:
        entry = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **entry}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def reservation(self, batch_id: str) -> float:
        kinds = [e for e in self.entries() if e.get("batch_id") == batch_id]
        if any(e["kind"] == "batch_release" for e in kinds):
            raise ValueError(f"batch {batch_id} was already collected")
        held = [e for e in kinds if e["kind"] == "batch_reserve"]
        if not held:
            raise ValueError(f"no reservation for batch {batch_id}")
        return float(held[0]["usd"])


def request_params(
    email: Mapping[str, Any], examples: Sequence[Mapping[str, Any]], model: str = MODEL
) -> dict[str, Any]:
    """The request for one email. Refuses (raises NotRedacted) unless the email and every example were redacted
    and the detector finds nothing left in them (amendment 003): no personal data leaves the machine."""
    for item in (*examples, email):
        check_safe_for_api(item)
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": INSTRUCTIONS,
        "messages": chat_messages(email, examples),
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        "thinking": {"type": "disabled"},
    }


def worst_case_usd(params: Mapping[str, Any], prices: Prices = HAIKU_5_5, batch: bool = False) -> float:
    chars = len(params["system"]) + sum(len(m["content"]) for m in params["messages"]) + len(json.dumps(SCHEMA))
    return api_cost(math.ceil(chars / CHARS_PER_TOKEN_WORST), params["max_tokens"], prices, batch)


def _answer(message: Any) -> tuple[str | None, str | None, bool]:
    if getattr(message, "stop_reason", None) == "refusal":
        return None, None, False
    text = "".join(getattr(b, "text", "") for b in message.content if getattr(b, "type", "") == "text")
    return parse_answer(text)


def classify(
    client: Any,
    email: Mapping[str, Any],
    *,
    examples: Sequence[Mapping[str, Any]],
    run: str,
    ledger: Ledger,
    model: str = MODEL,
    prices: Prices = HAIKU_5_5,
    clock: Callable[[], float] = time.perf_counter,
) -> Prediction:
    params = request_params(email, examples, model)
    ledger.check(worst_case_usd(params, prices))
    start = clock()
    try:
        message = client.messages.create(**params)
    except APIError as err:
        ledger.record(run=run, kind="error", id=email["id"], error=type(err).__name__, usd=0.0)
        return Prediction(email["id"], "A", None, None, False, latency_ms=(clock() - start) * 1000)
    latency_ms = (clock() - start) * 1000
    usage = message.usage
    usd = api_cost(usage.input_tokens, usage.output_tokens, prices)
    ledger.record(
        run=run,
        kind="call",
        id=email["id"],
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        usd=usd,
    )
    intent, urgency, valid = _answer(message)
    return Prediction(
        email["id"], "A", intent, urgency, valid, None, latency_ms, usage.input_tokens, usage.output_tokens, usd
    )


def run_realtime(
    client: Any,
    emails: Iterable[Mapping[str, Any]],
    *,
    examples: Sequence[Mapping[str, Any]],
    run: str,
    ledger: Ledger,
    **kwargs: Any,
) -> list[Prediction]:
    """One request at a time (as Stage 12 measured latency). Stops after five API errors in a row."""
    preds: list[Prediction] = []
    errors = 0
    for email in emails:
        p = classify(client, email, examples=examples, run=run, ledger=ledger, **kwargs)
        errors = errors + 1 if (not p.valid and p.input_tokens == 0) else 0
        if errors >= MAX_CONSECUTIVE_ERRORS:
            raise RuntimeError(f"{errors} API errors in a row; stopped (see the ledger)")
        preds.append(p)
    return preds


def submit_batch(
    client: Any,
    emails: Sequence[Mapping[str, Any]],
    *,
    examples: Sequence[Mapping[str, Any]],
    run: str,
    ledger: Ledger,
    model: str = MODEL,
    prices: Prices = HAIKU_5_5,
) -> str:
    """Reserve the worst case for the whole batch, then submit it. Returns the batch id."""
    requests = [{"custom_id": e["id"], "params": request_params(e, examples, model)} for e in emails]
    worst = sum(worst_case_usd(r["params"], prices, batch=True) for r in requests)
    ledger.check(worst)
    batch = client.messages.batches.create(requests=requests)
    ledger.record(run=run, kind="batch_reserve", batch_id=batch.id, n=len(requests), usd=worst)
    return batch.id


def wait_batch(
    client: Any,
    batch_id: str,
    *,
    poll_s: float = 60.0,
    timeout_s: float = 24 * 3600 + 600,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Poll until the batch has ended. Turnaround comes from the API's own created/ended times."""
    start = monotonic()
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            turnaround = (batch.ended_at - batch.created_at).total_seconds()
            return {
                "batch_id": batch_id,
                "created_at": batch.created_at.isoformat(),
                "ended_at": batch.ended_at.isoformat(),
                "turnaround_s": turnaround,
                "counts": batch.request_counts.model_dump(),
            }
        if monotonic() - start > timeout_s:
            raise TimeoutError(f"batch {batch_id} still {batch.processing_status} after {timeout_s:.0f} s")
        sleep(poll_s)


def collect_batch(
    client: Any, batch_id: str, *, run: str, ledger: Ledger, prices: Prices = HAIKU_5_5
) -> list[Prediction]:
    """Read every result once (by custom_id), record actual spend, release the reservation."""
    reserved = ledger.reservation(batch_id)
    preds: list[Prediction] = []
    for item in client.messages.batches.results(batch_id):
        result = item.result
        if result.type != "succeeded":
            ledger.record(run=run, kind="batch_result", batch_id=batch_id, id=item.custom_id, error=result.type)
            preds.append(Prediction(item.custom_id, "A-batch", None, None, False))
            continue
        message = result.message
        usage = message.usage
        usd = api_cost(usage.input_tokens, usage.output_tokens, prices, batch=True)
        ledger.record(
            run=run,
            kind="batch_result",
            batch_id=batch_id,
            id=item.custom_id,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            usd=usd,
        )
        intent, urgency, valid = _answer(message)
        preds.append(
            Prediction(
                item.custom_id,
                "A-batch",
                intent,
                urgency,
                valid,
                None,
                None,
                usage.input_tokens,
                usage.output_tokens,
                usd,
            )
        )
    ledger.record(run=run, kind="batch_release", batch_id=batch_id, usd=-reserved)
    return preds


def make_client(dotenv: Path | str = ".env") -> Any:  # pragma: no cover - needs a real key; checked in Part 5
    """The real client. The key comes from the environment or `.env`; only "set"/"missing" is ever reported."""
    import anthropic

    env.load_dotenv(dotenv)
    if env.status(env.KEY_NAME) != "set":
        raise RuntimeError(f"{env.KEY_NAME} is missing (set it with scripts/env_set_key.ps1)")
    return anthropic.Anthropic(max_retries=2, timeout=30.0)
