"""Fakes for the API client and the local model. No network, no model, no money."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any


def message(text: str, input_tokens: int = 900, output_tokens: int = 12, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason=stop_reason,
    )


class _Counts:
    def model_dump(self) -> dict[str, int]:
        return {"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0}


class FakeBatches:
    def __init__(self, client: FakeClient, statuses: Sequence[str] = ("in_progress", "ended")) -> None:
        self.client, self.statuses, self.polls = client, list(statuses), 0
        self.created: list[list[dict[str, Any]]] = []

    def create(self, *, requests: Sequence[dict[str, Any]]) -> Any:
        self.created.append(list(requests))
        return SimpleNamespace(id=f"msgbatch_{len(self.created)}")

    def retrieve(self, batch_id: str) -> Any:
        status = self.statuses[min(self.polls, len(self.statuses) - 1)]
        self.polls += 1
        t0 = datetime(2026, 12, 7, 2, 0, tzinfo=UTC)
        return SimpleNamespace(
            id=batch_id,
            processing_status=status,
            created_at=t0,
            ended_at=t0 + timedelta(minutes=14) if status == "ended" else None,
            request_counts=_Counts(),
        )

    def results(self, batch_id: str) -> Any:
        for req in self.created[int(batch_id.split("_")[1]) - 1]:
            cid = req["custom_id"]
            if cid in self.client.batch_errors:
                yield SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="errored"))
            else:
                text = self.client.answer(req["params"])
                yield SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=message(text)))


class FakeClient:
    """`answer(params) -> text`; `fail` raises for those email bodies; records every call's params."""

    def __init__(self, answer: Callable[[Mapping[str, Any]], str], error: Exception | None = None) -> None:
        self.answer, self.error = answer, error
        self.calls: list[dict[str, Any]] = []
        self.batch_errors: set[str] = set()
        self.messages = SimpleNamespace(create=self._create, batches=FakeBatches(self))

    def _create(self, **params: Any) -> Any:
        self.calls.append(params)
        if self.error is not None:
            raise self.error
        return message(self.answer(params))


def bodies(golds: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Each email by its original and its redacted body, so fakes recognise either."""
    from s19.redact import redact_email

    out: dict[str, Mapping[str, Any]] = {}
    for g in golds:
        out[g["body"]] = g
        out[redact_email(g)["body"]] = g
    return out


def answer_from(golds: Mapping[str, Mapping[str, Any]]) -> Callable[[Mapping[str, Any]], str]:
    """Answer with the gold label of the email being classified (found by its body in the last message)."""
    by_body = bodies(golds.values())

    def answer(params: Mapping[str, Any]) -> str:
        last = params["messages"][-1]["content"]
        for body, g in by_body.items():
            if body in last:
                return json.dumps({"intent": g["intent"], "urgency": g["urgency"]})
        return json.dumps({"intent": "other", "urgency": "low"})

    return answer


class CharBackend:
    """Character-level 'model': prefers the characters of one target answer by `margin` nats."""

    name = "fake"

    def __init__(self, target: Callable[[str], str], margin: float = 2.0) -> None:
        self.target, self.margin = target, margin
        self.queries = 0

    def tokenize(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def session(self, prompt: str) -> Any:
        return _CharSession(self, self.tokenize(self.target(prompt)))


class _CharSession:
    def __init__(self, backend: CharBackend, want: list[int]) -> None:
        self.backend, self.want, self.out = backend, want, []

    def advance(self, tokens: Sequence[int]) -> None:
        self.out.extend(tokens)

    def logprobs(self, candidates: Sequence[int]) -> list[float]:
        self.backend.queries += 1
        pos = len(self.out)
        on_track = self.out == self.want[:pos] and pos < len(self.want)
        return [0.0 if on_track and c == self.want[pos] else -self.backend.margin for c in candidates]
