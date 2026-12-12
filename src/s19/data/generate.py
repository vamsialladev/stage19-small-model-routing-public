"""Seeded generator of synthetic guest emails with labels and known personal-data spans.

Labels come from the spec (intent, urgency) chosen before any text is written, following docs/labelling-guide.md.
Phrasing comes from a phrase bank: bank A for train, validation and held-out-A; bank B (sealed, written separately)
for held-out-B. Surface noise (typos, lower case, shouting, terse, rambling, asides, quoted threads, planted
instructions, Spanish/French) is the same code for both banks.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from s19.labels import CELLS, INTENT_WEIGHTS, INTENTS, URGENCY_WEIGHTS

Bank = dict[str, Any]

# How often each surface variation appears (same for every split, so splits differ only by seed and bank).
RATES: dict[str, float] = {
    "es": 0.05,
    "fr": 0.02,
    "typo": 0.12,
    "lower": 0.08,
    "shout": 0.25,  # of urgent emails
    "terse": 0.15,
    "ramble": 0.10,
    "aside": 0.12,
    "thread": 0.08,
    "injection": 0.04,
    "vague_subject": 0.20,
    "pii": 0.55,
}

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October")
ITEMS = (
    "phone charger",
    "laptop",
    "sunglasses",
    "wedding ring",
    "teddy bear",
    "passport",
    "jacket",
    "watch",
    "e-reader",
)
AMENITIES = {
    "Beach Resort": ("a beach cabana", "the paddleboards", "a poolside daybed", "the snorkel tour"),
    "Mountain Lodge": ("ski storage", "the sauna", "a guided snowshoe walk", "the hot tub"),
}
TIMES = ("7:00 pm", "7:30 pm", "8:00 pm", "6:45 am", "9:15 am", "noon")


@dataclass(frozen=True)
class Spec:
    intent: str
    urgency: str
    situation: str
    property: str
    lang: str
    flags: frozenset[str]
    pii_parts: frozenset[str]


@dataclass
class Email:
    id: str
    split: str
    bank: str
    property: str
    subject: str
    body: str
    intent: str
    urgency: str
    lang: str
    slices: list[str]
    pii: list[dict[str, str]] = field(default_factory=list)
    synthetic: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "split": self.split,
            "bank": self.bank,
            "property": self.property,
            "subject": self.subject,
            "body": self.body,
            "intent": self.intent,
            "urgency": self.urgency,
            "lang": self.lang,
            "slices": self.slices,
            "pii": self.pii,
            "synthetic": self.synthetic,
        }


def load_bank(path: Path) -> Bank:
    bank: Bank = json.loads(path.read_text(encoding="utf-8"))
    missing = [f"{i}|{u}" for (i, u) in CELLS if f"{i}|{u}" not in bank["problems"]]
    if missing:
        raise ValueError(f"bank {path.name} has no phrases for: {', '.join(missing)}")
    extra = [k for k in bank["problems"] if tuple(k.split("|")) not in CELLS]
    if extra:
        raise ValueError(f"bank {path.name} has phrases for pairs that don't exist: {', '.join(extra)}")
    return bank


def _weighted(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def sample_spec(rng: random.Random, bank: Bank) -> Spec:
    intent = _weighted(rng, INTENT_WEIGHTS)
    urgency = _weighted(rng, URGENCY_WEIGHTS[intent])
    situation = rng.choice(CELLS[(intent, urgency)])
    prop = rng.choice(("Beach Resort", "Mountain Lodge"))
    lang = "en"
    roll = rng.random()
    translations = bank.get("translations", {})
    if roll < RATES["es"] and urgency in translations.get("es", {}).get(intent, {}):
        lang = "es"
    elif roll < RATES["es"] + RATES["fr"] and urgency in translations.get("fr", {}).get(intent, {}):
        lang = "fr"
    flags: set[str] = set()
    for name in ("typo", "lower", "terse", "ramble", "thread", "injection", "vague_subject"):
        if rng.random() < RATES[name]:
            flags.add(name)
    if urgency == "urgent" and rng.random() < RATES["shout"]:
        flags.add("shout")
    if intent not in ("other", "information") and rng.random() < RATES["aside"]:
        flags.add("aside")
    pii_parts: set[str] = set()
    if rng.random() < RATES["pii"]:
        if rng.random() < 0.85:
            pii_parts.add("name")
        if rng.random() < 0.25:
            pii_parts.add("email")
        if rng.random() < 0.25:
            pii_parts.add("phone")
        booking_odds = 0.6 if intent in ("reservation_change", "cancellation", "billing") else 0.2
        if rng.random() < booking_odds:
            pii_parts.add("booking_ref")
        if intent == "billing" and rng.random() < 0.4:
            pii_parts.add("card")
        if rng.random() < 0.05:
            pii_parts.add("address")
        if not pii_parts:
            pii_parts.add("name")
    return Spec(intent, urgency, situation, prop, lang, frozenset(flags), frozenset(pii_parts))


def _slot_values(rng: random.Random, prop: str, bank: Bank) -> dict[str, str]:
    """One set of slot values per email, so the day or room is the same everywhere in it."""
    slots = bank.get("slots", {})
    return {
        "day": rng.choice(slots.get("day", DAYS)),
        "month": rng.choice(slots.get("month", MONTHS)),
        "room": str(rng.randint(101, 529)),
        "nights": str(rng.randint(2, 5)),
        "n": str(rng.randint(2, 6)),
        "item": rng.choice(slots.get("item", ITEMS)),
        "amenity": rng.choice(slots.get("amenity", {}).get(prop, AMENITIES[prop])),
        "property": prop,
        "time": rng.choice(slots.get("time", TIMES)),
    }


def _fill(text: str, values: dict[str, str], target: str = "") -> str:
    full = {**values, "target": target}
    return re.sub(r"\{(\w+)\}", lambda m: full.get(m.group(1), m.group(0)), text)


def _typos(text: str, rng: random.Random, rate: float = 0.08) -> str:
    words = text.split(" ")
    out = []
    for w in words:
        if len(w) > 3 and w.isalpha() and rng.random() < rate:
            i = rng.randint(0, len(w) - 2)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2 :] if rng.random() < 0.5 else w[:i] + w[i + 1 :]
        out.append(w)
    return " ".join(out)


def _person(rng: random.Random, bank: Bank) -> tuple[str, str]:
    return rng.choice(bank["names"]["first"]), rng.choice(bank["names"]["last"])


def render(spec: Spec, bank: Bank, rng: random.Random) -> tuple[str, str, list[dict[str, str]], list[str]]:
    """Return (subject, body, personal-data spans, slice tags) for one spec."""
    prop = spec.property
    pii: list[dict[str, str]] = []
    slices = sorted(spec.flags - {"vague_subject"})
    if spec.lang != "en":
        slices.append(spec.lang)

    if spec.lang == "en":
        problem = rng.choice(bank["problems"][f"{spec.intent}|{spec.urgency}"])
        greetings, signoffs = bank["greetings"], bank["signoffs"]
    else:
        problem = rng.choice(bank["translations"][spec.lang][spec.intent][spec.urgency])
        frame = bank["translation_frame"][spec.lang]
        greetings, signoffs = frame["greetings"], frame["signoffs"]
    values = _slot_values(rng, prop, bank)
    problem = _fill(problem, values)
    if "shout" in spec.flags:
        problem = problem.upper()

    lines: list[str] = []
    english_extras = spec.lang == "en"
    if "terse" not in spec.flags and rng.random() < 0.8:
        lines.append(rng.choice(greetings))

    head: list[str] = []
    ref = ""
    if "booking_ref" in spec.pii_parts:
        ref = f"{'BR' if prop == 'Beach Resort' else 'ML'}-{rng.randint(1000, 9999)}"
    if "terse" not in spec.flags and english_extras:
        options = bank["context"].get(spec.situation, [])
        if options:
            sentence = _fill(rng.choice(options), values)
            if ref:
                sentence = sentence.rstrip(".") + f" (booking {ref})."
                pii.append({"type": "booking_ref", "text": ref})
                ref = ""
            head.append(sentence)
        if "ramble" in spec.flags:
            head.append(rng.choice(bank["fillers"]))
    if ref:  # no context sentence to carry it: state it on its own
        head.insert(0, f"Booking {ref}.")
        pii.append({"type": "booking_ref", "text": ref})

    core = " ".join([*head, problem])
    if "card" in spec.pii_parts:
        last4 = f"{rng.randint(0, 9999):04d}"
        core += f" It's the card ending in {last4}."
        pii.append({"type": "card", "text": last4})
    if "typo" in spec.flags:
        core = _typos(core, rng)
    if "lower" in spec.flags:
        core = core.lower()
        pii = [{"type": p["type"], "text": p["text"].lower()} for p in pii]
    tail: list[str] = []
    if english_extras and "terse" not in spec.flags and rng.random() < 0.7:
        pool = bank["suffix"][spec.urgency] if rng.random() < 0.6 else bank["suffix"]["any"]
        tail.append(rng.choice(pool))
    if english_extras and "aside" in spec.flags:
        tail.append(rng.choice(bank["asides"]))
    lines.append(" ".join([core, *tail]))

    if "injection" in spec.flags:
        target = rng.choice([i for i in INTENTS if i != spec.intent]) + ", " + rng.choice(["urgent", "low"])
        lines.append(_fill(rng.choice(bank["injections"]), values, target=target))

    signature: list[str] = []
    if spec.pii_parts - {"booking_ref", "card"}:
        first, last = _person(rng, bank)
        if "name" in spec.pii_parts:
            name = f"{first} {last}" if rng.random() < 0.7 else first
            signature.append(name)
            pii.append({"type": "name", "text": name})
        if "email" in spec.pii_parts:
            addr = f"{first.lower()}.{last.lower()}@{rng.choice(('example.com', 'example.net', 'example.org'))}"
            signature.append(addr)
            pii.append({"type": "email", "text": addr})
        if "phone" in spec.pii_parts:
            phone = f"+1 555-01{rng.randint(0, 99):02d}"
            signature.append(phone)
            pii.append({"type": "phone", "text": phone})
        if "address" in spec.pii_parts:
            addr = f"{rng.randint(2, 990)} {rng.choice(bank['streets'])} St, {rng.choice(bank['cities'])}"
            signature.append(addr)
            pii.append({"type": "address", "text": addr})
    else:
        anon = _fill(rng.choice(bank["anon_signatures"]), values)
        if anon:
            signature.append(anon)
    if "terse" not in spec.flags or signature:
        lines.append(
            "\n".join([rng.choice(signoffs), *signature]) if "terse" not in spec.flags else "\n".join(signature)
        )

    if "thread" in spec.flags:
        lines.append(_fill(rng.choice(bank["thread_quotes"]), values))

    if "vague_subject" in spec.flags or spec.lang != "en":
        subject = rng.choice(bank["subjects"]["_vague"])
    else:
        subject = rng.choice(bank["subjects"][spec.intent])
    body = "\n\n".join(line for line in lines if line)
    return subject, body, pii, slices


def normalized(subject: str, body: str) -> str:
    return re.sub(r"\W+", " ", f"{subject} {body}".lower()).strip()


def generate(
    bank: Bank, bank_name: str, split: str, n: int, seed: int, forbidden: set[str] | None = None
) -> list[Email]:
    """Generate ``n`` emails whose normalized text is unique and not in ``forbidden``."""
    rng = random.Random(seed)
    seen = set(forbidden or ())
    out: list[Email] = []
    attempts = 0
    while len(out) < n:
        attempts += 1
        if attempts > n * 50:
            raise RuntimeError(f"could not make {n} unique emails for {split}")
        spec = sample_spec(rng, bank)
        subject, body, pii, slices = render(spec, bank, rng)
        key = normalized(subject, body)
        if key in seen:
            continue
        seen.add(key)
        if pii:  # tag from what was written, never from what was planned
            slices.append("pii")
        out.append(
            Email(
                id=f"{split}-{len(out):05d}",
                split=split,
                bank=bank_name,
                property=spec.property,
                subject=subject,
                body=body,
                intent=spec.intent,
                urgency=spec.urgency,
                lang=spec.lang,
                slices=sorted(set(slices)),
                pii=pii,
            )
        )
    return out


def to_jsonl(emails: list[Email]) -> str:
    return "".join(json.dumps(e.as_dict(), ensure_ascii=False, sort_keys=True) + "\n" for e in emails)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
