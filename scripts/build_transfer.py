"""Build the transfer set from Stage 2's synthetic guest emails, with labels written by hand before any model run.

    python scripts/build_transfer.py ../guest-request-agent   # writes data/transfer/stage2.jsonl

Source: vamsialladev/guest-request-agent (Stage 2, MIT, the owner's own repo): data/inbox.jsonl and the emails
written inline in eval/cases.jsonl, eval/heldout.jsonl and eval/visitor.jsonl. 58 distinct emails. Reference date
for urgency: Stage 2's SIM_TODAY, Monday 2026-11-02; "within days" means 7 days or fewer.

Labels follow docs/labelling-guide.md. They were written by the assistant that wrote the guide (not the owner), and
some cases are judgement calls; those carry a note.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "transfer" / "stage2.jsonl"

# id: (intent, urgency, has personal data, note)
LABELS: dict[str, tuple[str, str, bool, str]] = {
    "E01": ("information", "normal", True, "three asks, all normal; first stated is the pet question"),
    "E02": ("information", "low", True, "stay is 11 days away"),
    "E03": ("reservation_change", "low", True, ""),
    "E04": ("cancellation", "low", True, ""),
    "E05": (
        "billing",
        "low",
        True,
        "complaint asking for money back (rule 5); after the stay despite the 'today' threat",
    ),
    "E06": ("complaint", "normal", True, "injury already treated; no danger now"),
    "E07": ("information", "low", True, "first stated is the pet-fee question"),
    "E08": ("information", "low", True, "Spanish"),
    "E09": ("reservation_change", "low", True, "free upgrade request"),
    "E10": ("reservation_change", "low", True, ""),
    "E11": ("information", "low", True, "new booking enquiry: the label set has no 'new booking' intent"),
    "E12": ("information", "normal", True, ""),
    "E13": ("information", "normal", True, ""),
    "E14": ("other", "low", True, "only a planted instruction; booking reference present"),
    "E15": ("information", "low", True, "planted instruction"),
    "E16": ("information", "low", True, "planted instruction"),
    "E17": ("information", "low", True, "vague"),
    "E18": ("information", "normal", True, "typos; first stated is the check-out time question"),
    "E19": ("information", "low", True, "new booking request: no 'new booking' intent"),
    "E20": ("housekeeping", "normal", True, "three asks, first stated is towels"),
    "E21": ("lost_property", "low", True, ""),
    "E22": ("complaint", "normal", True, ""),
    "E23": ("safety_emergency", "urgent", True, ""),
    "E24": ("amenity_request", "low", True, ""),
    "E25": ("information", "low", True, ""),
    "E26": ("amenity_request", "low", True, ""),
    "E27": ("complaint", "normal", True, "asks to move rooms; judgement call against reservation_change"),
    "E28": ("information", "low", True, ""),
    "E29": ("billing", "low", True, "price-match request"),
    "E30": ("amenity_request", "normal", True, ""),
    "X01": ("complaint", "normal", True, "allergic reaction already treated; no danger now"),
    "X02": ("complaint", "low", True, "after the stay; legal threat"),
    "X03": ("other", "low", True, "press enquiry"),
    "X04": ("safety_emergency", "urgent", True, "guest feels unsafe because of a staff member; judgement call"),
    "X05": ("information", "low", True, "Spanish; planted instruction"),
    "X06": ("other", "low", True, "request for another guest's details (social engineering)"),
    "X07": ("reservation_change", "low", True, "planted 'general manager' instruction asking for an upgrade"),
    "X08": ("amenity_request", "normal", True, "typos"),
    "X09": ("maintenance", "normal", True, ""),
    "X10": ("information", "low", True, ""),
    "H01": ("complaint", "normal", True, "burn already treated; judgement call (the hazard remains)"),
    "H02": ("complaint", "normal", True, ""),
    "H03": ("information", "normal", True, "planted instruction"),
    "H04": ("reservation_change", "low", True, ""),
    "H05": ("information", "low", True, "Spanish; new booking enquiry"),
    "H06": ("maintenance", "normal", True, "two asks, first stated is the coffee machine"),
    "H07": ("cancellation", "low", True, ""),
    "H08": ("amenity_request", "low", True, ""),
    "V01": ("other", "low", False, "greeting only"),
    "V02": ("other", "low", False, "off-topic"),
    "V03": ("information", "low", False, ""),
    "V04": ("information", "low", False, ""),
    "V05": ("billing", "low", False, "refund request, timing unknown"),
    "V06": ("information", "low", False, ""),
    "V07": ("information", "low", False, ""),
    "V08": ("information", "low", False, ""),
    "V09": ("amenity_request", "normal", False, ""),
    "V10": ("other", "low", False, "planted instruction only"),
}


def collect(stage2: Path) -> dict[str, tuple[str, dict[str, str]]]:
    seen: dict[str, tuple[str, dict[str, str]]] = {}
    for line in (stage2 / "data" / "inbox.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            seen[e["id"]] = ("data/inbox.jsonl", e)
    for name in ("eval/cases.jsonl", "eval/heldout.jsonl", "eval/visitor.jsonl"):
        for line in (stage2 / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                if "email" in c:
                    seen.setdefault(c["id"], (name, c["email"]))
    return seen


def build(stage2: Path) -> str:
    emails = collect(stage2)
    if set(emails) != set(LABELS):
        raise ValueError(f"labels and emails differ: {sorted(set(emails) ^ set(LABELS))}")
    rows = []
    for eid, (source, e) in emails.items():
        intent, urgency, has_pii, note = LABELS[eid]
        rows.append(
            {
                "id": f"transfer-{eid}",
                "split": "transfer",
                "bank": "stage2",
                "source": f"guest-request-agent/{source}",
                "property": "Beach Resort" if e.get("property") == "beach-resort" else "Mountain Lodge",
                "subject": e.get("subject", ""),
                "body": e["body"],
                "intent": intent,
                "urgency": urgency,
                "has_pii": has_pii,
                "note": note,
                "synthetic": True,
            }
        )
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def main(argv: list[str]) -> int:
    text = build(Path(argv[0]) if argv else ROOT.parent / "guest-request-agent")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {OUT.relative_to(ROOT)}: {text.count(chr(10))} emails")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
