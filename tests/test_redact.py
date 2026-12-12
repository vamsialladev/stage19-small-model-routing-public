"""Redaction before any model (amendment 003): same text for every arm, nothing personal reaches the API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from s19.data.generate import read_jsonl
from s19.redact import NotRedacted, Report, check_safe_for_api, redact_all, redact_email
from s19.routing.sensitivity import has_personal_data
from scripts import run_arm, verify_downloads

ROOT = Path(__file__).resolve().parents[1]
TRAIN = read_jsonl(ROOT / "data" / "splits" / "train.jsonl")
VAL = read_jsonl(ROOT / "data" / "splits" / "validation.jsonl")


def email(body: str, subject: str = "Hello", pii=(), id_: str = "t-1") -> dict:
    return {"id": id_, "subject": subject, "body": body, "intent": "billing", "urgency": "low", "pii": list(pii)}


def test_signature_name_and_contact_details_become_typed_placeholders():
    e = email("Hi,\n\nPlease send my invoice to ana.ruiz@example.org or call +1 555-0199.\n\nThanks,\nAna Ruiz")
    out = redact_email(e)
    assert out["body"] == ("Hi,\n\nPlease send my invoice to [email] or call [phone].\n\nThanks,\n[name]")
    assert out["redacted"] is True and (out["intent"], out["urgency"], out["id"]) == ("billing", "low", "t-1")
    assert e["body"].endswith("Ana Ruiz")  # the original is not changed


def test_every_occurrence_is_replaced_in_subject_and_body_but_not_inside_words():
    e = email("Booking AB-1234 please; AB-1234 again. The banana bread was lovely.\n\nThanks,\nAna", subject="AB-1234")
    out = redact_email(e)
    assert out["subject"] == "[booking ref]"
    assert out["body"].count("[booking ref]") == 2
    assert "banana bread" in out["body"] and out["body"].endswith("Thanks,\n[name]")


def test_a_span_the_detector_misses_is_still_removed_and_counted():
    # the detector finds the street but not the town after the comma
    e = email(
        "Please mail it to 12 Harbor Road, Lakeside.\n", pii=[{"type": "address", "text": "12 Harbor Road, Lakeside"}]
    )
    report = Report()
    out = redact_email(e, report)
    assert "Lakeside" not in out["body"] and "[address]" in out["body"]
    d = report.as_dict()
    assert d["detector_misses"] == 1 and d["detector_misses_by_extent"] == {"partial": 1}
    assert d["missed_ids"] == ["t-1"]
    assert "Harbor" not in json.dumps(d)  # the report never holds the personal text


def test_a_full_miss_is_labelled_full():
    e = email("Ring me on the usual number.", pii=[{"type": "phone", "text": "usual number"}])
    report = Report()
    assert "usual number" not in redact_email(e, report)["body"]
    assert report.as_dict()["detector_misses_by_extent"] == {"full": 1}


def test_a_planted_span_that_cannot_be_removed_stops_everything():
    # a planted span glued inside a longer word cannot be cut out on word boundaries: fail closed
    e = email("Contact Xana.", pii=[{"type": "name", "text": "ana"}])
    with pytest.raises(NotRedacted, match="still present"):
        redact_email(e)


@pytest.mark.parametrize("split, rows", [("train", TRAIN), ("validation", VAL)])
def test_on_the_real_splits_no_planted_text_survives_and_nothing_is_detected_after(split, rows):
    out, report = redact_all(rows)
    d = report.as_dict()
    assert d["emails"] == len(rows)
    assert d["redacted_emails"] == sum(bool(r["pii"]) for r in rows)  # exactly the emails with personal data
    for before, after in zip(rows, out, strict=True):
        text = after["subject"] + "\n" + after["body"]
        assert not any(p["text"] in text for p in before["pii"]), before["id"]
        assert not has_personal_data(after["subject"], after["body"]), before["id"]
        check_safe_for_api(after)
        if not before["pii"]:
            assert (after["subject"], after["body"]) == (before["subject"], before["body"])


def test_validation_counts_match_the_record():
    _, report = redact_all(VAL)
    d = report.as_dict()
    assert d["redacted_emails"] == 283
    assert d["spans_by_type"] == {"address": 12, "booking_ref": 83, "card": 7, "email": 79, "name": 256, "phone": 77}
    assert d["detector_misses_by_type"] == {"address": 12, "name": 1}
    assert d["detector_misses_by_extent"] == {"partial": 12, "full": 1} or d["detector_misses_by_extent"] == {
        "full": 1,
        "partial": 12,
    }


def test_check_safe_for_api():
    plain = "Is breakfast included in the rate?\n\nThanks"
    with pytest.raises(NotRedacted, match="not redacted"):
        check_safe_for_api(email(plain))
    check_safe_for_api({**email(plain), "redacted": True})
    # the detector's known false alarm: a lone word on the last line reads as a signature name, so it fails closed
    with pytest.raises(NotRedacted, match="still detected"):
        check_safe_for_api({**email("hello"), "redacted": True})


# --- the run command and downloads -------------------------------------------------------------------------------


def test_run_arm_refuses_the_api_on_the_transfer_set(capsys):
    assert run_arm.main(["--arm", "A", "--split", "transfer", "--run", "t"]) == 2
    assert run_arm.main(["--arm", "A-batch", "--split", "transfer", "--run", "t"]) == 2
    assert "span labels" in capsys.readouterr().out


def test_verify_downloads(tmp_path, capsys):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "a.txt").write_bytes(b"hello\n")
    manifest = tmp_path / "downloads.json"
    good = {
        "path": "m/a.txt",
        "source": "x",
        # sha256 and git blob id of b"hello\n"
        "expect": {"sha256": "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03", "bytes": 6},
    }
    blob = {"path": "m/a.txt", "source": "x", "expect": {"git_blob_sha1": "ce013625030ba8dba906f756967f9e9ca394464a"}}
    nodigest = {"path": "m/a.txt", "source": "x", "expect": {"note": "none"}}
    manifest.write_text(json.dumps({"files": [good, blob, nodigest]}), encoding="utf-8")
    assert verify_downloads.main([], root=tmp_path, manifest=manifest) == 0
    saved = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    assert saved[0]["bytes"] == 6 and saved[2]["sha256"] == good["expect"]["sha256"]
    assert verify_downloads.main(["--check"], root=tmp_path, manifest=manifest) == 0
    (tmp_path / "m" / "a.txt").write_bytes(b"hellO\n")
    assert verify_downloads.main(["--check"], root=tmp_path, manifest=manifest) == 1
    (tmp_path / "m" / "a.txt").unlink()
    assert verify_downloads.main(["--check"], root=tmp_path, manifest=manifest) == 1
    assert "missing" in capsys.readouterr().out


def test_the_committed_download_record_has_a_measured_hash_for_every_file():
    data = json.loads((ROOT / "data" / "downloads.json").read_text(encoding="utf-8"))
    # 11 approved first, then the 25 PyPI files (both 2026-12-08), then the pod's kernels Linux wheel (2026-12-10)
    assert len(data["files"]) == 37
    for f in data["files"]:
        assert len(f["sha256"]) == 64 and f["bytes"] > 0
        assert f["source"].startswith(
            ("https://huggingface.co/Qwen/", "https://github.com/ggml-org/", "https://files.pythonhosted.org/")
        )
        if "sha256" in f["expect"]:
            assert f["expect"]["sha256"] == f["sha256"]
