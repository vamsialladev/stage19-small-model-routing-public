"""The pre-registration is pinned, and the pin check catches a change."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from scripts import check_pins


def test_committed_pins_hold() -> None:
    assert check_pins.check() == []


def test_preregistration_is_pinned() -> None:
    names = [name for _, name in check_pins.read_pins(check_pins.PIN_FILE)]
    assert "docs/preregistration.md" in names


def test_a_changed_file_fails(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("marks\n", encoding="utf-8")
    pin = tmp_path / "pins"
    pin.write_text(f"{check_pins.file_hash(tmp_path / 'a.md')}  a.md\n", encoding="utf-8")
    assert check_pins.check(tmp_path, pin) == []
    (tmp_path / "a.md").write_text("looser marks\n", encoding="utf-8")
    assert check_pins.check(tmp_path, pin) == ["changed: a.md"]


def test_missing_file_and_empty_pins_fail(tmp_path: Path) -> None:
    pin = tmp_path / "pins"
    pin.write_text("# nothing\n", encoding="utf-8")
    assert check_pins.check(tmp_path, pin) == ["no pins in pins"]
    pin.write_text(("0" * 64) + "  gone.md\n", encoding="utf-8")
    assert check_pins.check(tmp_path, pin) == ["missing: gone.md"]


def test_crlf_and_lf_hash_the_same(tmp_path: Path) -> None:
    (tmp_path / "lf").write_bytes(b"a\nb\n")
    (tmp_path / "crlf").write_bytes(b"a\r\nb\r\n")
    assert check_pins.file_hash(tmp_path / "lf") == check_pins.file_hash(tmp_path / "crlf")


def test_bad_pin_line_is_refused(tmp_path: Path) -> None:
    pin = tmp_path / "pins"
    pin.write_text("abc docs/x.md\n", encoding="utf-8")
    with pytest.raises(ValueError):
        check_pins.read_pins(pin)


def test_main_reports(capsys: pytest.CaptureFixture[str]) -> None:
    assert check_pins.main([]) == 0
    assert "pins OK" in capsys.readouterr().out
    assert check_pins.main(["--print", "docs/preregistration.md"]) == 0
    assert "docs/preregistration.md" in capsys.readouterr().out


def test_network_is_blocked() -> None:
    with pytest.raises(RuntimeError):
        socket.create_connection(("example.org", 80))
