"""Tests never touch the network: any socket connection attempt fails the test.

One exception, only for tests marked `loopback` (the Results Explorer's render test): a connection to 127.0.0.1 or
::1, because Windows asyncio builds its self-pipe from a loopback socket pair (pattern from Stage 18).
"""

from __future__ import annotations

import socket

import pytest

LOOPBACK = ("127.0.0.1", "::1")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "loopback: allow loopback socket connections (asyncio's self-pipe)")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    loopback_ok = request.node.get_closest_marker("loopback") is not None
    real_connect = socket.socket.connect

    def guard_connect(sock: socket.socket, address: object, *args: object, **kwargs: object) -> None:
        host = address[0] if isinstance(address, tuple) else ""
        if loopback_ok and host in LOOPBACK:
            return real_connect(sock, address, *args, **kwargs)
        raise RuntimeError("network use in a test")

    def guard(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("network use in a test")

    monkeypatch.setattr(socket.socket, "connect", guard_connect)
    monkeypatch.setattr(socket, "create_connection", guard)
