"""The laptop's HTTP client to the pod, through RunPod's HTTPS proxy. Copied from Stage 15 (`s15.pod.http`).

Stage 15 used `httpx` with an honest User-Agent that names the project: Python's default `urllib` client got HTTP 403
from Cloudflare at RunPod's proxy (Stage 15 probe-2). Here the client is `httpx2`, the same library under its new
name, already installed as a dependency of the Anthropic SDK (requirements-api.txt): no new download. Nothing here
imitates a browser or works around the proxy; if this client is refused, the reachability gate tears the pod down.

The pod's file token goes only in the Authorization header. A transport error returns None and its text (which can
name the URL, never the header) is not printed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from s19 import __version__

USER_AGENT = f"stage19-small-model-routing/{__version__}"


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes
    server: str = ""  # the answering server's own name (e.g. "cloudflare"), for the reachability record


def request(
    method: str, url: str, token: str, body: bytes | None = None, timeout: float = 30.0, transport: Any = None
) -> Reply | None:
    """One request to the pod. None when nothing answered (connection error or timeout)."""
    import httpx2

    headers = {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT}
    try:
        with httpx2.Client(timeout=timeout, trust_env=False, follow_redirects=False, transport=transport) as client:
            r = client.request(method, url, headers=headers, content=body)
    except httpx2.HTTPError:
        return None
    return Reply(r.status_code, r.content, r.headers.get("server", ""))
