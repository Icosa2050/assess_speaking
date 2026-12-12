"""Bounded, local-only Ollama model pull used by first-run Setup."""

from __future__ import annotations

import json
import time
from typing import Callable
from urllib import request
from urllib.parse import urlsplit, urlunsplit

from app_core.runtime_providers import service_base_url

RECOMMENDED_OLLAMA_MODEL = "qwen3.5:4b"
PULL_MAX_SECONDS = 30 * 60
PULL_READ_TIMEOUT_SECONDS = 20


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open_local_request(req: request.Request):
    return request.build_opener(request.ProxyHandler({}), _NoRedirect).open(req, timeout=PULL_READ_TIMEOUT_SECONDS)


def _read_update_line(response, deadline: float) -> bytes:
    line = bytearray()
    while True:
        if time.monotonic() >= deadline:
            raise RuntimeError("Ollama model download timed out")
        chunk = response.read(1)
        if not chunk:
            return bytes(line)
        line.extend(chunk)
        if len(line) > 16_384:
            raise RuntimeError("Ollama returned an unexpected download update")
        if chunk == b"\n":
            return bytes(line)


def local_ollama_pull_url(base_url: str | None) -> str:
    """Reject non-loopback, credential-bearing and non-HTTP destinations."""
    service = service_base_url("ollama", base_url)
    parsed = urlsplit(service)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Ollama must use a local address")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Ollama must use a local address")
    try:
        if parsed.port is None:
            raise ValueError("Ollama must use a local port")
    except ValueError as exc:
        raise ValueError("Ollama must use a local port") from exc
    prefix = parsed.path.rstrip("/")
    if prefix.endswith("/api/pull"):
        prefix = prefix[: -len("/api/pull")]
    return urlunsplit(("http", parsed.netloc, f"{prefix}/api/pull", "", ""))


def pull_ollama_model(
    model: str,
    *,
    base_url: str | None,
    progress_callback: Callable[[dict[str, object]], None],
) -> None:
    if model != RECOMMENDED_OLLAMA_MODEL:
        raise ValueError("Unsupported Ollama model")
    try:
        url = local_ollama_pull_url(base_url)
        payload = json.dumps({"name": model, "stream": True}).encode("utf-8")
        req = request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        deadline = time.monotonic() + PULL_MAX_SECONDS
        completed = False
        with _open_local_request(req) as response:
            while time.monotonic() < deadline:
                line = _read_update_line(response, deadline)
                if not line:
                    break
                update = json.loads(line)
                if not isinstance(update, dict) or update.get("error"):
                    raise RuntimeError("Ollama could not download the model")
                total = update.get("total")
                current = update.get("completed")
                progress: dict[str, object] = {"stage": "downloading"}
                if isinstance(total, int) and total > 0 and isinstance(current, int) and current >= 0:
                    progress.update({"total_bytes": total, "downloaded_bytes": current})
                progress_callback(progress)
                if update.get("status") == "success":
                    completed = True
                    break
        if not completed:
            raise RuntimeError("Ollama did not finish the model download")
    except Exception as exc:  # quality: allow[broad-except] never expose local server response text
        raise RuntimeError("Ollama could not download the model. Start Ollama and try again.") from exc
