"""Release capabilities for optional Tutor routes."""
from __future__ import annotations

import json
import os
import ipaddress
from pathlib import Path
from urllib.parse import urlsplit


_CAPABILITIES = json.loads(Path(__file__).with_name("tutor_capabilities.json").read_text(encoding="utf-8"))


def local_tutor_enabled() -> bool:
    """The local Tutor is available only in explicitly opted-in development runs."""
    return _CAPABILITIES["local_tutor"] is True or os.environ.get("VOSTAVO_DEV_LOCAL_TUTOR") == "1"


def is_local_tutor_endpoint(base_url: str) -> bool:
    """Whether the Tutor endpoint runs on this Mac, regardless of provider."""
    host = None
    try:
        host = urlsplit(str(base_url or "").strip()).hostname
        if not host or host.lower().rstrip(".") == "localhost":
            return bool(host)
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_local_tutor_connection(connection: object | None) -> bool:
    return bool(connection and (getattr(connection, "is_local", False) or
        is_local_tutor_endpoint(getattr(connection, "base_url", ""))))
