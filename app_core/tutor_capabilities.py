"""Release capabilities for optional Tutor routes."""
from __future__ import annotations

import json
import os
from pathlib import Path


_CAPABILITIES = json.loads(Path(__file__).with_name("tutor_capabilities.json").read_text(encoding="utf-8"))


def local_tutor_enabled() -> bool:
    """The local Tutor is available only in explicitly opted-in development runs."""
    return _CAPABILITIES["local_tutor"] is True or os.environ.get("VOSTAVO_DEV_LOCAL_TUTOR") == "1"
