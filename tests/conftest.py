from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Tests must never use the developer's operating-system credential store.
os.environ["PYTHON_KEYRING_BACKEND"] = "scripts.journey_keyring.MemoryKeyring"
import keyring  # noqa: E402
from scripts.journey_keyring import MemoryKeyring  # noqa: E402

keyring.set_keyring(MemoryKeyring())
