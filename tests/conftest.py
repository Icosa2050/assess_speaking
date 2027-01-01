from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Force every test and its child processes away from the developer's data and
# cache, even when a test constructs a backend without explicit paths.
_test_homes = tempfile.TemporaryDirectory(prefix="vostavo-pytest-")
os.environ["VOSTAVO_HOME"] = str(Path(_test_homes.name) / "data")
os.environ["VOSTAVO_CACHE_HOME"] = str(Path(_test_homes.name) / "cache")
os.environ.pop("SPEAKING_STUDIO_HOME", None)
os.environ.pop("SPEAKING_STUDIO_CACHE_HOME", None)

# Tests must never use the developer's operating-system credential store.
os.environ["PYTHON_KEYRING_BACKEND"] = "scripts.journey_keyring.MemoryKeyring"
import keyring  # noqa: E402
from scripts.journey_keyring import MemoryKeyring  # noqa: E402

keyring.set_keyring(MemoryKeyring())
