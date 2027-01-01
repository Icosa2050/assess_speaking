"""The test runner must not write credentials to the operating-system keychain."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import keyring

from scripts.journey_keyring import MemoryKeyring


def test_pytest_forces_an_in_memory_keyring(monkeypatch):
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.macOS.Keyring")
    assert isinstance(keyring.get_keyring(), MemoryKeyring)
    assert os.environ["PYTHON_KEYRING_BACKEND"] == "keyring.backends.macOS.Keyring"


def test_single_backend_api_test_never_writes_to_developer_home():
    with tempfile.TemporaryDirectory(prefix="vostavo-isolation-probe-") as temp:
        root = Path(temp)
        home = root / "invented-home"
        home.mkdir()
        requested_data = root / "requested-data"
        requested_cache = root / "requested-cache"
        env = dict(os.environ, HOME=str(home), VOSTAVO_HOME=str(requested_data),
                   VOSTAVO_CACHE_HOME=str(requested_cache),
                   SPEAKING_STUDIO_HOME=str(root / "legacy-data"),
                   SPEAKING_STUDIO_CACHE_HOME=str(root / "legacy-cache"))
        result = subprocess.run([sys.executable, "-m", "pytest", "-q",
            "tests/test_app_backend_api.py::BackendApiTests::test_runtime_test_connection_and_whisper_endpoints_return_local_runtime_payloads"],
            cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        for path in (home / "Library" / "Application Support", home / "Library" / "Caches",
                     requested_data, requested_cache, root / "legacy-data", root / "legacy-cache"):
            assert not path.exists(), f"Test wrote outside its isolated pytest home: {path}"
