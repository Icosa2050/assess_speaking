"""The test runner must not write credentials to the operating-system keychain."""

import os

import keyring

from scripts.journey_keyring import MemoryKeyring


def test_pytest_forces_an_in_memory_keyring(monkeypatch):
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.macOS.Keyring")
    assert isinstance(keyring.get_keyring(), MemoryKeyring)
    assert os.environ["PYTHON_KEYRING_BACKEND"] == "keyring.backends.macOS.Keyring"
