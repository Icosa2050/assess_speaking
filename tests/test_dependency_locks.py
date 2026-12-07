"""CI must test the dependency versions that ship in the macOS DMG."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_LOCK = ROOT / "packaging/requirements-macos-arm64.txt"
CI_TEST_LOCK = ROOT / "packaging/requirements-ci-test.txt"
PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)")


def _requirement_blocks(path: Path) -> list[str]:
    """Return each requirement with its continuation lines joined."""
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    return [line for line in text.splitlines() if line and not line.lstrip().startswith("#")]


def _pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for block in _requirement_blocks(path):
        match = PIN.match(block)
        assert match, f"{path.name}: unpinned requirement {block[:80]!r}"
        pins[re.sub(r"[-_.]+", "-", match.group(1)).lower()] = match.group(2)
    return pins


def test_ci_test_lock_pins_every_production_package_to_the_same_version():
    production = _pins(PRODUCTION_LOCK)
    ci_test = _pins(CI_TEST_LOCK)
    missing = sorted(set(production) - set(ci_test))
    drifted = {name: (version, ci_test[name]) for name, version in production.items()
               if name in ci_test and ci_test[name] != version}
    assert not missing, f"CI test lock lacks production packages: {missing}"
    assert not drifted, f"CI test lock drifts from the DMG lock (production, ci): {drifted}"


def test_every_ci_test_lock_requirement_is_hashed():
    unhashed = [block.split()[0] for block in _requirement_blocks(CI_TEST_LOCK)
                if "--hash=sha256:" not in block]
    assert not unhashed, f"CI test lock entries without hashes: {unhashed}"
