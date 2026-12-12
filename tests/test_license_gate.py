"""The release licence gate must inspect each bundled ecosystem."""

from email.parser import Parser
import json
from pathlib import Path

import pytest

from scripts import generate_third_party_notices as notices
from scripts import license_gate


@pytest.mark.parametrize("declaration, restricted", [
    ("GPL-3.0-only", True), ("AGPL-3.0-or-later", True),
    ("GNU General Public License v3", True),
    ("GNU Affero General Public License v3", True),
    ("MIT OR GPL-2.0-only", True),
    ("LGPL-2.1-or-later", False),
    ("GNU Lesser General Public License v3", False),
    ("GNU Library General Public License v2", False),
    ("Lesser GPL v2.1", False),
    ("MIT", False),
])
def test_restricted_declarations(declaration: str, restricted: bool) -> None:
    assert license_gate.is_gpl_or_agpl(declaration) is restricted


def test_allowlist_requires_exact_declaration_and_justification(tmp_path: Path) -> None:
    path = tmp_path / "allowlist.json"
    record = {"ecosystem": "python", "name": "example", "version": "1.0",
              "license": "GPL-3.0-only", "justification": "Owner-approved exception for this exact wheel."}
    path.write_text(json.dumps({"exceptions": [record]}))
    allowed = license_gate.load_allowlist(path)
    license_gate.assert_permitted("python", "Example", "1.0", ["GPL-3.0-only"], allowed)
    with pytest.raises(RuntimeError, match="GPL/AGPL"):
        license_gate.assert_permitted("python", "example", "1.1", ["GPL-3.0-only"], allowed)
    with pytest.raises(RuntimeError, match="GPL/AGPL"):
        license_gate.assert_permitted("python", "example", "1.0", ["AGPL-3.0-only"], allowed)
    record["justification"] = ""
    path.write_text(json.dumps({"exceptions": [record]}))
    with pytest.raises(RuntimeError, match="Invalid GPL licence allow-list entry"):
        license_gate.load_allowlist(path)


def test_python_gate_checks_all_metadata_declarations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "requirements.txt"
    lock.write_text("example==1.0 \\\n    --hash=sha256:" + "a" * 64 + "\n")
    info = Parser().parsestr("Name: example\nVersion: 1.0\nLicense-Expression: MIT\n"
                             "Classifier: License :: OSI Approved :: GNU General Public License v3\n")

    class FakeDistribution:
        version = "1.0"
        metadata = info

    monkeypatch.setattr(notices.metadata, "distribution", lambda _name: FakeDistribution())
    with pytest.raises(RuntimeError, match="python example 1.0"):
        notices.python_notices(lock, allowed=set(), include_text=False)


def test_python_lock_parser_skips_uninstalled_platform_markers(tmp_path: Path) -> None:
    lock = tmp_path / "requirements.txt"
    lock.write_text('windows-only==1.0 ; sys_platform == "win32" \\\n    --hash=sha256:' + 'a' * 64 + '\n'
                    'example==1.0 \\\n    --hash=sha256:' + 'b' * 64 + '\n')
    assert notices._locked_python_pins(lock) == [('example', '1.0')]


def test_python_ci_gate_excludes_test_only_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / 'requirements.txt'
    lock.write_text('runtime==1.0 \\\n    --hash=sha256:' + 'a' * 64 + '\n'
                    'test-only==1.0 \\\n    --hash=sha256:' + 'b' * 64 + '\n')
    runtime = Parser().parsestr('Name: runtime\nVersion: 1.0\nLicense-Expression: MIT\n')

    class FakeDistribution:
        version = '1.0'
        metadata = runtime

    def installed(name):
        assert name == 'runtime'
        return FakeDistribution()

    monkeypatch.setattr(notices.metadata, 'distribution', installed)
    assert notices.python_notices(lock, allowed=set(), include_text=False, include_names={'runtime'}) == []


def test_python_build_tools_are_excluded_only_from_lock_check(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "requirements.txt"
    lock.write_text("pyinstaller==1.0 \\\n    --hash=sha256:" + "a" * 64 + "\n")
    info = Parser().parsestr("Name: pyinstaller\nVersion: 1.0\nLicense-Expression: GPL-2.0-only\n")

    class FakeDistribution:
        version = "1.0"
        metadata = info

    monkeypatch.setattr(notices.metadata, "distribution", lambda _name: FakeDistribution())
    assert notices.python_notices(lock, allowed=set(), include_text=False) == []


def test_npm_gate_checks_locked_runtime_graph(tmp_path: Path) -> None:
    modules = tmp_path / "node_modules"
    for name, declaration in (("runtime", "AGPL-3.0-only"), ("dev-only", "GPL-3.0-only")):
        directory = modules / name
        directory.mkdir(parents=True)
        (directory / "package.json").write_text(json.dumps({"version": "1.0", "license": declaration}))
    lock = tmp_path / "package-lock.json"
    lock.write_text(json.dumps({"packages": {"": {"dependencies": {"runtime": "1.0"}},
                                             "node_modules/runtime": {"version": "1.0"},
                                             "node_modules/dev-only": {"version": "1.0"}}}))
    with pytest.raises(RuntimeError, match="npm runtime 1.0"):
        notices.npm_notices(lock, modules, allowed=set(), include_text=False)
    allowed = {("npm", "runtime", "1.0", "AGPL-3.0-only")}
    assert notices.npm_notices(lock, modules, allowed=allowed, include_text=False) == []


def test_rust_gate_checks_locked_registry_crates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "Cargo.toml"
    manifest.write_text("[package]\nname='test'\nversion='1.0'\n")
    packages = [{"name": "crate", "version": "2.0", "license": "MIT OR GPL-3.0-only",
                 "source": "registry+https://example.test", "manifest_path": str(manifest)},
                {"name": "local", "version": "1.0", "license": "GPL-3.0-only",
                 "source": None, "manifest_path": str(manifest)}]
    monkeypatch.setattr(notices.subprocess, "check_output", lambda *_args, **_kwargs: json.dumps({"packages": packages}))
    with pytest.raises(RuntimeError, match="rust crate 2.0"):
        notices.rust_notices(manifest, allowed=set(), include_text=False)


@pytest.mark.parametrize("name", ["unexpected", "pyinstaller", "pyinstaller-hooks-contrib"])
def test_frozen_metadata_gate_catches_extra_distribution(tmp_path: Path, name: str) -> None:
    helper = tmp_path / "VostavoBackend.app"
    resources = helper / "Contents/Resources"
    metadata_dir = resources / f"{name}-1.0.dist-info"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\nLicense-Expression: GPL-3.0-only\n")
    (resources / "backend.so").write_bytes(b"native fixture")
    with pytest.raises(RuntimeError, match=f"python {name} 1.0"):
        notices.frozen_inventory(helper, allowed=set())
    (metadata_dir / "METADATA").unlink()
    with pytest.raises(RuntimeError, match="metadata is missing"):
        notices.frozen_inventory(helper, allowed=set())
