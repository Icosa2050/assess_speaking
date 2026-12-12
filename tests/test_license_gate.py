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


def test_python_license_file_only_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "requirements.txt"
    lock.write_text("example==1.0 \\\n    --hash=sha256:" + "a" * 64 + "\n")
    info = Parser().parsestr("Name: example\nVersion: 1.0\nLicense: UNKNOWN\nLicense-File: COPYING\n")

    class FakeDistribution:
        version = "1.0"
        metadata = info

        def read_text(self, filename: str) -> str | None:
            return "GNU GENERAL PUBLIC LICENSE\nVersion 3" if filename == "COPYING" else None

    monkeypatch.setattr(notices.metadata, "distribution", lambda _name: FakeDistribution())
    with pytest.raises(RuntimeError, match="python example 1.0"):
        notices.python_notices(lock, allowed=set(), include_text=False)


def test_npm_see_license_in_file_is_checked(tmp_path: Path) -> None:
    modules = tmp_path / "node_modules"
    directory = modules / "example"
    directory.mkdir(parents=True)
    (directory / "package.json").write_text(json.dumps({"version": "1.0", "license": "SEE LICENSE IN LICENSE"}))
    (directory / "LICENSE").write_text("GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3")
    lock = tmp_path / "package-lock.json"
    lock.write_text(json.dumps({"packages": {
        "": {"dependencies": {"example": "1.0"}}, "node_modules/example": {"version": "1.0"}
    }}))
    with pytest.raises(RuntimeError, match="npm example 1.0"):
        notices.npm_notices(lock, modules, allowed=set(), include_text=False)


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
    packages = [{"name": "crate", "version": "2.0", "license": "MIT AND GPL-3.0-only",
                 "source": "registry+https://example.test", "manifest_path": str(manifest)},
                {"name": "local", "version": "1.0", "license": "GPL-3.0-only",
                 "source": None, "manifest_path": str(manifest)}]
    monkeypatch.setattr(notices.subprocess, "check_output", lambda *_args, **_kwargs: json.dumps({"packages": packages}))
    with pytest.raises(RuntimeError, match="rust crate 2.0"):
        notices.rust_notices(manifest, allowed=set(), include_text=False)


@pytest.mark.parametrize("declaration", [
    "GPL/MIT", "GPL+", "GPL, MIT", "GPL; MIT", "UNKNOWN", "UNDECLARED",
    "SEE LICENSE IN LICENSE", "UNLICENSED", "MadeUp-1.0", "MIT AND GPL-3.0-only",
])
def test_licence_gate_fails_closed(declaration: str) -> None:
    with pytest.raises(RuntimeError, match="unverified licence"):
        license_gate.assert_permitted("npm", "example", "1.0", [declaration], set())


def test_licence_gate_rejects_missing_metadata_and_reads_license_files() -> None:
    with pytest.raises(RuntimeError, match="UNDECLARED"):
        license_gate.assert_permitted("python", "example", "1.0", [], set())
    with pytest.raises(RuntimeError, match="GPL-UNVERIFIED"):
        license_gate.assert_permitted("python", "example", "1.0", [],
                                      set(), license_texts=["GNU GENERAL PUBLIC LICENSE\nVersion 3"])
    license_gate.assert_permitted("python", "example", "1.0", ["UNKNOWN"],
                                  set(), license_texts=["MIT License\nCopyright"])


@pytest.mark.parametrize("declaration, permitted", [
    ("MIT OR GPL-3.0-only", True),
    ("MIT AND Apache-2.0", True),
    ("(MIT OR GPL-3.0-only) AND Apache-2.0", True),
    ("MIT AND GPL-3.0-only", False),
    ("GPL-3.0-only OR AGPL-3.0-only", False),
    ("MIT OR MadeUp-1.0", True),
    ("Apache-2.0 WITH LLVM-exception", True),
    ("Apache-2.0 WITH MadeUp-exception", False),
    ("LGPL-2.0-only", True),
    ("GNU Lesser General Public License v3", True),
])
def test_spdx_expression_policy(declaration: str, permitted: bool) -> None:
    if permitted:
        license_gate.assert_permitted("rust", "example", "1.0", [declaration], set())
    else:
        with pytest.raises(RuntimeError):
            license_gate.assert_permitted("rust", "example", "1.0", [declaration], set())


def test_trove_classifier_can_supply_unknown_python_license() -> None:
    license_gate.assert_permitted("python", "example", "1.0",
                                  ["UNKNOWN", "OSI Approved :: MIT License"], set())


def test_npm_optional_runtime_dependency_is_checked(tmp_path: Path) -> None:
    modules = tmp_path / "node_modules"
    for name, declaration in (("runtime", "MIT"), ("optional", "AGPL-3.0-only")):
        directory = modules / name
        directory.mkdir(parents=True)
        (directory / "package.json").write_text(json.dumps({"version": "1.0", "license": declaration}))
    lock = tmp_path / "package-lock.json"
    lock.write_text(json.dumps({"packages": {
        "": {"dependencies": {"runtime": "1.0"}},
        "node_modules/runtime": {"version": "1.0", "optionalDependencies": {"optional": "1.0"}},
        "node_modules/optional": {"version": "1.0", "optional": True},
    }}))
    with pytest.raises(RuntimeError, match="npm optional 1.0"):
        notices.npm_notices(lock, modules, allowed=set(), include_text=False)


def test_rust_license_file_only_is_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "Cargo.toml"
    manifest.write_text("[package]\nname='test'\nversion='1.0'\n")
    (tmp_path / "COPYING").write_text("GNU GENERAL PUBLIC LICENSE\nVersion 3")
    packages = [{"name": "crate", "version": "2.0", "license": None, "license_file": "COPYING",
                 "source": "registry+https://example.test", "manifest_path": str(manifest)}]
    monkeypatch.setattr(notices.subprocess, "check_output",
                        lambda *_args, **_kwargs: json.dumps({"packages": packages}))
    with pytest.raises(RuntimeError, match="rust crate 2.0"):
        notices.rust_notices(manifest, allowed=set(), include_text=False)


def test_frozen_analysis_rejects_metadata_less_third_party_module() -> None:
    source = "/opt/python/lib/site-packages/surprise/module.py"
    with pytest.raises(RuntimeError, match="no distribution metadata"):
        license_gate.bundled_distribution_names([("surprise.module", source, "PYMODULE")], package_map={})
    assert license_gate.bundled_distribution_names(
        [("surprise.module", source, "PYMODULE")], package_map={"surprise": ["Surprise_Package"]}
    ) == {"surprise-package"}
    assert license_gate.bundled_distribution_names(
        [("jaraco.classes", "/opt/python/lib/site-packages/jaraco/classes.py", "PYMODULE")],
        package_map={"jaraco": ["jaraco.classes"]}
    ) == {"jaraco-classes"}
    assert license_gate.bundled_distribution_names(
        [("_pyi_rth_utils.tempfile", "/opt/python/lib/site-packages/PyInstaller/fake-modules/_pyi_rth_utils/tempfile.py",
          "PYMODULE")], package_map={"PyInstaller": ["pyinstaller"]}
    ) == set()


def test_frozen_egg_info_metadata_is_checked(tmp_path: Path) -> None:
    helper = tmp_path / "VostavoBackend.app"
    resources = helper / "Contents/Resources"
    directory = resources / "example.egg-info"
    directory.mkdir(parents=True)
    (directory / "PKG-INFO").write_text(
        "Name: example\nVersion: 1.0\nLicense: GPL-3.0-only\n"
    )
    (resources / "backend.so").write_bytes(b"fixture")
    with pytest.raises(RuntimeError, match="python example 1.0"):
        notices.frozen_inventory(helper, allowed=set())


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
