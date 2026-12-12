#!/usr/bin/env python3
"""Generate deterministic notices from the locked macOS production inputs.

Run with the production Python interpreter after npm ci and cargo metadata are
available. The resulting file is embedded in both the webview and app Resources.
"""
from __future__ import annotations

import argparse
from email.parser import Parser
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import shutil
import shlex
import subprocess
import sys
from urllib.parse import urlsplit

if __package__:
    from .license_gate import assert_permitted, load_allowlist
else:  # Called directly by the frozen-build interpreter.
    from license_gate import assert_permitted, load_allowlist

ROOT = Path(__file__).resolve().parents[1]
BUILD_ONLY_PYTHON = frozenset({'pyinstaller', 'pyinstaller-hooks-contrib'})


def _license_files(directory: Path) -> list[tuple[str, str]]:
    if not directory.is_dir():
        return []
    result = []
    for path in sorted(directory.iterdir(), key=lambda item: item.name.lower()):
        if path.is_file() and re.match(r"(?i)^(license|licence|copying|notice)([._-]|$)", path.name):
            result.append((path.name, path.read_text(encoding="utf-8", errors="replace").strip()))
    return result


def _section(kind: str, name: str, version: str, license_name: str, texts: list[tuple[str, str]]) -> str:
    heading = f"{kind}: {name} {version}\nLicense: {license_name or 'UNDECLARED'}"
    return heading + "\n" + "\n".join(f"\n--- {filename} ---\n{content}\n" for filename, content in texts)


def _python_licenses(info) -> list[str]:
    return [*info.get_all("License-Expression", []), *info.get_all("License", []),
            *(value.removeprefix("License :: ") for value in info.get_all("Classifier", [])
              if value.startswith("License :: "))]


def _python_license_texts(dist, declarations: list[str]) -> list[str]:
    if any(value and value.upper() not in {'UNKNOWN', 'UNDECLARED', 'UNLICENSED', 'NOASSERTION'}
           and not value.upper().startswith('SEE LICENSE IN ') for value in declarations):
        return []
    filenames = set(dist.metadata.get_all("License-File", []) or [])
    filenames.update(value[len("SEE LICENSE IN "):].strip() for value in declarations
                     if value.upper().startswith("SEE LICENSE IN "))
    return [read_python_license_file(dist, filename) for filename in sorted(filenames)]


def _locked_python_pins(lock: Path) -> list[tuple[str, str]]:
    # The npm-only CI quality job has no Python dependencies installed.
    from packaging.requirements import Requirement

    pins = []
    for line in lock.read_text().splitlines():
        if not line or line[0].isspace() or line.startswith('#'):
            continue
        requirement = Requirement(line.removesuffix('\\').strip())
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        specifiers = list(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != '==':
            raise RuntimeError(f'Python lock contains an unpinned requirement: {line}')
        pins.append((requirement.name, specifiers[0].version))
    return sorted(pins, key=lambda pair: pair[0].lower())


def python_notices(lock: Path, *, allowed=None, include_text: bool = True,
                   include_names: set[str] | None = None) -> list[str]:
    result = []
    for name, version in _locked_python_pins(lock):
        if include_names is not None and name.lower() not in include_names:
            continue
        dist = metadata.distribution(name)
        if dist.version != version:
            raise RuntimeError(f"Python lock mismatch: {name} {version} != {dist.version}")
        declarations = _python_licenses(dist.metadata)
        # These two tools execute while freezing the helper; they are not
        # runtime distributions. Frozen metadata is checked separately, so
        # accidentally bundling either still fails the release gate.
        if allowed is not None and name.lower().replace('_', '-') not in BUILD_ONLY_PYTHON:
            assert_permitted("python", name, version, declarations, allowed,
                             license_texts=_python_license_texts(dist, declarations))
        if not include_text:
            continue
        license_name = dist.metadata.get("License-Expression") or dist.metadata.get("License") or ", ".join(declarations)
        files = []
        for filename in sorted(set(dist.metadata.get_all("License-File", []) or [])):
            content = read_python_license_file(dist, filename)
            files.append((filename, content.strip()))
        result.append(_section("Python", name, version, license_name, files))
    return result


def read_python_license_file(dist: metadata.Distribution, filename: str) -> str:
    """Wheels may place declared license files at either dist-info root or licenses/."""
    for candidate in (filename, f"licenses/{filename}"):
        try:
            content = dist.read_text(candidate)
        except (FileNotFoundError, ValueError):
            content = None
        if content:
            return content
    raise RuntimeError(f"Declared Python license file missing: {dist.metadata['Name']} {filename}")


def ffmpeg_notice(helper: Path, *, source_version: str = '', source_archive: str = '',
                  source_url: str = '', source_sha256: str = '',
                  require_source_reference: bool = False, allow_gpl_distribution: bool = False) -> str:
    """Record build-interpreter PyAV metadata and frozen-helper libraries."""
    version_output = subprocess.check_output([sys.executable, '-m', 'av', '--version'], text=True).strip()
    raw_configuration = re.search(r'(?m)^library configuration: (.+)$', version_output)
    if raw_configuration:
        try:
            flags = shlex.split(raw_configuration.group(1))
        except ValueError as error:
            raise RuntimeError('PyAV reported malformed FFmpeg configure flags') from error
        flags = ['--prefix=<FFMPEG_INSTALL_PREFIX>' if flag.startswith('--prefix=') else flag for flag in flags]
        sanitized = shlex.join(flags)
        version_output = (version_output[:raw_configuration.start(1)] + sanitized
                          + version_output[raw_configuration.end(1):])
    pyav = re.search(r'(?m)^PyAV v([^\s]+)$', version_output)
    configuration = re.search(r'(?m)^library configuration: (.+)$', version_output)
    licenses = re.findall(r'(?m)^library license: (.+)$', version_output)
    if not pyav or not configuration or not licenses:
        raise RuntimeError('PyAV did not report its version, FFmpeg configuration and license')
    libraries = sorted(path.relative_to(helper).as_posix() for path in helper.rglob('*.dylib') if path.is_file())
    if not libraries or not any(Path(path).name.startswith('libav') for path in libraries):
        raise RuntimeError('Frozen helper has no FFmpeg shared libraries to inventory')
    section = ('FFMPEG / PYAV IN THE FROZEN HELPER\n'
               + version_output + '\n'
               + f'Frozen helper shared libraries ({len(libraries)}; includes FFmpeg, PyAV and codec dependencies):\n'
               + '\n'.join(libraries))
    normalized = [license_name.upper() for license_name in licenses]
    if any(not name.startswith(('GPL', 'LGPL', 'NONFREE')) for name in normalized):
        raise RuntimeError(f'Unsupported FFmpeg license report: {licenses}')
    configure_flags = configuration.group(1)
    restricted = (any(not name.startswith('LGPL') for name in normalized)
                  or '--enable-nonfree' in configure_flags
                  or any(flag in configure_flags for flag in ('--enable-libx264', '--enable-libx265'))
                  or any(Path(path).name.startswith(('libx264', 'libx265')) for path in libraries))
    if require_source_reference and restricted and not allow_gpl_distribution:
        raise RuntimeError('GPL/nonfree FFmpeg or x264/x265 is not allowed in a release build; '
                           'replace it with an LGPL-only build or use --allow-gpl-ffmpeg-distribution after owner review')
    if source_archive:
        archive = Path(source_archive)
        if not archive.is_file():
            raise RuntimeError(f'FFmpeg corresponding-source archive is missing: {archive}')
        with archive.open('rb') as stream:
            actual_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
        if source_sha256 and source_sha256.lower() != actual_sha256:
            raise RuntimeError('FFmpeg corresponding-source archive SHA-256 mismatch')
        source_sha256 = actual_sha256
    if source_sha256 and not re.fullmatch(r'[0-9a-fA-F]{64}', source_sha256):
        raise RuntimeError('FFmpeg corresponding-source SHA-256 must be 64 hex characters')
    if source_url and (urlsplit(source_url).scheme not in {'http', 'https'} or not urlsplit(source_url).hostname):
        raise RuntimeError('FFmpeg corresponding-source URL must be an absolute hosted HTTP(S) URL')
    if require_source_reference and (not source_version or not source_url or not source_sha256):
        raise RuntimeError('FFmpeg release requires a source version, hosted URL and SHA-256')
    section += ('\n\nFFmpeg/PyAV corresponding-source reference:\n'
                + f'PyAV version: {pyav.group(1)}\n'
                + f'FFmpeg source version: {source_version or "SOURCE_VERSION_REQUIRED"}\n'
                + f'Corresponding-source hosted URL: {source_url or "SOURCE_URL_REQUIRED"}\n'
                + f'Corresponding-source SHA-256: {source_sha256 or "SOURCE_SHA256_REQUIRED"}\n'
                + f'FFmpeg configure flags: {configure_flags}')
    if restricted:
        section += ('\n\nPUBLIC DISTRIBUTION HOLD: This frozen build contains GPL/nonfree FFmpeg or x264/x265. '
                    'Owner review of compatibility and complete corresponding source is required.')
    license_files = ['GPL-3.0.txt'] if any(name.startswith('GPL') for name in normalized) else []
    lgpl_licenses = [name for name in licenses if name.upper().startswith('LGPL')]
    if lgpl_licenses:
        versions = [re.search(r'\b(2\.1|3(?:\.0)?)\b', license_name) for license_name in lgpl_licenses]
        if any(version is None for version in versions):
            raise RuntimeError(f'Unsupported FFmpeg LGPL license report: {licenses}')
        license_files.extend(['GPL-3.0.txt', 'LGPL-3.0.txt'] if any(version.group(1) != '2.1' for version in versions)
                             else ['LGPL-2.1.txt'])
    for filename in dict.fromkeys(license_files):
        section += f'\n\n--- {filename} ---\n' + (ROOT / 'packaging/licenses' / filename).read_text().strip()
    return section


def cpython_notice() -> str:
    license_path = Path(sys.base_prefix) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'LICENSE.txt'
    if not license_path.is_file():
        raise RuntimeError(f'Bundled CPython license missing: {license_path}')
    return _section('Runtime', 'CPython', '.'.join(map(str, sys.version_info[:3])),
                    'Python Software Foundation License', [('LICENSE.txt', license_path.read_text())])


def frozen_inventory(helper: Path, *, allowed=None) -> str:
    resources = helper / 'Contents/Resources'
    if not resources.is_dir():
        raise RuntimeError(f'Frozen helper resources missing: {resources}')
    metadata_dirs = sorted(path.relative_to(resources).as_posix() for path in resources.rglob('*.dist-info')
                           if path.is_dir())
    metadata_dirs += sorted(path.relative_to(resources).as_posix() for path in resources.rglob('*.egg-info')
                            if path.is_dir())
    if allowed is not None:
        for relative in metadata_dirs:
            directory = resources / relative
            path = directory / ('PKG-INFO' if relative.endswith('.egg-info') else 'METADATA')
            if not path.is_file():
                raise RuntimeError(f'Frozen Python distribution metadata is missing: {path}')
            info = Parser().parsestr(path.read_text(encoding='utf-8', errors='replace'))
            name, version = info.get('Name'), info.get('Version')
            if not name or not version:
                raise RuntimeError(f'Frozen Python distribution metadata is incomplete: {path}')
            declarations = _python_licenses(info)
            files = set(info.get_all('License-File', []) or [])
            files.update(value[len('SEE LICENSE IN '):].strip() for value in declarations
                         if value.upper().startswith('SEE LICENSE IN '))
            texts = []
            if not any(value and value.upper() not in {'UNKNOWN', 'UNDECLARED', 'UNLICENSED', 'NOASSERTION'}
                       and not value.upper().startswith('SEE LICENSE IN ') for value in declarations):
                for filename in sorted(files):
                    for candidate in (directory / filename, directory / 'licenses' / filename):
                        if candidate.is_file():
                            texts.append(candidate.read_text(encoding='utf-8', errors='replace'))
                            break
                    else:
                        raise RuntimeError(f'Frozen Python license file is missing: {directory / filename}')
            assert_permitted('python', name, version, declarations, allowed, license_texts=texts)
    native = sorted(path.relative_to(helper).as_posix() for path in helper.rglob('*')
                    if path.is_file() and (path.suffix in {'.dylib', '.so'} or path.name == 'vostavo-backend'))
    if not native or not metadata_dirs:
        raise RuntimeError('Frozen helper inventory is incomplete')
    return ('FROZEN PYINSTALLER HELPER INVENTORY\n'
            + f'Metadata directories ({len(metadata_dirs)}):\n' + '\n'.join(metadata_dirs)
            + f'\nNative files ({len(native)}):\n' + '\n'.join(native))


def npm_notices(lock: Path, node_modules: Path, *, allowed=None, include_text: bool = True) -> list[str]:
    packages = json.loads(lock.read_text())["packages"]
    pending = [("", name, field) for field in ("dependencies", "optionalDependencies")
               for name in packages[""].get(field, {})]
    seen = set()
    result = []
    while pending:
        parent, name, field = pending.pop()
        try:
            key = resolve_npm_dependency(packages, parent, name)
        except RuntimeError:
            if field in {"optionalDependencies", "peerDependencies"}:
                continue
            raise
        package = packages[key]
        installed = node_modules / key.removeprefix("node_modules/")
        if not installed.is_dir():
            if field in {'optionalDependencies', 'peerDependencies'} and package.get('optional'):
                continue
            raise RuntimeError(f'npm runtime package missing from node_modules: {key}')
        if key in seen:
            continue
        seen.add(key)
        manifest = json.loads((installed / "package.json").read_text())
        if manifest.get("version") != package["version"]:
            raise RuntimeError(f"npm lock mismatch: {name}")
        license_name = str(manifest.get("license", ""))
        if allowed is not None:
            texts = [content for _, content in _license_files(installed)]
            if license_name.upper().startswith('SEE LICENSE IN '):
                filename = license_name[len('SEE LICENSE IN '):].strip()
                relative = Path(filename)
                if relative.is_absolute() or '..' in relative.parts:
                    raise RuntimeError(f'Invalid npm licence-file path: {filename}')
                declared_file = installed / relative
                if not declared_file.is_file():
                    raise RuntimeError(f'npm licence file is missing: {declared_file}')
                texts.append(declared_file.read_text(encoding='utf-8', errors='replace'))
            assert_permitted("npm", name, package["version"], [license_name], allowed, license_texts=texts)
        pending.extend((key, dependency, field) for field in ("dependencies", "optionalDependencies",
                                                               "peerDependencies", "bundledDependencies",
                                                               "bundleDependencies")
                       for dependency in (package.get(field, {}) if isinstance(package.get(field, {}), dict)
                                          else package.get(field, [])))
        if include_text:
            result.append(_section("npm runtime", name, package["version"], license_name, _license_files(installed)))
    return sorted(result)


def resolve_npm_dependency(packages: dict, parent: str, name: str) -> str:
    """Follow Node's installed-package ancestor lookup recorded in package-lock."""
    current = parent
    while True:
        candidate = f"{current}/node_modules/{name}" if current else f"node_modules/{name}"
        if candidate in packages:
            return candidate
        if not current:
            break
        current = current.rsplit("/node_modules/", 1)[0] if "/node_modules/" in current else ""
    raise RuntimeError(f"npm runtime package missing from lock: {name} (required by {parent or 'root'})")


def rust_notices(manifest: Path, *, allowed=None, include_text: bool = True) -> list[str]:
    cargo = shutil.which('cargo') or str(Path.home() / '.cargo/bin/cargo')
    data = json.loads(subprocess.check_output([
        cargo, "metadata", "--locked", "--format-version", "1", "--manifest-path", str(manifest)
    ], text=True))
    # Cargo metadata resolves the locked cross-platform dependency graph. Include
    # every registry crate, even when target selection removes it from this DMG.
    result = []
    for package in data["packages"]:
        if not (package.get("source") or "").startswith("registry+"):
            continue
        license_name = package.get("license") or ""
        if allowed is not None:
            texts = []
            if package.get("license_file"):
                license_file = Path(package["manifest_path"]).parent / package["license_file"]
                if not license_file.is_file():
                    raise RuntimeError(f'Rust license file is missing: {license_file}')
                texts.append(license_file.read_text(encoding='utf-8', errors='replace'))
            assert_permitted("rust", package["name"], package["version"], [license_name], allowed,
                             license_texts=texts)
        if not include_text:
            continue
        directory = Path(package["manifest_path"]).parent
        result.append(_section("Rust crate", package["name"], package["version"], license_name, _license_files(directory)))
    return sorted(result)


def generate(lock: Path, npm_lock: Path, node_modules: Path, cargo_manifest: Path, helper: Path,
             *, ffmpeg_source_version: str = '', ffmpeg_source_archive: str = '',
             ffmpeg_source_url: str = '', ffmpeg_source_sha256: str = '',
             require_ffmpeg_source_reference: bool = False,
             allow_gpl_ffmpeg_distribution: bool = False,
             require_license_clearance: bool = False) -> str:
    allowed = load_allowlist() if require_license_clearance else None
    sections = [
        "VOSTAVO THIRD-PARTY NOTICES\nGenerated from the pinned macOS production Python lock, npm runtime graph, and Cargo.lock resolution.\n"
        "The Rust graph includes crates for other target platforms as a conservative superset.\n"
        "Whisper model weights are downloaded separately into the user's cache and are not in Vostavo.app.\n"
        "Check the model repository license before redistribution.\n"
        "Vostavo's own code is proprietary. All rights reserved. Copyright © 2026 Vostavo.\n",
        "GPL/AGPL declarations are checked against the owner allow-list.\n",
        cpython_notice(),
        ffmpeg_notice(helper, source_version=ffmpeg_source_version, source_archive=ffmpeg_source_archive,
                      source_url=ffmpeg_source_url, source_sha256=ffmpeg_source_sha256,
                      require_source_reference=require_ffmpeg_source_reference,
                      allow_gpl_distribution=allow_gpl_ffmpeg_distribution),
        frozen_inventory(helper, allowed=allowed),
        *python_notices(lock, allowed=allowed),
        *npm_notices(npm_lock, node_modules, allowed=allowed),
        *rust_notices(cargo_manifest, allowed=allowed),
    ]
    return "\n\n".join(sections) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--helper", type=Path)
    parser.add_argument("--check-licenses", action="store_true", help="Check installed packages against locked inputs without generating notices.")
    parser.add_argument("--component", choices=("python", "npm", "rust"), action="append",
                        help="Component to check; repeat as needed (default: all).")
    parser.add_argument("--python-lock", type=Path, default=ROOT / "packaging/requirements-macos-arm64.txt")
    parser.add_argument("--require-license-clearance", action="store_true")
    parser.add_argument("--ffmpeg-source-version", default='')
    parser.add_argument("--ffmpeg-source-archive", default='')
    parser.add_argument("--ffmpeg-source-url", default='')
    parser.add_argument("--ffmpeg-source-sha256", default='')
    parser.add_argument("--require-ffmpeg-source-reference", action='store_true')
    parser.add_argument("--allow-gpl-ffmpeg-distribution", action='store_true')
    args = parser.parse_args()
    if args.check_licenses:
        allowed = load_allowlist()
        components = set(args.component or ("python", "npm", "rust"))
        if "python" in components:
            production_lock = ROOT / "packaging/requirements-macos-arm64.txt"
            runtime_names = ({name.lower() for name, _ in _locked_python_pins(production_lock)}
                             if args.python_lock.resolve() != production_lock.resolve() else None)
            python_notices(args.python_lock, allowed=allowed, include_text=False,
                           include_names=runtime_names)
        if "npm" in components:
            npm_notices(ROOT / "frontend/package-lock.json", ROOT / "frontend/node_modules",
                        allowed=allowed, include_text=False)
        if "rust" in components:
            rust_notices(ROOT / "frontend/src-tauri/Cargo.toml", allowed=allowed, include_text=False)
        print("Locked GPL/AGPL licence check passed: " + ", ".join(sorted(components)))
        return
    if args.output is None or args.helper is None:
        parser.error("--output and --helper are required to generate notices")
    result = generate(ROOT / "packaging/requirements-macos-arm64.txt", ROOT / "frontend/package-lock.json",
                      ROOT / "frontend/node_modules", ROOT / "frontend/src-tauri/Cargo.toml", args.helper,
                      ffmpeg_source_version=args.ffmpeg_source_version,
                      ffmpeg_source_archive=args.ffmpeg_source_archive,
                      ffmpeg_source_url=args.ffmpeg_source_url,
                      ffmpeg_source_sha256=args.ffmpeg_source_sha256,
                      require_ffmpeg_source_reference=args.require_ffmpeg_source_reference,
                      allow_gpl_ffmpeg_distribution=args.allow_gpl_ffmpeg_distribution,
                      require_license_clearance=args.require_license_clearance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result)


if __name__ == "__main__":
    main()
