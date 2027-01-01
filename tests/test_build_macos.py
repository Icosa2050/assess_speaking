import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import zlib
import pytest

from scripts import build_macos
from scripts import create_dmg


TEST_IDENTITY = 'Developer ID Application: Test Team (ABCDEFGHIJ)'
TEST_MODEL = 'vendor/model:free'


def _main_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    root = tmp_path / 'repo'
    build = tmp_path / 'build'
    (root / 'app_core').mkdir(parents=True)
    (root / 'app_core/free_tutor_models.json').write_text(json.dumps({
        'default': TEST_MODEL, 'allowed': [TEST_MODEL], 'gate_passed': [],
    }))
    (root / 'app_core/tutor_capabilities.json').write_text('{"local_tutor": false}')
    tauri = root / 'frontend/src-tauri'
    tauri.mkdir(parents=True)
    (tauri / 'tauri.conf.json').write_text(json.dumps({
        'version': '0.1.0', 'identifier': 'com.vostavo.desktop',
        'bundle': {'copyright': build_macos.COPYRIGHT,
                   'macOS': {'minimumSystemVersion': build_macos.MINIMUM_MACOS}},
    }))
    (tauri / 'Cargo.toml').write_text('[package]\nversion = "0.1.0"\n')
    (root / 'packaging').mkdir()
    (root / 'packaging/requirements-macos-arm64.txt').write_text('locked requirements')
    monkeypatch.setattr(build_macos, 'ROOT', root)
    monkeypatch.setattr(build_macos, 'BUILD', build)
    monkeypatch.setattr(build_macos.sys, 'platform', 'darwin')
    monkeypatch.setattr(build_macos.platform, 'machine', lambda: 'arm64')
    monkeypatch.delenv(build_macos.PROFILE_ENV, raising=False)
    monkeypatch.delenv('VITE_DEV_LOCAL_TUTOR', raising=False)
    monkeypatch.delenv('VOSTAVO_DEV_LOCAL_TUTOR', raising=False)

    def fake_output(command):
        if command[0] == 'security':
            return f'  1) {"A" * 40} "{TEST_IDENTITY}"'
        if '-c' in command and 'platform.python_version' in command[command.index('-c') + 1]:
            return build_macos.PYTHON_VERSION + ' arm64'
        if command[0] == 'git':
            return 'abcdef123456'
        return 'mock-version'

    monkeypatch.setattr(build_macos, 'output', fake_output)
    return root, build, root / 'app_core/free_tutor_models.json'


def _mock_completed_build(root: Path, build: Path, monkeypatch: pytest.MonkeyPatch):
    python = build / 'venv/bin/python'
    python.parent.mkdir(parents=True)
    python.write_bytes(b'python')
    wheels = build / 'lgpl-pyav/wheels'
    wheels.mkdir(parents=True)
    (wheels / 'av-14.2.0-mock.whl').write_bytes(b'wheel')
    helper = build / 'dist/VostavoBackend.app/Contents'
    (helper / 'MacOS').mkdir(parents=True)
    (helper / 'Info.plist').write_bytes(plistlib.dumps({'CFBundleShortVersionString': '0.1.0'}))
    (helper / 'MacOS/vostavo-backend').write_bytes(b'helper')
    desktop = root / 'frontend/src-tauri/target/release/vostavo-desktop'
    desktop.parent.mkdir(parents=True)
    desktop.write_bytes(b'desktop')
    icon = root / 'frontend/src-tauri/icons/icon.png'
    icon.parent.mkdir()
    icon.write_bytes(b'icon')
    (root / 'frontend/public').mkdir()
    commands = []
    marker_at_sign = []

    def fake_run(args, **_kwargs):
        commands.append([str(arg) for arg in args])
        name = Path(args[0]).name
        if name == 'ditto' and len(args) == 3:
            shutil.copytree(args[1], args[2])
        elif name == 'package_lgpl_sources.sh':
            Path(args[2]).write_bytes(b'source archive')
        elif len(args) > 1 and Path(args[1]).name == 'generate_third_party_notices.py':
            Path(args[args.index('--output') + 1]).write_text('notices')
        elif len(args) > 1 and Path(args[1]).name == 'create_dmg.py':
            Path(args[3]).write_bytes(b'dmg')
        elif name == 'codesign' and '--sign' in args and Path(args[-1]) == build / 'stage/Vostavo.app':
            info = plistlib.loads((build / 'stage/Vostavo.app/Contents/Info.plist').read_bytes())
            marker_at_sign.append(info.get('VostavoLocalTestBuild'))
        if name in {'xcrun', 'stapler', 'spctl', 'security'}:
            raise AssertionError(f'Apple service or Keychain access in mocked build: {name}')
        if '--self-test' in args:
            return SimpleNamespace(stdout='{"ok": true}')
        return SimpleNamespace(stdout='')

    monkeypatch.setattr(build_macos, 'run', fake_run)
    monkeypatch.setattr(build_macos, 'packaging_lock_without_upstream_av', lambda lock: lock)
    monkeypatch.setattr(build_macos, 'strip_local_wheel_origin', lambda *_: None)
    monkeypatch.setattr(build_macos, 'relocate_lgpl_ffmpeg', lambda *_: None)
    monkeypatch.setattr(build_macos, 'strip_pyav_build_symbols', lambda *_: None)
    monkeypatch.setattr(build_macos, 'ffmpeg_license_report', lambda *_: {'ok': True})
    monkeypatch.setattr(build_macos, 'validate_frozen_audio', lambda *_, **__: {'wav': True})
    monkeypatch.setattr(build_macos, 'assert_delivery_feature', lambda *_, **__: None)
    monkeypatch.setattr(build_macos, 'audit', lambda *_: {'minimum_macos': build_macos.MINIMUM_MACOS})
    monkeypatch.setattr(build_macos, 'redact_bundled_user_paths', lambda *_: None)
    monkeypatch.setattr(build_macos, 'assert_no_user_paths', lambda *_: None)
    monkeypatch.setattr(build_macos, 'verify_helper_relink_entitlement', lambda *_: None)
    monkeypatch.setattr(build_macos.shutil, 'which', lambda _: 'cargo')
    return commands, marker_at_sign


def test_release_blocks_ungated_free_tutor_candidate(tmp_path: Path) -> None:
    config = tmp_path / 'app_core/free_tutor_models.json'
    config.parent.mkdir()
    config.write_text(json.dumps({'default': 'vendor/model:free', 'allowed': ['vendor/model:free'], 'gate_passed': []}))
    with pytest.raises(RuntimeError, match='Tutor gate'):
        build_macos.assert_release_free_tutor_gate(tmp_path)
    config.write_text(json.dumps({'default': 'vendor/model:free', 'allowed': ['vendor/model:free'],
                                  'gate_passed': ['vendor/model:free']}))
    build_macos.assert_release_free_tutor_gate(tmp_path)


def test_release_blocks_local_tutor_capability_and_dev_override(tmp_path: Path, monkeypatch) -> None:
    for key in ('VOSTAVO_DEV_LOCAL_TUTOR', 'VITE_DEV_LOCAL_TUTOR'):
        monkeypatch.delenv(key, raising=False)
    config = tmp_path / 'app_core/tutor_capabilities.json'
    config.parent.mkdir()
    config.write_text('{"local_tutor": false}')
    build_macos.assert_release_local_tutor_disabled(tmp_path)
    config.write_text('{"local_tutor": true}')
    with pytest.raises(RuntimeError, match='local Tutor'):
        build_macos.assert_release_local_tutor_disabled(tmp_path)
    config.write_text('{"local_tutor": false}')
    for key in ('VOSTAVO_DEV_LOCAL_TUTOR', 'VITE_DEV_LOCAL_TUTOR'):
        monkeypatch.setenv(key, '1')
        with pytest.raises(RuntimeError, match='local Tutor'):
            build_macos.assert_release_local_tutor_disabled(tmp_path)
        monkeypatch.delenv(key)
    env_file = tmp_path / 'frontend/.env.local'
    env_file.parent.mkdir()
    env_file.write_text('VITE_DEV_LOCAL_TUTOR=1\n')
    with pytest.raises(RuntimeError, match='local Tutor'):
        build_macos.assert_release_local_tutor_disabled(tmp_path)
    (tmp_path / 'frontend/.env.production').write_text('VITE_DEV_LOCAL_TUTOR=0\n')
    build_macos.assert_release_local_tutor_disabled(tmp_path)
    (tmp_path / 'frontend/.env.production').write_text('VITE_DEV_LOCAL_TUTOR=\n')
    build_macos.assert_release_local_tutor_disabled(tmp_path)


def test_release_notices_require_general_licence_clearance(tmp_path: Path) -> None:
    args = (tmp_path / 'python', tmp_path / 'notices', tmp_path / 'helper', '7.1.1',
            tmp_path / 'source.tar.gz', 'https://example.test/source.tar.gz', 'a' * 64)
    release = build_macos.notice_command(*args, release=True, allow_gpl_ffmpeg_distribution=False)
    assert '--require-license-clearance' in release
    assert '--require-ffmpeg-source-reference' in release
    internal = build_macos.notice_command(*args, release=False, allow_gpl_ffmpeg_distribution=False)
    assert '--require-license-clearance' not in internal


def test_lgpl_gate_rejects_gpl_configurations_and_links() -> None:
    libraries = {name: {"configuration": "--disable-everything --enable-shared", "license": "LGPL version 2.1 or later"}
                 for name in ("libavcodec", "libavdevice", "libavfilter", "libavformat",
                              "libavutil", "libswresample", "libswscale")}
    assert build_macos.assert_lgpl_ffmpeg({"pyav_version": "14.2.0", "libraries": libraries})
    for forbidden in ("--enable-gpl", "--enable-nonfree", "--enable-version3", "--enable-libx264", "--enable-libx265"):
        changed = {**libraries, "libavcodec": {**libraries["libavcodec"], "configuration": forbidden}}
        with pytest.raises(RuntimeError, match="Forbidden FFmpeg"):
            build_macos.assert_lgpl_ffmpeg({"pyav_version": "14.2.0", "libraries": changed})
    with pytest.raises(RuntimeError, match="Forbidden FFmpeg"):
        build_macos.assert_lgpl_ffmpeg({"pyav_version": "14.2.0", "libraries": {
            **libraries, "libavcodec": {**libraries["libavcodec"], "license": "GPL version 3 or later"}}})
    assert build_macos.FORBIDDEN_CODEC_LIBRARIES.search("@loader_path/libx264.164.dylib")
    assert build_macos.FORBIDDEN_CODEC_LIBRARIES.search("/bundle/libx265.199.dylib")


def test_frozen_audio_gate_checks_every_fixture_and_rejects_failed_decode(tmp_path: Path) -> None:
    seen = []

    def validate(command, **kwargs):
        filename = Path(command[2]).name
        seen.append(filename)
        Path(command[6]).write_text(json.dumps({'ok': filename != 'tone-alac.m4a',
                                                'detail': 'synthetic decoder rejected'}))
        if filename == 'tone-alac.m4a':
            raise subprocess.CalledProcessError(2, command)

    with patch.object(build_macos, 'run', side_effect=validate):
        with pytest.raises(RuntimeError, match='tone-alac.m4a.*synthetic decoder rejected'):
            build_macos.validate_frozen_audio(tmp_path / 'helper', env={'PATH': '/usr/bin'})
    assert seen == list(build_macos.SYNTHETIC_AUDIO)

    seen.clear()

    def accept(command, **kwargs):
        seen.append(Path(command[2]).name)
        Path(command[6]).write_text('{"ok": true}')

    with patch.object(build_macos, 'run', side_effect=accept):
        results = build_macos.validate_frozen_audio(tmp_path / 'helper', env={'PATH': '/usr/bin'})
    assert list(results) == list(build_macos.SYNTHETIC_AUDIO)
    assert all(results.values())


@pytest.mark.skipif(sys.platform != 'darwin', reason='bsdtar-based macOS packaging')
def test_corresponding_source_archive_is_byte_reproducible(tmp_path: Path) -> None:
    contents = {
        'sources/ffmpeg-7.1.1.tar.xz': b'ffmpeg source fixture',
        'sources/av-14.2.0.tar.gz': b'pyav source fixture',
        'configure-flags.txt': b'--prefix=/opt/vostavo-ffmpeg\n--disable-everything\n',
        'ffmpeg-7.1.1/COPYING.LGPLv2.1': b'LGPL fixture',
        'av-14.2.0/LICENSE.txt': b'PyAV fixture',
    }
    def populate(work: Path) -> None:
        for relative, content in contents.items():
            path = work / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    work = tmp_path / 'first-checkout/work'
    populate(work)
    archive = tmp_path / 'first-source.tar.gz'
    command = [build_macos.ROOT / 'scripts/package_lgpl_sources.sh', work, archive]
    subprocess.run(['sh', '-c', 'umask 077; exec "$@"', 'sh', *command], check=True, capture_output=True)
    first = hashlib.sha256(archive.read_bytes()).hexdigest()
    time.sleep(1.1)  # Cross the tar timestamp boundary; the old archive changed here.
    subprocess.run(['sh', '-c', 'umask 022; exec "$@"', 'sh', *command], check=True, capture_output=True)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == first
    other_work = tmp_path / 'different-checkout/work'
    populate(other_work)
    other_archive = tmp_path / 'different-source.tar.gz'
    subprocess.run([build_macos.ROOT / 'scripts/package_lgpl_sources.sh', other_work, other_archive],
                   check=True, capture_output=True)
    assert other_archive.read_bytes() == archive.read_bytes()


def test_ffmpeg_recipe_records_stable_prefix() -> None:
    script = (build_macos.ROOT / 'scripts/build_lgpl_pyav.sh').read_text()
    assert 'CONFIG_PREFIX=/opt/vostavo-ffmpeg' in script
    assert 'make install DESTDIR="$WORK/ffmpeg-stage"' in script
    assert 'printf \'%s\\n\' "${FLAGS[@]}"' in script
    assert './configure "${FLAGS[@]}"' in script


def test_bundle_rejects_embedded_mac_user_paths(tmp_path: Path) -> None:
    bundle = tmp_path / 'Vostavo.app'
    bundle.mkdir()
    (bundle / 'neutral.txt').write_text('/opt/vostavo-ffmpeg\nC:/Users/Barney')
    build_macos.assert_no_user_paths(bundle)
    (bundle / 'ffmpeg.dylib').write_bytes(b'prefix=/Users/build-user/.build-macos/ffmpeg-install\x00')
    with pytest.raises(RuntimeError, match='ffmpeg.dylib'):
        build_macos.assert_no_user_paths(bundle)
    (bundle / 'ffmpeg.dylib').unlink()
    (bundle / 'origin.txt').write_text('file:/Users/build-user/wheel.whl')
    with pytest.raises(RuntimeError, match='origin.txt'):
        build_macos.assert_no_user_paths(bundle)
    (bundle / 'origin.txt').unlink()
    (bundle / 'user-link').symlink_to('/Users/build-user/private.dylib')
    with pytest.raises(RuntimeError, match='user-link'):
        build_macos.assert_no_user_paths(bundle)


def test_bundle_redacts_native_and_metadata_paths_without_changing_binary_length(tmp_path: Path) -> None:
    bundle = tmp_path / 'Vostavo.app'
    binary = bundle / 'Contents/Frameworks/vendor.so'
    metadata = bundle / 'Contents/Resources/vendor-1.0.dist-info/METADATA'
    binary.parent.mkdir(parents=True)
    metadata.parent.mkdir(parents=True)
    binary.write_bytes(b'\xcf\xfa\xed\xfeprefix=/Users/builder/private\x00')
    metadata.write_text('Source: file:///Users/runner/work/vendor\n')
    original_size = binary.stat().st_size
    build_macos.redact_bundled_user_paths(bundle)
    assert binary.stat().st_size == original_size
    assert b'/build/' in binary.read_bytes()
    assert '/build/' in metadata.read_text()
    executable = bundle / 'Contents/MacOS/vostavo-desktop'
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b'\xcf\xfa\xed\xfepath=/Users/builder/checkout\x00')
    build_macos.redact_bundled_user_paths(bundle)
    assert b'/build/' in executable.read_bytes()
    build_macos.assert_no_user_paths(bundle)


def test_local_pyav_wheel_origin_is_removed(tmp_path: Path) -> None:
    origin = tmp_path / 'av-14.2.0.dist-info/direct_url.json'
    origin.parent.mkdir()
    origin.write_text('{"url":"file:///Users/build-user/wheel.whl"}')
    with patch.object(build_macos, 'output', return_value=str(tmp_path)):
        build_macos.strip_local_wheel_origin(tmp_path / 'python')
    assert not origin.exists()


def test_pyav_build_symbols_are_stripped_before_freezing(tmp_path: Path) -> None:
    extension = tmp_path / 'av/_core.cpython-312-darwin.so'
    extension.parent.mkdir()
    extension.write_bytes(b'compiled extension')
    with patch.object(build_macos, 'output', return_value=str(tmp_path)), patch.object(build_macos, 'run') as run:
        build_macos.strip_pyav_build_symbols(tmp_path / 'python')
    run.assert_called_once_with(['strip', '-S', '-x', extension])


def test_packaging_lock_never_installs_upstream_av() -> None:
    original = (build_macos.ROOT / 'packaging/requirements-macos-arm64.txt').read_text()
    filtered = build_macos.packaging_lock_without_upstream_av(original)
    assert 'av==14.2.0' not in filtered
    assert 'faster-whisper==1.2.0' in filtered
    with pytest.raises(RuntimeError, match='Cannot isolate'):
        build_macos.packaging_lock_without_upstream_av('faster-whisper==1.2.0\n')
def test_generated_notices_are_in_app_before_signing(tmp_path: Path) -> None:
    bundle = tmp_path / 'stage/Vostavo.app'
    notices = tmp_path / 'THIRD_PARTY_NOTICES.txt'
    notices.write_bytes(b'generated notice for this build\n')
    destination = bundle / 'Contents/Resources/THIRD_PARTY_NOTICES.txt'

    def check_before_sign(*_args, **_kwargs):
        assert destination.read_bytes() == notices.read_bytes()

    with patch.object(build_macos, 'sign', side_effect=check_before_sign) as signed:
        build_macos.sign_app_with_notices(bundle, notices, '-', False, tmp_path / 'entitlements.plist')
    signed.assert_called_once()


def test_internal_acceptance_command_is_required_only_in_internal_binary(tmp_path: Path) -> None:
    binary = tmp_path / 'vostavo-desktop'
    binary.write_bytes(b'ordinary release shell VOSTAVO_DEVICE_ONLY_DRAFTS_REQUIRED')
    build_macos.assert_delivery_feature(binary, release=True)
    with pytest.raises(RuntimeError):
        build_macos.assert_delivery_feature(binary, release=False)
    binary.write_bytes(b'ordinary shell VOSTAVO_INTERNAL_DMG_ACCEPTANCE VOSTAVO_INTERNAL_DMG_KEY_SERVICE')
    build_macos.assert_delivery_feature(binary, release=False)
    with pytest.raises(RuntimeError):
        build_macos.assert_delivery_feature(binary, release=True)
    binary.write_bytes(b'ordinary release shell')
    with pytest.raises(RuntimeError, match='Device-only draft policy'):
        build_macos.assert_delivery_feature(binary, release=True)


def test_native_audit_preserves_mac_os_14_floor(tmp_path: Path) -> None:
    binary = tmp_path / "Vostavo.app" / "Contents" / "MacOS" / "vostavo-desktop"
    with patch.object(build_macos, "macho_files", return_value=[binary]), patch.object(
        build_macos,
        "output",
        side_effect=["arm64", "binary:\n\t/usr/lib/libSystem.B.dylib", "minos 13.4", ""],
    ):
        result = build_macos.audit(tmp_path / "Vostavo.app")

    assert build_macos.MINIMUM_MACOS == "14.0"
    assert result["minimum_macos"] == "14.0"


def test_native_audit_rejects_x264_link(tmp_path: Path) -> None:
    binary = tmp_path / 'Vostavo.app' / 'Contents/MacOS/vostavo-desktop'
    with patch.object(build_macos, 'macho_files', return_value=[binary]), patch.object(
        build_macos, 'output', side_effect=['arm64', 'binary:\n\t@rpath/libx264.164.dylib']
    ):
        with pytest.raises(RuntimeError, match='Forbidden GPL codec library linked'):
            build_macos.audit(tmp_path / 'Vostavo.app')


def test_release_cargo_environment_blocks_ambient_debug_assertions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('RUSTFLAGS', '-C debug-assertions=on')
    monkeypatch.setenv('CARGO_ENCODED_RUSTFLAGS', '-C\x1fdebug-assertions=on')
    monkeypatch.setenv('CARGO_BUILD_RUSTFLAGS', '-C debug-assertions=on')
    monkeypatch.setenv('CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS', 'true')
    env = build_macos.cargo_environment()
    assert env['CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS'] == 'false'
    assert env['MACOSX_DEPLOYMENT_TARGET'] == '14.0'
    assert all(key not in env for key in ('RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'CARGO_BUILD_RUSTFLAGS'))


def test_frozen_helper_declares_the_same_mac_os_floor() -> None:
    spec = ast.parse((build_macos.ROOT / "packaging/vostavo-backend.spec").read_text())
    bundle = next(
        node for node in ast.walk(spec)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "BUNDLE"
    )
    info_plist = next(keyword.value for keyword in bundle.keywords if keyword.arg == "info_plist")
    assert isinstance(info_plist, ast.Dict)
    minimum = next(
        value for key, value in zip(info_plist.keys, info_plist.values)
        if ast.literal_eval(key) == "LSMinimumSystemVersion"
    )
    assert ast.literal_eval(minimum) == build_macos.MINIMUM_MACOS


def test_frozen_helper_includes_free_tutor_model_config() -> None:
    source = (build_macos.ROOT / "packaging/vostavo-backend.spec").read_text()
    spec = ast.parse(source)
    data_assignment = next(node for node in spec.body if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == 'datas' for target in node.targets))
    assert isinstance(data_assignment.value, ast.List)
    assert any(isinstance(item, ast.Tuple) and len(item.elts) == 2
               and ast.get_source_segment(source, item.elts[0]) == "str(root / 'app_core/free_tutor_models.json')"
               and ast.literal_eval(item.elts[1]) == 'app_core'
               for item in data_assignment.value.elts)


def test_developer_id_profile_must_authorize_exact_app_and_keychain_group() -> None:
    app_id = 'L98MZWWR98.com.vostavo.desktop'
    signing_certificate = b'signing certificate fixture'
    signing_cert_sha1 = hashlib.sha1(signing_certificate).hexdigest().upper()
    profile = {
        'ProvisionsAllDevices': True,
        'ExpirationDate': datetime.now(timezone.utc) + timedelta(days=30),
        'TeamIdentifier': ['L98MZWWR98'],
        'DeveloperCertificates': [signing_certificate],
        'Entitlements': {
            'com.apple.application-identifier': app_id,
            'com.apple.developer.team-identifier': 'L98MZWWR98',
            'keychain-access-groups': ['L98MZWWR98.*'],
            'get-task-allow': False,
        },
    }
    assert build_macos.validate_profile(profile, 'com.vostavo.desktop', 'L98MZWWR98', signing_cert_sha1) == {
        'com.apple.application-identifier': app_id,
        'com.apple.developer.team-identifier': 'L98MZWWR98',
        'keychain-access-groups': [app_id],
    }
    for change in (
        {'ProvisionsAllDevices': False},
        {'TeamIdentifier': ['OTHERTEAM']},
        {'DeveloperCertificates': [b'another certificate fixture']},
        {'Entitlements': {**profile['Entitlements'], 'com.apple.application-identifier': 'L98MZWWR98.other.app'}},
        {'Entitlements': {**profile['Entitlements'], 'keychain-access-groups': ['OTHERTEAM.*']}},
        {'Entitlements': {**profile['Entitlements'], 'get-task-allow': True}},
        {'Entitlements': {**profile['Entitlements'], 'get-task-allow': 1}},
    ):
        with pytest.raises(RuntimeError, match='does not authorize'):
            build_macos.validate_profile({**profile, **change}, 'com.vostavo.desktop', 'L98MZWWR98', signing_cert_sha1)
    with pytest.raises(RuntimeError, match='expired'):
        build_macos.validate_profile({**profile, 'ExpirationDate': datetime.now(timezone.utc) - timedelta(days=1)},
                                     'com.vostavo.desktop', 'L98MZWWR98', signing_cert_sha1)
    with pytest.raises(RuntimeError, match='malformed'):
        build_macos.validate_profile({**profile, 'Entitlements': []},
                                     'com.vostavo.desktop', 'L98MZWWR98', signing_cert_sha1)


def test_signing_identity_must_resolve_to_one_certificate() -> None:
    identity = 'Developer ID Application: Markus Frommherz (L98MZWWR98)'
    certificate_hash = 'A' * 40
    line = f'  1) {certificate_hash} "{identity}"'
    assert build_macos.signing_certificate_sha1(identity, line) == certificate_hash
    with pytest.raises(RuntimeError, match='missing or ambiguous'):
        build_macos.signing_certificate_sha1(identity, line + '\n' + line)
    with pytest.raises(RuntimeError, match='missing or ambiguous'):
        build_macos.signing_certificate_sha1(identity, line.replace(identity, 'Other identity'))


def test_profile_is_embedded_and_its_claims_are_signed(tmp_path: Path) -> None:
    bundle = tmp_path / 'Vostavo.app'
    (bundle / 'Contents').mkdir(parents=True)
    source = tmp_path / 'Vostavo-Developer-ID.provisionprofile'
    source.write_bytes(b'profile fixture')
    app_id = 'L98MZWWR98.com.vostavo.desktop'
    claims = {'com.apple.application-identifier': app_id,
              'com.apple.developer.team-identifier': 'L98MZWWR98',
              'keychain-access-groups': [app_id]}
    output = tmp_path / 'entitlements.plist'
    assert build_macos.embed_profile(bundle, source, claims, output) == output
    assert (bundle / 'Contents/embedded.provisionprofile').read_bytes() == source.read_bytes()
    signed = plistlib.loads(output.read_bytes())
    assert all(signed[key] == value for key, value in claims.items())
    assert signed['com.apple.security.device.audio-input'] is True
    with patch.object(build_macos, 'run', return_value=type('Result', (), {'stdout': plistlib.dumps(signed)})()):
        build_macos.verify_signed_profile_claims(bundle, claims)
    with patch.object(build_macos, 'run', return_value=type('Result', (), {'stdout': plistlib.dumps({})})()):
        with pytest.raises(RuntimeError, match='missing the authorized'):
            build_macos.verify_signed_profile_claims(bundle, claims)


def test_signed_helper_keeps_lgpl_dylibs_replaceable(tmp_path: Path) -> None:
    helper = tmp_path / 'VostavoBackend.app'
    approved = {'com.apple.security.cs.disable-library-validation': True}
    with patch.object(build_macos, 'run', return_value=type('Result', (), {'stdout': plistlib.dumps(approved)})()):
        build_macos.verify_helper_relink_entitlement(helper)
    with patch.object(build_macos, 'run', return_value=type('Result', (), {'stdout': plistlib.dumps({})})()):
        with pytest.raises(RuntimeError, match='blocks replacement'):
            build_macos.verify_helper_relink_entitlement(helper)


def test_local_sign_only_never_requests_apple_timestamp(tmp_path: Path) -> None:
    with patch.object(build_macos, 'macho_files', return_value=[]), patch.object(build_macos, 'run') as signed:
        build_macos.sign(tmp_path, 'certificate-sha1', True, tmp_path / 'entitlements.plist', local_sign_only=True)
    for call in signed.call_args_list:
        args = call.args[0]
        if args[0] == 'codesign' and '--sign' in args:
            assert '--timestamp=none' in args
            assert '--timestamp' not in args


def test_distribution_release_still_blocks_ungated_default_before_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, build, _ = _main_inputs(tmp_path, monkeypatch)
    monkeypatch.setenv(build_macos.PROFILE_ENV, str(root / 'profile'))
    monkeypatch.setattr(build_macos, 'load_profile', lambda *args: {})
    monkeypatch.setattr(build_macos, 'run', lambda *args, **kwargs: pytest.fail('build work started'))
    with pytest.raises(RuntimeError, match='Release blocked: the default free Tutor model has not passed the Tutor gate'):
        build_macos.main(['--mode', 'release', '--identity', TEST_IDENTITY,
                          '--notary-profile', 'mock-notary'])
    assert not build.exists()


@pytest.mark.parametrize('local_sign_only', [False, True])
@pytest.mark.parametrize('invalid', [
    'missing', 'unreadable', 'malformed', 'missing-default', 'not-allowed',
    'non-free', 'openrouter', 'wrong-allowed', 'wrong-gate-passed',
    'allowed-nonstring', 'allowed-non-free', 'allowed-openrouter',
    'gate-passed-nonstring', 'gate-passed-outside-allowed',
])
def test_every_release_rejects_invalid_free_tutor_config_before_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_sign_only: bool, invalid: str
) -> None:
    root, build, model_file = _main_inputs(tmp_path, monkeypatch)
    config = json.loads(model_file.read_text())
    if invalid == 'missing':
        model_file.unlink()
    elif invalid == 'unreadable':
        model_file.unlink()
        model_file.mkdir()
    elif invalid == 'malformed':
        model_file.write_text('{')
    else:
        if invalid == 'missing-default':
            del config['default']
        elif invalid == 'not-allowed':
            config['allowed'] = []
        elif invalid == 'non-free':
            config['default'] = 'vendor/model'
        elif invalid == 'openrouter':
            config['default'] = 'openrouter/model:free'
            config['allowed'] = [config['default']]
        elif invalid == 'wrong-allowed':
            config['allowed'] = 'vendor/model:free'
        elif invalid == 'wrong-gate-passed':
            config['gate_passed'] = 'vendor/model:free'
        elif invalid == 'allowed-nonstring':
            config['allowed'].append(42)
        elif invalid == 'allowed-non-free':
            config['allowed'].append('vendor/other')
        elif invalid == 'allowed-openrouter':
            config['allowed'].append('openrouter/other:free')
        elif invalid == 'gate-passed-nonstring':
            config['gate_passed'] = [42]
        elif invalid == 'gate-passed-outside-allowed':
            config['gate_passed'] = ['vendor/other:free']
        model_file.write_text(json.dumps(config))
    args = ['--mode', 'release', '--identity', TEST_IDENTITY]
    if local_sign_only:
        args += ['--local-sign-only', '--allow-drafts-disabled']
    else:
        args += ['--notary-profile', 'mock-notary']
        monkeypatch.setenv(build_macos.PROFILE_ENV, str(root / 'profile'))
        monkeypatch.setattr(build_macos, 'load_profile', lambda *values: {})
    monkeypatch.setattr(build_macos, 'run', lambda *values, **kwargs: pytest.fail('build work started'))
    with pytest.raises(RuntimeError, match='Release blocked: the default free Tutor model has not passed the Tutor gate'):
        build_macos.main(args)
    assert not build.exists()


@pytest.mark.parametrize('gate_passed', [False, True])
def test_local_signed_main_marks_only_ungated_test_build_before_signing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], gate_passed: bool
) -> None:
    root, build, model_file = _main_inputs(tmp_path, monkeypatch)
    if gate_passed:
        config = json.loads(model_file.read_text())
        config['gate_passed'] = [TEST_MODEL]
        model_file.write_text(json.dumps(config))
    else:
        profile = tmp_path / 'profile'
        profile.write_bytes(b'mocked profile')
        monkeypatch.setenv(build_macos.PROFILE_ENV, str(profile))
        monkeypatch.setattr(build_macos, 'load_profile', lambda *args: {'mock_claim': True})

        def fake_embed(bundle, source, claims, output):
            (bundle / 'Contents/embedded.provisionprofile').write_bytes(source.read_bytes())
            output.write_bytes(plistlib.dumps(claims))
            return output

        monkeypatch.setattr(build_macos, 'embed_profile', fake_embed)
        monkeypatch.setattr(build_macos, 'verify_signed_profile_claims', lambda *args: None)
    commands, marker_at_sign = _mock_completed_build(root, build, monkeypatch)
    args = ['--mode', 'release', '--identity', TEST_IDENTITY,
            '--local-sign-only', '--notary-profile', 'mock-notary']
    if gate_passed:
        args.append('--allow-drafts-disabled')
    assert build_macos.main(args) == 0
    report = json.loads((build / 'build-report.json').read_text())
    assert report['free_tutor_gate_passed'] is gate_passed
    assert report['local_test_build'] is not gate_passed
    suffix = 'arm64-signed-unnotarized' if gate_passed else 'arm64-local-test-unnotarized'
    artifact = build / f'Vostavo-0.1.0-{suffix}.dmg'
    assert report['artifact'] == str(artifact)
    assert artifact.read_bytes() == b'dmg'
    info = plistlib.loads((build / 'stage/Vostavo.app/Contents/Info.plist').read_bytes())
    assert info.get('VostavoLocalTestBuild') is (None if gate_passed else True)
    assert marker_at_sign == [None if gate_passed else True]
    assert report['provisioning_profile_embedded'] is not gate_passed
    assert report['draft_storage'] == ('unavailable' if gate_passed else 'device-only')
    if not gate_passed:
        assert (build / 'stage/Vostavo.app/Contents/embedded.provisionprofile').read_bytes() == b'mocked profile'
    assert (build / 'LGPL-corresponding-source.tar.gz').read_bytes() == b'source archive'
    assert not any(command[0] in {'xcrun', 'stapler', 'spctl', 'security'} for command in commands)
    assert all('--timestamp' not in command for command in commands)
    text = capsys.readouterr().out
    warning = 'Local test build, not for distribution: the free Tutor model has not passed its quality gate.'
    assert text.count(warning) == (0 if gate_passed else 2)
    if not gate_passed:
        assert text.startswith(warning + '\n')
        assert text.rstrip().endswith(warning)


@pytest.mark.parametrize('arguments', [
    ['--mode', 'release', '--identity', TEST_IDENTITY, '--notary-profile', 'mock-notary'],
    ['--mode', 'release', '--identity', TEST_IDENTITY, '--local-sign-only', '--allow-drafts-disabled'],
    ['--mode', 'internal'],
])
def test_v5_rejected_before_signing_or_building(tmp_path, monkeypatch, arguments):
    _, build, _ = _main_inputs(tmp_path, monkeypatch)
    monkeypatch.setenv('VOSTAVO_INTERNAL_V5', '1')
    monkeypatch.setattr(build_macos, 'output', lambda *_: pytest.fail('signing lookup started'))
    monkeypatch.setattr(build_macos, 'run', lambda *_, **__: pytest.fail('build work started'))
    with pytest.raises(RuntimeError, match='VOSTAVO_INTERNAL_V5'):
        build_macos.main(arguments)
    assert not build.exists()


def test_local_test_release_still_blocks_enabled_local_tutor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, build, _ = _main_inputs(tmp_path, monkeypatch)
    (root / 'app_core/tutor_capabilities.json').write_text('{"local_tutor": true}')
    monkeypatch.setattr(build_macos, 'run', lambda *args, **kwargs: pytest.fail('build work started'))
    with pytest.raises(RuntimeError, match='local Tutor must be disabled'):
        build_macos.main(['--mode', 'release', '--identity', TEST_IDENTITY,
                          '--local-sign-only', '--allow-drafts-disabled'])
    assert not build.exists()


def test_distribution_release_still_blocks_enabled_local_tutor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, build, model_file = _main_inputs(tmp_path, monkeypatch)
    config = json.loads(model_file.read_text())
    config['gate_passed'] = [TEST_MODEL]
    model_file.write_text(json.dumps(config))
    (root / 'app_core/tutor_capabilities.json').write_text('{"local_tutor": true}')
    monkeypatch.setenv(build_macos.PROFILE_ENV, str(root / 'profile'))
    monkeypatch.setattr(build_macos, 'load_profile', lambda *args: {})
    monkeypatch.setattr(build_macos, 'run', lambda *args, **kwargs: pytest.fail('build work started'))
    with pytest.raises(RuntimeError, match='local Tutor must be disabled'):
        build_macos.main(['--mode', 'release', '--identity', TEST_IDENTITY,
                          '--notary-profile', 'mock-notary'])
    assert not build.exists()


def test_internal_main_does_not_read_release_model_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, model_file = _main_inputs(tmp_path, monkeypatch)
    model_file.unlink()
    monkeypatch.setattr(build_macos, 'packaging_lock_without_upstream_av', lambda lock: lock)
    monkeypatch.setattr(build_macos, 'run', lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('entered build')))
    with pytest.raises(RuntimeError, match='entered build'):
        build_macos.main(['--mode', 'internal'])


def test_notarized_release_refuses_missing_profile(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(build_macos.PROFILE_ENV, raising=False)
    monkeypatch.setattr(build_macos.sys, 'platform', 'darwin')
    monkeypatch.setattr(build_macos.platform, 'machine', lambda: 'arm64')
    monkeypatch.setattr(build_macos, 'output', lambda _: 'Developer ID Application: Markus Frommherz (L98MZWWR98)')
    with pytest.raises(SystemExit) as exc_info:
        build_macos.main(['--mode', 'release', '--identity',
                          'Developer ID Application: Markus Frommherz (L98MZWWR98)',
                          '--notary-profile', 'vostavo-notary'])
    assert exc_info.value.code == 2
    assert build_macos.PROFILE_ENV in capsys.readouterr().err


def test_local_signed_release_requires_explicit_disabled_drafts_acknowledgment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    identity = 'Developer ID Application: Markus Frommherz (L98MZWWR98)'
    monkeypatch.delenv(build_macos.PROFILE_ENV, raising=False)
    monkeypatch.setattr(build_macos.sys, 'platform', 'darwin')
    monkeypatch.setattr(build_macos.platform, 'machine', lambda: 'arm64')
    monkeypatch.setattr(build_macos, 'BUILD', tmp_path / 'build')
    monkeypatch.setattr(build_macos, 'output', lambda _: f'  1) {"A" * 40} "{identity}"')
    args = ['--mode', 'release', '--identity', identity, '--local-sign-only']
    with pytest.raises(SystemExit) as exc_info:
        build_macos.main(args)
    assert exc_info.value.code == 2
    assert '--allow-drafts-disabled' in capsys.readouterr().err
    with patch.object(build_macos, 'run', side_effect=RuntimeError('reached build')):
        with pytest.raises(RuntimeError, match='reached build'):
            build_macos.main(args + ['--allow-drafts-disabled'])
    with pytest.raises(SystemExit) as exc_info:
        build_macos.main(['--mode', 'internal', '--local-sign-only'])
    assert exc_info.value.code == 2


def test_notarization_pipeline_dry_run_orders_app_before_dmg(tmp_path: Path) -> None:
    """No Apple tool is invoked: every command is intercepted and inspected."""
    stage = tmp_path / 'stage'
    stage.mkdir()
    bundle = stage / 'Vostavo.app'
    bundled_notices = bundle / 'Contents/Resources/THIRD_PARTY_NOTICES.txt'
    bundled_notices.parent.mkdir(parents=True)
    bundled_notices.write_text('notice from the signed app')
    archive = tmp_path / 'Vostavo.zip'
    dmg = tmp_path / 'Vostavo.dmg'
    commands: list[list[str]] = []

    def fake_run(args, **_kwargs):
        if Path(args[0]).name == 'python':
            assert bundled_notices.read_text() == 'notice from the signed app'
        commands.append([str(value) for value in args])
        return None

    def fake_output(args):
        commands.append([str(value) for value in args])
        return '{"status":"Accepted","id":"dry-run"}'

    with patch.object(build_macos, 'BUILD', tmp_path), patch.object(build_macos, 'run', side_effect=fake_run), patch.object(build_macos, 'output', side_effect=fake_output):
        result = build_macos.package_dmg(stage, bundle, dmg, release=True, local_sign_only=False,
                                         profile='mock-profile', signing_identity='mock-identity')
    assert result['app_notarization']['status'] == 'Accepted'
    assert result['dmg_notarization']['status'] == 'Accepted'
    assert (stage / 'Applications').readlink() == Path('/Applications')

    assert commands == [
        ['ditto', '-c', '-k', '--keepParent', str(bundle), str(archive)],
        ['xcrun', 'notarytool', 'submit', str(archive), '--keychain-profile', 'mock-profile', '--wait', '--output-format', 'json'],
        ['xcrun', 'stapler', 'staple', str(bundle)],
        ['xcrun', 'stapler', 'validate', str(bundle)],
        ['spctl', '-a', '-t', 'exec', '-vvv', str(bundle)],
        ['uv', 'pip', 'install', '--python', str(tmp_path / 'venv/bin/python'), '--require-hashes',
         '-r', str(build_macos.ROOT / 'packaging/requirements-dmg-build.txt')],
        [str(tmp_path / 'venv/bin/python'), str(build_macos.ROOT / 'scripts/create_dmg.py'), str(stage), str(dmg)],
        ['codesign', '--force', '--sign', 'mock-identity', '--timestamp', str(dmg)],
        ['xcrun', 'notarytool', 'submit', str(dmg), '--keychain-profile', 'mock-profile', '--wait', '--output-format', 'json'],
        ['xcrun', 'stapler', 'staple', str(dmg)],
        ['xcrun', 'stapler', 'validate', str(dmg)],
        ['spctl', '-a', '-t', 'open', '--context', 'context:primary-signature', '-vvv', str(dmg)],
    ]


def test_local_signed_dmg_skips_notarization(tmp_path: Path) -> None:
    stage = tmp_path / 'stage'
    stage.mkdir()
    with patch.object(build_macos, 'run') as run_mock, patch.object(build_macos, 'output') as output_mock:
        result = build_macos.package_dmg(stage, stage / 'Vostavo.app', tmp_path / 'Vostavo.dmg',
                                         release=True, local_sign_only=True, profile='', signing_identity='mock-identity')
    assert result == {}
    assert not output_mock.called
    assert [Path(call.args[0][0]).name for call in run_mock.call_args_list] == ['uv', 'python', 'codesign']
    assert run_mock.call_args_list[1].args[0][1] == build_macos.ROOT / 'scripts/create_dmg.py'
    assert '--timestamp=none' in run_mock.call_args_list[2].args[0]


def test_dmg_uses_default_light_colors_regardless_of_palette_order(tmp_path: Path) -> None:
    css = tmp_path / 'frontend/public/palettes.css'
    css.parent.mkdir(parents=True)
    css.write_text("""
[data-theme="dark"] {
  --color-brand: #aaaaaa;
}
:root, [data-palette="indigo"] {
  --color-brand: #123456;
}
[data-palette="plum"] {
  --color-canvas: #bbbbbb;
}
""")
    with patch.object(create_dmg, 'ROOT', tmp_path):
        assert create_dmg.light_theme_color('--color-brand') == (0x12, 0x34, 0x56)
        with pytest.raises(RuntimeError, match='Missing light theme color: --color-canvas'):
            create_dmg.light_theme_color('--color-canvas')


def test_dmg_layout_creates_only_two_visible_items_and_deterministic_arrow(tmp_path: Path) -> None:
    stage = tmp_path / 'stage'
    (stage / 'Vostavo.app').mkdir(parents=True)
    artifact = tmp_path / 'Vostavo.dmg'
    calls = []

    def fake_build_dmg(filename, volume_name, *, settings):
        calls.append((filename, volume_name, settings))
        assert Path(settings['background']).is_file()
        assert Path(settings['background']).with_name('dmg-background@2x.png').is_file()

    with patch.dict(sys.modules, {'dmgbuild': SimpleNamespace(build_dmg=fake_build_dmg)}):
        create_dmg.main(stage, artifact)
    assert len(calls) == 1
    filename, volume_name, settings = calls[0]
    assert (filename, volume_name) == (str(artifact), 'Vostavo')
    assert settings['files'] == [str(stage / 'Vostavo.app')]
    assert settings['symlinks'] == {'Applications': '/Applications'}
    assert settings['hide'] == ['.background.tiff']
    assert settings['window_rect'] == ((100, 100), (640, 300))
    assert settings['icon_locations'] == {'Vostavo.app': (150, 120), 'Applications': (490, 120)}
    assert settings['default_view'] == 'icon-view'
    assert all(settings[key] is False for key in ('show_toolbar', 'show_sidebar', 'show_status_bar',
                                                 'show_pathbar', 'show_tab_view'))
    background = Path(settings['background'])
    image = background.read_bytes()
    assert image.startswith(b'\x89PNG\r\n\x1a\n')
    assert image[16:24] == (640).to_bytes(4, 'big') + (300).to_bytes(4, 'big')
    idat_length = int.from_bytes(image[33:37], 'big')
    raw = zlib.decompress(image[41:41 + idat_length])
    brand = bytes(create_dmg.light_theme_color('--color-brand'))
    canvas = bytes(create_dmg.light_theme_color('--color-canvas'))
    pixels = (raw[row + column:row + column + 3]
              for row in range(0, len(raw), 1 + 640 * 3)
              for column in range(1, 1 + 640 * 3, 3))
    colors = set(pixels)
    assert brand in colors
    assert any(color not in (brand, canvas) for color in colors)  # anti-aliased edge
    create_dmg.write_background(background)
    assert background.read_bytes() == image
    retina = background.with_name('dmg-background@2x.png')
    retina_image = retina.read_bytes()
    assert retina_image[16:24] == (1280).to_bytes(4, 'big') + (600).to_bytes(4, 'big')
    create_dmg.write_background(retina, scale=2)
    assert retina.read_bytes() == retina_image
