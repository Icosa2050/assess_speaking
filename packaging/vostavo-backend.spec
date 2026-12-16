# Built only from the clean production environment, never the development venv.
import json
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata
from scripts.generate_third_party_notices import _locked_python_pins
from scripts.license_gate import bundled_distribution_names, canonical_distribution_name

root = Path(SPECPATH).parent
version = json.loads((root / 'frontend/src-tauri/tauri.conf.json').read_text())['version']
datas = [(str(root / 'locales'), 'locales'), (str(root / 'samples/cefr'), 'samples/cefr'),
         (str(root / 'assessment_runtime/data'), 'assessment_runtime/data'),
         (str(root / 'app_core/free_tutor_models.json'), 'app_core'),
         (str(root / 'app_core/tutor_capabilities.json'), 'app_core')]
binaries = []
ffmpeg_libdir = Path(os.environ['VOSTAVO_LGPL_FFMPEG_LIBDIR'])
if not ffmpeg_libdir.is_dir():
    raise RuntimeError('Pinned LGPL FFmpeg dylibs are missing')
binaries += [(str(path), 'av/.dylibs') for path in sorted(ffmpeg_libdir.glob('lib*.dylib'))]
hidden = []
for package in ('app_backend', 'app_core', 'assess_core', 'assessment_runtime'):
    hidden += collect_submodules(package)
for package in ('faster_whisper', 'onnxruntime', 'ctranslate2', 'certifi', 'keyring'):
    datas += collect_data_files(package)
    binaries += collect_dynamic_libs(package)
# Copy metadata for every production distribution so the release inventory
# can inspect every declared licence, including modules added by hidden imports.
locked = {canonical_distribution_name(name) for name, _ in
          _locked_python_pins(root / 'packaging/requirements-macos-arm64.txt')}
for distribution in sorted(locked - {'pyinstaller', 'pyinstaller-hooks-contrib'}):
    datas += copy_metadata(distribution)
hidden += ['keyring.backends.macOS', 'keyring.backends.fail', 'uvicorn.logging', 'uvicorn.loops.auto',
           'uvicorn.loops.asyncio', 'uvicorn.protocols.http.auto', 'uvicorn.protocols.http.h11_impl',
           'uvicorn.protocols.websockets.auto', 'uvicorn.lifespan.on', 'uvicorn.lifespan.off',
           'assessment_runtime.responses_client', 'assess_speaking', 'scripts.progress_dashboard']
a = Analysis([str(root / 'scripts/run_backend.py')], pathex=[str(root)], binaries=binaries,
             datas=datas, hiddenimports=hidden,
             excludes=['pytest', 'playwright', 'coverage', 'tkinter', 'IPython', 'streamlit', 'pandas'],
             noarchive=False)
bundled = bundled_distribution_names([*a.pure, *a.binaries])
build_tools = bundled & {'pyinstaller', 'pyinstaller-hooks-contrib'}
if build_tools:
    raise RuntimeError(f'Build-only Python distributions bundled in helper: {sorted(build_tools)}')
unlocked = bundled - locked
if unlocked:
    raise RuntimeError(f'Bundled Python distributions absent from production lock: {sorted(unlocked)}')
for module, *_ in a.pure:
    if module.split('.')[0] in {'pytest', 'playwright', 'coverage', 'IPython', 'streamlit', 'pandas'}:
        raise RuntimeError(f'Development-only module in packaged runtime: {module}')
for destination, *_ in a.datas:
    if Path(destination).name == '.env':
        raise RuntimeError('Environment secrets must never be bundled')
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='vostavo-backend', console=False,
          strip=False, upx=False, target_arch='arm64')
collection = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='vostavo-backend')
app = BUNDLE(collection, name='VostavoBackend.app', bundle_identifier='com.vostavo.desktop.backend',
             info_plist={'CFBundleShortVersionString': version, 'CFBundleVersion': version,
                         'LSBackgroundOnly': True, 'LSMinimumSystemVersion': '14.0'})
