# macOS delivery

The build produces an Apple Silicon DMG with the frontend, Rust desktop shell,
CPython helper, media decoder and ASR runtime. Whisper model weights are downloaded
into the user's cache, not included in the DMG. Python, Node, Homebrew and system
FFmpeg are not required on the destination Mac.

## Build an internal artifact

On an Apple Silicon Mac with Xcode command-line tools, Node 24, Rust and uv:

```sh
UV_CACHE_DIR=/tmp/vostavo-uv-cache .venv/bin/python scripts/build_macos.py --mode internal
```

The controller uses pinned CPython 3.12.11, a separate hashed production lock,
`npm ci --ignore-scripts`, a locked Rust build and embedded production frontend.
No npm dependency changes or install lifecycle scripts are required. Build inputs
must be reviewed before installing dependencies; the build excludes .env and
learner state. Python native dependencies are checked for arm64, external library
paths and deployment targets. The signed frozen helper must pass its self-test.

Output is under `.build-macos/`:

- `Vostavo-0.1.0-arm64-internal-adhoc.dmg`
- adjacent SHA-256 checksum
- `build-report.json` with native linkage and build evidence
- `THIRD_PARTY_NOTICES.txt`, also embedded in `Vostavo.app/Contents/Resources`
  and available from Settings → About → Third-party licenses

`--reuse-helper` is an internal iteration option, never a release option. Use the
full build after Python changes. Internal signing enables Hardened Runtime; the
ad-hoc helper needs a library-validation exception because it has no Team ID.
Developer ID release mode does not include that exception. See Apple's
[library validation documentation](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.security.cs.disable-library-validation).

An internal artifact is not a public Gatekeeper-approved release. Do not tell
learners to disable Gatekeeper or remove quarantine to install it.

## Automated artifact acceptance

With `large-v3-turbo` already downloaded into Vostavo's Whisper cache:

```sh
.venv/bin/python scripts/test_macos_delivery.py \
  .build-macos/Vostavo-0.1.0-arm64-internal-adhoc.dmg \
  --report .build-macos/acceptance-report.json
VOSTAVO_TEST_LISTENERS=1 .venv/bin/python -m pytest tests/test_desktop_shutdown.py
```

The artifact test mounts read-only, copies the app, ejects, and runs the frozen
helper from `/` with repository, Homebrew and global-cache reads denied. It copies
turbo weights into an isolated cache, runs real English/Italian sample ASR and
spawned assessment workers, checks upload duration decoding, reports, ranged
recording playback, persistence across restart and ownership cleanup. No paid
provider calls are made: local deterministic feedback is tested with an
unavailable local LLM. This is a backend artifact test; it does not prove native
microphone permissions or the Rust webview UI. Existing Chromium journeys cover
upload, synthetic microphone retries and history/progress for both languages.

## Developer ID release

First install a valid **Developer ID Application** identity in Keychain. In the
Apple Developer portal, select the signing team and register an explicit App ID
for `com.vostavo.desktop` with **Keychain Sharing**. Create a **Developer ID**
distribution provisioning profile for that App ID and the selected Developer ID
Application certificate. Save the downloaded `.provisionprofile` outside the
repository and set `VOSTAVO_PROVISIONING_PROFILE` to its absolute path. The
build checks the profile's expiration, team, App ID, Keychain group and exact
signing certificate, embeds it at `Vostavo.app/Contents/embedded.provisionprofile`,
and verifies the signed entitlements. The expected entitlements are
`com.apple.application-identifier=TEAMID.com.vostavo.desktop`,
`com.apple.developer.team-identifier=TEAMID`, and
`keychain-access-groups=[TEAMID.com.vostavo.desktop]`. Use a profile obtained
directly from the Apple Developer portal; the build decodes its CMS container
and validates claims but does not independently validate the CMS certificate
chain.

Store notarization credentials in a named Keychain profile. First, run a local
Developer ID signing build to produce the corresponding-source archive without
notarization or Apple upload:

```sh
export VOSTAVO_PROVISIONING_PROFILE='/absolute/path/outside/repo/Vostavo-Developer-ID.provisionprofile'
.venv/bin/python scripts/build_macos.py --mode release \
  --identity 'Developer ID Application: YOUR TEAM (TEAMID)' \
  --local-sign-only
```

The profile is still needed for draft storage. Without a profile, explicitly
add `--allow-drafts-disabled`; the build report records
`"draft_storage": "unavailable"`, and the signed DMG is only a signing/runtime
diagnostic. `--local-sign-only` never notarizes or contacts Apple, even when a
`--notary-profile` is also supplied.

If the default free Tutor model has not passed its quality gate, this command
produces `Vostavo-<version>-arm64-local-test-unnotarized.dmg` for signed local
testing only. The app carries `VostavoLocalTestBuild = true` in `Info.plist`,
and `build-report.json` records `"local_test_build": true` and
`"free_tutor_gate_passed": false`. Never distribute this marked build. Once the
default model has passed, local signing keeps the
`Vostavo-<version>-arm64-signed-unnotarized.dmg` name without the app test marker;
the report records that the gate passed. Builds for distribution still require
the default model to pass the gate.

Host the resulting `.build-macos/LGPL-corresponding-source.tar.gz` and verify
that recipients can retrieve those exact bytes. Capture the local archive's
SHA-256 with `shasum -a 256`; the build report also records it as
`ffmpeg_source_sha256`. The recorded FFmpeg configure prefix is the stable
`/opt/vostavo-ffmpeg`; installation is staged in the local build directory,
so the archive hash does not depend on the checkout path. Run the notarized build with unchanged pinned inputs and the hosted URL:

```sh
source_sha256=$(shasum -a 256 .build-macos/LGPL-corresponding-source.tar.gz | awk '{print $1}')
.venv/bin/python scripts/build_macos.py --mode release \
  --identity 'Developer ID Application: YOUR TEAM (TEAMID)' \
  --notary-profile YOUR_PROFILE \
  --ffmpeg-source-version 7.1.1 \
  --ffmpeg-source-archive .build-macos/LGPL-corresponding-source.tar.gz \
  --ffmpeg-source-url 'https://YOUR_HOST/LGPL-corresponding-source.tar.gz' \
  --ffmpeg-source-sha256 "$source_sha256"
```

Release mode fails before building when its signing prerequisites are absent.
Packaged release drafts require the data-protection, `ThisDeviceOnly`,
non-synchronizable Keychain item; a missing entitlement fails closed and the UI
reports drafts unavailable. Development and internal builds retain a logged
login-Keychain fallback.

The notarized release path signs
nested native code inside-out, notarizes/staples the app, creates/signs/notarizes/
staples the DMG and verifies codesign, stapler and spctl. Run the artifact suite
against that actual release DMG too. The release path requires testing with a real
certificate; internal acceptance cannot establish release library-validation
compatibility.

For the pinned LGPL FFmpeg build, pass `--ffmpeg-source-version` with the
exact FFmpeg release, `--ffmpeg-source-archive` with the local
`.build-macos/LGPL-corresponding-source.tar.gz`, and `--ffmpeg-source-url` with
the hosted URL of those exact archive bytes. The generator derives the SHA-256
from the local archive; if `--ffmpeg-source-sha256` is also supplied, it must
match. A release build requires the source version, hosted URL and SHA-256,
and records the URL and hash in the notices and build report. The archive stays
outside the DMG. Hosting it is an owner release action; verify recipients can
retrieve it before publishing the DMG. The notice also records PyAV's reported
version, license and configure flags. For the current pinned build, the notice
includes the full LGPL 2.1 text. This source reference and license text do not
replace the owner's review of LGPL relinking obligations.
The build fails if PyAV reports GPL/nonfree FFmpeg or the helper bundles
x264/x265. `build_macos.py` accepts `--allow-gpl-ffmpeg-distribution` and passes
it to the notice generator, but the flag does not bypass the build's LGPL-only
and native-library checks.

Release mode checks licences for every production-lock Python runtime
distribution, every frozen Python distribution, installed npm runtime and
optional dependency, and registry crate in the locked Cargo graph. PyInstaller
analysis also rejects a bundled third-party module that cannot be mapped to a
locked distribution. Unknown, missing, or unparseable declarations fail closed;
declared licence files are checked when metadata has no usable expression.
SPDX `OR` permits a package if a permitted branch can be chosen, while every
`AND` branch must be permitted. LGPL declarations remain permitted. Any
exception needs the exact ecosystem, name, version and licence text in
`packaging/gpl-license-allowlist.json` with an owner justification. That file
is empty under the current proprietary-code decision. PyInstaller and its hooks
are excluded as build tools; bundling their code would fail the frozen-module
and metadata checks. CI runs dry checks against installed, platform-selected
Python packages shared with the production lock, the npm runtime graph, and
fetched Rust crates. The notice generator's
`--check-licenses` option runs the same checks locally after those dependencies
are installed. A declared licence gate does not replace review of actual native
libraries or the final signed bundle.

## Release checklist

Before distribution, the owner must review the original license audit, its
December 2026 follow-up note, and the generated notices. The pinned PyAV 14.2.0
build uses audio-only FFmpeg 7.1.1 under LGPL 2.1 or later, produced by
`scripts/build_lgpl_pyav.sh`. Release builds reject GPL/nonfree FFmpeg and
x264/x265. The former `praat-parselmouth==0.4.6` GPL dependency is removed;
pause extraction now uses NumPy and the existing PCM WAV decoder. The owner
must review LGPL relinking obligations. Vostavo's own code is proprietary,
all rights reserved: Copyright © 2026 Vostavo.

1. Confirm the Developer ID Application identity, explicit
   `com.vostavo.desktop` App ID and Developer ID provisioning profile. Verify
   its team, certificate, expiry and device-only Keychain entitlement. Keep the
   profile and notary Keychain credential outside the repository.
2. Run the local `tests/test_build_macos.py` dry-run. It mocks `notarytool` and
   `stapler` and checks that the app archive is submitted and stapled before
   DMG creation, then the signed DMG is submitted and stapled. It contacts no
   Apple service. Confirm the CI Python, npm and Rust licence dry checks pass,
   and review any proposed owner allow-list entry with its exact declaration
   and justification before building.
3. Run the `--local-sign-only` build above to produce
   `.build-macos/LGPL-corresponding-source.tar.gz`. Its archive path is unchanged
   when the DMG has the `local-test-unnotarized` name; use that marked app only
   for signed local testing and never distribute it. Host the exact source
   archive and verify the hosted bytes have the same SHA-256 as the local
   archive before the notarized build. Keep the pinned source and build inputs
   the same for both builds.
4. Once owner credentials and the hosted source URL are available, run the
   notarized release build command above with `--ffmpeg-source-version`,
   `--ffmpeg-source-archive` and `--ffmpeg-source-url`.
   It signs the app, submits `Vostavo.zip`, staples and validates `Vostavo.app`,
   then creates/signs/submits/staples and validates the DMG. Record both Apple
   acceptance IDs from `build-report.json`.
5. Verify `codesign --verify --deep --strict` on the app; run `xcrun stapler
   validate` on both app and DMG; run `spctl -a -t exec -vvv` on the app and
   `spctl -a -t open --context context:primary-signature -vvv` on the DMG.
   Verify `Info.plist` version `0.1.0`, identifier `com.vostavo.desktop`,
   copyright and minimum macOS `14.0` against the build report.
6. Verify the adjacent SHA-256 checksum with `(cd .build-macos && shasum -a
   256 -c Vostavo-0.1.0-arm64.dmg.sha256)`. Archive the DMG, checksum,
   build report, notices and the human acceptance record together.
7. On a clean Mac or user, download the DMG with quarantine preserved. Launch
   from Applications, save and reopen a draft in the **real UI**, and confirm
   the microphone permission prompt appears on first recording. After stapling,
   disconnect the network and confirm first launch succeeds offline. Check
   playback, a completed review, history persistence and no orphan helper on
   quit. Record OS version and outcomes.

## Interactive release acceptance

On a second Mac or clean macOS user:

1. Download the release DMG in a browser, preserving quarantine. Open it, copy
   Vostavo to Applications, eject, and launch without developer tools installed.
2. Confirm the app loads without a localhost frontend dev server. Configure a
   provider through Settings; verify sign-in/browser return if using ChatGPT.
3. Download the recommended ASR model with an empty cache. Reopen offline and
   verify its cached availability.
4. Grant microphone access when prompted. Record/save an English attempt and an
   Italian attempt; replay each, retry and verify History progress.
5. Deny microphone access in a fresh test user and verify recovery guidance;
   do not reset the main user's privacy database.
6. Quit during processing, reopen, confirm no orphan backend/worker remains and
   saved history is intact. While the loading window is visible, run
   `open -n /Applications/Vostavo.app` and confirm no blank main window appears.
   After the main window loads, record its position and size, run the command
   again, and confirm the same window is focused without moving or resizing.
   Minimize it, run the command again, and confirm it is unminimized.
   Hide the loaded app with Cmd-H, run the command again, and confirm the same
   window is shown and focused without moving or resizing.
   Check the startup log under the selected app-data root if it fails.

State and caches remain outside the application bundle. Per-launch independent
API and media tokens pass through held stdin; readiness files contain port/PID,
not credentials. Media URL credentials authorize only read-only history audio.
Public signing, actual quarantine/App Translocation, physical microphone/TCC and
cold-cache download must be recorded independently of source test results.
