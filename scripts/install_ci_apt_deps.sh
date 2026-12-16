#!/usr/bin/env bash
# Install CI-only Ubuntu packages without relying on third-party runner sources.
set -euo pipefail

mode=${1:?expected browser or system mode}
shift
if [[ "$mode" != browser && "$mode" != system ]]; then
  echo "expected browser or system mode" >&2
  exit 2
fi
if [[ "$mode" == browser && $# -eq 0 ]]; then
  echo "browser mode needs at least one browser" >&2
  exit 2
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source /etc/os-release
codename=${VERSION_CODENAME:?Ubuntu codename unavailable}
cache_dir=${RUNNER_TEMP:?RUNNER_TEMP unavailable}/apt-debs
mkdir -p "$cache_dir"

# Playwright invokes apt-get itself. This apt configuration also applies to it,
# and excludes runner extras such as packages.microsoft.com and NodeSource.
sudo tee /etc/apt/apt.conf.d/99vostavo-ci >/dev/null <<'APT'
Dir::Etc::sourcelist "vostavo-ci.list";
Dir::Etc::sourceparts "-";
APT::Update::Error-Mode "any";
Acquire::Retries "1";
Acquire::http::Timeout "15";
Acquire::https::Timeout "15";
DPkg::Lock::Timeout "30";
Binary::apt::APT::Keep-Downloaded-Packages "true";
APT

write_sources() {
  local mirror=$1
  local security=$2
  sudo tee /etc/apt/vostavo-ci.list >/dev/null <<APT
deb http://${mirror}/ubuntu ${codename} main restricted universe multiverse
deb http://${mirror}/ubuntu ${codename}-updates main restricted universe multiverse
deb http://${mirror}/ubuntu ${codename}-backports main restricted universe multiverse
deb http://${security}/ubuntu ${codename}-security main restricted universe multiverse
APT
}

clear_apt_locks() {
  # A timed-out apt may leave a child holding a kernel lock briefly. Never
  # remove the lock files: that would allow two package managers to run.
  local locks=(
    /var/lib/dpkg/lock /var/lib/dpkg/lock-frontend
    /var/lib/apt/lists/lock /var/cache/apt/archives/lock
  )
  if ! command -v fuser >/dev/null; then
    echo "::warning::fuser unavailable; dpkg will check package-manager locks" >&2
    return 0
  fi
  local i
  for (( i = 0; i < 10; i++ )); do
    if ! sudo fuser -s "${locks[@]}"; then return 0; fi
    sleep 1
  done
  echo "Stopping package-manager processes still holding apt/dpkg locks" >&2
  sudo fuser -k -TERM "${locks[@]}" >/dev/null 2>&1 || true
  for (( i = 0; i < 5; i++ )); do
    if ! sudo fuser -s "${locks[@]}"; then return 0; fi
    sleep 1
  done
  sudo fuser -k -KILL "${locks[@]}" >/dev/null 2>&1 || true
  for (( i = 0; i < 3; i++ )); do
    if ! sudo fuser -s "${locks[@]}"; then return 0; fi
    sleep 1
  done
  if sudo fuser -s "${locks[@]}"; then
    echo "::error::dependency install failed (package-manager lock): apt/dpkg lock remains held" >&2
    return 1
  fi
}

# apt validates restored archives against the signed package indexes. Only .deb
# files are restored; indexes are refreshed on every attempt.
if compgen -G "$cache_dir/*.deb" >/dev/null; then
  sudo cp -n "$cache_dir/"*.deb /var/cache/apt/archives/
  echo "Restored $(find "$cache_dir" -maxdepth 1 -name '*.deb' | wc -l | tr -d ' ') apt archives"
fi

started=$SECONDS
dpkg_recovery_failed=0
for attempt in 1 2; do
  if (( attempt == 1 )); then
    write_sources archive.ubuntu.com security.ubuntu.com
  else
    # The first bound may have stopped apt while dpkg was unpacking packages.
    # Clear that state before apt tries the alternate mirror. Missing packages
    # may still make configure fail; let the second apt attempt repair them.
    echo "Checking dpkg state before alternate Ubuntu mirror"
    clear_apt_locks
    if ! python "$root/scripts/run_bounded_check.py" 60 sudo dpkg --configure -a; then
      dpkg_recovery_failed=1
      echo "::warning::dpkg recovery did not complete; retrying apt with the alternate mirror" >&2
    fi
    echo "Primary Ubuntu mirror failed or was too slow; trying Azure Ubuntu mirror"
    write_sources azure.archive.ubuntu.com azure.archive.ubuntu.com
  fi
  echo "Apt attempt $attempt ($mode) using $(sed -n '1s|.*http://\([^/]*\)/.*|\1|p' /etc/apt/vostavo-ci.list)"

  if [[ "$mode" == browser ]]; then
    if (cd "$root/frontend" && python "$root/scripts/run_bounded_check.py" 165 npm exec --no -- playwright install-deps "$@") &&
       python "$root/scripts/run_bounded_check.py" 45 sudo apt-get install -y --no-install-recommends ffmpeg; then
      break
    fi
  else
    if python "$root/scripts/run_bounded_check.py" 180 bash -c 'sudo apt-get update && sudo apt-get install -y --no-install-recommends "$@"' bash "$@"; then
      break
    fi
  fi

  if (( attempt == 2 )); then
    if (( dpkg_recovery_failed )); then
      echo "::error::dependency install failed (mirror/dpkg): recovery and the alternate mirror attempt failed" >&2
    else
      echo "::error::dependency install failed (mirror): both bounded Ubuntu mirror attempts failed" >&2
    fi
    exit 1
  fi
done

# Persist newly downloaded archives for actions/cache's post-job save.
sudo find /var/cache/apt/archives -maxdepth 1 -name '*.deb' -exec cp -n {} "$cache_dir/" \;
sudo chown -R "$(id -u):$(id -g)" "$cache_dir"
echo "Dependency install completed in $((SECONDS - started))s; $(find "$cache_dir" -maxdepth 1 -name '*.deb' | wc -l | tr -d ' ') archives cached"
if [[ "$mode" == browser ]]; then
  ffmpeg -version | head -n 1
fi
