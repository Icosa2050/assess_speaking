"""Fail when an npm lockfile entry is not pinned to a tarball and hash.

Without ``resolved`` and ``integrity``, ``npm ci`` resolves the version from
whatever registry is configured and has nothing to check the tarball against.
See docs/security/npm-dependency-policy.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCKFILES = ("frontend/package-lock.json",)


def find_unpinned(lockfile: dict) -> list[str]:
    """Return package paths that lack ``resolved`` or ``integrity``."""
    packages = lockfile.get("packages")
    if not isinstance(packages, dict) or not packages:
        return ["<lockfile has no 'packages' map; lockfileVersion >= 2 required>"]
    problems: list[str] = []
    for key, entry in packages.items():
        # "" is the root project; links point at local workspaces; bundled
        # dependencies ship inside their parent's tarball.
        if key == "" or entry.get("link") or entry.get("inBundle"):
            continue
        missing = [field for field in ("resolved", "integrity") if not entry.get(field)]
        if missing:
            problems.append(f"{key}@{entry.get('version', '?')}: missing {', '.join(missing)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "lockfiles",
        nargs="*",
        default=list(DEFAULT_LOCKFILES),
        help="Lockfiles to check (repo-relative or absolute).",
    )
    args = parser.parse_args(argv)
    failed = False
    for name in args.lockfiles:
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        problems = find_unpinned(json.loads(path.read_text(encoding="utf-8")))
        for problem in problems:
            sys.stdout.write(f"{name}: {problem}\n")
        if problems:
            failed = True
            sys.stdout.write(f"{name}: {len(problems)} package(s) lack resolved/integrity.\n")
        else:
            sys.stdout.write(f"{name}: every package has resolved and integrity.\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
