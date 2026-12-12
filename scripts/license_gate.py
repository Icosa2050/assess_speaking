"""Reject GPL/AGPL distributions in the proprietary desktop bundle."""

from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "packaging/gpl-license-allowlist.json"
RESTRICTED = re.compile(
    r"(?<![A-Z])(?<!LESSER )(?<!LIBRARY )(?:AGPL|GPL)(?:V?\d|[-\s.]|$)|"
    r"(?<!LESSER )(?<!LIBRARY )\b(?:GNU\s+)?(?:AFFERO\s+)?GENERAL PUBLIC LICENSE\b",
    re.IGNORECASE,
)


def is_gpl_or_agpl(declaration: str) -> bool:
    """Match GPL/AGPL names and SPDX tokens, while allowing LGPL."""
    return bool(RESTRICTED.search(declaration))


def load_allowlist(path: Path = ALLOWLIST) -> set[tuple[str, str, str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"exceptions"} or not isinstance(data["exceptions"], list):
        raise RuntimeError(f"Invalid GPL licence allow-list: {path}")
    allowed = set()
    for entry in data["exceptions"]:
        if not isinstance(entry, dict) or set(entry) != {"ecosystem", "name", "version", "license", "justification"}:
            raise RuntimeError(f"Invalid GPL licence allow-list entry: {entry!r}")
        ecosystem, name, version, license_name, justification = (entry[key] for key in
            ("ecosystem", "name", "version", "license", "justification"))
        if (ecosystem not in {"python", "npm", "rust"} or
            not all(isinstance(value, str) and value.strip() for value in (name, version, license_name, justification)) or
            not is_gpl_or_agpl(license_name)):
            raise RuntimeError(f"Invalid GPL licence allow-list entry: {entry!r}")
        allowed.add((ecosystem, name.lower(), version, license_name))
    return allowed


def assert_permitted(ecosystem: str, name: str, version: str, declarations: list[str],
                     allowed: set[tuple[str, str, str, str]]) -> None:
    for declaration in declarations:
        if is_gpl_or_agpl(declaration) and (ecosystem, name.lower(), version, declaration) not in allowed:
            raise RuntimeError(f"GPL/AGPL licence forbidden in release: {ecosystem} {name} {version}: {declaration}")
