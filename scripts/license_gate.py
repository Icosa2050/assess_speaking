"""Fail closed on uncleared third-party licences in the proprietary desktop bundle."""

from __future__ import annotations

import json
import importlib.metadata as metadata
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "packaging/gpl-license-allowlist.json"
RESTRICTED = re.compile(
    r"(?<![A-Z])(?<!LESSER )(?<!LIBRARY )(?:AGPL|GPL)(?=[^A-Z]|$)|"
    r"(?<!LESSER )(?<!LIBRARY )\b(?:GNU\s+)?(?:AFFERO\s+)?GENERAL PUBLIC LICENSE\b",
    re.IGNORECASE,
)
PERMITTED_IDS = frozenset({
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0",
    "ISC", "LGPL-2.0", "LGPL-2.0+", "LGPL-2.0-only", "LGPL-2.0-or-later",
    "LGPL-2.1", "LGPL-2.1+", "LGPL-2.1-only", "LGPL-2.1-or-later",
    "LGPL-3.0", "LGPL-3.0+", "LGPL-3.0-only", "LGPL-3.0-or-later",
    "MIT", "MIT-0", "MPL-2.0", "PSF-2.0",
    "Unicode-3.0", "Unlicense", "Zlib",
})
ALIASES = {
    "3-Clause BSD License": "BSD-3-Clause",
    "Apache 2.0": "Apache-2.0",
    "BSD": "BSD-3-Clause",
    "MIT License": "MIT",
    "GNU Lesser General Public License v3": "LGPL-3.0-only",
    "GNU Library General Public License v2": "LGPL-2.0-only",
    "Lesser GPL v2.1": "LGPL-2.1-only",
    "Python Software Foundation License": "PSF-2.0",
    "OSI Approved :: Apache Software License": "Apache-2.0",
    "OSI Approved :: BSD License": "BSD-3-Clause",
    "OSI Approved :: MIT License": "MIT",
    "OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
}
UNKNOWN = frozenset({"", "UNKNOWN", "UNDECLARED", "UNLICENSED", "NOASSERTION"})
TOKEN = re.compile(r"\s*([()]|[A-Za-z0-9][A-Za-z0-9.+-]*)")


def is_gpl_or_agpl(declaration: str) -> bool:
    """Find restricted names in metadata, including legacy GPL/MIT and GPL+."""
    return bool(RESTRICTED.search(declaration))


def canonical_distribution_name(name: str) -> str:
    """Normalize Python distribution names as pip does for lock matching."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _permitted_expression(declaration: str) -> bool:
    """Evaluate the small SPDX expression grammar: WITH, AND, then OR."""
    value = ALIASES.get(declaration.strip(), declaration.strip())
    # Cargo has historically used slash for a dual licence. Accept this legacy
    # spelling only when every branch is already a known permitted identifier.
    if "/" in value:
        parts = re.split(r"\s*/\s*", value)
        if not parts or any(part not in PERMITTED_IDS for part in parts):
            return False
        value = " OR ".join(parts)
    tokens = []
    position = 0
    while position < len(value):
        match = TOKEN.match(value, position)
        if match is None:
            return False
        tokens.append(match.group(1))
        position = match.end()
    if not tokens:
        return False

    class Parser:
        index = 0

        def atom(self) -> bool:
            if self.index >= len(tokens):
                raise ValueError("missing licence")
            current = tokens[self.index]
            self.index += 1
            if current == "(":
                accepted = self.or_expression()
                if self.index >= len(tokens) or tokens[self.index] != ")":
                    raise ValueError("unclosed expression")
                self.index += 1
                return accepted
            if current in {"AND", "OR", "WITH", ")"}:
                raise ValueError("unexpected operator")
            accepted = current in PERMITTED_IDS
            if self.index < len(tokens) and tokens[self.index] == "WITH":
                self.index += 1
                if self.index >= len(tokens):
                    raise ValueError("missing exception")
                accepted = accepted and tokens[self.index] == "LLVM-exception"
                self.index += 1
            return accepted

        def and_expression(self) -> bool:
            accepted = self.atom()
            while self.index < len(tokens) and tokens[self.index] == "AND":
                self.index += 1
                branch = self.atom()
                accepted = accepted and branch
            return accepted

        def or_expression(self) -> bool:
            accepted = self.and_expression()
            while self.index < len(tokens) and tokens[self.index] == "OR":
                self.index += 1
                branch = self.and_expression()
                accepted = accepted or branch
            return accepted

    try:
        parser = Parser()
        accepted = parser.or_expression()
        return accepted and parser.index == len(tokens)
    except ValueError:
        return False


def _license_file_declaration(content: str) -> str:
    identifiers = re.findall(r"(?mi)^\s*SPDX-License-Identifier:\s*([^\r\n]+)", content)
    if identifiers:
        return " AND ".join(f"({identifier.strip()})" for identifier in identifiers)
    start = content[:1000]
    if is_gpl_or_agpl(start):
        return "GPL-UNVERIFIED"
    for title, identifier in ((r"\bMIT License\b", "MIT"),
                              (r"\bApache License\s+Version 2\.0\b", "Apache-2.0"),
                              (r"\bBSD 2-Clause\b", "BSD-2-Clause"),
                              (r"\bBSD 3-Clause\b", "BSD-3-Clause"),
                              (r"\bGNU Lesser General Public License\b", "LGPL-3.0-only")):
        if re.search(title, start, re.IGNORECASE):
            return identifier
    return "UNVERIFIED-LICENSE-FILE"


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
            not all(isinstance(value, str) and value.strip() for value in (name, version, license_name, justification))):
            raise RuntimeError(f"Invalid GPL licence allow-list entry: {entry!r}")
        allowed.add((ecosystem, name.lower(), version, license_name))
    return allowed


def assert_permitted(ecosystem: str, name: str, version: str, declarations: list[str],
                     allowed: set[tuple[str, str, str, str]],
                     *, license_texts: list[str] | None = None) -> None:
    """Require a parsed permitted declaration or an exact justified exception."""
    declared = [value.strip() for value in declarations if value and value.strip()]
    useful = [value for value in declared if value.upper() not in UNKNOWN
              and not value.upper().startswith("SEE LICENSE IN ")]
    if not useful and license_texts:
        useful = [_license_file_declaration(content) for content in license_texts]
    if not useful:
        useful = [declared[0] if declared else "UNDECLARED"]
    for declaration in useful:
        if not _permitted_expression(declaration) and (ecosystem, name.lower(), version, declaration) not in allowed:
            raise RuntimeError(f"GPL/AGPL or unverified licence forbidden in release: "
                               f"{ecosystem} {name} {version}: {declaration}")


def bundled_distribution_names(entries: list[tuple], *, package_map: dict[str, list[str]] | None = None) -> set[str]:
    """Map PyInstaller's analysed site-packages modules/binaries to distributions.

    An unowned third-party module cannot be cleared by a lock or by metadata,
    so fail the build while its source path is still available.
    """
    package_map = package_map if package_map is not None else metadata.packages_distributions()
    result = set()
    for name, source, *_ in entries:
        parts = Path(source).parts
        if "site-packages" not in parts:
            continue
        root = parts[parts.index("site-packages") + 1]
        if root.endswith((".dist-info", ".egg-info")):
            continue
        # PyInstaller supplies these loader shims itself; they are not a
        # separately licensed Python distribution in the frozen application.
        if root.lower() == "pyinstaller" and len(parts) > parts.index("site-packages") + 2:
            subdirectory = parts[parts.index("site-packages") + 2]
            if subdirectory in {"loader", "fake-modules"}:
                continue
        choices = (str(name).split(".")[0], root.removesuffix(".libs"), root)
        distributions = next((package_map[choice] for choice in choices if choice in package_map), None)
        if not distributions:
            raise RuntimeError(f"Bundled Python module has no distribution metadata: {name} ({source})")
        result.update(canonical_distribution_name(distribution) for distribution in distributions)
    return result
