"""A conservative view of Tutor errors for downstream evidence and practice.

Keep the original reply for transcript checking. Consumers of evidence use this
projection so a doubtful or contradictory quote cannot become a learned error.
"""
from __future__ import annotations

from typing import Any
from unicodedata import normalize


def _evidence_key(value: str) -> str:
    return " ".join(normalize("NFKC", value).replace("’", "'").split()).casefold()


def _correction_key(value: str) -> str:
    return _evidence_key(value).removesuffix(".").rstrip()


def supported_tutor_errors(report: dict[str, Any]) -> list[dict[str, Any]]:
    if "transcript_uncertain" in (report.get("warnings") or []):
        return []
    tutor = report.get("tutor")
    errors = tutor.get("errors") if isinstance(tutor, dict) else None
    if not isinstance(errors, list):
        return []

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in errors:
        if not isinstance(item, dict) or not isinstance(item.get("quote"), str) or not item["quote"].strip():
            continue
        groups.setdefault(_evidence_key(item["quote"]), []).append(item)

    supported = []
    for group in groups.values():
        first = group[0]
        if any(item.get("certainty") != "sure" or item.get("asr_artifact") is not False
               or item.get("listen_to_check") is True for item in group):
            continue
        if not all(all(isinstance(item.get(key), str) and item[key].strip()
                       for key in ("correction", "rule", "category")) for item in group):
            continue
        if len({_correction_key(item["correction"]) for item in group}) != 1:
            continue
        projected = dict(first)
        projected["categories"] = tuple(dict.fromkeys(item["category"].strip() for item in group))
        supported.append(projected)
    return supported


def saved_grammar_categories(report: dict[str, Any], csv_categories: str = "") -> tuple[str, ...]:
    """Use a saved Tutor's verified evidence; fall back to CSV for legacy reports."""
    tutor = report.get("tutor") if isinstance(report, dict) else None
    if isinstance(tutor, dict) and isinstance(tutor.get("errors"), list):
        return tuple(dict.fromkeys(category for item in supported_tutor_errors(report)
                                   for category in item["categories"]))
    return tuple(dict.fromkeys(item.strip() for item in str(csv_categories).split("|") if item.strip()))
