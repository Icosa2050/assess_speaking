"""A conservative view of Tutor errors for downstream evidence and practice.

Keep the original reply for transcript checking. Consumers of evidence use this
projection so a doubtful or contradictory quote cannot become a learned error.
"""
from __future__ import annotations

from typing import Any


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
        groups.setdefault(item["quote"].strip().casefold(), []).append(item)

    supported = []
    for group in groups.values():
        if len(group) != 1:
            continue
        first = group[0]
        if (first.get("certainty") != "sure" or first.get("asr_artifact") is not False
                or first.get("listen_to_check") is True):
            continue
        if all(isinstance(first.get(key), str) and first[key].strip()
               for key in ("correction", "rule", "category")):
            supported.append(first)
    return supported
