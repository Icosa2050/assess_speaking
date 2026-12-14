"""Identity of the exact synthetic material shown to a blind judge."""

import hashlib
import json


def judge_input_hash(case: dict, rows: list[dict]) -> str:
    payload = {
        "case": {
            key: case[key] for key in ("language", "transcript", "key", "traps")
        },
        "outputs": [
            {key: row.get(key) for key in ("arm", "output", "transport_error")}
            for row in sorted(rows, key=lambda row: row["arm"])
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
