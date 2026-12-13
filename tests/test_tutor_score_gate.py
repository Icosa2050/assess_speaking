"""Synthetic scorer edge cases for release-gate coverage and perfect false-claim scores."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


ARM = "vostavo:tutor:openrouter:google/gemini-3.8-flash"
SCORER = Path(__file__).resolve().parents[1] / "benchmarks/feedback_quality/score.py"


@pytest.mark.parametrize("cover_every_case", [True, False])
def test_tutor_gate_preserves_zero_false_claims_and_requires_every_case(tmp_path, cover_every_case):
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([
        {"id": case, "real": False, "key": [{"id": "e1", "in_transcript": True}], "traps": []}
        for case in ("one", "two")
    ]))
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    runs = []
    judges = [[], []]
    for index in range(6):
        case = ("one", "two")[index // 3] if cover_every_case else "one"
        run = index % 3 if cover_every_case else index
        runs.append({"arm": ARM, "case": case, "run": run, "output": "valid", "latency_s": 1, "usage": {}})
        score = {"errors": {"e1": {"found": True, "correction_ok": True, "explanation": "right"}},
                 "wrong_claims": [], "needless_edits": 0, "extra_valid": 0,
                 "asr_artifact_blamed": False, "actionability": 2, "level_fit": 2}
        for judge in judges:
            judge.append({"case": case, "run": run, "labels": {"A": ARM}, "scores": {"A": score}})
    (runs_dir / "default.jsonl").write_text("\n".join(json.dumps(row) for row in runs) + "\n")
    judge_paths = []
    for index, records in enumerate(judges):
        path = tmp_path / f"judge{index}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        judge_paths.append(path)
    result = subprocess.run([sys.executable, "-I", str(SCORER), str(runs_dir), str(corpus),
                             "--judges", *(str(path) for path in judge_paths)],
                            capture_output=True, text=True, timeout=10)
    if cover_every_case:
        assert result.returncode == 0, result.stdout + result.stderr
        assert '"false_claims_per_session": 0.0' in result.stdout
    else:
        assert result.returncode == 1, result.stdout + result.stderr
        assert '"at least three judged runs per synthetic case": false' in result.stdout
