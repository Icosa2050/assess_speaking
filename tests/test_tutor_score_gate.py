"""Synthetic scorer edge cases for release-gate coverage and perfect false-claim scores."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
from benchmarks.feedback_quality.identity import judge_input_hash


ARM = "vostavo:tutor:openrouter:google/gemini-3.8-flash"
SCORER = Path(__file__).resolve().parents[1] / "benchmarks/feedback_quality/score.py"


@pytest.mark.parametrize("cover_every_case,duplicate_judge", [(True, False), (False, False), (True, True)])
def test_tutor_gate_preserves_zero_false_claims_and_requires_every_case(tmp_path, cover_every_case, duplicate_judge):
    corpus = tmp_path / "corpus.json"
    corpus_cases = [
        {"id": case, "real": False, "language": "en", "transcript": "I goes home.",
         "key": [{"id": "e1", "in_transcript": True}], "traps": []}
        for case in ("one", "two")
    ]
    corpus.write_text(json.dumps(corpus_cases))
    case_data = {case["id"]: case for case in corpus_cases}
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    runs = []
    judges = [[], []]
    for index in range(6):
        case = ("one", "two")[index // 3] if cover_every_case else "one"
        run = index % 3 if cover_every_case else index
        row = {"arm": ARM, "case": case, "run": run, "output": "valid", "latency_s": 1, "usage": {}}
        runs.append(row)
        score = {"errors": {"e1": {"found": True, "correction_ok": True, "explanation": "right"}},
                 "wrong_claims": [], "needless_edits": 0, "extra_valid": 0,
                 "asr_artifact_blamed": False, "actionability": 2, "level_fit": 2}
        for judge_index, records in enumerate(judges):
            records.append({"case": case, "run": run, "judge": "claude:opus" if duplicate_judge or judge_index == 0 else "codex:gpt-6.2-sol",
                          "labels": {"A": ARM}, "scores": {"A": score},
                          "input_hash": judge_input_hash(case_data[case], [row])})
    (runs_dir / "default.jsonl").write_text("\n".join(json.dumps(row) for row in runs) + "\n")
    judge_paths = []
    for index, records in enumerate(judges):
        path = tmp_path / f"judge{index}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        judge_paths.append(path)
    result = subprocess.run([sys.executable, "-I", str(SCORER), str(runs_dir), str(corpus),
                             "--judges", *(str(path) for path in judge_paths)],
                            capture_output=True, text=True, timeout=10)
    if cover_every_case and not duplicate_judge:
        assert result.returncode == 0, result.stdout + result.stderr
        assert '"false_claims_per_session": 0.0' in result.stdout
    else:
        assert result.returncode == 1, result.stdout + result.stderr
        if duplicate_judge:
            assert '"all sessions have two blind judges": false' in result.stdout
        else:
            assert '"at least three judged runs per synthetic case": false' in result.stdout
