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


def test_tutor_gate_reports_asr_hidden_blame_without_counting_an_unseen_error_as_a_miss(tmp_path):
    case = {
        "id": "asr-rewrite", "real": False, "language": "en", "transcript": "I go home.",
        "key": [
            {"id": "visible", "in_transcript": True, "note": ""},
            {"id": "hidden", "in_transcript": False, "note": "Known 0.2 ASR rewrite"},
        ], "traps": [],
    }
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([case]))
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    judges = [[], []]
    runs = []
    for run in range(1, 4):
        row = {"arm": ARM, "case": case["id"], "run": run, "output": "feedback", "latency_s": 1}
        runs.append(row)
        score = {
            "errors": {"visible": {"found": True, "correction_ok": True, "explanation": "right"},
                       "hidden": {"found": False, "correction_ok": False, "explanation": "none"}},
            "wrong_claims": [], "needless_edits": 0, "extra_valid": 0,
            "asr_artifact_blamed": True, "actionability": 2, "level_fit": 2,
        }
        for index, records in enumerate(judges):
            records.append({"case": case["id"], "run": run,
                            "judge": ("claude:opus", "codex:gpt-6.2-sol")[index],
                            "labels": {"A": ARM}, "scores": {"A": score},
                            "input_hash": judge_input_hash(case, [row])})
    (runs_dir / "default.jsonl").write_text("\n".join(json.dumps(row) for row in runs) + "\n")
    judge_paths = []
    for index, records in enumerate(judges):
        path = tmp_path / f"judge{index}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        judge_paths.append(path)

    result = subprocess.run([sys.executable, "-I", str(SCORER), str(runs_dir), str(corpus),
                             "--judges", *(str(path) for path in judge_paths)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    gate = json.loads(result.stdout.split("### 0.1.0 default Tutor release gate", 1)[1])
    assert gate["input_error_recall"] == 1
    assert gate["asr_hidden_case_blame"] == {"flagged_judgments": 6, "judge_responses": 6}
    assert gate["asr_hidden_spoken_errors"] == [{"case": case["id"], "error": "hidden", "note": "Known 0.2 ASR rewrite"}]


@pytest.mark.parametrize("supplemental_complete", [True, False])
def test_tutor_gate_reports_supplemental_failures_without_certifying_them_for_0_1(tmp_path, supplemental_complete):
    release = {"id": "release", "real": False, "language": "en", "transcript": "I goes home.",
               "key": [{"id": "e1", "in_transcript": True}], "traps": []}
    supplemental = {"id": "p3", "real": False, "language": "en", "transcript": "I goes home.",
                    "suite": "supplemental_0_2",
                    "key": [{"id": "e1", "in_transcript": True}], "traps": ["ASR rewrite"]}
    missing = {**supplemental, "id": "p3-missing"}
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([release, supplemental, missing]))
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    judges = [[], []]
    runs = []
    for case, run_count in ((release, 3), (supplemental, 3 if supplemental_complete else 6),
                            (missing, 3 if supplemental_complete else 0)):
        for run in range(1, run_count + 1):
            row = {"arm": ARM, "case": case["id"], "run": run, "output": "feedback", "latency_s": 1}
            runs.append(row)
            score = {"errors": {"e1": {"found": True, "correction_ok": True, "explanation": "right"}},
                     "wrong_claims": ["false rule"] if case is not release else [],
                     "needless_edits": int(case is not release), "extra_valid": 0,
                     "asr_artifact_blamed": case is not release, "actionability": 2, "level_fit": 2}
            for index, records in enumerate(judges):
                records.append({"case": case["id"], "run": run,
                                "judge": ("claude:opus", "codex:gpt-6.2-sol")[index],
                                "labels": {"A": ARM}, "scores": {"A": score},
                                "input_hash": judge_input_hash(case, [row])})
    (runs_dir / "default.jsonl").write_text("\n".join(json.dumps(row) for row in runs) + "\n")
    paths = []
    for index, records in enumerate(judges):
        path = tmp_path / f"judge{index}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        paths.append(path)
    result = subprocess.run([sys.executable, "-I", str(SCORER), str(runs_dir), str(corpus),
                             "--judges", *(str(path) for path in paths)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    gate = json.loads(result.stdout.split("### 0.1.0 default Tutor release gate", 1)[1])
    assert gate["release_case_ids"] == ["release"]
    assert gate["checks"]["known ASR artefacts never blamed"] is True
    assert gate["supplemental_0_2"]["fully_judged_sessions"] == 6
    assert gate["supplemental_0_2"]["expected_sessions"] == 6
    assert gate["supplemental_0_2"]["fully_judged_per_case"] == {
        "p3": 3 if supplemental_complete else 6,
        "p3-missing": 3 if supplemental_complete else 0,
    }
    assert gate["supplemental_0_2"]["all_cases_have_three_judged_runs"] is supplemental_complete
    assert gate["supplemental_0_2"]["metrics"]["false_claims_per_session"] == 1
    assert gate["supplemental_0_2"]["per_case"]["p3"]["asr_artifact_blamed_rate"] == 1
    assert gate["expanded_synthetic"]["false_claims_per_session"] == 2 / 3
