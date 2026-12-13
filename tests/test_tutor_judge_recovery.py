"""Synthetic judge resumes failed attempts and ignores superseded harness rows."""

import json
import subprocess
import sys
from pathlib import Path

from benchmarks.feedback_quality import judge
from benchmarks.feedback_quality.identity import judge_input_hash


def test_judge_retries_failed_record_and_uses_latest_harness_attempt(tmp_path, monkeypatch):
    arm = "vostavo:tutor:openrouter:google/gemini-3.8-flash"
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([{
        "id": "case", "language": "en", "transcript": "I goes home.", "traps": [],
        "key": [{"id": "e1", "spoken": "I goes", "expected": "I go", "rule": "I takes go",
                 "in_transcript": True, "note": ""}],
    }]))
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "default.jsonl").write_text("\n".join(json.dumps({
        "arm": arm, "case": "case", "run": 1, "output": output,
    }) for output in ("", "I go home is the correction.")) + "\n")
    judged = tmp_path / "judge.jsonl"
    judged.write_text(json.dumps({"case": "case", "run": 1, "judge": "claude:opus", "error": "temporary outage"}) + "\n")
    prompts = []

    def fake_chat(_backend, _model, prompt):
        prompts.append(prompt)
        return json.dumps({"scores": {"S01": {"errors": {"e1": {
            "found": True, "correction_ok": True, "explanation": "right",
        }}}}}), {}

    monkeypatch.setattr(judge, "chat", fake_chat)
    monkeypatch.setattr(sys, "argv", ["judge.py", "claude:opus", str(judged), str(runs), str(corpus)])
    monkeypatch.delenv("ARM_INCLUDE", raising=False)
    monkeypatch.delenv("ARM_EXCLUDE", raising=False)
    judge.main()
    records = [json.loads(line) for line in judged.read_text().splitlines()]
    assert len(records) == 2
    assert records[-1]["labels"] == {"S01": arm}
    assert len(prompts) == 1
    assert prompts[0].count("=== OUTPUT") == 1
    assert "I go home is the correction." in prompts[0]
    assert "[system failed" not in prompts[0]


def test_changed_harness_output_invalidates_old_judgment_and_score(tmp_path, monkeypatch):
    arm = "vostavo:tutor:openrouter:google/gemini-3.8-flash"
    case = {
        "id": "case", "real": False, "language": "en", "transcript": "I goes home.", "traps": [],
        "key": [{"id": "e1", "spoken": "I goes", "expected": "I go", "rule": "I takes go",
                 "in_transcript": True, "note": ""}],
    }
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([case]))
    runs = tmp_path / "runs"
    runs.mkdir()
    output_path = runs / "default.jsonl"
    old = {"arm": arm, "case": "case", "run": 1, "output": "[No AI feedback]", "latency_s": 0}
    new = {**old, "output": "I goes -> I go: with I, use go."}
    output_path.write_text(json.dumps(old) + "\n" + json.dumps(new) + "\n")
    old_score = {"errors": {"e1": {"found": False, "correction_ok": False, "explanation": "none"}},
                 "wrong_claims": ["stale claim"], "asr_artifact_blamed": False}
    new_score = {"errors": {"e1": {"found": True, "correction_ok": True, "explanation": "right"}},
                 "wrong_claims": [], "asr_artifact_blamed": False}
    judged = tmp_path / "judge.jsonl"
    stale = {"case": "case", "run": 1, "judge": "claude:opus", "labels": {"S01": arm},
             "scores": {"S01": old_score}, "input_hash": judge_input_hash(case, [old])}
    judged.write_text(json.dumps(stale) + "\n")
    prompts = []

    def fake_chat(_backend, _model, prompt):
        prompts.append(prompt)
        return json.dumps({"scores": {"S01": new_score}}), {}

    monkeypatch.setattr(judge, "chat", fake_chat)
    monkeypatch.setattr(sys, "argv", ["judge.py", "claude:opus", str(judged), str(runs), str(corpus)])
    monkeypatch.delenv("ARM_INCLUDE", raising=False)
    monkeypatch.delenv("ARM_EXCLUDE", raising=False)
    judge.main()
    records = [json.loads(line) for line in judged.read_text().splitlines()]
    assert len(prompts) == 1
    assert len(records) == 2
    assert records[-1]["input_hash"] == judge_input_hash(case, [new])
    assert records[-1]["scores"]["S01"] == new_score

    second_judge = tmp_path / "second.jsonl"
    second_judge.write_text(json.dumps({**records[-1], "judge": "codex:gpt-6.2-sol"}) + "\n")
    result = subprocess.run(
        [sys.executable, "-I", str(Path(judge.__file__).with_name("score.py")),
         str(runs), str(corpus), "--judges", str(judged), str(second_judge)],
        capture_output=True, text=True, check=False,
    )
    gate = json.loads(result.stdout.split("### 0.1.0 default Tutor release gate\n", 1)[1])
    assert gate["input_error_recall"] == 1
    assert gate["fully_correct_of_found"] == 1
    assert gate["false_claims_per_session"] == 0
    assert gate["checks"]["all sessions have two blind judges"] is False  # only one run in this fixture
