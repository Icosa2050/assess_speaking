"""Synthetic judge resumes failed attempts and ignores superseded harness rows."""

import json
import sys

from benchmarks.feedback_quality import judge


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
