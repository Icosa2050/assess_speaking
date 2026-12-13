"""Synthetic benchmark resume must not certify stale Tutor generations."""

import json
import sys
from unittest.mock import Mock

from benchmarks.feedback_quality import harness


def test_harness_regenerates_when_effective_prompt_or_case_changes(tmp_path, monkeypatch):
    arm = "vostavo:tutor:openrouter:google/gemini-3.8-flash"
    case = {"id": "synthetic", "transcript": "I goes home.", "language": "en", "cefr": "B1",
            "theme": "A visit", "target_duration_sec": 90, "asr_words": []}
    corpus = tmp_path / "corpus.json"
    output = tmp_path / "runs.jsonl"
    corpus.write_text(json.dumps([case]), encoding="utf-8")
    output.write_text(json.dumps({"arm": arm, "case": case["id"], "run": 1,
        "generation_fingerprint": harness.generation_fingerprint(arm, case), "output": "{}"}) + "\n", encoding="utf-8")
    generate = Mock(return_value=("{}", {}, {}))
    monkeypatch.setattr(harness, "run", generate)
    monkeypatch.setattr(sys, "argv", ["harness.py", arm, str(output), str(corpus), "--runs", "1"])

    harness.main()
    generate.assert_not_called()

    case["theme"] = "A different visit"
    corpus.write_text(json.dumps([case]), encoding="utf-8")
    harness.main()
    generate.assert_called_once()
    harness.main()
    generate.assert_called_once()

    original_prompt = harness.tutor_prompt
    monkeypatch.setattr(harness, "tutor_prompt", lambda *args, **kwargs: original_prompt(*args, **kwargs) + "\nNew instruction")
    harness.main()
    assert generate.call_count == 2
    assert json.loads(output.read_text(encoding="utf-8").splitlines()[-1])["generation_fingerprint"] == harness.generation_fingerprint(arm, case)

    harness.main()
    assert generate.call_count == 2
