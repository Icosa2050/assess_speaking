"""Opt-in local Ollama smoke; never runs in ordinary pytest or CI."""

import os

import pytest

from assessment_runtime.assessment_prompts import coaching_prompt, rubric_prompt
from assessment_runtime.llm_client import generate_coaching_summary, generate_rubric


@pytest.mark.skipif(os.getenv("VOSTAVO_TEST_LIVE_OLLAMA") != "1", reason="set VOSTAVO_TEST_LIVE_OLLAMA=1")
def test_local_ollama_produces_grounded_compact_feedback():
    transcript = "Working from home can saves commuting time. Companies should offer a balanced system."
    metrics = {"duration_sec": 60, "word_count": len(transcript.split())}
    model = os.getenv("VOSTAVO_TEST_OLLAMA_MODEL", "qwen3.5:4b")
    rubric, _ = generate_rubric(
        "ollama", model, rubric_prompt(transcript, metrics, "Remote work", expected_language="en", feedback_language="en"),
        timeout_sec=180, transcript=transcript,
    )
    compact, _ = generate_coaching_summary(
        "ollama", model,
        coaching_prompt(metrics, rubric.to_dict(), "Remote work", 60,
                        expected_language="en", feedback_language="en", transcript=transcript),
        timeout_sec=180, target_duration_sec=60, rubric=rubric.to_dict(), transcript=transcript,
        feedback_language="en", practice_language="en",
    )
    assert compact.summary
    assert compact.next_step
    assert 1 <= len(compact.fixes) <= 3
