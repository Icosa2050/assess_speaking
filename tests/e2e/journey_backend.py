"""Real API/jobs/metrics/storage with fixture ASR and AI, for isolated journeys only.

Spawned workers re-import this test launcher. Production never imports it.
"""
from pathlib import Path
import json
import sys
import os
import webbrowser
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if (not os.environ.get('VOSTAVO_FIXTURE_GUARD_LOG') or
        not getattr(webbrowser.open, '__vostavo_fixture_guard__', False)):
    raise RuntimeError('Fixture isolation is missing; journey backend was not started')
sys.path.insert(0, str(ROOT))
import assess_speaking
from app_core import diagnostics as startup_diagnostics
from assessment_runtime.tutor import TutorFeedback

_original_assessment = assess_speaking.run_assessment


def fixture_assessment(audio, whisper_model, llm_model, **kwargs):
    theme = kwargs.get("theme", "")
    if theme == "journey-fixture-failure":
        raise RuntimeError("Journey fixture: assessment failed; retry is safe.")
    if theme == "journey-fixture-cancel":
        kwargs["status_callback"]("scoring_rubric")
        time.sleep(6)
    language = kwargs.get("expected_language", "it")
    transcript = {
        "en": "I visited a library yesterday. I enjoyed reading there and would like to return with a friend.",
        "it": "Ieri ho visitato una biblioteca. Mi è piaciuto leggere e vorrei tornarci con un amico.",
    }[language]

    def transcribe_fixture(wav, *args, **options):
        duration = assess_speaking.load_audio_features(wav)["duration_sec"]
        tokens = transcript.split()
        step = duration / len(tokens)
        return {
            "text": transcript, "detected_language": language, "language_probability": 1.0,
            "compute_type_used": "fixture", "compute_fallback_used": False,
            "words": [{"text": token, "t0": i * step, "t1": (i + .8) * step} for i, token in enumerate(tokens)],
        }

    tutor = TutorFeedback(
        scores={key: 4 for key in ("fluency", "cohesion", "accuracy", "range", "overall", "topic_relevance_score")},
        on_topic=True, language_ok=True, errors=[], summary="Fixture Tutor feedback",
        priorities=[{"pattern": pattern, "explanation": "Practise with your own sentence.", "practice": [transcript]}
                    for pattern in ("Detail", "Sequence")],
        retry_task="Retell the answer with a clear closing sentence.",
        level_comment="This connected answer approaches the B1 target.",
    )
    with patch.object(assess_speaking, "transcribe", transcribe_fixture), \
         patch.object(assess_speaking, "generate_tutor", return_value=(tutor, json.dumps(tutor.to_dict()))):
        result = _original_assessment(audio, whisper_model, llm_model, **kwargs)
    report = result["report"]
    report["input"]["scoring_model_version"] = "journey-fixture-v1"
    report["input"]["fixture_inference"] = True
    report["warnings"].append("journey_fixture_inference")
    return result


assess_speaking.run_assessment = fixture_assessment
# This launcher replaces ASR inference, so its diagnostic must describe the
# fixture model as available too. Production diagnostics are unchanged.
startup_diagnostics.describe_model_availability = lambda model: {
    "cached": True, "cached_path": f"journey-fixture:{model}",
}
# Readiness probes the saved local tutor model before a learner can enter Speak.
# The journey worker supplies that model through fixture inference, without an
# Ollama process, so its bounded health check must describe the same fixture.
startup_diagnostics.llm_health_check = lambda **_kwargs: {
    "endpoint": "journey-fixture",
    "payload": {"models": [{"name": "journey-fixture"}]},
}

if __name__ == "__main__":
    import os
    from scripts.prepare_journey_audio import prepare
    if os.environ.get("VOSTAVO_JOURNEY_AUDIO_DIR"):
        prepare(Path(os.environ["VOSTAVO_JOURNEY_AUDIO_DIR"]))
    from scripts.run_backend import main
    raise SystemExit(main())
