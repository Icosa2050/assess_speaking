import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from assessment_runtime.runner import AssessmentRunRequest, _build_meta, execute_assessment_run
from assess_core.schemas import CompactFeedback
from assessment_runtime.llm_client import LLMClientError, OllamaContextTooLongError, OLLAMA_TOO_LONG_MESSAGE
from test_schemas import _report_data


def _assessment_payload() -> dict:
    return {
        "metrics": {
            "duration_sec": 30.0,
            "wpm": 100.0,
            "word_count": 50,
        },
        "transcript_full": "hello world",
        "transcript_preview": "hello world",
        "llm_rubric": '{"ok": true}',
        "report": {
            "session_id": "sess-1",
            "schema_version": 2,
            "input": {
                "provider": "openrouter",
                "llm_model": "google/gemini-3.1-pro-preview",
                "learning_language": "en",
                "feedback_language": "en",
                "task_family": "free_monologue",
                "speaker_id": "bern",
                "theme": "travel",
                "target_duration_sec": 90,
            },
            "checks": {
                "duration_pass": True,
                "topic_pass": True,
                "language_pass": True,
            },
            "scores": {
                "final": 78.0,
                "band": "B2",
            },
            "rubric": {
                "fluency": 4,
                "cohesion": 4,
                "accuracy": 4,
                "range": 4,
                "overall": 4,
                "recurring_grammar_errors": [],
                "coherence_issues": [],
            },
            "coaching": {
                "top_3_priorities": ["More connectors", "", ""],
                "next_focus": "Use transitions",
            },
            "warnings": [],
            "errors": [],
            "requires_human_review": False,
        },
    }


class AssessmentRunnerTests(unittest.TestCase):
    def test_coaching_resume_context_overflow_keeps_saved_work_and_warning(self):
        for language, transcript in (("en", "I visited my family."), ("it", "Ho visitato la mia famiglia.")):
            for cloud_broker in (False, True):
                with self.subTest(language=language, cloud_broker=cloud_broker):
                    self._assert_context_overflow_then_successful_coaching_resume(language, transcript, cloud_broker)

    def _assert_context_overflow_then_successful_coaching_resume(self, language: str, transcript: str, cloud_broker: bool):
        report = _report_data()
        report["metrics"]["duration_sec"] = 90.0
        report["checks"]["content_validity_pass"] = True
        report["scores"]["final"] = 3.1
        report["input"].update(expected_language=language, feedback_language=language, theme="travel",
                               target_duration_sec=90, speaker_id="bern", task_family="free_monologue")
        report["warnings"] = ["coaching_unavailable"]
        report["errors"] = ["audio_quality_warning"]
        saved = {"report": report, "metrics": report["metrics"], "transcript_full": transcript,
                 "transcript_preview": transcript, "llm_rubric": "{}"}
        request = AssessmentRunRequest(audio=Path("sample.wav"), no_log=True, provider="ollama",
            llm_model="fixture", expected_language=language, feedback_language=language, theme="travel",
            target_duration_sec=90, coaching_resume_payload=saved, cloud_broker=cloud_broker)
        with mock.patch("assessment_runtime.llm_client.generate_coaching_summary",
                        side_effect=OllamaContextTooLongError()):
            result = execute_assessment_run(request)
        self.assertIn("llm_context_too_long", result.report["warnings"])
        self.assertIn("coaching_unavailable", result.report["warnings"])
        self.assertEqual(result.report["scores"]["final"], 3.1)
        self.assertEqual(result.output["transcript_preview"], transcript)

        repeated_request = AssessmentRunRequest(audio=Path("sample.wav"), no_log=True, provider="ollama",
            llm_model="fixture", expected_language=language, feedback_language=language, theme="travel",
            target_duration_sec=90, coaching_resume_payload={**saved, "report": result.report},
            cloud_broker=cloud_broker)
        with mock.patch("assessment_runtime.llm_client.generate_coaching_summary",
                        side_effect=OllamaContextTooLongError()):
            repeated = execute_assessment_run(repeated_request)
        self.assertEqual(repeated.report["warnings"].count("llm_context_too_long"), 1)
        self.assertEqual(repeated.report["errors"].count(OLLAMA_TOO_LONG_MESSAGE), 1)

        coaching = CompactFeedback.from_dict({
            "summary": "Clear answer.", "fixes": [],
            "next_step": "Use one specific example next time.",
            "feedback_language": language, "practice_language": language,
        })
        retry = AssessmentRunRequest(audio=Path("sample.wav"), no_log=True, provider="ollama",
            llm_model="larger-fixture", expected_language=language, feedback_language=language, theme="travel",
            target_duration_sec=90, coaching_resume_payload={**saved, "report": repeated.report},
            cloud_broker=cloud_broker)
        with mock.patch("assessment_runtime.llm_client.generate_coaching_summary",
                        return_value=(coaching, "{}")) as generate:
            recovered = execute_assessment_run(retry)
        self.assertEqual(generate.call_args.kwargs["model"], "larger-fixture")
        self.assertNotIn("llm_context_too_long", recovered.report["warnings"])
        self.assertNotIn("coaching_unavailable", recovered.report["warnings"])
        self.assertEqual(recovered.report["errors"], ["audio_quality_warning"])
        self.assertEqual(recovered.report["scores"], repeated.report["scores"])
        self.assertEqual(recovered.report["rubric"], repeated.report["rubric"])
        self.assertEqual(recovered.report["coaching"]["summary"], "Clear answer.")

    @mock.patch("assess_speaking.build_progress_delta", return_value=None)
    @mock.patch("assess_speaking.run_assessment")
    def test_coaching_resume_keeps_grade_when_retry_fails_and_only_replaces_feedback_on_success(
        self, mock_run_assessment, _mock_progress,
    ):
        report = _report_data()
        report["metrics"]["duration_sec"] = 90.0
        report["checks"]["content_validity_pass"] = True
        report["scores"]["final"] = 3.1
        report["input"].update(expected_language="en", feedback_language="en", theme="travel",
                               target_duration_sec=90, speaker_id="bern", task_family="free_monologue",
                               whisper_model="small")
        report["warnings"] = ["coaching_unavailable"]
        report["errors"] = ["audio_quality_warning"]
        mock_run_assessment.return_value = {
            "metrics": report["metrics"], "transcript_full": "I took a train to Rome.",
            "transcript_preview": "I took a train to Rome.", "llm_rubric": "{}", "report": report,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            audio = root / "take.wav"
            audio.write_bytes(b"recording")
            cache = root / "stages"
            first = execute_assessment_run(AssessmentRunRequest(
                audio=audio, log_dir=root, stage_cache_dir=cache, provider="openrouter",
                llm_model="old-model", whisper_model="small", expected_language="en", feedback_language="en",
                theme="travel", target_duration_sec=90,
            ))
            request = AssessmentRunRequest(
                audio=audio, log_dir=root, stage_cache_dir=cache, provider="ollama",
                llm_model="new-model", whisper_model="large-v3-turbo", expected_language="en", feedback_language="en",
                theme="travel", target_duration_sec=90,
                coaching_resume_payload=first.saved_payload,
            )
            original_bytes = first.report_path.read_bytes()
            history_before = (root / "history.csv").read_bytes()
            with mock.patch("assessment_runtime.llm_client.generate_coaching_summary",
                            side_effect=LLMClientError("coaching retry failed")):
                with self.assertRaisesRegex(LLMClientError, "coaching retry failed"):
                    execute_assessment_run(request)
            self.assertEqual(first.report_path.read_bytes(), original_bytes)
            self.assertEqual((root / "history.csv").read_bytes(), history_before)
            from app_core.services import history_rows
            self.assertEqual(history_rows(root)[0]["final_score"], 3.1)

            coaching = CompactFeedback.from_dict({
                "summary": "Clear answer.", "fixes": [],
                "next_step": "Record a 90 second retry with one example.",
                "feedback_language": "en", "practice_language": "en",
            })
            with mock.patch("assessment_runtime.llm_client.generate_coaching_summary",
                            return_value=(coaching, "{}")) as generate:
                resumed = execute_assessment_run(request)
            self.assertEqual(generate.call_args.kwargs["model"], "new-model")
            self.assertEqual(mock_run_assessment.call_count, 1)
            self.assertEqual(resumed.report["scores"], first.report["scores"])
            self.assertEqual(resumed.report["rubric"], first.report["rubric"])
            self.assertEqual(resumed.report["errors"], first.report["errors"])
            self.assertEqual(resumed.report["session_id"], first.report["session_id"])
            self.assertEqual(resumed.report["input"]["whisper_model"], "small")
            self.assertEqual(resumed.meta["whisper_model"], "small")
            self.assertEqual(resumed.meta["practice"]["whisper_model"], "small")
            with (root / "history.csv").open(newline="", encoding="utf-8") as handle:
                self.assertEqual(list(csv.DictReader(handle))[0]["whisper"], "small")
            self.assertNotIn("coaching_unavailable", resumed.report["warnings"])
            self.assertEqual(history_rows(root)[0]["final_score"], 3.1)
            self.assertEqual(len(history_rows(root)), 1)
            self.assertEqual(first.report_path.read_bytes(), original_bytes)
            self.assertNotEqual(resumed.report_path, first.report_path)

    def test_comparison_context_uses_actual_scorer_mode_and_measurement_settings(self):
        report = _assessment_payload()["report"]
        report["input"].update(scoring_model_version="scorer-v4", rubric_prompt_version="rubric-v2", pause_threshold_offset_db=14)
        report["scores"]["mode"] = "hybrid"
        request = AssessmentRunRequest(audio=Path("sample.wav"), target_cefr="b2")
        original = _build_meta(request=request, report=report, timestamp="now")["practice"]
        self.assertEqual(original["scoring_version"], "scorer-v4")
        self.assertEqual(original["goal"], "B2")
        self.assertEqual(original["scoring_mode"], "hybrid")
        report["input"]["asr_decoding_policy"] = "local_v2"
        changed_policy = _build_meta(request=request, report=report, timestamp="now")["practice"]
        self.assertNotEqual(original["analysis_signature"], changed_policy["analysis_signature"])
        del report["input"]["asr_decoding_policy"]
        report["scores"]["mode"] = "deterministic_only"
        fallback = _build_meta(request=request, report=report, timestamp="now")["practice"]
        self.assertNotEqual(original["scoring_mode"], fallback["scoring_mode"])
        report["input"]["pause_threshold_offset_db"] = 18
        changed = _build_meta(request=request, report=report, timestamp="now")["practice"]
        self.assertNotEqual(original["analysis_signature"], changed["analysis_signature"])

    @mock.patch("assess_speaking.build_progress_delta", return_value=None)
    @mock.patch("assess_speaking.run_assessment")
    def test_execute_assessment_run_no_log_returns_stdout_payload(self, mock_run_assessment, _mock_progress):
        mock_run_assessment.return_value = _assessment_payload()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = execute_assessment_run(
                AssessmentRunRequest(
                    audio=Path(tmpdir) / "sample.wav",
                    whisper_model="small",
                    asr_provider="faster_whisper_chunked",
                    llm_model="google/gemini-3.1-pro-preview",
                    provider="openrouter",
                    expected_language="en",
                    feedback_language="en",
                    task_family="free_monologue",
                    speaker_id="bern",
                    theme="travel",
                    target_duration_sec=90,
                    log_dir=Path(tmpdir),
                    no_log=True,
                )
            )

        payload = json.loads(result.stdout_json)
        self.assertEqual(result.report_path, None)
        self.assertIsNone(result.saved_payload)
        self.assertEqual(payload["report"]["session_id"], "sess-1")
        self.assertEqual(result.meta["provider"], "openrouter")
        self.assertEqual(result.meta["asr_provider"], "faster_whisper_chunked")

    @mock.patch("assess_speaking.build_progress_delta", return_value=None)
    @mock.patch("assess_speaking.run_assessment")
    def test_execute_assessment_run_persists_report_and_history(self, mock_run_assessment, _mock_progress):
        mock_run_assessment.return_value = _assessment_payload()

        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = Path(tmpdir) / "sample.wav"
            audio_path.write_bytes(b"fake-audio")
            result = execute_assessment_run(
                AssessmentRunRequest(
                    audio=audio_path,
                    whisper_model="small",
                    asr_provider="faster_whisper_chunked",
                    llm_model="google/gemini-3.1-pro-preview",
                    provider="openrouter",
                    expected_language="en",
                    feedback_language="en",
                    task_family="free_monologue",
                    speaker_id="bern",
                    theme="travel",
                    target_duration_sec=90,
                    log_dir=Path(tmpdir),
                    notes="Remember examples",
                    target_cefr="B2",
                    prompt_id="travel-b2",
                    prompt_text="Describe your trip and explain what you learned.",
                    retry_of_session_id="previous-session",
                )
            )

            self.assertIsNotNone(result.report_path)
            self.assertTrue(result.report_path.exists())
            self.assertTrue((Path(tmpdir) / "history.csv").exists())
            saved = json.loads(result.report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["transcript_full"], "hello world")
            self.assertEqual(saved["notes"], "Remember examples")
            self.assertEqual(saved["meta"]["practice"]["goal"], "B2")
            self.assertEqual(saved["meta"]["practice"]["retry_of_session_id"], "previous-session")
            from app_core.services import history_rows
            rows = history_rows(tmpdir)
            self.assertEqual(rows[0]["practice"]["prompt_text"], "Describe your trip and explain what you learned.")
            self.assertEqual(rows[0]["practice"]["goal"], "B2")
            self.assertEqual(rows[0]["elapsed_wpm"], 100.0)
            self.assertIsNone(rows[0]["pause_total_sec"])

    @mock.patch("assess_speaking.build_progress_delta", return_value=None)
    @mock.patch("assess_speaking.run_assessment")
    def test_execute_assessment_run_pads_short_priority_lists(self, mock_run_assessment, _mock_progress):
        payload = _assessment_payload()
        payload["report"]["coaching"]["top_3_priorities"] = ["Use clearer connectors"]
        mock_run_assessment.return_value = payload

        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = Path(tmpdir) / "sample.wav"
            audio_path.write_bytes(b"fake-audio")
            result = execute_assessment_run(
                AssessmentRunRequest(
                    audio=audio_path,
                    whisper_model="tiny",
                    llm_model="demo",
                    provider="openrouter",
                    target_cefr="B1",
                    theme="Travel",
                    task_family="free_monologue",
                    speaker_id="speaker",
                    target_duration_sec=60,
                    expected_language="en",
                    language_profile_key="en",
                    feedback_language="en",
                    dry_run=True,
                    log_dir=Path(tmpdir),
                )
            )

            self.assertIsNotNone(result.report_path)
            history = (Path(tmpdir) / "history.csv").read_text(encoding="utf-8")
            self.assertIn("Use clearer connectors", history)

    @mock.patch("assess_speaking.build_progress_delta", return_value=None)
    @mock.patch("assess_speaking.run_assessment")
    def test_execute_assessment_run_forwards_status_callback(self, mock_run_assessment, _mock_progress):
        events: list[str] = []

        def _fake_run_assessment(*_args, **kwargs):
            callback = kwargs.get("status_callback")
            self.assertIsNotNone(callback)
            callback("transcribing")
            callback("finalizing_report")
            return _assessment_payload()

        mock_run_assessment.side_effect = _fake_run_assessment

        with tempfile.TemporaryDirectory() as tmpdir:
            execute_assessment_run(
                AssessmentRunRequest(
                    audio=Path(tmpdir) / "sample.wav",
                    whisper_model="small",
                    asr_provider="faster_whisper_chunked",
                    llm_model="google/gemini-3.1-pro-preview",
                    provider="openrouter",
                    expected_language="en",
                    feedback_language="en",
                    task_family="free_monologue",
                    speaker_id="bern",
                    theme="travel",
                    target_duration_sec=90,
                    log_dir=Path(tmpdir),
                    no_log=True,
                ),
                status_callback=events.append,
            )

        self.assertEqual(events, ["transcribing", "finalizing_report"])

    @mock.patch("assess_speaking.build_progress_delta", return_value=None)
    @mock.patch("assess_speaking.run_assessment")
    def test_execute_assessment_run_forwards_asr_provider(self, mock_run_assessment, _mock_progress):
        mock_run_assessment.return_value = _assessment_payload()

        with tempfile.TemporaryDirectory() as tmpdir:
            execute_assessment_run(
                AssessmentRunRequest(
                    audio=Path(tmpdir) / "sample.wav",
                    whisper_model="small",
                    asr_provider="faster_whisper_chunked",
                    llm_model="google/gemini-3.1-pro-preview",
                    provider="openrouter",
                    log_dir=Path(tmpdir),
                    no_log=True,
                )
            )

        self.assertEqual(mock_run_assessment.call_args.kwargs["asr_provider"], "faster_whisper_chunked")


if __name__ == "__main__":
    unittest.main()
