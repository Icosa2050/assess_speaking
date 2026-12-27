import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import assess_speaking
from assessment_runtime import assessment_prompts
from assessment_runtime import asr
from assess_core.schemas import RubricResult
from assessment_runtime.llm_client import LLMClientError, OllamaContextTooLongError, OLLAMA_TOO_LONG_MESSAGE
from assessment_runtime.tutor import TutorFeedback, TUTOR_PROMPT_VERSION


def _sample_tutor(*, score: int = 4, on_topic: bool = True, language_ok: bool = True) -> TutorFeedback:
    return TutorFeedback(
        scores={key: score for key in ("fluency", "cohesion", "accuracy", "range", "overall", "topic_relevance_score")},
        on_topic=on_topic, language_ok=language_ok, errors=[], summary="A clear attempt with room to improve.",
        priorities=[{"pattern": pattern, "explanation": "Practice this pattern.", "practice": ["Repeat a sentence from your attempt."]}
                    for pattern in ("Form", "Agreement", "Structure")],
        retry_task="Retell the answer with these patterns.", level_comment="This is progress toward B1.",
    )


def _sample_report(*, overall: int = 4) -> dict:
    rubric = {
        "fluency": overall,
        "cohesion": overall,
        "accuracy": overall,
        "range": overall,
        "overall": overall,
        "comments_fluency": "ok",
        "comments_cohesion": "ok",
        "comments_accuracy": "ok",
        "comments_range": "ok",
        "overall_comment": "ok",
        "on_topic": True,
    }
    return {
        "schema_version": 2,
        "session_id": "sess-123",
        "timestamp_utc": "2026-03-07T10:00:00+00:00",
        "input": {
            "provider": "openrouter",
            "llm_model": "google/gemini-3.1-pro-preview",
            "whisper_model": "large-v3",
            "expected_language": "it",
            "speaker_id": "bern",
            "task_family": "travel_narrative",
            "detected_language": "it",
            "detected_language_probability": 0.99,
            "theme": "la mia città",
            "target_duration_sec": 60.0,
            "prompt_version": "rubric_multilingual_v1",
            "rubric_prompt_version": "rubric_multilingual_v1",
            "coaching_prompt_version": "coaching_multilingual_v1",
            "transcription_basis": "automatic_asr",
            "transcription_caveat": "Assessment is based on automatic transcription and may contain ASR errors.",
            "asr_compute_type": "default",
            "asr_fallback_compute_type": "int8",
            "asr_compute_type_used": "default",
            "asr_compute_fallback_used": False,
            "pause_threshold_offset_db": -10.0,
        },
        "metrics": {
            "duration_sec": 30.0,
            "pause_count": 1,
            "pause_total_sec": 1.0,
            "speaking_time_sec": 29.0,
            "word_count": 40,
            "wpm": 82.8,
            "fillers": 1,
            "cohesion_markers": 1,
            "complexity_index": 1,
        },
        "checks": {
            "duration_pass": False,
            "topic_pass": True,
            "content_validity_pass": True,
            "min_words_pass": True,
            "language_pass": True,
            "asr_speaking_time_sec": 28.5,
            "speaking_time_delta_sec": 0.5,
            "asr_pause_consistent": True,
        },
        "scores": {
            "deterministic": 3.2,
            "llm": float(overall),
            "final": 3.68,
            "band": 4,
            "mode": "hybrid",
        },
        "requires_human_review": False,
        "transcript_preview": "ciao mondo",
        "warnings": [],
        "errors": [],
        "rubric": {
            **rubric,
            "topic_relevance_score": overall,
            "language_ok": True,
            "recurring_grammar_errors": [],
            "coherence_issues": [],
            "lexical_gaps": [],
            "evidence_quotes": ["ciao mondo"],
            "confidence": "medium",
        },
        "coaching": {
            "strengths": ["Resti sul tema."],
            "top_3_priorities": ["Più connettivi", "Meno filler", "Passato più stabile"],
            "next_focus": "Ordina meglio gli eventi",
            "next_exercise": "Racconta di nuovo il viaggio usando prima/poi/alla fine.",
            "coach_summary": "Buona base, ma la sequenza narrativa va resa più chiara.",
        },
        "timings_ms": {"audio_features": 10.0, "asr": 20.0, "llm": 30.0},
    }


class MetricsAndPromptTests(unittest.TestCase):
    def test_metrics_from_handles_fillers_and_markers(self):
        words = [
            {"text": "buongiorno"},
            {"text": "eh"},
            {"text": "oggi"},
            {"text": "parlo"},
            {"text": "di"},
            {"text": "efficienza"},
            {"text": "energetica"},
            {"text": "inoltre"},
            {"text": "che"},
            {"text": "qualora"},
        ]
        audio = {"duration_sec": 12.0, "pauses": [(1.0, 1.5, 0.5), (5.0, 5.7, 0.7)]}
        result = assess_speaking.metrics_from(words, audio)
        self.assertEqual(result["duration_sec"], 12.0)
        self.assertEqual(result["pause_count"], 2)
        self.assertAlmostEqual(result["pause_total_sec"], 1.2)
        self.assertAlmostEqual(result["speaking_time_sec"], 10.8)
        self.assertEqual(result["word_count"], 10)
        self.assertAlmostEqual(result["wpm"], 55.6)
        self.assertEqual(result["fillers"], 1)
        self.assertEqual(result["cohesion_markers"], 1)
        self.assertEqual(result["complexity_index"], 2)

    def test_metrics_from_uses_english_language_profile(self):
        words = [
            {"text": "Um"},
            {"text": "however"},
            {"text": "I"},
            {"text": "think"},
            {"text": "that"},
            {"text": "if"},
            {"text": "we"},
            {"text": "travel"},
        ]
        audio = {"duration_sec": 20.0, "pauses": [(3.0, 3.5, 0.5)]}
        result = assess_speaking.metrics_from(words, audio, language_code="en")
        self.assertEqual(result["fillers"], 1)
        self.assertEqual(result["cohesion_markers"], 1)
        self.assertEqual(result["complexity_index"], 2)

    def test_rubric_prompt_it_includes_theme_and_schema(self):
        metrics = {
            "duration_sec": 12,
            "speaking_time_sec": 10,
            "pause_total_sec": 2,
            "pause_count": 3,
            "word_count": 120,
            "wpm": 72.5,
            "fillers": 1,
            "cohesion_markers": 2,
            "complexity_index": 4,
        }
        prompt = assess_speaking.rubric_prompt_it("Trascritto", metrics, "la mia città")
        self.assertIn("la mia città", prompt)
        self.assertIn("on_topic", prompt)
        self.assertIn("topic_relevance_score", prompt)
        self.assertIn("recurring_grammar_errors", prompt)
        self.assertIn("Reply ONLY with valid JSON", prompt)

    def test_rubric_prompt_sanitizes_triple_quotes(self):
        metrics = {
            "duration_sec": 12,
            "speaking_time_sec": 10,
            "pause_total_sec": 2,
            "pause_count": 3,
            "word_count": 120,
            "wpm": 72.5,
            "fillers": 1,
            "cohesion_markers": 2,
            "complexity_index": 4,
        }
        prompt = assess_speaking.rubric_prompt_it('Ho detto """ciao"""', metrics, "la mia città")
        self.assertNotIn('"""ciao"""', prompt)
        self.assertIn("'''ciao'''", prompt)

    def test_coaching_prompt_serializes_rubric_as_json(self):
        metrics = {
            "speaking_time_sec": 10,
            "pause_total_sec": 2,
            "pause_count": 3,
            "word_count": 120,
            "wpm": 72.5,
            "fillers": 1,
            "cohesion_markers": 2,
            "complexity_index": 4,
        }
        rubric = {
            "on_topic": True,
            "language_ok": True,
            "overall_comment": 'Ha detto "ciao"',
            "optional_note": None,
        }
        prompt = assess_speaking.coaching_prompt_it(metrics, rubric, "la mia città", 180.0)
        self.assertIn('"on_topic": true', prompt)
        self.assertIn('"optional_note": null', prompt)
        self.assertIn('\\"ciao\\"', prompt)

    def test_rubric_prompt_targets_learning_language_but_returns_feedback_language(self):
        metrics = {
            "duration_sec": 12,
            "speaking_time_sec": 10,
            "pause_total_sec": 2,
            "pause_count": 3,
            "word_count": 120,
            "wpm": 72.5,
            "fillers": 1,
            "cohesion_markers": 2,
            "complexity_index": 4,
        }
        prompt = assessment_prompts.rubric_prompt(
            "Transcript",
            metrics,
            "remote work",
            expected_language="it",
            feedback_language="en",
        )
        self.assertIn("ASR transcript in Italian", prompt)
        self.assertIn("Write every natural-language string value in English", prompt)
        self.assertIn("Do NOT translate `category` or `confidence` values", prompt)
        self.assertIn("Do NOT translate `examples` or `evidence_quotes`", prompt)
        self.assertIn("`evidence_quotes` must contain exact, untranslated complete words or phrases", prompt)

    def test_coaching_prompt_targets_learning_language_but_returns_feedback_language(self):
        metrics = {
            "speaking_time_sec": 10,
            "pause_total_sec": 2,
            "pause_count": 3,
            "word_count": 120,
            "wpm": 72.5,
            "fillers": 1,
            "cohesion_markers": 2,
            "complexity_index": 4,
        }
        prompt = assessment_prompts.coaching_prompt(
            metrics,
            {"overall_comment": "ok", "language_ok": True, "confidence": "high"},
            "remote work",
            180.0,
            expected_language="it",
            feedback_language="en",
        )
        self.assertIn("practice task in Italian", prompt)
        self.assertIn("must be in English (UI language)", prompt)
        self.assertIn("`better` must be a meaning-preserving sentence in Italian", prompt)
        self.assertNotIn('"confidence": "high"', prompt)
        self.assertIn("spoken retry lasting 180 seconds", prompt)
        self.assertIn("Give zero to three fixes", prompt)
        self.assertIn("Never translate either example", prompt)

    def test_language_name_falls_back_to_explicit_code_description(self):
        self.assertEqual(
            assessment_prompts.language_name("nl"),
            "the language identified by code 'nl'",
        )


class ParsingAndBaselineTests(unittest.TestCase):
    def test_extract_rubric_json_from_code_block(self):
        payload = """
        Risposta:
        ```json
        {"overall": 4, "fluency": 4}
        ```
        """
        parsed = assess_speaking.extract_rubric_json(payload)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["overall"], 4)

    def test_extract_rubric_json_handles_trailing_braces(self):
        payload = 'prefix {"overall":4,"comments":"{ok}"} suffix }'
        parsed = assess_speaking.extract_rubric_json(payload)
        self.assertEqual(parsed["overall"], 4)
        self.assertEqual(parsed["comments"], "{ok}")

    def test_extract_rubric_json_invalid_returns_none(self):
        self.assertIsNone(assess_speaking.extract_rubric_json("not json"))

    def test_evaluate_baseline_returns_expected_flags(self):
        metrics = {"wpm": 120, "fillers": 3, "cohesion_markers": 1, "complexity_index": 1}
        result = assess_speaking.evaluate_baseline("B2", metrics)
        self.assertTrue(result["passed"])
        self.assertTrue(result["targets"]["wpm"]["ok"])

    def test_evaluate_baseline_passes_fast_speech_and_observes_phrase_counters(self):
        metrics = {"wpm": 172.6, "fillers": 0, "cohesion_markers": 1, "complexity_index": 14}
        result = assess_speaking.evaluate_baseline("C1", metrics)

        self.assertTrue(result["passed"])
        self.assertEqual(result["targets"]["wpm"]["expected"], "≥110")
        self.assertTrue(result["targets"]["wpm"]["ok"])
        self.assertEqual(result["targets"]["wpm"]["status"], "pass")
        self.assertEqual(result["targets"]["cohesion_markers"]["status"], "observed")
        self.assertIsNone(result["targets"]["cohesion_markers"]["ok"])
        self.assertEqual(result["targets"]["complexity_index"]["status"], "observed")
        self.assertIsNone(result["targets"]["complexity_index"]["ok"])

    def test_evaluate_baseline_observed_phrase_counters_do_not_fail_c1(self):
        metrics = {"wpm": 120, "fillers": 0, "cohesion_markers": 0, "complexity_index": 0}
        result = assess_speaking.evaluate_baseline("C1", metrics)

        self.assertTrue(result["passed"])
        self.assertEqual(result["targets"]["cohesion_markers"]["status"], "observed")
        self.assertIsNone(result["targets"]["cohesion_markers"]["expected"])
        self.assertEqual(result["targets"]["complexity_index"]["status"], "observed")
        self.assertIsNone(result["targets"]["complexity_index"]["expected"])

    def test_evaluate_baseline_missing_hard_metric_is_not_assessed(self):
        metrics = {"wpm": 120, "cohesion_markers": 0, "complexity_index": 0}
        result = assess_speaking.evaluate_baseline("C1", metrics)

        self.assertFalse(result["valid"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["missing_required_metrics"], ["fillers"])
        for target in result["targets"].values():
            self.assertEqual(target["status"], "not_assessed")
            self.assertIsNone(target["ok"])

    def test_evaluate_baseline_observed_counters_do_not_require_threshold_config(self):
        c1_without_observed_thresholds = {
            "wpm_min": 110,
            "fillers_max": 3,
            "notes": "C1 baseline without observed counter thresholds.",
        }

        with mock.patch.dict(assess_speaking.CEFR_BASELINES, {"C1": c1_without_observed_thresholds}):
            result = assess_speaking.evaluate_baseline(
                "C1",
                {"wpm": 120, "fillers": 0, "cohesion_markers": 0, "complexity_index": 0},
            )

        self.assertTrue(result["passed"])
        self.assertEqual(result["targets"]["cohesion_markers"]["status"], "observed")
        self.assertEqual(result["targets"]["complexity_index"]["status"], "observed")

    def test_evaluate_baseline_still_fails_slow_speech(self):
        metrics = {"wpm": 90, "fillers": 0, "cohesion_markers": 8, "complexity_index": 8}
        result = assess_speaking.evaluate_baseline("C1", metrics)

        self.assertFalse(result["passed"])
        self.assertFalse(result["targets"]["wpm"]["ok"])
        self.assertEqual(result["targets"]["wpm"]["status"], "fail")

    def test_evaluate_baseline_marks_zero_thresholds_observed(self):
        metrics = {"wpm": 97, "fillers": 0, "cohesion_markers": 0, "complexity_index": 0}
        result = assess_speaking.evaluate_baseline("B1", metrics)
        self.assertTrue(result["valid"])
        self.assertEqual(result["targets"]["cohesion_markers"]["status"], "observed")
        self.assertIsNone(result["targets"]["cohesion_markers"]["ok"])
        self.assertEqual(result["targets"]["complexity_index"]["status"], "observed")
        self.assertIsNone(result["targets"]["complexity_index"]["ok"])

    def test_evaluate_baseline_invalidates_when_content_gate_fails(self):
        metrics = {"wpm": 97, "fillers": 0, "cohesion_markers": 0, "complexity_index": 0}
        result = assess_speaking.evaluate_baseline(
            "B1",
            metrics,
            checks={
                "language_pass": True,
                "topic_pass": False,
                "content_validity_pass": False,
            },
        )
        self.assertFalse(result["valid"])
        self.assertEqual(result["invalidated_by"], ["topic_pass", "content_validity_pass"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["targets"]["wpm"]["status"], "not_assessed")
        self.assertIsNone(result["targets"]["wpm"]["ok"])

    def test_three_word_recording_cannot_pass_pace_or_fillers(self):
        metrics = {"word_count": 3, "speaking_time_sec": 2.25, "wpm": 80, "fillers": 0}
        checks = assess_speaking.compute_checks(metrics, None, 60, 5, 0.8, True)
        result = assess_speaking.evaluate_baseline("B1", metrics, checks=checks)

        self.assertFalse(result["valid"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["invalidated_by"], ["duration_pass", "min_words_pass"])
        self.assertEqual(result["unverified_gates"], ["content_validity_pass"])
        for target in result["targets"].values():
            self.assertEqual(target["status"], "not_assessed")
            self.assertIsNone(target["ok"])

    def test_baseline_requires_content_evidence_even_for_long_recording(self):
        result = assess_speaking.evaluate_baseline(
            "B1", {"word_count": 100, "wpm": 100, "fillers": 0},
            checks={"language_pass": True, "topic_pass": None, "content_validity_pass": None,
                    "duration_pass": True, "min_words_pass": True},
        )
        self.assertFalse(result["valid"])
        self.assertEqual(result["unverified_gates"], ["content_validity_pass"])
        self.assertEqual(result["targets"]["fillers"]["status"], "not_assessed")

    def test_baseline_checks_allow_eligible_speech_but_withhold_short_attempts(self):
        checks = dict.fromkeys(assess_speaking.BASELINE_INVALIDATING_GATES, True)
        metrics = {"word_count": 100, "wpm": 100, "fillers": 0}
        self.assertTrue(assess_speaking.evaluate_baseline("B1", metrics, checks=checks)["passed"])
        checks["duration_pass"] = False
        result = assess_speaking.evaluate_baseline("B1", metrics, checks=checks)
        self.assertFalse(result["valid"])
        self.assertEqual(result["invalidated_by"], ["duration_pass"])

    def test_baseline_uses_new_decoded_duration_gate(self):
        rubric = RubricResult(
            fluency=4, cohesion=4, accuracy=4, range=4, overall=4,
            comments_fluency="ok", comments_cohesion="ok", comments_accuracy="ok",
            comments_range="ok", overall_comment="ok", on_topic=True,
        )
        for duration, expected_valid in ((29.99, False), (30.0, True)):
            with self.subTest(duration=duration):
                metrics = {"duration_sec": duration, "speaking_time_sec": 10.0,
                           "word_count": 40, "wpm": 120, "fillers": 0}
                checks = assess_speaking.compute_checks(metrics, rubric, 90, 5, 0.8, True)
                result = assess_speaking.evaluate_baseline("B1", metrics, checks=checks)
                self.assertIs(checks["duration_pass"], expected_valid)
                self.assertFalse(checks["speaking_time_ratio_pass"])
                self.assertIs(result["valid"], expected_valid)
                self.assertEqual(result["invalidated_by"], [] if expected_valid else ["duration_pass"])


class OllamaHelpersTests(unittest.TestCase):
    @mock.patch("assess_speaking.generate_rubric")
    def test_call_ollama_uses_bounded_validated_client(self, mock_generate):
        mock_generate.return_value = (mock.Mock(), '{"overall": 4}')
        result = assess_speaking.call_ollama("llama", "prompt", timeout_sec=7)
        self.assertEqual(result, '{"overall": 4}')
        self.assertEqual(mock_generate.call_args.kwargs["timeout_sec"], 7)
        self.assertEqual(mock_generate.call_args.kwargs["provider"], "ollama")

    @mock.patch("assess_speaking.generate_rubric", side_effect=assess_speaking.LLMClientError("Request timed out"))
    def test_call_ollama_reports_timeout(self, _mock_generate):
        payload = json.loads(assess_speaking.call_ollama("llama", "prompt"))
        self.assertEqual(payload["error"], "ollama_not_running_or_model_missing")
        self.assertIn("timed out", payload["detail"])

    @mock.patch("assess_speaking.subprocess.run")
    def test_list_ollama_models_success(self, mock_run):
        mock_run.return_value = mock.Mock(stdout="models")
        self.assertEqual(assess_speaking.list_ollama_models(), "models")


class SelftestAndTranscribeTests(unittest.TestCase):
    @mock.patch("assess_speaking.call_ollama", return_value="ok")
    def test_selftest_uses_ollama_when_provider_is_selected(self, mock_call):
        result = assess_speaking.selftest("llama3.1", provider="ollama")
        self.assertEqual(result, "ok")
        self.assertIn("la mia città", mock_call.call_args[0][1])

    @mock.patch("assess_speaking.generate_rubric")
    def test_selftest_uses_openrouter_when_provider_selected(self, mock_generate):
        mock_generate.return_value = (
            RubricResult(
                fluency=3,
                cohesion=3,
                accuracy=3,
                range=3,
                overall=3,
                comments_fluency="ok",
                comments_cohesion="ok",
                comments_accuracy="ok",
                comments_range="ok",
                overall_comment="ok",
                on_topic=True,
            ),
            "{}",
        )
        payload = json.loads(assess_speaking.selftest(model="google/gemini-3.1-pro-preview", provider="openrouter"))
        self.assertEqual(payload["overall"], 3)

    def test_transcribe_requires_whisper_model(self):
        with mock.patch.object(asr, "WhisperModel", None):
            with self.assertRaises(RuntimeError):
                assess_speaking.transcribe(Path("sample.wav"))

    def test_transcribe_rewords_missing_socksio(self):
        class BrokenModel:
            def __init__(self, *args, **kwargs):
                raise ImportError("Using SOCKS proxy, but the 'socksio' package is not installed.")

        with mock.patch.object(asr, "WhisperModel", BrokenModel):
            with self.assertRaises(RuntimeError) as ctx:
                assess_speaking.transcribe(Path("sample.wav"))
        self.assertIn("SOCKS proxy detected", str(ctx.exception))

    def test_transcribe_rewords_proxy_download_failure(self):
        class ProxyError(Exception):
            __module__ = "httpx"

        class BrokenModel:
            def __init__(self, *args, **kwargs):
                raise ProxyError("403 Forbidden")

        with mock.patch.object(asr, "WhisperModel", BrokenModel):
            with self.assertRaises(RuntimeError) as ctx:
                assess_speaking.transcribe(Path("sample.wav"))
        self.assertIn("Whisper model download failed", str(ctx.exception))

    def test_transcribe_collects_segments(self):
        class DummyWord:
            def __init__(self, word, start, end):
                self.word = word
                self.start = start
                self.end = end

        class DummySegment:
            def __init__(self, text, words):
                self.text = text
                self.words = words

        class DummyInfo:
            language = "it"
            language_probability = 0.99

        class DummyModel:
            def __init__(self, *args, **kwargs):
                pass

            def transcribe(self, path, **kwargs):
                segments = [
                    DummySegment(
                        " Ciao mondo ",
                        [DummyWord("Ciao", 0.0, 0.4), DummyWord("Mondo", 0.4, 0.8)],
                    )
                ]
                return segments, DummyInfo()

        with mock.patch.object(asr, "WhisperModel", DummyModel):
            result = assess_speaking.transcribe(Path("sample.wav"), model_size="tiny")
        self.assertEqual(result["text"], "Ciao mondo")
        self.assertEqual(result["detected_language"], "it")
        self.assertEqual(
            result["words"],
            [
                {"t0": 0.0, "t1": 0.4, "text": "ciao"},
                {"t0": 0.4, "t1": 0.8, "text": "mondo"},
            ],
        )


class LmsConfigTests(unittest.TestCase):
    def test_resolve_lms_token_prefers_cli_token(self):
        with mock.patch.dict("os.environ", {"CANVAS_TOKEN": "env-token"}, clear=False):
            token, source = assess_speaking.resolve_lms_token("canvas", "cli-token")
        self.assertEqual(token, "cli-token")
        self.assertEqual(source, "cli")


class RunAssessmentTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(assess_speaking, "generate_tutor", return_value=(_sample_tutor(), "{}"))
        self.mock_tutor = patcher.start()
        self.addCleanup(patcher.stop)

    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 60.0, "pauses": []})
    @mock.patch.object(assess_speaking, "transcribe")
    def test_local_context_overflow_warns_in_english_and_italian(self, transcribe, _audio):
        self.mock_tutor.side_effect = OllamaContextTooLongError()
        for language, words in (("en", "I visited my family last summer"),
                                ("it", "Ho visitato la mia famiglia questa estate")):
            transcribe.return_value = {"text": words, "detected_language": language,
                "language_probability": 0.99, "compute_type_used": "default", "compute_fallback_used": False,
                "words": [{"t0": i * 5.0, "t1": (i + 1) * 5.0, "text": word}
                          for i, word in enumerate(words.split())]}
            result = assess_speaking.run_assessment(Path("sample.wav"), provider="ollama", llm_model="fixture",
                expected_language=language, feedback_language=language, target_duration_sec=60.0)
            self.assertIn("llm_context_too_long", result["report"]["warnings"])
            self.assertNotIn("llm_unavailable", result["report"]["warnings"])
            self.assertEqual(result["transcript_full"], words)
            self.assertIn(OLLAMA_TOO_LONG_MESSAGE, result["report"]["errors"])

    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 60.0, "pauses": []})
    @mock.patch.object(assess_speaking, "transcribe")
    def test_local_ollama_does_not_reuse_v3_tutor_cache_as_v4(self, transcribe, _audio):
        from assessment_runtime.checkpoints import StageCache
        words = "I visited my family last summer"
        transcribe.return_value = {"text": words, "detected_language": "en", "language_probability": 0.99,
            "compute_type_used": "default", "compute_fallback_used": False,
            "words": [{"t0": i * 5.0, "t1": (i + 1) * 5.0, "text": word}
                      for i, word in enumerate(words.split())]}
        original_run = StageCache.run
        tutor_identity = {}
        def capture(cache, name, identity, produce):
            if name == "tutor":
                tutor_identity.update(identity)
            return original_run(cache, name, identity, produce)
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(StageCache, "run", capture):
            root = Path(temp)
            audio = root / "take.wav"
            audio.write_bytes(b"recording")
            cache = root / "stages"
            kwargs = {"provider": "ollama", "llm_model": "fixture", "expected_language": "en",
                      "feedback_language": "en", "target_duration_sec": 60.0, "stage_cache_dir": cache}
            assess_speaking.run_assessment(audio, **kwargs)
            self.assertEqual(tutor_identity["llm_inference_profile"], "ollama_native_schema_no_thinking_v4")
            manifest_path = cache / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            old_identity = {key: value for key, value in tutor_identity.items() if key != "llm_inference_profile"}
            manifest["stages"]["tutor"]["key"] = hashlib.sha256(
                json.dumps(old_identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
            manifest_path.write_text(json.dumps(manifest))
            assess_speaking.run_assessment(audio, **kwargs)
        self.assertEqual(self.mock_tutor.call_count, 2)
    @mock.patch.object(
        assess_speaking,
        "generate_coaching_summary",
        return_value=(
            mock.Mock(
                to_dict=mock.Mock(
                    return_value={
                        "strengths": ["Resti sul tema."],
                        "top_3_priorities": ["Più connettivi", "Meno filler", "Passato più stabile"],
                        "next_focus": "Ordina meglio gli eventi",
                        "next_exercise": "Racconta di nuovo il viaggio usando prima/poi/alla fine.",
                        "coach_summary": "Buona base, ma la sequenza narrativa va resa più chiara.",
                    }
                )
            ),
            '{"coach_summary":"ok"}',
        ),
    )
    @mock.patch.object(assess_speaking, "generate_feedback", return_value=[{"id": "res"}])
    @mock.patch.object(assess_speaking, "evaluate_baseline", return_value={"level": "B1", "passed": True})
    @mock.patch.object(
        assess_speaking,
        "generate_rubric",
        return_value=(
            RubricResult(
                fluency=4,
                cohesion=4,
                accuracy=3,
                range=4,
                overall=4,
                comments_fluency="ok",
                comments_cohesion="ok",
                comments_accuracy="ok",
                comments_range="ok",
                overall_comment="ok",
                on_topic=True,
            ),
            '{"overall":4,"on_topic":true}',
        ),
    )
    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 70.0, "pauses": [(5.0, 6.0, 1.0)]})
    @mock.patch.object(
        assess_speaking,
        "transcribe",
        return_value={
            "text": "parlo della mia città e dei trasporti pubblici",
            "detected_language": "it",
            "language_probability": 0.99,
            "compute_type_used": "default",
            "compute_fallback_used": False,
            "words": [
                {"t0": 0.0, "t1": 10.0, "text": "parlo"},
                {"t0": 10.0, "t1": 20.0, "text": "della"},
                {"t0": 20.0, "t1": 30.0, "text": "mia"},
                {"t0": 30.0, "t1": 40.0, "text": "città"},
                {"t0": 40.0, "t1": 69.0, "text": "trasporti"},
            ],
        },
    )
    def test_run_assessment_returns_legacy_payload_plus_report(
        self,
        _mock_transcribe,
        _mock_audio,
        _mock_generate_rubric,
        _mock_baseline,
        _mock_feedback,
        _mock_generate_coaching,
    ):
        result = assess_speaking.run_assessment(
            Path("sample.wav"),
            llm_model="google/gemini-3.1-pro-preview",
            provider="openrouter",
            feedback_enabled=True,
            target_cefr="B1",
            expected_language="it",
            theme="la mia città",
            target_duration_sec=60.0,
        )
        self.assertEqual(_mock_transcribe.call_args.kwargs["language"], "it")
        self.assertIn("metrics", result)
        self.assertEqual(result["transcript_preview"], "parlo della mia città e dei trasporti pubblici")
        self.assertIn("baseline_comparison", result)
        self.assertIn("suggested_training", result)
        self.assertIn("report", result)
        self.assertEqual(result["report"]["input"]["provider"], "openrouter")
        self.assertEqual(result["report"]["scores"]["mode"], "hybrid")
        self.assertEqual(result["report"]["input"]["transcription_basis"], "automatic_asr")
        self.assertEqual(result["report"]["input"]["asr_decoding_policy"], "local_v2")
        self.assertIn("automatic transcription", result["report"]["input"]["transcription_caveat"])
        self.assertIsNotNone(result["report"]["coaching"])
        self.assertEqual(len(result["report"]["coaching"]["top_3_priorities"]), 3)
        self.assertFalse(result["report"]["requires_human_review"])

    def test_resolve_model_uses_pinned_openrouter_rubric_model(self):
        settings = assess_speaking.Settings(openrouter_rubric_model="anthropic/claude-sonnet-4.5")
        self.assertEqual(
            assess_speaking._resolve_model("openrouter", None, settings),
            "anthropic/claude-sonnet-4.5",
        )

    def test_german_backend_run_skips_compact_coaching_before_provider_call(self):
        asr = {
            "text": "Ich spreche über meine Stadt und den öffentlichen Verkehr.",
            "detected_language": "de", "language_probability": 0.99,
            "compute_type_used": "default", "compute_fallback_used": False,
            "words": [{"t0": 0.0, "t1": 1.0, "text": word} for word in
                      ("Ich", "spreche", "über", "meine", "Stadt", "und", "den", "Verkehr")],
        }
        rubric = RubricResult(
            fluency=4, cohesion=4, accuracy=4, range=4, overall=4,
            comments_fluency="ok", comments_cohesion="ok", comments_accuracy="ok",
            comments_range="ok", overall_comment="ok", on_topic=True,
        )
        with mock.patch.object(assess_speaking, "transcribe", return_value=asr), \
             mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 70.0, "pauses": []}), \
             mock.patch.object(assess_speaking, "generate_rubric", return_value=(rubric, "{}")), \
             mock.patch.object(assess_speaking, "generate_coaching_summary") as coaching_call:
            result = assess_speaking.run_assessment(
                Path("synthetic.wav"), provider="ollama", llm_model="fixture",
                expected_language="de", feedback_language="de", target_duration_sec=60.0,
            )
        coaching_call.assert_not_called()
        self.mock_tutor.assert_called_once()
        self.assertIsNotNone(result["report"]["tutor"])

    @mock.patch.object(assess_speaking, "generate_rubric")
    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 30.0, "pauses": []})
    @mock.patch.object(
        assess_speaking,
        "transcribe",
        return_value={
            "text": "I am talking about my city.",
            "detected_language": "en",
            "language_probability": 0.95,
            "compute_type_used": "default",
            "compute_fallback_used": False,
            "words": [
                {"t0": 0.0, "t1": 3.0, "text": "i"},
                {"t0": 3.0, "t1": 6.0, "text": "am"},
                {"t0": 6.0, "t1": 9.0, "text": "talking"},
                {"t0": 9.0, "t1": 12.0, "text": "about"},
                {"t0": 12.0, "t1": 15.0, "text": "city"},
            ],
        },
    )
    def test_run_assessment_skips_llm_on_language_mismatch(self, _mock_transcribe, _mock_audio, mock_generate):
        result = assess_speaking.run_assessment(
            Path("sample.wav"),
            llm_model="google/gemini-3.1-pro-preview",
            provider="openrouter",
            expected_language="it",
        )
        self.assertTrue(result["report"]["requires_human_review"])
        self.assertIn("language_mismatch", result["report"]["warnings"])
        self.assertIsNone(result["report"]["rubric"])
        self.assertIsNone(result["report"]["checks"]["topic_pass"])
        self.assertLessEqual(result["report"]["scores"]["final"], 2.5)
        self.assertEqual(len(result["report"]["coaching"]["top_3_priorities"]), 3)
        mock_generate.assert_not_called()

    @mock.patch.object(
        assess_speaking,
        "generate_coaching_summary",
        return_value=(
            mock.Mock(
                to_dict=mock.Mock(
                    return_value={
                        "strengths": ["Hai completato il tentativo."],
                        "top_3_priorities": [
                            "Usa piu italiano",
                            "Aggiungi dettagli",
                            "Parla piu a lungo",
                        ],
                        "next_focus": "Usa piu italiano",
                        "next_exercise": "Ripeti il tema in italiano.",
                        "coach_summary": "Serve una verifica linguistica piu affidabile.",
                    }
                )
            ),
            '{"coach_summary":"ok"}',
        ),
    )
    @mock.patch.object(
        assess_speaking,
        "generate_rubric",
        return_value=(
            RubricResult(
                fluency=1,
                cohesion=1,
                accuracy=1,
                range=1,
                overall=1,
                comments_fluency="nonsense",
                comments_cohesion="nonsense",
                comments_accuracy="nonsense",
                comments_range="nonsense",
                overall_comment="nonsense",
                on_topic=False,
                topic_relevance_score=1,
                language_ok=False,
                recurring_grammar_errors=[],
                coherence_issues=[],
                lexical_gaps=[],
                evidence_quotes=["blah blah"],
                confidence="high",
            ),
            '{"overall":1,"language_ok":false}',
        ),
    )
    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 45.0, "pauses": []})
    @mock.patch.object(
        assess_speaking,
        "transcribe",
        return_value={
            "text": "blah blah ta da doo doo",
            "detected_language": "en",
            "language_probability": 0.30,
            "compute_type_used": "default",
            "compute_fallback_used": False,
            "words": [
                {"t0": 0.0, "t1": 5.0, "text": "blah"},
                {"t0": 5.0, "t1": 10.0, "text": "blah"},
                {"t0": 10.0, "t1": 15.0, "text": "ta"},
                {"t0": 15.0, "t1": 20.0, "text": "da"},
                {"t0": 20.0, "t1": 25.0, "text": "doo"},
                {"t0": 25.0, "t1": 30.0, "text": "doo"},
            ],
        },
    )
    def test_run_assessment_lets_llm_judge_low_confidence_language_mismatch(
        self,
        _mock_transcribe,
        _mock_audio,
        mock_generate,
        _mock_generate_coaching,
    ):
        self.mock_tutor.return_value = (_sample_tutor(score=1, on_topic=False, language_ok=False), "{}")
        result = assess_speaking.run_assessment(
            Path("sample.wav"),
            llm_model="google/gemini-3.1-pro-preview",
            provider="openrouter",
            expected_language="it",
            target_cefr="B1",
        )
        report = result["report"]
        self.assertTrue(report["requires_human_review"])
        self.assertIn("language_detection_uncertain", report["warnings"])
        self.assertNotIn("llm_skipped_language_mismatch", report["warnings"])
        self.assertFalse(report["checks"]["language_pass"])
        self.assertFalse(report["checks"]["content_validity_pass"])
        self.assertEqual(report["scores"]["mode"], "hybrid")
        self.assertFalse(result["baseline_comparison"]["valid"])
        self.mock_tutor.assert_called_once()

    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 30.0, "pauses": []})
    @mock.patch.object(
        assess_speaking,
        "transcribe",
        return_value={
            "text": "Eins, zwei, drei.",
            "detected_language": "de",
            "language_probability": 0.99,
            "compute_type_used": "default",
            "compute_fallback_used": False,
            "words": [
                {"t0": 0.0, "t1": 1.0, "text": "eins"},
                {"t0": 1.0, "t1": 2.0, "text": "zwei"},
                {"t0": 2.0, "t1": 3.0, "text": "drei"},
            ],
        },
    )
    def test_run_assessment_language_mismatch_mentions_short_transcript_in_fallback_coaching(self, _mock_transcribe, _mock_audio):
        result = assess_speaking.run_assessment(
            Path("sample.wav"),
            expected_language="it",
            feedback_language="de",
            theme="cambiamento climatico",
            target_duration_sec=180,
        )
        self.assertEqual(result["transcript_full"], "Eins, zwei, drei.")
        self.assertIsNone(result["report"]["checks"]["topic_pass"])
        self.assertIn("Eins, zwei, drei.", result["report"]["coaching"]["coach_summary"])
        self.assertIn("Deutsch", result["report"]["coaching"]["coach_summary"])

    @mock.patch.object(assess_speaking, "generate_coaching_summary", side_effect=LLMClientError("coach timeout"))
    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 50.0, "pauses": []})
    @mock.patch.object(
        assess_speaking,
        "transcribe",
        return_value={
            "text": "parlo della mia città e dei trasporti pubblici",
            "detected_language": "it",
            "language_probability": 0.99,
            "compute_type_used": "default",
            "compute_fallback_used": False,
            "words": [
                {"t0": 0.0, "t1": 10.0, "text": "parlo"},
                {"t0": 10.0, "t1": 20.0, "text": "della"},
                {"t0": 20.0, "t1": 30.0, "text": "mia"},
                {"t0": 30.0, "t1": 40.0, "text": "città"},
                {"t0": 40.0, "t1": 49.0, "text": "trasporti"},
            ],
        },
    )
    @mock.patch.object(
        assess_speaking,
        "generate_rubric",
        return_value=(
            RubricResult(
                fluency=4,
                cohesion=4,
                accuracy=3,
                range=4,
                overall=4,
                comments_fluency="ok",
                comments_cohesion="ok",
                comments_accuracy="ok",
                comments_range="ok",
                overall_comment="ok",
                on_topic=True,
            ),
            '{"overall":4}',
        ),
    )
    def test_run_assessment_uses_fallback_when_coaching_call_fails(
        self,
        _mock_generate_rubric,
        _mock_transcribe,
        _mock_audio,
        _mock_generate_coaching,
    ):
        self.mock_tutor.side_effect = LLMClientError("Tutor timeout")
        result = assess_speaking.run_assessment(
            Path("sample.wav"), llm_model="google/gemini-3.1-pro-preview", provider="openrouter", llm_timeout_sec=3.0,
        )
        self.assertIn("llm_unavailable", result["report"]["warnings"])
        self.assertIn("Tutor timeout", " ".join(result["report"]["errors"]))
        self.assertEqual(len(result["report"]["coaching"]["top_3_priorities"]), 3)
        self.assertEqual(result["report"]["scores"]["mode"], "deterministic_only")

    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 50.0, "pauses": []})
    @mock.patch.object(
        assess_speaking,
        "transcribe",
        return_value={
            "text": "parlo della mia città e dei trasporti pubblici",
            "detected_language": "it",
            "language_probability": 0.99,
            "compute_type_used": "default",
            "compute_fallback_used": False,
            "words": [
                {"t0": 0.0, "t1": 10.0, "text": "parlo"},
                {"t0": 10.0, "t1": 20.0, "text": "della"},
                {"t0": 20.0, "t1": 30.0, "text": "mia"},
                {"t0": 30.0, "t1": 40.0, "text": "città"},
                {"t0": 40.0, "t1": 49.0, "text": "trasporti"},
            ],
        },
    )
    @mock.patch.object(assess_speaking, "generate_rubric", side_effect=LLMClientError("Request timed out after 3.0s"))
    def test_run_assessment_marks_timeout_as_degraded(self, _mock_generate, _mock_transcribe, _mock_audio):
        self.mock_tutor.side_effect = LLMClientError("Request timed out after 3.0s")
        result = assess_speaking.run_assessment(
            Path("sample.wav"),
            llm_model="google/gemini-3.1-pro-preview",
            provider="openrouter",
            llm_timeout_sec=3.0,
        )
        self.assertIn("llm_unavailable", result["report"]["warnings"])
        self.assertIn("timed out", " ".join(result["report"]["errors"]))
        self.assertTrue(result["report"]["requires_human_review"])
        self.assertEqual(result["report"]["scores"]["mode"], "deterministic_only")
        self.assertEqual(len(result["report"]["coaching"]["top_3_priorities"]), 3)

    @mock.patch.object(
        assess_speaking,
        "generate_coaching_summary",
        return_value=(
            mock.Mock(
                to_dict=mock.Mock(
                    return_value={
                        "strengths": ["Tema rispettato."],
                        "top_3_priorities": ["Più dettagli", "Più connettivi", "Meno filler"],
                        "next_focus": "Più dettagli",
                        "next_exercise": "Ripeti il tema con più dettagli concreti.",
                        "coach_summary": "Buona base.",
                    }
                )
            ),
            '{"coach_summary":"ok"}',
        ),
    )
    @mock.patch.object(assess_speaking, "generate_rubric", return_value=(RubricResult.from_dict(_sample_report()["rubric"]), json.dumps(_sample_report()["rubric"])))
    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 40.0, "pauses": [(1.0, 2.0, 1.0)]})
    @mock.patch.object(
        assess_speaking,
        "transcribe",
        return_value={
            "text": "ciao mondo adesso parlo della mia città",
            "detected_language": "it",
            "language_probability": 0.99,
            "compute_type_used": "default",
            "compute_fallback_used": False,
            "words": [
                {"t0": 0.0, "t1": 1.0, "text": "ciao"},
                {"t0": 1.0, "t1": 2.0, "text": "mondo"},
                {"t0": 2.0, "t1": 3.0, "text": "adesso"},
                {"t0": 3.0, "t1": 4.0, "text": "parlo"},
                {"t0": 4.0, "t1": 5.0, "text": "della"},
                {"t0": 5.0, "t1": 6.0, "text": "mia"},
                {"t0": 6.0, "t1": 7.0, "text": "città"},
            ],
        },
    )
    def test_run_assessment_explicit_ollama_path_still_builds_report(
        self,
        _mock_transcribe,
        _mock_audio,
        _mock_call,
        _mock_generate_coaching,
    ):
        result = assess_speaking.run_assessment(Path("sample.wav"), llm_model="llama3.1", provider="ollama")
        self.assertEqual(result["report"]["input"]["provider"], "ollama")
        self.assertEqual(result["report"]["input"]["feedback_claim_policy"], "bounded_text_claims_v3")
        self.assertEqual(self.mock_tutor.call_args.kwargs["timeout_sec"], assess_speaking.Settings.from_env().llm_timeout_sec)
        self.assertEqual(result["report"]["scores"]["mode"], "hybrid")
        self.assertIsNotNone(result["report"]["coaching"])
        self.assertIn("llm_rubric", result)
        prompt = self.mock_tutor.call_args.kwargs["prompt"]
        self.assertIn(_mock_transcribe.return_value["text"], prompt)
        self.assertEqual(result["report"]["input"]["coaching_prompt_version"], TUTOR_PROMPT_VERSION)

    def test_run_assessment_dry_run_returns_stubbed_payload(self):
        result = assess_speaking.run_assessment(
            Path("sample.wav"),
            llm_model="llama3.1",
            target_cefr="B2",
            dry_run=True,
        )
        self.assertEqual(result["report"]["warnings"], ["dry_run"])
        self.assertTrue(result["report"]["requires_human_review"])
        self.assertEqual(result["report"]["input"]["whisper_model"], "large-v3-turbo")
        self.assertEqual(result["report"]["scores"]["mode"], "deterministic_only")
        self.assertEqual(len(result["report"]["coaching"]["top_3_priorities"]), 3)
        self.assertIn("baseline_comparison", result)

    @mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 45.0, "pauses": [(10.0, 10.6, 0.6)]})
    @mock.patch.object(
        assess_speaking,
        "transcribe",
        return_value={
            "text": "However I think that if we work remotely we can focus more clearly on our goals.",
            "detected_language": "en",
            "language_probability": 0.98,
            "compute_type_used": "default",
            "compute_fallback_used": False,
            "words": [
                {"t0": 0.0, "t1": 4.0, "text": "however"},
                {"t0": 4.0, "t1": 8.0, "text": "i"},
                {"t0": 8.0, "t1": 12.0, "text": "think"},
                {"t0": 12.0, "t1": 16.0, "text": "that"},
                {"t0": 16.0, "t1": 20.0, "text": "if"},
                {"t0": 20.0, "t1": 24.0, "text": "we"},
                {"t0": 24.0, "t1": 28.0, "text": "work"},
                {"t0": 28.0, "t1": 32.0, "text": "remotely"},
                {"t0": 32.0, "t1": 36.0, "text": "focus"},
            ],
        },
    )
    @mock.patch.object(
        assess_speaking,
        "generate_rubric",
        return_value=(
            RubricResult(
                fluency=4,
                cohesion=4,
                accuracy=4,
                range=5,
                overall=4,
                comments_fluency="ok",
                comments_cohesion="ok",
                comments_accuracy="ok",
                comments_range="ok",
                overall_comment="ok",
                on_topic=True,
                topic_relevance_score=5,
                language_ok=True,
                recurring_grammar_errors=[],
                coherence_issues=[],
                lexical_gaps=[],
                evidence_quotes=["However I think"],
                confidence="high",
            ),
            '{"overall":4}',
        ),
    )
    @mock.patch.object(
        assess_speaking,
        "generate_coaching_summary",
        return_value=(
            mock.Mock(
                to_dict=mock.Mock(
                    return_value={
                        "strengths": ["Strong structure."],
                        "top_3_priorities": ["Add detail", "Use more examples", "Keep pace steady"],
                        "next_focus": "Add detail",
                        "next_exercise": "Repeat the prompt with one concrete example.",
                        "coach_summary": "Strong answer.",
                    }
                )
            ),
            '{"coach_summary":"ok"}',
        ),
    )
    def test_run_assessment_adds_provisional_english_dimension_scores(
        self,
        _mock_coaching,
        _mock_rubric,
        _mock_transcribe,
        _mock_audio,
    ):
        result = assess_speaking.run_assessment(
            Path("sample.wav"),
            llm_model="google/gemini-3.1-pro-preview",
            provider="openrouter",
            expected_language="en",
            theme="remote work",
            task_family="opinion_monologue",
            target_duration_sec=45.0,
        )
        scores = result["report"]["scores"]
        self.assertEqual(scores["scorer_version"], "hybrid_language_profile_v2")
        self.assertEqual(scores["language_profile_key"], "en_live")
        self.assertEqual(scores["language_profile_version"], "language_profile_en_v3_live")
        self.assertIn("dimensions", scores)
        self.assertIn("cefr_estimate", scores)
        self.assertEqual(scores["cefr_estimate"]["language"], "en")
        self.assertFalse(scores["cefr_estimate"]["calibrated"])
        self.assertEqual(result["report"]["input"]["language_profile"], "en")
        self.assertEqual(result["report"]["input"]["language_profile_key"], "en_live")

    def test_run_assessment_uses_italian_live_profile_by_default(self):
        result = assess_speaking.run_assessment(
            Path("sample.wav"),
            llm_model="google/gemini-3.1-pro-preview",
            provider="openrouter",
            expected_language="it",
            dry_run=True,
        )
        scores = result["report"]["scores"]
        report_input = result["report"]["input"]
        self.assertEqual(scores["language_profile_key"], "it_live")
        self.assertEqual(scores["language_profile_version"], "language_profile_it_v2_live")
        self.assertEqual(report_input["language_profile_key"], "it_live")
        self.assertEqual(report_input["language_profile_version"], "language_profile_it_v2_live")


class MainCliTests(unittest.TestCase):
    def test_main_without_arguments_exits(self):
        buf = io.StringIO()
        with mock.patch("sys.argv", ["assess_speaking.py"]), contextlib.redirect_stderr(buf):
            with self.assertRaises(SystemExit) as exc:
                assess_speaking.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("Bitte Audio-Datei", buf.getvalue())

    def test_main_list_ollama(self):
        buf = io.StringIO()
        with (
            mock.patch("sys.argv", ["assess_speaking.py", "--list-ollama"]),
            mock.patch.object(assess_speaking, "list_ollama_models", return_value="models"),
            contextlib.redirect_stdout(buf),
        ):
            assess_speaking.main()
        self.assertEqual(buf.getvalue().strip(), "models")

    def test_main_selftest(self):
        buf = io.StringIO()
        with (
            mock.patch("sys.argv", ["assess_speaking.py", "--selftest", "--provider", "ollama", "--llm-model", "llama3.1"]),
            mock.patch.object(assess_speaking, "selftest", return_value='{"ok": true}'),
            contextlib.redirect_stdout(buf),
        ):
            assess_speaking.main()
        self.assertEqual(buf.getvalue().strip(), '{"ok": true}')

    @mock.patch("assess_speaking.run_assessment")
    def test_main_normalizes_none_as_disabled_asr_fallback(self, mock_run_assessment):
        mock_run_assessment.return_value = {
            "metrics": _sample_report()["metrics"],
            "transcript_full": "ciao mondo",
            "transcript_preview": "ciao mondo",
            "llm_rubric": json.dumps(_sample_report()["rubric"]),
            "report": _sample_report(),
        }
        stdout = io.StringIO()
        stderr = io.StringIO()
        args = [
            "assess_speaking.py",
            "sample.wav",
            "--no-log",
            "--asr-fallback-compute-type",
            "none",
        ]
        with (
            mock.patch("sys.argv", args),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            assess_speaking.main()
        self.assertIsNone(mock_run_assessment.call_args.kwargs["asr_fallback_compute_type"])

    @mock.patch("assess_speaking.run_assessment")
    def test_main_passes_feedback_language_to_run_assessment(self, mock_run_assessment):
        mock_run_assessment.return_value = {
            "metrics": _sample_report()["metrics"],
            "transcript_full": "ciao mondo",
            "transcript_preview": "ciao mondo",
            "llm_rubric": json.dumps(_sample_report()["rubric"]),
            "report": _sample_report(),
        }
        stdout = io.StringIO()
        stderr = io.StringIO()
        args = [
            "assess_speaking.py",
            "sample.wav",
            "--no-log",
            "--expected-language",
            "it",
            "--feedback-language",
            "en",
        ]
        with (
            mock.patch("sys.argv", args),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            assess_speaking.main()
        self.assertEqual(mock_run_assessment.call_args.kwargs["feedback_language"], "en")

    def test_cli_ollama_uses_direct_assessment_path_in_english_and_italian(self):
        from assessment_runtime.runner import AssessmentRunResult
        result = AssessmentRunResult(meta={}, output={}, stdout_json="{}", report={},
                                     report_path=None, saved_payload={})
        for language in ("en", "it"):
            with (
                self.subTest(language=language),
                mock.patch("sys.argv", ["assess_speaking.py", "sample.wav", "--no-log", "--provider", "ollama",
                                       "--llm-model", "fixture", "--expected-language", language,
                                       "--feedback-language", language]),
                mock.patch("assessment_runtime.runner.execute_assessment_run", return_value=result) as execute,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                assess_speaking.main()
            request = execute.call_args.args[0]
            self.assertEqual(request.provider, "ollama")
            self.assertEqual(request.expected_language, language)
            self.assertFalse(request.cloud_broker)

    @mock.patch("assess_speaking.run_assessment")
    def test_main_passes_language_profile_key_to_run_assessment(self, mock_run_assessment):
        mock_run_assessment.return_value = {
            "metrics": _sample_report()["metrics"],
            "transcript_full": "ciao mondo",
            "transcript_preview": "ciao mondo",
            "llm_rubric": json.dumps(_sample_report()["rubric"]),
            "report": _sample_report(),
        }
        stdout = io.StringIO()
        stderr = io.StringIO()
        args = [
            "assess_speaking.py",
            "sample.wav",
            "--no-log",
            "--expected-language",
            "en",
            "--language-profile-key",
            "en",
        ]
        with (
            mock.patch("sys.argv", args),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            assess_speaking.main()
        self.assertEqual(mock_run_assessment.call_args.kwargs["language_profile_key"], "en")

    @mock.patch("assess_speaking.run_assessment")
    def test_main_lms_dry_run_uses_env_token_and_skips_upload(self, mock_run_assessment):
        stdout = io.StringIO()
        stderr = io.StringIO()
        mock_run_assessment.return_value = {
            "metrics": {"word_count": 4, "duration_sec": 5.0, "wpm": 48.0},
            "transcript_full": "ciao",
            "transcript_preview": "ciao",
            "llm_rubric": '{"overall": 4}',
            "report": _sample_report(),
        }
        args = [
            "assess_speaking.py",
            "sample.wav",
            "--no-log",
            "--lms-type",
            "canvas",
            "--lms-url",
            "https://canvas.example.edu",
            "--lms-course-id",
            "7",
            "--lms-assign-id",
            "42",
            "--lms-dry-run",
        ]
        with (
            mock.patch("sys.argv", args),
            mock.patch.dict("os.environ", {"CANVAS_TOKEN": "env-token"}, clear=False),
            mock.patch.object(assess_speaking, "upload_to_canvas") as mock_upload,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            assess_speaking.main()
        mock_upload.assert_not_called()
        self.assertIn('"metrics"', stdout.getvalue())
        self.assertIn("[lms] Dry run:", stderr.getvalue())
        self.assertIn('"token_source": "env:CANVAS_TOKEN"', stderr.getvalue())

    @mock.patch("assess_speaking.run_assessment")
    def test_main_logs_history_with_report_payload(self, mock_run_assessment):
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_run_assessment.return_value = {
                "metrics": _sample_report()["metrics"],
                "transcript_full": "ciao mondo",
                "transcript_preview": "ciao mondo",
                "llm_rubric": json.dumps(_sample_report()["rubric"]),
                "report": _sample_report(),
            }
            stdout = io.StringIO()
            stderr = io.StringIO()
            args = [
                "assess_speaking.py",
                "sample.wav",
                "--log-dir",
                tmpdir,
                "--theme",
                "la mia città",
            ]
            with (
                mock.patch("sys.argv", args),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                assess_speaking.main()
            payload = json.loads(stdout.getvalue())
            self.assertIn("report", payload)
            history = Path(tmpdir) / "history.csv"
            sessions = Path(tmpdir) / "sessions.jsonl"
            self.assertTrue(history.exists())
            self.assertTrue(sessions.exists())
            history_body = history.read_text(encoding="utf-8")
            self.assertIn("session_id", history_body)
            self.assertIn("speaker_id", history_body)
            self.assertIn("task_family", history_body)
            self.assertIn("top_priority_1", history_body)
            session_lines = [line for line in sessions.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(session_lines), 1)
            session_payload = json.loads(session_lines[0])
            self.assertEqual(session_payload["session_id"], "sess-123")
            self.assertIn("Ergebnis gespeichert", stderr.getvalue())

    @mock.patch("assess_speaking.run_assessment")
    def test_main_does_not_compare_legacy_history_without_provenance(self, mock_run_assessment):
        with tempfile.TemporaryDirectory() as tmpdir:
            history = Path(tmpdir) / "history.csv"
            history.write_text(
                ",".join(assess_speaking.HISTORY_FIELDNAMES) + "\n"
                "2026-03-01T10:00:00,sess-122,2,bern,it,travel_narrative,trip,old.wav,large-v3,gemini,week1,180,50,90,75,true,true,true,3,3,3,3,3.0,3.1,3,false,Più connettivi,Meno filler,Più dettagli,preposition_choice,missing_sequence_markers,/tmp/old.json\n",
                encoding="utf-8",
            )
            report = _sample_report()
            report["rubric"]["recurring_grammar_errors"] = [
                {
                    "category": "preposition_choice",
                    "explanation": "Confusione con in/a.",
                    "examples": ["sono andato a Spagna"],
                }
            ]
            mock_run_assessment.return_value = {
                "metrics": report["metrics"],
                "transcript_full": "ciao mondo",
                "transcript_preview": "ciao mondo",
                "llm_rubric": json.dumps(report["rubric"]),
                "report": report,
            }
            stdout = io.StringIO()
            args = [
                "assess_speaking.py",
                "sample.wav",
                "--log-dir",
                tmpdir,
                "--speaker-id",
                "bern",
                "--task-family",
                "travel_narrative",
            ]
            with mock.patch("sys.argv", args), contextlib.redirect_stdout(stdout):
                assess_speaking.main()
            payload = json.loads(stdout.getvalue())
            self.assertIsNone(payload["report"].get("progress_delta"))

    def test_append_history_rejects_legacy_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            history = Path(tmpdir) / "history.csv"
            history.write_text(
                "timestamp,audio,whisper,llm,label,duration_sec,wpm,word_count,overall,report_path\n"
                "2025-10-06T14:58:01,travel_story.wav,large-v3,llama3.1,baseline,43.09,95.9,54,3.5,/path/to/1.json\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "Unsupported history.csv schema"):
                assess_speaking.append_history(
                    history,
                    {
                        "timestamp": "2026-03-07T10:00:00",
                        "session_id": "sess-123",
                        "schema_version": 2,
                        "speaker_id": "bern",
                        "task_family": "travel_narrative",
                        "theme": "trip",
                        "audio": "new.wav",
                        "whisper": "large-v3",
                        "llm": "google/gemini-3.1-pro-preview",
                        "label": "week2",
                        "target_duration_sec": 180,
                        "duration_sec": 60,
                        "wpm": 100,
                        "word_count": 100,
                        "duration_pass": True,
                        "topic_pass": True,
                        "language_pass": True,
                        "fluency": 4,
                        "cohesion": 4,
                        "accuracy": 4,
                        "range": 4,
                        "overall": 4,
                        "final_score": 4.1,
                        "band": 4,
                        "requires_human_review": False,
                        "top_priority_1": "Più connettivi",
                        "top_priority_2": "Meno filler",
                        "top_priority_3": "Più dettagli",
                        "grammar_error_categories": "preposition_choice",
                        "coherence_issue_categories": "missing_sequence_markers",
                        "report_path": "/path/to/2.json",
                    },
                )
            body = history.read_text(encoding="utf-8")
            self.assertEqual(body.splitlines()[0], "timestamp,audio,whisper,llm,label,duration_sec,wpm,word_count,overall,report_path")
            self.assertEqual(len(body.splitlines()), 2)


class ConvertToWavTests(unittest.TestCase):
    class _NamedTempFileStub:
        def __init__(self, path: Path):
            self.name = str(path)
            self._path = path

        def __enter__(self):
            self._path.touch()
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    @mock.patch("assessment_runtime.media.write_wav", side_effect=FileNotFoundError("missing file"))
    def test_convert_to_wav_cleans_up_missing_input(self, _mock_run):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_wav = Path(tmpdir) / "in-conversion.wav"
            with mock.patch(
                "assess_speaking.tempfile.NamedTemporaryFile",
                return_value=self._NamedTempFileStub(tmp_wav),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    assess_speaking._convert_to_wav(Path("in.mp3"))
        self.assertIn("Audio conversion failed", str(ctx.exception))
        self.assertFalse(tmp_wav.exists())

    @mock.patch(
        "assessment_runtime.media.write_wav",
        side_effect=ValueError("bad input"),
    )
    def test_convert_to_wav_handles_decoder_failure(self, _mock_run):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_wav = Path(tmpdir) / "broken-conversion.wav"
            with mock.patch(
                "assess_speaking.tempfile.NamedTemporaryFile",
                return_value=self._NamedTempFileStub(tmp_wav),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    assess_speaking._convert_to_wav(Path("broken.mp3"))
        self.assertIn("Audio conversion failed", str(ctx.exception))
        self.assertFalse(tmp_wav.exists())


if __name__ == "__main__":
    unittest.main()
