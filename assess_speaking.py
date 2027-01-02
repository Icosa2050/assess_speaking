#!/usr/bin/env python3
"""CLI entrypoint for speaking assessment."""

from __future__ import annotations

from assessment_runtime.eligibility import annotate_report

import argparse
from collections import Counter
import csv
import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit
from uuid import uuid4

from assess_core.language_profiles import default_language_profile_key, resolve_language_profile
from assess_core.schemas import AssessmentReport, PRACTICE_LANGUAGES, REPORT_SCHEMA_VERSION, RubricResult, SchemaValidationError
from assess_core.settings import Settings
from app_core.runtime_providers import default_base_url, normalize_provider, resolved_base_url
from assessment_runtime.asr import available_asr_providers, transcribe as _transcribe
from assessment_runtime.feedback_claims import FEEDBACK_CLAIM_POLICY
from assessment_runtime.take_transcript import LOCAL_ASR_DECODING_POLICY, OutdatedTranscript, SnapshotChanged, read_transcript, _digest
from assessment_runtime.transcript_quality import TRANSCRIPT_QUALITY_POLICY, transcript_quality
from assessment_runtime.recording_policy import require_review_duration
from assessment_runtime.assessment_prompts import (
    COACHING_PROMPT_VERSION,
    PROMPT_VERSION,
    RUBRIC_PROMPT_VERSION,
    coaching_prompt,
    coaching_prompt_it as _coaching_prompt_it,
    rubric_prompt,
    rubric_prompt_it as _rubric_prompt_it,
    selftest_prompt_it,
)
from assessment_runtime.audio_features import load_audio_features as _load_audio_features
from assessment_runtime.dimension_scoring import aggregate_dimension_scores, score_dimensions
from assessment_runtime.feedback import build_fallback_coaching, generate_feedback
from assessment_runtime.llm_client import (
    LLMClientError,
    PaidTutorOutputLimitError,
    PaidTutorInvalidAnswerError,
    PaidTutorFormatError,
    PaidTutorRequestError,
    LLMSchemaError,
    LLMTranscriptUncertaintyError,
    OllamaContextTooLongError,
    OPENROUTER_INFERENCE_PROFILE,
    LMSTUDIO_INFERENCE_PROFILE,
    OLLAMA_INFERENCE_PROFILE,
    ollama_inference_profile,
    extract_json_object as _extract_json_object,
    generate_coaching_summary,
    generate_rubric,
    generate_tutor,
)
from assessment_runtime.tutor import TutorFeedback, TUTOR_PROMPT_VERSION, recent_recurring_errors, tutor_prompt
from assessment_runtime.lms import (
    build_canvas_submission_data,
    build_moodle_submission_data,
    upload_to_canvas,
    upload_to_moodle,
)
from assessment_runtime.metrics import metrics_from as _metrics_from
from assessment_runtime.scoring import compute_checks, deterministic_score, final_scores, rubric_score

# Heuristic CEFR baselines derived from the Council of Europe's global scale and
# EF SET can-do descriptions, with speaking-rate expectations anchored to the
# average conversational speed (120-150 wpm) reported by VirtualSpeech.
CEFR_BASELINES = {
    "B1": {
        "wpm_min": 80,
        "wpm_max": 130,
        "fillers_max": 6,
        "cohesion_min": 0,
        "complexity_min": 0,
        "notes": "Produce testo connesso su esperienze personali; ritmo ancora in sviluppo ma comprensibile.",
    },
    "B2": {
        "wpm_min": 100,
        "wpm_max": 150,
        "fillers_max": 4,
        "cohesion_min": 1,
        "complexity_min": 1,
        "notes": "Interazione fluida e spontanea con idee articolate su temi conosciuti.",
    },
    "C1": {
        "wpm_min": 110,
        "wpm_max": 160,
        "fillers_max": 3,
        "cohesion_min": 2,
        "complexity_min": 2,
        "notes": "Discorso ben strutturato e preciso, con uso flessibile del linguaggio.",
    },
}

LMS_TOKEN_ENVS = {
    "canvas": "CANVAS_TOKEN",
    "moodle": "MOODLE_TOKEN",
}

NONE_SENTINELS = {"", "none", "null"}
TRANSCRIPTION_BASIS = "automatic_asr"
TRANSCRIPTION_CAVEAT = "Assessment is based on automatic transcription and may contain ASR errors."
SCORING_MODEL_VERSION = "hybrid_language_profile_v2"
LANGUAGE_MISMATCH_CONFIDENCE_THRESHOLD = 0.75
HISTORY_FIELDNAMES = [
    "timestamp",
    "session_id",
    "schema_version",
    "speaker_id",
    "learning_language",
    "task_family",
    "theme",
    "audio",
    "whisper",
    "llm",
    "label",
    "target_duration_sec",
    "duration_sec",
    "wpm",
    "word_count",
    "duration_pass",
    "topic_pass",
    "language_pass",
    "fluency",
    "cohesion",
    "accuracy",
    "range",
    "overall",
    "final_score",
    "band",
    "requires_human_review",
    "top_priority_1",
    "top_priority_2",
    "top_priority_3",
    "grammar_error_categories",
    "coherence_issue_categories",
    "report_path",
]


def load_audio_features(wav_path: Path, threshold_offset_db: float = -10.0) -> dict:
    return _load_audio_features(wav_path, threshold_offset_db=threshold_offset_db)


def transcribe(
    path: Path,
    model_size: str = "large-v3-turbo",
    language: str | None = None,
    compute_type: str = "default",
    fallback_compute_type: str | None = "int8",
    *,
    asr_provider: str = "faster_whisper",
    file_strategy: str = "auto",
    chunk_duration_sec: float = 20 * 60,
    cached_only: bool = False,
    on_model_ready: Callable[[], None] | None = None,
) -> dict:
    return _transcribe(
        path,
        model_size=model_size,
        language=language,
        compute_type=compute_type,
        fallback_compute_type=fallback_compute_type,
        asr_provider=asr_provider,
        file_strategy=file_strategy,
        chunk_duration_sec=chunk_duration_sec,
        **({"cached_only": True} if cached_only else {}),
        **({"on_model_ready": on_model_ready} if on_model_ready is not None else {}),
    )


def metrics_from(
    words: list[dict],
    audio_feats: dict,
    *,
    language_code: str = "it",
    language_profile_key: str | None = None,
) -> dict:
    return _metrics_from(
        words,
        audio_feats,
        language_code=language_code,
        language_profile_key=language_profile_key,
    )


def rubric_prompt_it(transcript: str, metrics: dict, theme: str = "tema libero") -> str:
    return _rubric_prompt_it(transcript, metrics, theme)


def coaching_prompt_it(metrics: dict, rubric: dict, theme: str, target_sec: float) -> str:
    return _coaching_prompt_it(metrics, rubric, theme, target_sec)


def call_ollama(model: str, prompt: str, timeout_sec: float | None = None) -> str:
    """Compatibility helper using the same bounded, validated client as assessment jobs."""
    try:
        _rubric, raw = generate_rubric(
            provider="ollama", model=model, prompt=prompt,
            timeout_sec=timeout_sec if timeout_sec is not None else Settings.from_env().llm_timeout_sec,
            max_validation_retries=1,
        )
        return raw
    except LLMClientError as exc:
        return json.dumps({"error": "ollama_not_running_or_model_missing", "detail": str(exc)})


def list_ollama_models() -> str:
    try:
        proc = subprocess.run(
            ["curl", "-s", "http://localhost:11434/api/tags"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout
    except subprocess.CalledProcessError as exc:
        return json.dumps({"error": "ollama_tags_failed", "detail": exc.stderr})


def extract_rubric_json(payload: str) -> Optional[dict]:
    try:
        return _extract_json_object(payload)
    except SchemaValidationError:
        return None


def _normalize_optional_string(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if value.strip().lower() in NONE_SENTINELS:
        return None
    return value


def build_report_path(log_dir: Path, audio: Path, label: Optional[str], when: datetime) -> Path:
    timestamp = when.strftime("%Y%m%dT%H%M%S")
    slug_parts = [audio.stem.replace(" ", "_") or "audio"]
    if label:
        slug_parts.append(re.sub(r"[^a-zA-Z0-9_-]", "_", label.strip()) or "label")
    slug = "-".join(slug_parts)
    return log_dir / f"{timestamp}_{slug}.json"


def append_history(history_path: Path, row: dict) -> None:
    from app_core.cloud_policy import locked_file
    import tempfile
    with locked_file(history_path.with_suffix(".lock")):
        existing = []
        if history_path.exists():
            with history_path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != HISTORY_FIELDNAMES:
                    raise RuntimeError(f"Unsupported history.csv schema in {history_path}.")
                existing = list(reader)
        # A new analysis revision of one take replaces its journal pointer, not its retained report.
        existing = [prior for prior in existing if not row.get("session_id") or prior.get("session_id") != row["session_id"]]
        existing.append({key: row.get(key, "") for key in HISTORY_FIELDNAMES})
        fd, name = tempfile.mkstemp(dir=history_path.parent)
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDNAMES)
                writer.writeheader()
                writer.writerows(existing)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, history_path)
        finally:
            if os.path.exists(name):
                os.unlink(name)


def append_session_jsonl(sessions_path: Path, payload: dict) -> None:
    from app_core.cloud_policy import locked_file
    sessions_path.parent.mkdir(parents=True, exist_ok=True)
    with locked_file(sessions_path.with_suffix(".lock")), sessions_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _extract_issue_categories(rubric: dict | None, field: str) -> str:
    if not isinstance(rubric, dict):
        return ""
    issues = rubric.get(field)
    if not isinstance(issues, list):
        return ""
    categories = [item.get("category", "") for item in issues if isinstance(item, dict) and item.get("category")]
    return "|".join(categories)


def _report_grammar_categories(report: dict) -> str:
    if "transcript_uncertain" in (report.get("warnings") or []):
        return ""
    tutor = report.get("tutor")
    if isinstance(tutor, dict) and isinstance(tutor.get("errors"), list):
        from assessment_runtime.evidence import saved_grammar_categories
        return "|".join(saved_grammar_categories(report))
    return _extract_issue_categories(report.get("rubric"), "recurring_grammar_errors")


def _analysis_endpoint_local(base_url: str, *, provider: str, cloud_broker: bool = False) -> bool:
    if provider == "chatgpt_handoff":
        return True
    # Managed OpenRouter requests use the official endpoint even if a saved
    # connection carries a loopback URL from an older/manual setup.
    if cloud_broker and provider == "openrouter":
        return False
    host = urlsplit(base_url).hostname
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _parse_history_bool(value: str) -> Optional[bool]:
    lowered = str(value).strip().lower()
    if not lowered:
        return None
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    return None


def _parse_history_float(value: str) -> Optional[float]:
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _split_pipe_categories(value: str) -> list[str]:
    return [item.strip() for item in str(value).split("|") if item.strip()]


def build_progress_delta(history_path: Path, report: dict, *, practice: dict | None = None,
                         current_timestamp: str | None = None) -> Optional[dict]:
    speaker_id = str(report.get("input", {}).get("speaker_id") or "").strip()
    learning_language = str(report.get("input", {}).get("learning_language") or report.get("input", {}).get("expected_language") or "").strip().lower()
    task_family = str(report.get("input", {}).get("task_family") or "").strip()
    if not speaker_id or not task_family or not history_path.exists():
        return None

    with history_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        prior_rows = [
            row
            for row in reader
            if row.get("speaker_id", "").strip() == speaker_id
            and row.get("task_family", "").strip() == task_family
            and (
                not learning_language
                or not row.get("learning_language", "").strip()
                or row.get("learning_language", "").strip().lower() == learning_language
            )
        ]

    # CSV rows alone do not carry enough provenance to compare analysis settings.
    from assessment_runtime.comparison import comparable_history_rows
    prior_rows = comparable_history_rows(history_path, report, practice, prior_rows, current_timestamp)
    if not prior_rows:
        return None

    previous = prior_rows[-1]
    previous_priorities = [
        previous.get("top_priority_1", "").strip(),
        previous.get("top_priority_2", "").strip(),
        previous.get("top_priority_3", "").strip(),
    ]
    previous_priorities = [item for item in previous_priorities if item]
    latest_priorities = [item for item in (report.get("coaching", {}) or {}).get("top_3_priorities", []) if item]
    if not latest_priorities:
        latest_priorities = [str(item.get("why") or "") for item in (report.get("coaching", {}) or {}).get("fixes", [])
                             if isinstance(item, dict) and str(item.get("why") or "").strip()]

    current_grammar = _split_pipe_categories(_report_grammar_categories(report))
    current_coherence = _split_pipe_categories(
        _extract_issue_categories(report.get("rubric"), "coherence_issues")
    )

    grammar_counts = Counter()
    coherence_counts = Counter()
    from assessment_runtime.evidence import saved_grammar_categories
    for row in prior_rows:
        try:
            prior_payload = json.loads(Path(row["report_path"]).read_text(encoding="utf-8"))
            prior_report = prior_payload["report"]
            if isinstance(prior_report, dict):
                grammar_counts.update(saved_grammar_categories(prior_report, row.get("grammar_error_categories", "")))
        except (OSError, ValueError, KeyError, TypeError, UnicodeError):
            pass
        coherence_counts.update(_split_pipe_categories(row.get("coherence_issue_categories", "")))

    def _gate_change(key: str) -> str:
        current_value = bool(report.get("checks", {}).get(key))
        previous_value = _parse_history_bool(previous.get(key, ""))
        if previous_value is None:
            return "unknown"
        if previous_value == current_value:
            return "unchanged"
        return "improved" if current_value else "regressed"

    current_scores = report.get("scores", {})
    current_metrics = report.get("metrics", {})
    previous_final = _parse_history_float(previous.get("final_score", ""))
    previous_overall = _parse_history_float(previous.get("overall", ""))
    previous_wpm = _parse_history_float(previous.get("wpm", ""))

    def _delta(current_value: object, previous_value: Optional[float]) -> Optional[float]:
        try:
            current_float = float(current_value)
        except (TypeError, ValueError):
            return None
        if previous_value is None:
            return None
        return round(current_float - previous_value, 2)

    return {
        "comparison_verified": True,
        "comparison_scope": {
            "speaker_id": speaker_id,
            "learning_language": learning_language,
            "task_family": task_family,
        },
        "previous_session_id": previous.get("session_id", ""),
        "previous_timestamp": previous.get("timestamp", ""),
        "same_task_family_sessions_before": len(prior_rows),
        "score_delta": {
            "final": _delta(current_scores.get("final"), previous_final),
            "overall": _delta((report.get("rubric") or {}).get("overall"), previous_overall),
            "wpm": _delta(current_metrics.get("wpm"), previous_wpm),
        },
        "gate_delta": {
            "duration_pass": _gate_change("duration_pass"),
            "topic_pass": _gate_change("topic_pass"),
            "language_pass": _gate_change("language_pass"),
        },
        "latest_priorities": latest_priorities,
        "previous_priorities": previous_priorities,
        # Rephrasing advice does not establish that an issue appeared or was resolved.
        "new_priorities": [],
        "resolved_priorities": [],
        "repeating_grammar_categories": [item for item in current_grammar if grammar_counts[item] > 0],
        "repeating_coherence_categories": [item for item in current_coherence if coherence_counts[item] > 0],
    }


BASELINE_INVALIDATING_GATES = (
    "language_pass", "topic_pass", "content_validity_pass", "duration_pass", "min_words_pass",
)
BASELINE_REQUIRED_METRICS = ("wpm", "fillers")


def _baseline_invalidated_by(checks: dict | None) -> list[str]:
    if not isinstance(checks, dict):
        return []
    return [gate for gate in BASELINE_INVALIDATING_GATES if checks.get(gate) is False]


def _missing_required_baseline_metrics(metrics: dict) -> list[str]:
    return [metric for metric in BASELINE_REQUIRED_METRICS if metrics.get(metric) is None]


def _baseline_target(
    *,
    expected: object,
    actual: object,
    ok: bool | None = None,
    observed_only: bool = False,
    not_assessed: bool = False,
) -> dict:
    if not_assessed:
        return {
            "expected": expected,
            "actual": actual,
            "ok": None,
            "status": "not_assessed",
        }
    if observed_only:
        return {
            "expected": expected,
            "actual": actual,
            "ok": None,
            "status": "observed",
        }
    return {
        "expected": expected,
        "actual": actual,
        "ok": ok,
        "status": "pass" if ok else "fail",
    }


def evaluate_baseline(level: Optional[str], metrics: dict, *, checks: dict | None = None) -> Optional[dict]:
    if not level:
        return None
    cfg = CEFR_BASELINES.get(level.upper())
    if not cfg:
        return None
    invalidated_by = _baseline_invalidated_by(checks)
    # A missing content assessment cannot establish that mechanical metrics came
    # from meaningful speech (for example when a tiny transcript skips the LLM).
    unverified_gates = (
        [gate for gate in ("content_validity_pass", "language_pass")
         if checks.get(gate) is None and (gate == "content_validity_pass" or gate in checks)]
        if isinstance(checks, dict) else []
    )
    missing_required_metrics = _missing_required_baseline_metrics(metrics)
    invalidated = bool(invalidated_by)
    not_assessed = invalidated or bool(missing_required_metrics) or bool(unverified_gates)
    valid = not not_assessed

    def hard_target(metric: str, expected: str, predicate) -> dict:
        actual = metrics.get(metric)
        return _baseline_target(
            expected=expected,
            actual=actual,
            ok=False if actual is None else predicate(actual),
            not_assessed=not_assessed,
        )

    targets = {
        "wpm": hard_target(
            "wpm",
            f"≥{cfg['wpm_min']}",
            lambda actual: actual >= cfg["wpm_min"],
        ),
        "fillers": hard_target(
            "fillers",
            f"≤{cfg['fillers_max']}",
            lambda actual: actual <= cfg["fillers_max"],
        ),
        "cohesion_markers": _baseline_target(
            expected=None,
            actual=metrics.get("cohesion_markers"),
            observed_only=True,
            not_assessed=not_assessed,
        ),
        "complexity_index": _baseline_target(
            expected=None,
            actual=metrics.get("complexity_index"),
            observed_only=True,
            not_assessed=not_assessed,
        ),
    }
    assessed_targets = [item for item in targets.values() if item["status"] in {"pass", "fail"}]
    passed = bool(assessed_targets) and all(item["status"] == "pass" for item in assessed_targets)
    return {
        "level": level.upper(),
        "valid": valid,
        "passed": passed if valid else False,
        "invalidated_by": invalidated_by,
        "unverified_gates": unverified_gates,
        "missing_required_metrics": missing_required_metrics,
        "targets": targets,
        "comment": cfg["notes"],
    }


def _augment_scores_with_language_profile(
    scores: dict,
    *,
    metrics: dict,
    checks: dict,
    rubric: RubricResult | None,
    expected_language: str,
    language_profile_key: str | None,
    detected_language_probability: float | None,
) -> dict:
    enriched = dict(scores)
    enriched["scorer_version"] = SCORING_MODEL_VERSION
    profile = resolve_language_profile(expected_language, profile_key=language_profile_key)
    if profile is None:
        return enriched
    dimensions = score_dimensions(
        metrics=metrics,
        rubric=rubric,
        checks=checks,
        profile=profile,
        detected_language_probability=detected_language_probability,
    )
    cefr_estimate = aggregate_dimension_scores(dimensions, profile=profile)
    cefr_estimate["language"] = profile.code
    enriched["language_profile_key"] = language_profile_key or default_language_profile_key(expected_language)
    enriched["language_profile_version"] = profile.scorer_version
    enriched["dimensions"] = dimensions
    enriched["cefr_estimate"] = cefr_estimate
    return enriched


def _infer_provider(
    provider: Optional[str],
    llm_model: Optional[str],
    settings: Settings,
) -> str:
    if provider:
        return normalize_provider(provider)
    return normalize_provider(settings.provider)


def _resolve_model(provider: str, llm_model: Optional[str], settings: Settings) -> str:
    if llm_model:
        return llm_model
    if provider == "openrouter":
        return settings.openrouter_rubric_model
    return settings.ollama_model


def _resolve_llm_api_key(provider: str) -> str | None:
    if os.getenv("LLM_API_KEY"):
        return os.getenv("LLM_API_KEY")
    if provider == "openrouter":
        return os.getenv("OPENROUTER_API_KEY")
    if provider == "ollama":
        return os.getenv("OLLAMA_API_KEY")
    return None


def _resolve_llm_base_url(provider: str, override: str | None, settings: Settings) -> str:
    return resolved_base_url(provider, override or settings.llm_base_url or default_base_url(provider))


def selftest(
    model: str | None = None,
    provider: str | None = None,
    timeout_sec: float | None = None,
    llm_base_url: str | None = None,
) -> str:
    settings = Settings.from_env()
    chosen_provider = _infer_provider(provider, model, settings)
    chosen_model = model or _resolve_model(chosen_provider, None, settings)
    chosen_base_url = _resolve_llm_base_url(chosen_provider, llm_base_url, settings)
    api_key = _resolve_llm_api_key(chosen_provider)
    prompt = selftest_prompt_it()

    if chosen_provider == "ollama" and chosen_base_url == default_base_url("ollama") and not api_key:
        return call_ollama(chosen_model, prompt, timeout_sec=timeout_sec or settings.llm_timeout_sec)

    try:
        rubric, _raw = generate_rubric(
            provider=chosen_provider,
            model=chosen_model,
            prompt=prompt,
            timeout_sec=timeout_sec or settings.llm_timeout_sec,
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url=chosen_base_url,
            api_key=api_key,
            openrouter_http_referer=os.getenv("OPENROUTER_HTTP_REFERER"),
            openrouter_app_title=os.getenv("OPENROUTER_APP_TITLE"),
            max_validation_retries=1,
        )
        return json.dumps(rubric.to_dict(), ensure_ascii=False, indent=2)
    except LLMClientError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


def _convert_to_wav(audio_path: Path) -> Path:
    tmp_wav: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav",
            prefix=f"{audio_path.stem}-",
        ) as tmp_handle:
            tmp_wav = Path(tmp_handle.name)
        from assessment_runtime.media import write_wav
        write_wav(audio_path, tmp_wav)
        return tmp_wav
    except (ValueError, OSError, ImportError) as exc:
        if tmp_wav and tmp_wav.exists():
            tmp_wav.unlink()
        raise RuntimeError(f"Audio conversion failed: {exc}") from exc


def _asr_speaking_time_from_words(words: list[dict]) -> float:
    spans = [
        (float(word["t0"]), float(word["t1"]))
        for word in words
        if "t0" in word and "t1" in word
    ]
    if not spans:
        return 0.0
    starts, ends = zip(*spans)
    return max(0.0, max(ends) - min(starts))


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 1)


def _language_probability(value: object) -> float | None:
    if value is None:
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, probability))


def _language_codes_match(detected_language: str, expected_language: str) -> bool:
    return detected_language.strip().lower() == expected_language.strip().lower()


def _is_confident_language_mismatch(
    detected_language: str,
    expected_language: str,
    probability: float | None,
) -> bool:
    if _language_codes_match(detected_language, expected_language):
        return False
    if probability is None:
        return True
    return probability >= LANGUAGE_MISMATCH_CONFIDENCE_THRESHOLD


def transcript_blocker(result, language, duration):
    """Apply the analysis language and word rules before offering approval."""
    if _is_confident_language_mismatch(str(result.get("detected_language") or language), language,
                                       _language_probability(result.get("language_probability"))):
        return "wrong_language"
    metrics = metrics_from(result["words"], {"duration_sec": duration, "pauses": []},
                           language_code=language, language_profile_key=default_language_profile_key(language))
    return "too_few_words" if metrics["word_count"] < Settings.from_env().min_word_count else None


def _validate_rubric_payload(payload: Optional[dict]) -> RubricResult | None:
    if payload is None:
        return None
    try:
        return RubricResult.from_dict(payload)
    except SchemaValidationError:
        return None


def _dry_run_assessment(
    *,
    audio: Path,
    whisper_model: str,
    asr_provider: str,
    llm_model: str,
    provider: str,
    expected_language: str,
    language_profile_key: str | None,
    feedback_language: str,
    theme: str,
    task_family: str,
    speaker_id: Optional[str],
    target_duration_sec: float,
    target_cefr: Optional[str],
    settings: Settings,
) -> dict:
    metrics = {
        "duration_sec": 65.0,
        "pause_count": 2,
        "pause_total_sec": 5.0,
        "speaking_time_sec": 60.0,
        "word_count": 120,
        "wpm": 120.0,
        "fillers": 1,
        "cohesion_markers": 2,
        "complexity_index": 2,
    }
    transcript = "Questa e una valutazione di prova generata in modalita dry run."
    checks = compute_checks(
        metrics=metrics,
        rubric=None,
        target_duration_sec=target_duration_sec,
        min_word_count=settings.min_word_count,
        duration_pass_ratio=settings.duration_pass_ratio,
        language_pass=True,
    )
    checks["asr_speaking_time_sec"] = metrics["speaking_time_sec"]
    checks["speaking_time_delta_sec"] = 0.0
    checks["asr_pause_consistent"] = True
    scores = final_scores(
        deterministic=deterministic_score(metrics),
        llm=None,
        topic_pass=checks["topic_pass"],
        topic_fail_cap_score=settings.topic_fail_cap_score,
        language_pass=checks["language_pass"],
        content_validity_pass=checks["content_validity_pass"],
    )
    scores = _augment_scores_with_language_profile(
        scores,
        metrics=metrics,
        checks=checks,
        rubric=None,
        expected_language=expected_language,
        language_profile_key=language_profile_key,
        detected_language_probability=1.0,
    )
    profile = resolve_language_profile(expected_language, profile_key=language_profile_key)
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "session_id": str(uuid4()),
        "timestamp_utc": AssessmentReport.now_timestamp(),
        "input": {
            "provider": provider,
            "llm_model": llm_model,
            "whisper_model": whisper_model,
            "asr_provider": asr_provider,
            "expected_language": expected_language,
            "feedback_language": feedback_language,
            "detected_language": expected_language,
            "detected_language_probability": 1.0,
            "theme": theme,
            "task_family": task_family,
            "speaker_id": speaker_id,
            "target_duration_sec": target_duration_sec,
            "prompt_version": PROMPT_VERSION,
            "rubric_prompt_version": RUBRIC_PROMPT_VERSION,
            "coaching_prompt_version": TUTOR_PROMPT_VERSION,
            "feedback_claim_policy": FEEDBACK_CLAIM_POLICY,
            "transcription_basis": TRANSCRIPTION_BASIS,
            "transcription_caveat": TRANSCRIPTION_CAVEAT,
            "dry_run": True,
            "audio_path": str(audio),
            "scoring_model_version": SCORING_MODEL_VERSION,
            "llm_inference_profile": None,
            "language_profile": profile.code if profile is not None else None,
            "language_profile_key": language_profile_key,
            "language_profile_version": profile.scorer_version if profile is not None else None,
        },
        "metrics": metrics,
        "checks": checks,
        "scores": scores,
        "requires_human_review": True,
        "transcript_preview": transcript[:400],
        "warnings": ["dry_run"],
        "errors": [],
        "rubric": None,
        "coaching": build_fallback_coaching(
            metrics=metrics,
            checks=checks,
            theme=theme,
            target_duration_sec=target_duration_sec,
            ui_locale=feedback_language,
            learning_language=expected_language,
            transcript=transcript,
            detected_language=expected_language,
        ),
        "timings_ms": {"audio_features": 0.0, "asr": 0.0, "llm": 0.0},
    }
    out = {
        "metrics": metrics,
        "transcript_full": transcript,
        "transcript_preview": transcript[:400],
        "llm_rubric": json.dumps({"error": "llm_skipped_dry_run"}),
        "report": AssessmentReport.from_dict(annotate_report(report)).to_dict(),
    }
    baseline = evaluate_baseline(target_cefr, metrics, checks=checks) if target_cefr else None
    if baseline:
        out["baseline_comparison"] = baseline
    return out


def run_assessment(
    audio: Path,
    whisper_model: str = "large-v3-turbo",
    llm_model: Optional[str] = None,
    *,
    provider: Optional[str] = None,
    asr_provider: Optional[str] = None,
    feedback_enabled: bool = False,
    train_dir: Path = Path("training"),
    target_cefr: Optional[str] = None,
    theme: str = "tema libero",
    task_family: Optional[str] = None,
    speaker_id: Optional[str] = None,
    target_duration_sec: float = 120.0,
    expected_language: Optional[str] = None,
    language_profile_key: Optional[str] = None,
    feedback_language: Optional[str] = None,
    min_word_count: Optional[int] = None,
    llm_timeout_sec: Optional[float] = None,
    llm_base_url: Optional[str] = None,
    llm_api_key: str | Callable[[], str] | None = None,
    asr_compute_type: Optional[str] = None,
    asr_fallback_compute_type: Optional[str] = None,
    pause_threshold_offset_db: Optional[float] = None,
    dry_run: bool = False,
    status_callback: Callable[[str], None] | None = None,
    on_local_asr_ready: Callable[[], None] | None = None,
    on_local_asr_complete: Callable[[], None] | None = None,
    stage_cache_dir: Path | None = None,
    cloud_asr: Callable[[], dict] | None = None,
    llm_connection_id: str = "",
    history_path: Path | None = None,
    cloud_broker: bool = False,
    cached_only: bool = False,
    use_take_transcript: bool = False,
    take_checks: dict | None = None,
) -> dict:
    settings = Settings.from_env()
    manual_handoff = provider == "chatgpt_handoff"
    chosen_provider = "chatgpt_handoff" if manual_handoff else _infer_provider(provider, llm_model, settings)
    chosen_model = "" if manual_handoff else _resolve_model(chosen_provider, llm_model, settings)
    chosen_language = expected_language or settings.expected_language
    chosen_profile_key = (
        str(language_profile_key).strip().lower()
        if language_profile_key is not None and str(language_profile_key).strip()
        else default_language_profile_key(chosen_language)
    )
    chosen_feedback_language = feedback_language or chosen_language
    chosen_task_family = task_family or settings.task_family
    chosen_speaker_id = speaker_id or settings.speaker_id
    chosen_asr_provider = asr_provider or settings.asr_provider
    chosen_min_words = min_word_count if min_word_count is not None else settings.min_word_count
    chosen_llm_timeout = llm_timeout_sec if llm_timeout_sec is not None else settings.llm_timeout_sec
    chosen_llm_base_url = "" if manual_handoff else _resolve_llm_base_url(chosen_provider, llm_base_url, settings)
    chosen_llm_api_key = None if manual_handoff else llm_api_key if llm_api_key is not None else (None if chosen_provider in {"chatgpt", "xai", "groq"} else _resolve_llm_api_key(chosen_provider))
    chosen_asr_compute_type = asr_compute_type or settings.asr_compute_type
    chosen_asr_fallback = (
        settings.asr_fallback_compute_type
        if asr_fallback_compute_type is None
        else asr_fallback_compute_type
    )
    chosen_pause_threshold = (
        settings.pause_threshold_offset_db
        if pause_threshold_offset_db is None
        else pause_threshold_offset_db
    )

    if dry_run:
        return _dry_run_assessment(
            audio=audio,
            whisper_model=whisper_model,
            asr_provider=chosen_asr_provider,
            llm_model=chosen_model,
            provider=chosen_provider,
            expected_language=chosen_language,
            language_profile_key=chosen_profile_key,
            feedback_language=chosen_feedback_language,
            theme=theme,
            task_family=chosen_task_family,
            speaker_id=chosen_speaker_id,
            target_duration_sec=target_duration_sec,
            target_cefr=target_cefr,
            settings=settings,
        )

    from assessment_runtime.checkpoints import StageCache
    from assess_core.schemas import CoachingSummary, CompactFeedback
    from assessment_runtime.cloud_transport import provenance
    import hashlib
    stage_cache = StageCache(stage_cache_dir) if stage_cache_dir else None
    audio_hash = ""
    if stage_cache or use_take_transcript:
        with audio.open("rb") as handle:
            audio_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    def cached(name, identity, produce):
        return stage_cache.run(name, {"audio_sha256": audio_hash, **identity}, produce) if stage_cache else produce()
    def cached_generation(name, prompt, produce, *, asr_words=None):
        if not stage_cache:
            return produce()
        def packed():
            value, raw = produce()
            from assessment_runtime.cloud_transport import provenance
            routes = provenance.get() or []
            return {"value": value.to_dict(), "raw": raw, "cloud_route": routes[-1] if routes else None}
        identity = {"prompt": prompt, "provider": chosen_provider, "model": chosen_model,
                    "base_url": chosen_llm_base_url, "connection_id": llm_connection_id,
                    "checkpoint_version": 2}
        if chosen_provider == "ollama" and ollama_inference_profile(chosen_llm_base_url) == OLLAMA_INFERENCE_PROFILE:
            identity["llm_inference_profile"] = OLLAMA_INFERENCE_PROFILE
        if name == "tutor":
            identity["asr_evidence_sha256"] = hashlib.sha256(json.dumps(
                asr_words, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")).hexdigest()
        saved = cached(name, identity, packed)
        from assessment_runtime.cloud_transport import provenance
        routes = provenance.get()
        if routes is not None and saved.get("cloud_route") and (not routes or routes[-1] != saved["cloud_route"]):
            routes.append(saved["cloud_route"])
        if name == "tutor":
            return TutorFeedback(**saved["value"]), saved["raw"]
        cls = (RubricResult if name == "rubric" else
               CompactFeedback if "fixes" in saved["value"] else CoachingSummary)
        return cls.from_dict(saved["value"]), saved["raw"]

    tmp_wav = audio
    created_tmp = False
    if audio.suffix.lower() != ".wav":
        tmp_wav = _convert_to_wav(audio)
        created_tmp = True

    # Broker workers own their provenance list. Direct calls need one scoped
    # list per assessment so a later take cannot inherit an earlier charge.
    provenance_token = provenance.set([]) if provenance.get() is None else None
    try:
        timings_ms: dict[str, float] = {}
        warnings: list[str] = []
        errors: list[str] = []
        rubric_obj: RubricResult | None = None
        tutor_obj: TutorFeedback | None = None
        coaching_obj = None
        llm_raw = ""

        def _emit_status(phase: str) -> None:
            # Backend status updates should never break the assessment itself.
            if status_callback is None:
                return
            try:
                status_callback(phase)
            except Exception:
                return

        _emit_status("analyzing_audio")
        stage_start = time.perf_counter()
        audio_feats = cached("audio", {"threshold": chosen_pause_threshold}, lambda: load_audio_features(tmp_wav, threshold_offset_db=chosen_pause_threshold))
        timings_ms["audio_features"] = _elapsed_ms(stage_start)

        # Apply the same rule to recordings, uploads, CLI runs and resumed jobs.
        # Reject before local/cloud transcription or any model-generated review.
        require_review_duration(float(audio_feats["duration_sec"]))

        _emit_status("transcribing")
        stage_start = time.perf_counter()
        def transcribe_local():
            try:
                return transcribe(
                    tmp_wav, whisper_model, language=chosen_language, compute_type=chosen_asr_compute_type,
                    fallback_compute_type=chosen_asr_fallback, asr_provider=chosen_asr_provider,
                    **({"cached_only": True} if cached_only else {}),
                    **({"on_model_ready": on_local_asr_ready} if on_local_asr_ready is not None else {}))
            finally:
                if on_local_asr_complete is not None:
                    on_local_asr_complete()

        if use_take_transcript:
            # Feedback and retries consume the reviewed words from this same take.
            stored = read_transcript(audio, audio_hash, chosen_language,
                                     expected_checksum=take_checks["transcript"] if take_checks else None)
            if cloud_asr or not stored or not stored[1]["text"].strip():
                raise OutdatedTranscript("Transcribe this recording before requesting feedback.")
            whisper_model, asr_result = stored
            chosen_asr_provider = "faster_whisper"
        else:
            asr_result = cached("transcript", {"asr_provider": chosen_asr_provider, "model": whisper_model, "normalization_policy": "groq_v3" if cloud_asr else LOCAL_ASR_DECODING_POLICY, "compute": chosen_asr_compute_type, "fallback": chosen_asr_fallback, "language": chosen_language},
                lambda: cloud_asr() if cloud_asr else transcribe_local())
        timings_ms["asr"] = _elapsed_ms(stage_start)

        metrics = metrics_from(
            asr_result["words"],
            audio_feats,
            language_code=chosen_language,
            language_profile_key=chosen_profile_key,
        )
        transcript = asr_result["text"]
        asr_quality = transcript_quality(asr_result)
        transcript_uncertain = asr_quality["status"] == "uncertain"
        if transcript_uncertain:
            warnings.append("transcript_uncertain")
        detected_language = str(asr_result.get("detected_language") or chosen_language)
        language_probability = _language_probability(asr_result.get("language_probability"))
        asr_language_pass = _language_codes_match(detected_language, chosen_language)
        hard_language_mismatch = _is_confident_language_mismatch(
            detected_language,
            chosen_language,
            language_probability,
        )
        if hard_language_mismatch:
            warnings.extend(["language_mismatch", "llm_skipped_language_mismatch"])
            errors.append(f"Detected language '{detected_language}' does not match expected '{chosen_language}'.")
            timings_ms["llm"] = 0.0
        elif manual_handoff:
            warnings.append("llm_skipped_manual_handoff")
            timings_ms["llm"] = 0.0
        else:
            if not asr_language_pass:
                warnings.append("language_detection_uncertain")
            if metrics["word_count"] < chosen_min_words:
                warnings.append("llm_skipped_low_word_count")
                timings_ms["llm"] = 0.0
            else:
                _emit_status("scoring_rubric")
                recent_errors = cached("tutor_history", {
                    "speaker_id": chosen_speaker_id, "language": chosen_language,
                    "history_path": str(history_path), "checkpoint_version": 1,
                }, lambda: recent_recurring_errors(
                    history_path, speaker_id=chosen_speaker_id, language=chosen_language,
                    exclude_session_id=stage_cache.attempt_id() if stage_cache else None,
                ))
                if take_checks and _digest(recent_errors) != take_checks["history"]:
                    raise SnapshotChanged("Review the changed context before sending.")
                prompt = tutor_prompt(
                    transcript, language=chosen_language, feedback_language=chosen_feedback_language,
                    target_cefr=target_cefr, theme=theme, target_duration_sec=target_duration_sec,
                    recent_errors=recent_errors,
                )
                stage_start = time.perf_counter()
                try:
                    tutor_obj, llm_raw = cached_generation("tutor", prompt, lambda: generate_tutor(
                        provider=chosen_provider, model=chosen_model, prompt=prompt,
                        transcript=transcript, asr_words=asr_result["words"],
                        timeout_sec=chosen_llm_timeout,
                        openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
                        base_url=chosen_llm_base_url, api_key=chosen_llm_api_key,
                        openrouter_http_referer=os.getenv("OPENROUTER_HTTP_REFERER"),
                        openrouter_app_title=os.getenv("OPENROUTER_APP_TITLE"),
                        max_validation_retries=1,
                    ), asr_words=asr_result["words"])
                    if transcript_uncertain:
                        for item in tutor_obj.errors:
                            item["certainty"] = "possible_asr_artifact"
                            item["listen_to_check"] = True
                    rubric_obj = tutor_obj.to_rubric()
                    coaching_obj = tutor_obj.to_coaching(
                        feedback_language=chosen_feedback_language, practice_language=chosen_language)
                except PaidTutorFormatError as exc:
                    warnings.append("paid_tutor_format_unsupported")
                    errors.append(str(exc))
                    routes = provenance.get()
                    if isinstance(routes, list) and not any(isinstance(route, dict) and
                            route.get("failure") == "paid_tutor_format_unsupported" for route in routes):
                        routes.append({"provider": chosen_provider, "model": chosen_model,
                                       "connection_id": llm_connection_id, "cost_usd": 0,
                                       "request_sent": True, "failure": "paid_tutor_format_unsupported"})
                    llm_raw = json.dumps({"error": "paid_tutor_format_unsupported", "detail": str(exc)})
                except PaidTutorInvalidAnswerError as exc:
                    warnings.append("paid_tutor_invalid_answer")
                    errors.append(str(exc))
                    routes = provenance.get()
                    if isinstance(routes, list) and not any(isinstance(route, dict) and
                            route.get("failure") == "paid_tutor_invalid_answer" for route in routes):
                        routes.append({"provider": chosen_provider, "model": chosen_model,
                                       "cost_usd": exc.cost_usd, "failure": "paid_tutor_invalid_answer"})
                    llm_raw = json.dumps({"error": "paid_tutor_invalid_answer", "detail": str(exc)})
                except PaidTutorOutputLimitError as exc:
                    warnings.append("paid_tutor_output_limit")
                    errors.append(str(exc))
                    routes = provenance.get()
                    if isinstance(routes, list) and not any(isinstance(route, dict) and
                            route.get("failure") == "paid_tutor_output_limit" for route in routes):
                        routes.append({"provider": chosen_provider, "model": chosen_model,
                                       "cost_usd": exc.cost_usd, "failure": "paid_tutor_output_limit"})
                    llm_raw = json.dumps({"error": "paid_tutor_output_limit", "detail": str(exc)})
                except PaidTutorRequestError as exc:
                    warnings.append("llm_unavailable")
                    errors.append(str(exc))
                    routes = provenance.get()
                    if not isinstance(routes, list):
                        routes = []
                        provenance.set(routes)
                    if not any(isinstance(route, dict) and route.get("failure") == "llm_unavailable" for route in routes):
                        routes.append({"provider": chosen_provider, "model": chosen_model,
                                       "cost_usd": exc.cost_usd, "failure": "llm_unavailable"})
                    llm_raw = json.dumps({"error": "llm_unavailable", "detail": str(exc)})
                except LLMSchemaError as exc:
                    warnings.append("llm_invalid_schema")
                    errors.append(str(exc))
                    llm_raw = json.dumps({"error": "llm_invalid_schema", "detail": str(exc)})
                except LLMClientError as exc:
                    warning = "llm_context_too_long" if isinstance(exc, OllamaContextTooLongError) else "llm_unavailable"
                    warnings.append(warning)
                    errors.append(str(exc))
                    llm_raw = json.dumps({"error": warning, "detail": str(exc)})
                timings_ms["llm"] = _elapsed_ms(stage_start)

        if not llm_raw and not rubric_obj:
            llm_raw = json.dumps({"error": "llm_skipped"})

        language_detection_confident = (
            asr_language_pass and language_probability is not None
            and language_probability >= LANGUAGE_MISMATCH_CONFIDENCE_THRESHOLD
        )
        language_pass = False if hard_language_mismatch else True if language_detection_confident else None
        if not language_detection_confident and not hard_language_mismatch and "language_detection_uncertain" not in warnings:
            warnings.append("language_detection_uncertain")
        if rubric_obj is not None and rubric_obj.language_ok is False:
            language_pass = False
        checks = compute_checks(
            metrics=metrics, rubric=rubric_obj, target_duration_sec=target_duration_sec,
            min_word_count=chosen_min_words, duration_pass_ratio=settings.duration_pass_ratio,
            language_pass=language_pass,
        )
        checks["language_detection_confident"] = language_detection_confident
        timings_ms["coaching"] = 0.0

        _emit_status("finalizing_report")
        det_score = deterministic_score(metrics)
        llm_score = rubric_score(rubric_obj)
        asr_speaking_time_sec = round(_asr_speaking_time_from_words(asr_result["words"]), 2)
        speaking_time_delta_sec = round(abs(float(metrics["speaking_time_sec"]) - asr_speaking_time_sec), 2)
        asr_pause_consistent = speaking_time_delta_sec <= max(3.0, float(metrics["duration_sec"]) * 0.25)
        if not asr_pause_consistent:
            warnings.append("asr_pause_mismatch")
        checks["asr_speaking_time_sec"] = asr_speaking_time_sec
        checks["speaking_time_delta_sec"] = speaking_time_delta_sec
        checks["asr_pause_consistent"] = asr_pause_consistent
        baseline = evaluate_baseline(target_cefr, metrics, checks=checks) if target_cefr and not transcript_uncertain else None
        scores = final_scores(
            deterministic=det_score,
            llm=llm_score,
            topic_pass=checks["topic_pass"],
            topic_fail_cap_score=settings.topic_fail_cap_score,
            language_pass=checks["language_pass"],
            content_validity_pass=checks["content_validity_pass"],
        )
        scores = _augment_scores_with_language_profile(
            scores,
            metrics=metrics,
            checks=checks,
            rubric=rubric_obj,
            expected_language=chosen_language,
            language_profile_key=chosen_profile_key,
            detected_language_probability=language_probability,
        )
        profile = resolve_language_profile(chosen_language, profile_key=chosen_profile_key)
        cloud_asr_preview = chosen_asr_provider == "groq" and asr_quality["status"] == "unknown"
        if cloud_asr_preview:
            warnings.append("cloud_asr_preview")
        requires_human_review = cloud_asr_preview or transcript_uncertain or llm_score is None or not language_pass or checks["content_validity_pass"] is False
        if coaching_obj is None:
            coaching_obj = build_fallback_coaching(
                metrics=metrics,
                checks=checks,
                theme=theme,
                target_duration_sec=target_duration_sec,
                ui_locale=chosen_feedback_language,
                learning_language=chosen_language,
                transcript=transcript,
                detected_language=detected_language,
            )

        inference_profile = None
        if rubric_obj is not None:
            inference_profile = (ollama_inference_profile(chosen_llm_base_url) if chosen_provider == "ollama"
                                 else {"lmstudio": LMSTUDIO_INFERENCE_PROFILE,
                                       "openrouter": OPENROUTER_INFERENCE_PROFILE}.get(chosen_provider))

        report = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "session_id": str(uuid4()),
            "timestamp_utc": AssessmentReport.now_timestamp(),
            "input": {
                "provider": chosen_provider,
                "llm_model": chosen_model,
                "llm_connection_id": llm_connection_id,
                "analysis_local": _analysis_endpoint_local(
                    chosen_llm_base_url, provider=chosen_provider, cloud_broker=cloud_broker),
                "whisper_model": whisper_model,
                "asr_provider": chosen_asr_provider,
                "asr_model": asr_result.get("asr_model", whisper_model),
                **({"asr_decoding_policy": LOCAL_ASR_DECODING_POLICY} if not cloud_asr else {}),
                "asr_diagnostic_policy": asr_result.get("diagnostic_policy", TRANSCRIPT_QUALITY_POLICY),
                "cloud_routes": provenance.get() or [],
                "expected_language": chosen_language,
                "feedback_language": chosen_feedback_language,
                "detected_language": detected_language,
                "detected_language_probability": language_probability,
                "transcript_quality": asr_quality,
                "transcript_quality_policy": TRANSCRIPT_QUALITY_POLICY,
                "theme": theme,
                "task_family": chosen_task_family,
                "speaker_id": chosen_speaker_id,
                "target_duration_sec": target_duration_sec,
                "prompt_version": PROMPT_VERSION,
                "rubric_prompt_version": RUBRIC_PROMPT_VERSION,
                "coaching_prompt_version": TUTOR_PROMPT_VERSION,
            "feedback_claim_policy": FEEDBACK_CLAIM_POLICY,
                "transcription_basis": TRANSCRIPTION_BASIS,
                "transcription_caveat": TRANSCRIPTION_CAVEAT,
                "asr_compute_type": chosen_asr_compute_type,
                "asr_fallback_compute_type": chosen_asr_fallback,
                "asr_compute_type_used": asr_result.get("compute_type_used", chosen_asr_compute_type),
                "asr_compute_fallback_used": bool(asr_result.get("compute_fallback_used", False)),
                "pause_threshold_offset_db": chosen_pause_threshold,
                "scoring_model_version": SCORING_MODEL_VERSION,
                "llm_inference_profile": inference_profile,
                "language_profile": profile.code if profile is not None else None,
                "language_profile_key": chosen_profile_key,
                "language_profile_version": profile.scorer_version if profile is not None else None,
            },
            "metrics": metrics,
            "checks": checks,
            "scores": scores,
            "requires_human_review": requires_human_review,
            "transcript_preview": transcript[:400],
            "warnings": warnings,
            "errors": errors,
            "rubric": rubric_obj.to_dict() if rubric_obj else None,
            "coaching": coaching_obj.to_dict() if hasattr(coaching_obj, "to_dict") else coaching_obj,
            "tutor": tutor_obj.to_dict() if tutor_obj else None,
            "timings_ms": timings_ms,
        }

        suggestions = None
        if feedback_enabled:
            try:
                suggestions = generate_feedback(metrics, train_dir)
                if suggestions:
                    report["suggested_training"] = suggestions
            except RuntimeError as exc:
                report["warnings"].append("feedback_generation_failed")
                report["errors"].append(str(exc))

        validated_report = AssessmentReport.from_dict(annotate_report(report)).to_dict()

        out = {
            "metrics": metrics,
            "transcript_full": transcript,
            "transcript_preview": transcript[:400],
            "llm_rubric": llm_raw,
            "report": validated_report,
        }
        if baseline:
            out["baseline_comparison"] = baseline
        if suggestions:
            out["suggested_training"] = suggestions
        return out
    finally:
        if provenance_token is not None:
            provenance.reset(provenance_token)
        if created_tmp:
            try:
                tmp_wav.unlink()
            except Exception:
                pass


def lms_config_requested(args) -> bool:
    return any(
        [
            args.lms_type,
            args.lms_url,
            args.lms_token,
            args.lms_course_id is not None,
            args.lms_assign_id is not None,
            args.lms_score is not None,
            args.lms_dry_run,
        ]
    )


def resolve_lms_token(lms_type: Optional[str], cli_token: Optional[str]):
    if cli_token:
        return cli_token, "cli"
    if not lms_type:
        return None, None
    env_name = LMS_TOKEN_ENVS.get(lms_type)
    if env_name and os.getenv(env_name):
        return os.getenv(env_name), f"env:{env_name}"
    return None, None


def validate_lms_config(args, resolved_token: Optional[str]) -> None:
    if not lms_config_requested(args):
        return
    if not args.lms_type:
        raise RuntimeError("Incomplete LMS configuration: missing --lms-type.")

    missing = []
    if not args.lms_url:
        missing.append("--lms-url")
    if not resolved_token:
        env_name = LMS_TOKEN_ENVS.get(args.lms_type, "provider token env var")
        missing.append(f"--lms-token or {env_name}")
    if args.lms_assign_id is None:
        missing.append("--lms-assign-id")
    if args.lms_type == "canvas" and args.lms_course_id is None:
        missing.append("--lms-course-id")

    if missing:
        raise RuntimeError(f"Incomplete LMS configuration: missing {', '.join(missing)}.")


def build_lms_dry_run_preview(
    args,
    *,
    token_source: str,
    attachment_path: Path,
    attachment_size_bytes: int,
    resources: list | None,
):
    if args.lms_type == "canvas":
        submission_data = build_canvas_submission_data(score=args.lms_score, resources=resources)
    else:
        submission_data = build_moodle_submission_data(score=args.lms_score, resources=resources)

    preview = {
        "dry_run": True,
        "provider": args.lms_type,
        "base_url": args.lms_url,
        "assignment_id": args.lms_assign_id,
        "token_source": token_source,
        "attachment_path": str(attachment_path.resolve()),
        "attachment_size_bytes": attachment_size_bytes,
        "submission_data": submission_data,
    }
    if args.lms_type == "canvas":
        preview["course_id"] = args.lms_course_id
    return preview


def main() -> None:
    settings = Settings.from_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="?", type=Path, help="Pfad zu WAV/MP3/M4A/...")
    ap.add_argument("--whisper", default="large-v3-turbo", choices=["large-v3-turbo"], help="faster-whisper Modell")
    ap.add_argument("--asr-provider", choices=available_asr_providers(), default=settings.asr_provider, help="ASR provider")
    ap.add_argument("--provider", choices=["openrouter", "ollama", "lmstudio", "openai_compatible"], help="LLM provider")
    ap.add_argument("--llm-model", help="LLM model name for the selected provider")
    ap.add_argument("--llm-base-url", help="Override base URL for the selected provider")
    ap.add_argument("--expected-language", default=settings.expected_language, help="Erwarteter Sprachcode")
    ap.add_argument("--language-profile-key", help="Optionaler Schlüssel für ein bestimmtes Sprachprofil")
    ap.add_argument("--feedback-language", help="Sprachcode fuer Coaching- und Kommentartexte")
    ap.add_argument("--theme", default="tema libero", help="Thema der Sprechaufgabe")
    ap.add_argument("--task-family", default=settings.task_family, help="Familie der Sprechaufgabe für Verlaufsauswertungen")
    ap.add_argument("--speaker-id", default=settings.speaker_id, help="Optionale ID der sprechenden Person")
    ap.add_argument("--target-duration-sec", type=float, default=120.0, help="Zielsprechdauer in Sekunden")
    ap.add_argument("--min-word-count", type=int, default=settings.min_word_count, help="Minimale Wortzahl für LLM-Bewertung")
    ap.add_argument("--llm-timeout", type=float, default=settings.llm_timeout_sec, help="LLM timeout in Sekunden")
    ap.add_argument("--asr-compute-type", default=settings.asr_compute_type, help="faster-whisper compute type")
    ap.add_argument(
        "--asr-fallback-compute-type",
        type=_normalize_optional_string,
        default=settings.asr_fallback_compute_type,
        help="Fallback compute type",
    )
    ap.add_argument("--pause-threshold-offset-db", type=float, default=settings.pause_threshold_offset_db, help="Pause threshold offset in dB")
    ap.add_argument("--feedback", action="store_true", help="Generate training-material suggestions based on metrics")
    ap.add_argument("--train-dir", type=Path, default=Path("training"), help="Directory containing manifest.json with training resources")
    ap.add_argument("--lms-type", choices=["canvas", "moodle"], help="LMS provider to upload results to")
    ap.add_argument("--lms-url", help="Base URL of the LMS API (e.g. https://canvas.example.edu)")
    ap.add_argument("--lms-token", help="Access token for LMS authentication")
    ap.add_argument("--lms-course-id", type=int, help="Canvas course id (required when --lms-type=canvas)")
    ap.add_argument("--lms-assign-id", type=int, help="Assignment id to submit the report to")
    ap.add_argument("--lms-score", type=float, help="Optional score to include in the submission")
    ap.add_argument("--lms-dry-run", action="store_true", help="Show LMS submission details without uploading")
    ap.add_argument("--list-ollama", action="store_true", help="verfügbare Ollama-Modelle anzeigen")
    ap.add_argument("--selftest", action="store_true", help="Mini-Test gegen das LLM (ohne Audio) ausführen")
    ap.add_argument("--dry-run", action="store_true", help="Erzeuge einen Stub-Bericht ohne ASR/LLM (für E2E-Tests)")
    ap.add_argument("--log-dir", default="reports", help="Pfad zum Speichern der Ergebnisse (Default: reports)")
    ap.add_argument("--no-log", action="store_true", help="Speichern der Ergebnisse deaktivieren")
    ap.add_argument("--label", help="Optionales Label für die Auswertung (z. B. Lerner, Aufgabe)")
    ap.add_argument("--notes", help="Freitextnotiz, wird nur im gespeicherten Bericht abgelegt")
    ap.add_argument("--target-cefr", choices=sorted(CEFR_BASELINES), help="Optionales CEFR-Ziel zur Baseline-Bewertung")
    args = ap.parse_args()

    chosen_provider = _infer_provider(args.provider, args.llm_model, settings)
    chosen_model = _resolve_model(chosen_provider, args.llm_model, settings)

    if args.list_ollama:
        print(list_ollama_models())
        return

    if args.selftest:
        print(selftest(model=chosen_model, provider=chosen_provider, timeout_sec=args.llm_timeout, llm_base_url=args.llm_base_url))
        return

    if not args.audio:
        print("Bitte Audio-Datei angeben oder --selftest bzw. --list-ollama nutzen.", file=sys.stderr)
        sys.exit(2)

    lms_token, lms_token_source = resolve_lms_token(args.lms_type, args.lms_token)
    validate_lms_config(args, lms_token)

    from assessment_runtime.runner import AssessmentRunRequest, execute_assessment_run

    run_result = execute_assessment_run(
        AssessmentRunRequest(
            audio=args.audio,
            whisper_model=args.whisper,
            llm_model=chosen_model,
            provider=chosen_provider,
            asr_provider=args.asr_provider,
            feedback_enabled=args.feedback,
            train_dir=args.train_dir,
            target_cefr=args.target_cefr,
            theme=args.theme,
            task_family=args.task_family,
            speaker_id=args.speaker_id,
            target_duration_sec=args.target_duration_sec,
            expected_language=args.expected_language,
            language_profile_key=args.language_profile_key,
            feedback_language=args.feedback_language,
            min_word_count=args.min_word_count,
            llm_timeout_sec=args.llm_timeout,
            llm_base_url=args.llm_base_url,
            asr_compute_type=args.asr_compute_type,
            asr_fallback_compute_type=args.asr_fallback_compute_type,
            pause_threshold_offset_db=args.pause_threshold_offset_db,
            dry_run=args.dry_run,
            log_dir=Path(args.log_dir),
            no_log=args.no_log,
            label=args.label or "",
            notes=args.notes or "",
        )
    )
    out = run_result.output
    report = run_result.report
    meta = run_result.meta
    stdout_json = run_result.stdout_json
    print(stdout_json)

    if lms_config_requested(args):
        attachment_path = Path("report.json")
        resources = out.get("suggested_training")
        if args.lms_dry_run:
            preview = build_lms_dry_run_preview(
                args,
                token_source=lms_token_source or "unknown",
                attachment_path=attachment_path,
                attachment_size_bytes=len(stdout_json.encode("utf-8")),
                resources=resources,
            )
            print("[lms] Dry run:", file=sys.stderr)
            print(json.dumps(preview, ensure_ascii=False, indent=2), file=sys.stderr)
        else:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                suffix=".json",
                prefix="assess-speaking-",
                delete=False,
            ) as tmp_attachment:
                tmp_attachment.write(stdout_json)
                attachment_path = Path(tmp_attachment.name)
            try:
                if args.lms_type == "canvas":
                    upload_to_canvas(
                        base_url=args.lms_url,
                        token=lms_token,
                        course_id=args.lms_course_id,
                        assignment_id=args.lms_assign_id,
                        score=args.lms_score,
                        attachment_path=attachment_path,
                        resources=resources,
                    )
                elif args.lms_type == "moodle":
                    upload_to_moodle(
                        base_url=args.lms_url,
                        token=lms_token,
                        assignment_id=args.lms_assign_id,
                        score=args.lms_score,
                        attachment_path=attachment_path,
                        resources=resources,
                    )
                print("[lms] Report uploaded successfully.", file=sys.stderr)
            except RuntimeError as exc:
                print(f"[lms] Failed to upload: {exc}", file=sys.stderr)
            finally:
                try:
                    attachment_path.unlink()
                except Exception:
                    pass
    if run_result.report_path is not None:
        print(f"Ergebnis gespeichert in {run_result.report_path}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, SchemaValidationError) as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        sys.exit(1)
