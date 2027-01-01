"""The single-call Tutor contract and its assessment integration."""

import json
import hashlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import assess_speaking
from assess_core.schemas import SchemaValidationError
from assessment_runtime import llm_client
from assessment_runtime.tutor import CATEGORIES, TutorFeedback, recent_recurring_errors, tutor_json_schema, tutor_prompt
from assessment_runtime.evidence import supported_tutor_errors


TRANSCRIPT = "Last summer I go to Brighton. There was many people. My sister buyed cake. We was happy."


def payload() -> dict:
    return {
        "scores": {"fluency": 4, "cohesion": 4, "accuracy": 2, "range": 3, "overall": 3, "topic_relevance_score": 5},
        "on_topic": True, "language_ok": True,
        "errors": [
            {"quote": quote, "correction": correction, "rule": rule, "category": category,
             "certainty": "sure", "asr_artifact": False}
            for quote, correction, rule, category in (
                ("I go", "I went", "A finished past trip takes the simple past.", "tense_aspect"),
                ("There was many people", "There were many people", "Existential be agrees with plural people.", "number_agreement"),
                ("buyed cake", "bought cake", "Buy has the irregular past form bought.", "verb_form"),
                ("We was happy.", "We were happy", "We takes were in the past.", "verb_form"),
            )
        ],
        "summary": "The trip has a clear sequence. Past tense and agreement need practice.",
        "priorities": [
            {"pattern": "Past forms", "explanation": "Retell the trip in the past.", "practice": ["Last summer I went to Brighton."]},
            {"pattern": "Agreement", "explanation": "Match the verb to the plural subject.", "practice": ["There were many people."]},
        ],
        "retry_task": "Retell your Brighton trip for 90 seconds using went, bought, and were.",
        "level_comment": "At B1, a connected trip story is expected. Make past forms more reliable.",
    }


def _schema_at(schema: dict, path: tuple) -> dict:
    for part in path:
        schema = schema["items"] if isinstance(part, int) else schema["properties"][part]
    return schema


def _schema_paths(schema: dict, kind: str, path: tuple = ()):
    if schema["type"] == kind:
        yield path
    if schema["type"] == "object":
        for key, child in schema["properties"].items():
            yield from _schema_paths(child, kind, (*path, key))
    elif schema["type"] == "array":
        yield from _schema_paths(schema["items"], kind, (*path, 0))


def _schema_accepts(schema: dict, value) -> bool:
    assert set(schema) <= {"type", "properties", "required", "additionalProperties", "items",
                           "minItems", "maxItems", "minLength", "enum", "minimum", "maximum"}
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict) or not set(schema["required"]).issubset(value):
            return False
        properties = schema["properties"]
        if schema["additionalProperties"] is False and not set(value).issubset(properties):
            return False
        return all(_schema_accepts(properties[key], item) for key, item in value.items() if key in properties)
    if kind == "array":
        return (isinstance(value, list) and len(value) >= schema.get("minItems", 0)
                and len(value) <= schema.get("maxItems", float("inf"))
                and all(_schema_accepts(schema["items"], item) for item in value))
    if kind == "string":
        return (isinstance(value, str) and len(value) >= schema.get("minLength", 0)
                and ("enum" not in schema or value in schema["enum"]))
    if kind == "integer":
        return (type(value) is int and schema.get("minimum", float("-inf")) <= value
                <= schema.get("maximum", float("inf")))
    if kind == "boolean":
        return type(value) is bool
    raise AssertionError(f"Unsupported Tutor schema type: {kind}")


_UNCHANGED = object()
_REMOVED = object()


def _schema_consistency_cases():
    schema = tutor_json_schema()
    cases = [pytest.param((), _UNCHANGED, True, id="baseline")]
    for kind in ("object", "array", "string", "integer", "boolean"):
        for path in _schema_paths(schema, kind):
            label = "-".join(map(str, path)) or "root"
            cases.append(pytest.param(path, None, False, id=f"null-{label}"))
            if kind == "object":
                for key in _schema_at(schema, path)["required"]:
                    cases.append(pytest.param((*path, key), _REMOVED, False, id=f"missing-{label}-{key}"))
                cases.append(pytest.param((*path, "unexpected"), "extra", False, id=f"extra-{label}"))
            elif kind == "array":
                cases.append(pytest.param(path, {}, False, id=f"not-array-{label}"))
            elif kind == "string":
                cases.extend([
                    pytest.param(path, "", False, id=f"empty-{label}"),
                ])
                for option in _schema_at(schema, path).get("enum", []):
                    cases.append(pytest.param(path, option, True, id=f"enum-{label}-{option}"))
                if "enum" in _schema_at(schema, path):
                    cases.append(pytest.param(path, "unknown_label", False, id=f"bad-enum-{label}"))
            elif kind == "integer":
                cases.extend([
                    pytest.param(path, True, False, id=f"bool-{label}"),
                    pytest.param(path, 0, False, id=f"below-{label}"),
                    pytest.param(path, 6, False, id=f"above-{label}"),
                    pytest.param(path, 5, True, id=f"upper-bound-{label}"),
                ])
            elif kind == "boolean":
                cases.extend([
                    pytest.param(path, 1, False, id=f"not-bool-{label}"),
                    pytest.param(path, False, True, id=f"false-{label}"),
                ])
    cases.extend([
        pytest.param(("errors",), [], True, id="empty-errors"),
        pytest.param(("priorities",), [], False, id="no-priorities"),
        pytest.param(("priorities",), lambda old: old[:1], False, id="one-priority"),
        pytest.param(("priorities",), lambda old: old + [old[0]], True, id="three-priorities"),
        pytest.param(("priorities",), lambda old: old * 2, False, id="four-priorities"),
        pytest.param(("priorities", 0, "practice"), [], False, id="empty-practice"),
        pytest.param(("priorities", 0, "practice"), ["First drill.", "Second drill."], True, id="two-drills"),
    ])
    return cases


@pytest.mark.parametrize("path,replacement,expected", _schema_consistency_cases())
def test_tutor_schema_matches_structural_validator(path, replacement, expected):
    schema = tutor_json_schema()
    assert set(_schema_at(schema, ("errors", 0, "category"))["enum"]) == set(CATEGORIES)
    assert set(_schema_at(schema, ("errors", 0, "certainty"))["enum"]) == {"sure", "possible_asr_artifact"}
    for object_path in _schema_paths(schema, "object"):
        object_schema = _schema_at(schema, object_path)
        assert set(object_schema["required"]) == set(object_schema["properties"])
        assert object_schema["additionalProperties"] is False

    value = deepcopy(payload())
    if replacement is not _UNCHANGED:
        if not path:
            value = replacement
        else:
            target = value
            for part in path[:-1]:
                target = target[part]
            key = path[-1]
            if replacement is _REMOVED:
                target.pop(key)
            else:
                old = target.get(key) if isinstance(target, dict) else target[key]
                target[key] = replacement(old) if callable(replacement) else deepcopy(replacement)
    schema_valid = _schema_accepts(schema, value)
    assert schema_valid is expected
    try:
        TutorFeedback.from_dict(value, TRANSCRIPT)
    except SchemaValidationError:
        validator_valid = False
    else:
        validator_valid = True
    assert validator_valid is schema_valid


@pytest.mark.parametrize("path", [
    path for path in _schema_paths(tutor_json_schema(), "string")
    if "minLength" in _schema_at(tutor_json_schema(), path)
])
def test_tutor_validator_rejects_blank_text_without_provider_regex(path):
    schema = tutor_json_schema()
    assert "pattern" not in _schema_at(schema, path)
    value = deepcopy(payload())
    target = value
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = " \n "
    assert _schema_accepts(schema, value)
    with pytest.raises(SchemaValidationError):
        TutorFeedback.from_dict(value, TRANSCRIPT)


def test_tutor_keeps_every_error_and_repairs_final_period():
    result = TutorFeedback.from_dict(payload(), TRANSCRIPT)
    assert len(result.errors) == 4
    assert result.errors[-1]["correction"] == "We were happy."
    assert result.to_rubric().overall == 3
    assert assess_speaking._report_grammar_categories({"tutor": result.to_dict()}) == "tense_aspect|number_agreement|verb_form"


def test_tutor_practice_schema_matches_validator_minimum():
    practice_schema = tutor_json_schema()["properties"]["priorities"]["items"]["properties"]["practice"]
    assert practice_schema["minItems"] == 1
    assert TutorFeedback.from_dict(payload(), TRANSCRIPT).priorities[0]["practice"]
    value = payload()
    value["priorities"][0]["practice"] = []
    with pytest.raises(SchemaValidationError, match=r"priorities\[0\]"):
        TutorFeedback.from_dict(value, TRANSCRIPT)


def test_uncertain_transcript_errors_do_not_enter_recurring_history(tmp_path):
    report = {"warnings": ["transcript_uncertain"], "tutor": TutorFeedback.from_dict(payload(), TRANSCRIPT).to_dict()}
    assert assess_speaking._report_grammar_categories(report) == ""
    (tmp_path / "prior.json").write_text(json.dumps({"report": report}), encoding="utf-8")
    history = tmp_path / "history.csv"
    history.write_text("speaker_id,learning_language,report_path\nlearner,en,prior.json\n", encoding="utf-8")
    assert recent_recurring_errors(history, speaker_id="learner", language="en") == []


def test_supported_errors_exclude_doubtful_conflicting_and_duplicate_quotes():
    value = payload()
    sure, doubtful = value["errors"][:2]
    doubtful["certainty"] = "possible_asr_artifact"
    repeated = dict(sure)
    conflicting = dict(sure, correction="I had gone")
    report = {"tutor": {"errors": [sure, doubtful, repeated, conflicting, value["errors"][2]]}}
    assert [item["quote"] for item in supported_tutor_errors(report)] == ["buyed cake"]
    report["warnings"] = ["transcript_uncertain"]
    assert supported_tutor_errors(report) == []
    report.pop("warnings")
    report["tutor"]["errors"] = [sure, dict(sure)]
    assert [item["quote"] for item in supported_tutor_errors(report)] == [sure["quote"]]
    report["tutor"]["errors"] = [sure, dict(sure, certainty="possible_asr_artifact")]
    assert supported_tutor_errors(report) == []


def test_same_italian_correction_keeps_one_quote_and_both_categories(tmp_path):
    error = {"quote": "abbiamo andato", "correction": "siamo andati", "rule": "Use essere.",
             "category": "auxiliary_choice", "certainty": "sure", "asr_artifact": False}
    report = {"tutor": {"errors": [error, dict(error, category="number_agreement"), dict(error)]}}
    supported = supported_tutor_errors(report)
    assert [(item["quote"], item["correction"]) for item in supported] == [
        ("abbiamo andato", "siamo andati")]
    assert supported[0]["categories"] == ("auxiliary_choice", "number_agreement")
    assert assess_speaking._report_grammar_categories(report) == "auxiliary_choice|number_agreement"
    (tmp_path / "prior.json").write_text(json.dumps({"report": report}), encoding="utf-8")
    history = tmp_path / "history.csv"
    history.write_text("session_id,speaker_id,learning_language,report_path\nprior,learner,it,prior.json\n", encoding="utf-8")
    assert recent_recurring_errors(history, speaker_id="learner", language="it") == [
        "abbiamo andato → siamo andati"]


@pytest.mark.parametrize("transcript,quotes,corrections", [
    ("Ho andato a Roma. Poi ho andato a Milano.",
     ("Ho andato", "ho andato"), ("Sono andato", "sono andato")),
    ("L’ho  visto. Poi l'ho visto.",
     ("L’ho  visto", "l'ho visto"), ("L’ho  visto bene", "l'ho visto bene")),
])
def test_italian_repeat_normalises_case_spaces_and_apostrophes_once(
        tmp_path, transcript, quotes, corrections):
    value = payload()
    value["errors"] = [
        {"quote": quote, "correction": correction, "rule": "Use the corrected form.",
         "category": "auxiliary_choice", "certainty": "sure", "asr_artifact": False}
        for quote, correction in zip(quotes, corrections)
    ]
    tutor = TutorFeedback.from_dict(value, transcript)
    report = {"tutor": tutor.to_dict()}
    assert [item["quote"] for item in supported_tutor_errors(report)] == [quotes[0]]
    assert tutor.to_rubric().evidence_quotes == [quotes[0]]
    (tmp_path / "prior.json").write_text(json.dumps({"report": report}), encoding="utf-8")
    history = tmp_path / "history.csv"
    history.write_text("session_id,speaker_id,learning_language,report_path\nprior,learner,it,prior.json\n", encoding="utf-8")
    assert recent_recurring_errors(history, speaker_id="learner", language="it") == [
        f"{quotes[0]} → {corrections[0]}"]


def test_italian_repeat_with_optional_final_correction_period_keeps_one_quote():
    value = payload()
    value["errors"] = [
        {"quote": quote, "correction": correction, "rule": "Use essere.",
         "category": "auxiliary_choice", "certainty": "sure", "asr_artifact": False}
        for quote, correction in (("Ho andato", "Sono andato"), ("ho andato", "sono andato."))
    ]
    tutor = TutorFeedback.from_dict(value, "Ho andato a Roma. Poi ho andato a Milano.")
    report = {"tutor": tutor.to_dict()}
    assert [item["quote"] for item in supported_tutor_errors(report)] == ["Ho andato"]
    assert tutor.to_rubric().evidence_quotes == ["Ho andato"]


def test_recent_errors_reload_filters_rows_and_promotes_older_safe_rows(tmp_path):
    history = tmp_path / "history.csv"
    rows = []
    for index in range(7):
        value = payload()
        value["errors"] = [dict(value["errors"][0], quote="I go", correction=f"I went {index}")]
        if index in (5, 6):
            value["errors"][0]["certainty"] = "possible_asr_artifact"
        (tmp_path / f"prior{index}.json").write_text(json.dumps({"report": {"tutor": value}}), encoding="utf-8")
        rows.append(f"s{index},learner,en,prior{index}.json")
    history.write_text("session_id,speaker_id,learning_language,report_path\n" + "\n".join(rows) + "\n", encoding="utf-8")
    assert recent_recurring_errors(history, speaker_id="learner", language="en") == [
        f"I go → I went {index}" for index in (4, 3, 2, 1, 0)]


def test_filtered_history_uses_exact_no_history_tutor_request(tmp_path):
    report = {"tutor": {"errors": [dict(payload()["errors"][0], certainty="possible_asr_artifact")]}}
    (tmp_path / "prior.json").write_text(json.dumps({"report": report}), encoding="utf-8")
    history = tmp_path / "history.csv"
    history.write_text("session_id,speaker_id,learning_language,report_path\nprior,learner,en,prior.json\n", encoding="utf-8")
    filtered = recent_recurring_errors(history, speaker_id="learner", language="en")
    kwargs = dict(language="en", feedback_language="en", target_cefr="B1", theme="A trip", target_duration_sec=90)
    assert filtered == []
    assert tutor_prompt(TRANSCRIPT, recent_errors=filtered, **kwargs) == tutor_prompt(TRANSCRIPT, **kwargs)
    assert tutor_prompt(TRANSCRIPT, recent_errors=["I go → I went"], **kwargs) != tutor_prompt(TRANSCRIPT, **kwargs)


def test_synthetic_quality_gate_requests_remain_byte_identical():
    from benchmarks.feedback_quality.harness import tutor_case_prompt
    cases = json.loads((Path(__file__).resolve().parents[1] / "benchmarks/feedback_quality/corpus_synthetic.json").read_text())
    expected = {
        "kit-en": "4dd314a26a180d2b8b493494cb187e78569d47fec895834a9dc4ca36e75752da",
        "kit-it": "e36b26b9124473a55cade6b7b7659244770289d67350c0ec81e6b9fff3c4aa12",
        "heldout-en": "9eda03f2334a5a4af4c80db298753ba1ee62790bcb47e88f48e05e99615f6bee",
        "heldout-it": "311cc711a2ce5aa02132397f0e2ddd9fb70c02755fcafda2bbcb1800441192d3",
        "heldout-en-categories": "db8eb3c0471ca49e6d17179b1eb2d6617ef486d4cda8c09cd87a0bfc64897681",
        "heldout-it-categories": "5e6b3c6598024aff863923a32a161d6c17546a24b8566a99e4594783a2db9c1f",
        "en45-asr": "eec2000092105547e54a2e869e74d81c2b48f6cb27e091fe688e8600bf6ccfa0",
        "it45-asr": "7f9b0783c9965813200a8883a616f5e5b979427d977d5131cea6638092417228",
        "it-video": "749f30145a35fa89f1ff79f7e39b11e3ce2fbe9258be209d468c6406635d5db1",
        "it-control": "641f2125c63892311c48a77b6fa16188a7a22f9c5e7f91e971b2de29d332cbc6",
        "en-mp4": "78098d06cb54b7ebdc575cd95a02fb96c2f661d809d77bf67dd0ea31c899e7ed",
        "en-m4a": "78098d06cb54b7ebdc575cd95a02fb96c2f661d809d77bf67dd0ea31c899e7ed",
    }
    assert {case["id"]: hashlib.sha256(tutor_case_prompt(case).encode()).hexdigest() for case in cases} == expected


def test_low_confidence_quote_is_flagged_instead_of_rejected():
    words = [{"text": word, "probability": 0.49 if word == "was" else 0.99}
             for word in TRANSCRIPT.split()]
    result = TutorFeedback.from_dict(payload(), TRANSCRIPT, words)
    assert len(result.errors) == 4
    assert result.errors[-1]["listen_to_check"] is True
    assert result.errors[-1]["certainty"] == "possible_asr_artifact"
    assert result.errors[0]["listen_to_check"] is False


def test_quote_must_be_in_transcript():
    value = payload()
    value["errors"][0]["quote"] = "I goed"
    with pytest.raises(SchemaValidationError, match="not in the transcript"):
        TutorFeedback.from_dict(value, TRANSCRIPT)


@pytest.mark.parametrize("invalid", [[], {}])
def test_invalid_certainty_is_a_schema_error(invalid):
    value = payload()
    value["errors"][0]["certainty"] = invalid
    with pytest.raises(SchemaValidationError, match="invalid labels"):
        TutorFeedback.from_dict(value, TRANSCRIPT)


def test_endpoint_locality_uses_the_effective_host():
    assert assess_speaking._analysis_endpoint_local("http://localhost:11434/v1", provider="ollama")
    assert assess_speaking._analysis_endpoint_local("http://127.0.0.1:1234/v1", provider="openai_compatible", cloud_broker=True)
    assert assess_speaking._analysis_endpoint_local("http://[::1]:1234/v1", provider="openai_compatible")
    assert not assess_speaking._analysis_endpoint_local("https://openrouter.ai/api/v1", provider="openrouter")
    assert not assess_speaking._analysis_endpoint_local("http://localhost:1234/v1", provider="openrouter", cloud_broker=True)


@pytest.mark.parametrize("duration", [60, 120, 180])
def test_tutor_retry_task_uses_selected_duration(duration):
    prompt = tutor_prompt(TRANSCRIPT, language="en", feedback_language="en",
                          target_cefr="B1", theme="A trip", target_duration_sec=duration)
    assert f"Target speaking duration: {duration} seconds" in prompt
    assert f"{duration}-second retry task" in prompt
    assert "90-second retry task" not in prompt


def test_recent_errors_include_saved_legacy_rubric_examples(tmp_path):
    report_path = tmp_path / "prior.json"
    report_path.write_text(json.dumps({"report": {"rubric": {"recurring_grammar_errors": [
        {"category": "preposition_choice", "explanation": "old model rule", "examples": ["a Spagna"]},
    ]}}}), encoding="utf-8")
    history = tmp_path / "history.csv"
    history.write_text("session_id,speaker_id,learning_language,report_path\ncurrent,learner,it,prior.json\n", encoding="utf-8")
    assert recent_recurring_errors(history, speaker_id="learner", language="it") == ["preposition_choice: a Spagna"]
    assert recent_recurring_errors(history, speaker_id="learner", language="it", exclude_session_id="current") == []


def test_cloud_tutor_uses_one_validated_completion_without_grammar_regexes():
    with mock.patch.object(llm_client, "_chat_completion", return_value=json.dumps(payload())) as complete:
        result, _ = llm_client.generate_tutor("openrouter", "vendor/model:free", "prompt",
                                               transcript=TRANSCRIPT, asr_words=None)
    assert len(result.errors) == 4
    complete.assert_called_once()
    assert complete.call_args.kwargs["extra_payload"] == {"max_tokens": 8192}
    assert complete.call_args.kwargs["tutor_request"] is True


def test_truncated_cloud_tutor_retries_the_same_single_stage_response():
    with mock.patch.object(llm_client, "_chat_completion", side_effect=[
        llm_client.LLMClientError("Chat completion was truncated before a final answer"),
        json.dumps(payload()),
    ]) as complete:
        result, _ = llm_client.generate_tutor("openrouter", "vendor/model:free", "prompt",
                                               transcript=TRANSCRIPT)
    assert len(result.errors) == 4
    assert complete.call_count == 2


def test_truncated_paid_tutor_does_not_send_a_second_request():
    from assessment_runtime.cloud_transport import mark_request_dispatched
    def sent_then_truncated(*_args, **_kwargs):
        mark_request_dispatched()
        raise llm_client.LLMClientError("Chat completion was truncated before a final answer")
    with mock.patch.object(llm_client, "_chat_completion", side_effect=sent_then_truncated) as complete:
        with pytest.raises(llm_client.PaidTutorOutputLimitError):
            llm_client.generate_tutor("openrouter", "google/gemini-4-hydrogen", "prompt",
                                      transcript=TRANSCRIPT)
    complete.assert_called_once()
    assert complete.call_args.kwargs["extra_payload"] == {"max_tokens": 16384}


@pytest.mark.parametrize("invalid", ["{}", "Sorry, I cannot assess this.", '{"scores":'])
def test_invalid_paid_tutor_answer_is_rejected_without_repair_request(invalid):
    with mock.patch.object(llm_client, "_chat_completion", side_effect=[invalid, json.dumps(payload())]) as complete:
        with pytest.raises(llm_client.PaidTutorInvalidAnswerError):
            llm_client.generate_tutor("openrouter", "google/gemini-4-hydrogen", "prompt",
                                      transcript=TRANSCRIPT)
    complete.assert_called_once()


@pytest.mark.parametrize("provider", ["groq", "xai"])
@pytest.mark.parametrize("outcome", ["invalid", "truncated"])
def test_billable_sdk_tutor_never_repairs_after_an_unusable_reply(provider, outcome):
    sdk = mock.MagicMock()
    sdk.__enter__.return_value = sdk
    if provider == "groq":
        result = mock.Mock()
        result.model_dump.return_value = {"choices": [{"message": {"content": "{}"},
            "finish_reason": "length" if outcome == "truncated" else "stop"}]}
        sdk.chat.completions.create.return_value = result
        expected = llm_client.PaidTutorOutputLimitError if outcome == "truncated" else llm_client.PaidTutorInvalidAnswerError
    else:
        events = ([SimpleNamespace(type="response.incomplete")] if outcome == "truncated" else [
            SimpleNamespace(type="response.output_text.delta", delta="{}"),
            SimpleNamespace(type="response.completed", response=SimpleNamespace(status="completed")),
        ])
        sdk.responses.create.return_value.__enter__.return_value = events
        expected = llm_client.PaidTutorRequestError if outcome == "truncated" else llm_client.PaidTutorInvalidAnswerError
    with mock.patch("assessment_runtime.responses_client.OpenAI", return_value=sdk), \
         mock.patch("assessment_runtime.responses_client.DefaultHttpxClient"):
        with pytest.raises(expected):
            llm_client.generate_tutor(provider, "fixture-model", "prompt", transcript=TRANSCRIPT,
                                      api_key="fixture-key")
    if provider == "groq":
        sdk.chat.completions.create.assert_called_once()
    else:
        sdk.responses.create.assert_called_once()


@pytest.mark.parametrize("outcome", ["invalid", "truncated"])
def test_unknown_cost_remote_tutor_never_repairs(outcome):
    response = {"choices": [{"message": {"content": "{}"},
        "finish_reason": "length" if outcome == "truncated" else "stop"}]}
    with mock.patch.object(llm_client, "_post_json", return_value=response) as post:
        with pytest.raises(llm_client.PaidTutorOutputLimitError if outcome == "truncated"
                           else llm_client.PaidTutorInvalidAnswerError):
            llm_client.generate_tutor("openai_compatible", "remote-model", "prompt", transcript=TRANSCRIPT,
                                      base_url="https://remote.example/v1", api_key="fixture-key")
    post.assert_called_once()


def test_paid_invalid_reply_keeps_reported_cost_without_provenance_list():
    from assessment_runtime.cloud_transport import provenance
    response = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"cost": 0.014}}
    token = provenance.set(None)
    try:
        with mock.patch.object(llm_client, "_post_json", return_value=response) as post:
            with pytest.raises(llm_client.PaidTutorInvalidAnswerError) as caught:
                llm_client.generate_tutor("openrouter", "vendor/paid", "prompt", transcript=TRANSCRIPT,
                                          api_key="fixture-key")
    finally:
        provenance.reset(token)
    post.assert_called_once()
    assert caught.value.cost_usd == 0.014


def test_empty_paid_tutor_answer_is_rejected_without_repair_request():
    from assessment_runtime.cloud_transport import mark_request_dispatched
    def sent_then_empty(*_args, **_kwargs):
        mark_request_dispatched()
        raise llm_client.LLMClientError("Chat completion returned no assistant text")
    with mock.patch.object(llm_client, "_chat_completion", side_effect=sent_then_empty) as complete:
        with pytest.raises(llm_client.PaidTutorInvalidAnswerError):
            llm_client.generate_tutor("openrouter", "google/gemini-4-hydrogen", "prompt",
                                      transcript=TRANSCRIPT)
    complete.assert_called_once()


def test_invalid_free_tutor_answer_still_repairs():
    with mock.patch.object(llm_client, "_chat_completion", side_effect=["{}", json.dumps(payload())]) as complete:
        result, _ = llm_client.generate_tutor("openrouter", "vendor/model:free", "prompt",
                                               transcript=TRANSCRIPT)
    assert result.scores["overall"] == 3
    assert complete.call_count == 2


@pytest.mark.parametrize(("provider", "tutor_url"), [
    ("chatgpt", None), ("ollama", "https://ollama.com"),
])
def test_plan_tutor_answer_still_repairs(provider, tutor_url):
    with mock.patch.object(llm_client, "_chat_completion", side_effect=["{}", json.dumps(payload())]) as complete:
        result, _ = llm_client.generate_tutor(provider, "fixture-model", "prompt",
                                               transcript=TRANSCRIPT, base_url=tutor_url)
    assert result.scores["overall"] == 3
    assert complete.call_count == 2


@pytest.mark.parametrize(("scaled_delay", "times_out"), [(0.015, False), (0.075, True)])
def test_paid_connection_probe_has_total_sixty_second_budget_without_resend(scaled_delay, times_out):
    import time
    from assessment_runtime.total_deadline import with_total_deadline

    def scaled_deadline(call, seconds):
        assert seconds == 60
        return with_total_deadline(call, seconds / 1000)

    def provider_reply(*_args):
        time.sleep(scaled_delay)
        answer = payload()
        answer["errors"] = []
        return {"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}]}

    with mock.patch("assessment_runtime.total_deadline.with_total_deadline", side_effect=scaled_deadline), \
         mock.patch.object(llm_client, "_post_json", side_effect=provider_reply) as post:
        if times_out:
            with pytest.raises(llm_client.LLMClientError, match="Request timed out after 60.0s"):
                llm_client.test_connection(provider="openrouter", model="vendor/paid", api_key="fixture-key", timeout_sec=60)
        else:
            llm_client.test_connection(provider="openrouter", model="vendor/paid", api_key="fixture-key", timeout_sec=60)
    post.assert_called_once()


@pytest.mark.parametrize(("status", "expected_error"), [
    (400, llm_client.PaidTutorFormatError),
    (404, llm_client.PaidTutorFormatError),
    (502, llm_client.LLMClientError),
])
def test_paid_json_format_refusal_never_sends_compatibility_request_even_in_connection_probe(status, expected_error):
    with mock.patch.object(llm_client, "_post_json", side_effect=llm_client.LLMClientError(
        f"HTTP {status}: response_format json_object is unsupported", status=status)) as send:
        with pytest.raises(expected_error):
            llm_client.test_connection(provider="openrouter", model="vendor/paid", api_key="fixture-key")
    send.assert_called_once()


def test_paid_tutor_allows_240_seconds_without_changing_free_timeout():
    with mock.patch.object(llm_client, "_chat_completion", return_value=json.dumps(payload())) as complete:
        llm_client.generate_tutor("openrouter", "google/gemini-4-hydrogen", "prompt",
                                  transcript=TRANSCRIPT, timeout_sec=180)
        llm_client.generate_tutor("openrouter", "vendor/model:free", "prompt",
                                  transcript=TRANSCRIPT, timeout_sec=180)
    assert [call.args[3] for call in complete.call_args_list] == [240, 180]


def test_paid_tutor_timeout_never_resends():
    from assessment_runtime.cloud_transport import mark_request_dispatched
    def sent_then_timeout(*_args, **_kwargs):
        mark_request_dispatched()
        raise llm_client.LLMClientError("Request timed out after 240.0s")
    with mock.patch.object(llm_client, "_chat_completion", side_effect=sent_then_timeout) as complete:
        with pytest.raises(llm_client.PaidTutorRequestError, match="may be unknown"):
            llm_client.generate_tutor("openrouter", "google/gemini-4-hydrogen", "prompt",
                                      transcript=TRANSCRIPT)
    complete.assert_called_once()


def test_paid_tutor_connection_loss_never_resends():
    from assessment_runtime.cloud_transport import mark_request_dispatched
    def sent_then_lost(*_args, **_kwargs):
        mark_request_dispatched()
        raise llm_client.LLMClientError("Network error: connection lost")
    with mock.patch.object(llm_client, "_chat_completion", side_effect=sent_then_lost) as complete:
        with pytest.raises(llm_client.PaidTutorRequestError, match="may be unknown"):
            llm_client.generate_tutor("openrouter", "google/gemini-4-hydrogen", "prompt",
                                      transcript=TRANSCRIPT)
    complete.assert_called_once()


def test_paid_tutor_budget_reaches_cloud_transport_without_changing_free_budget():
    from assessment_runtime.cloud_transport import completion
    messages = []
    token = completion.set(lambda message: (messages.append(message) or {"text": json.dumps(payload())}))
    try:
        llm_client.generate_tutor("openrouter", "google/gemini-4-hydrogen", "prompt", transcript=TRANSCRIPT)
        llm_client.generate_tutor("openrouter", "vendor/model:free", "prompt", transcript=TRANSCRIPT)
    finally:
        completion.reset(token)
    assert [message["max_output_tokens"] for message in messages] == [16384, 8192]


def test_tutor_budget_reaches_cloud_transport():
    from assessment_runtime.cloud_transport import completion
    messages = []
    token = completion.set(lambda message: (messages.append(message) or {"text": json.dumps(payload())}))
    try:
        llm_client.generate_tutor("openrouter", "vendor/model:free", "prompt", transcript=TRANSCRIPT)
    finally:
        completion.reset(token)
    assert len(messages) == 1
    assert messages[0]["max_output_tokens"] == 8192
    assert messages[0]["json_object"] is True


@pytest.mark.parametrize("word_probability,uncertain", [(0.99, False), (0.2, True)])
def test_runtime_sends_level_and_topic_and_makes_one_tutor_call(word_probability, uncertain):
    value = TutorFeedback.from_dict(payload(), TRANSCRIPT)
    words = [{"t0": i * 1.0, "t1": (i + 1) * 1.0, "text": word, "probability": word_probability}
             for i, word in enumerate(TRANSCRIPT.split())]
    asr = {"text": TRANSCRIPT, "words": words, "detected_language": "en", "language_probability": 0.99,
           "compute_type_used": "default", "compute_fallback_used": False}
    with mock.patch.object(assess_speaking, "transcribe", return_value=asr), \
         mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 90.0, "pauses": []}), \
         mock.patch.object(assess_speaking, "generate_tutor", return_value=(value, json.dumps(payload()))) as call, \
         mock.patch.object(assess_speaking, "generate_rubric") as old_rubric, \
         mock.patch.object(assess_speaking, "generate_coaching_summary") as old_coaching:
        report = assess_speaking.run_assessment(Path("synthetic.wav"), provider="openrouter",
            llm_model="google/gemini-3.8-flash", expected_language="en", feedback_language="en",
            target_cefr="B1", theme="A trip abroad", min_word_count=1,
            llm_base_url="http://localhost:1234/v1", cloud_broker=True)["report"]
    call.assert_called_once()
    assert "Target CEFR: B1" in call.call_args.kwargs["prompt"]
    assert "A trip abroad" in call.call_args.kwargs["prompt"]
    old_rubric.assert_not_called()
    old_coaching.assert_not_called()
    assert len(report["tutor"]["errors"]) == 4
    assert report["scores"]["llm"] is not None
    assert report["input"]["analysis_local"] is False
    assert ("transcript_uncertain" in report["warnings"]) is uncertain
    if uncertain:
        assert all(item["certainty"] == "possible_asr_artifact" and item["listen_to_check"]
                   for item in report["tutor"]["errors"])
        assert assess_speaking._report_grammar_categories(report) == ""


def test_direct_paid_failures_do_not_inherit_prior_assessment_provenance():
    asr = {"text": TRANSCRIPT, "words": [{"text": word, "t0": i, "t1": i + 1}
            for i, word in enumerate(TRANSCRIPT.split())], "detected_language": "en",
           "language_probability": .99, "compute_type_used": "default", "compute_fallback_used": False}
    with mock.patch.object(assess_speaking, "transcribe", return_value=asr), \
         mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 90.0, "pauses": []}), \
         mock.patch.object(assess_speaking, "generate_tutor", side_effect=[
             llm_client.PaidTutorRequestError(.014), llm_client.PaidTutorRequestError(.025)]):
        reports = [assess_speaking.run_assessment(Path("synthetic.wav"), provider="openrouter",
            llm_model=model, asr_provider="local", expected_language="en", feedback_language="en",
            min_word_count=1)["report"] for model in ("vendor/first", "vendor/second")]
    assert reports[0]["input"]["cloud_routes"][-1]["model"] == "vendor/first"
    assert reports[0]["input"]["cloud_routes"][-1]["cost_usd"] == .014
    assert reports[1]["input"]["cloud_routes"] == [{"provider": "openrouter", "model": "vendor/second",
                                                      "cost_usd": .025, "failure": "llm_unavailable"}]


def test_paid_cutoff_keeps_transcript_and_marks_saved_report(tmp_path):
    audio = tmp_path / "synthetic.wav"
    audio.write_bytes(b"fixture audio")
    asr = {"text": TRANSCRIPT, "words": [{"text": word, "probability": 0.99}
        for word in TRANSCRIPT.split()], "detected_language": "en", "language_probability": 0.99}
    with mock.patch.object(assess_speaking, "transcribe", return_value=asr), \
         mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 90.0, "pauses": []}), \
         mock.patch.object(assess_speaking, "generate_tutor", side_effect=llm_client.PaidTutorOutputLimitError()) as send:
        output = assess_speaking.run_assessment(audio, provider="openrouter",
            llm_model="google/gemini-4-hydrogen", expected_language="en", feedback_language="en",
            min_word_count=1, stage_cache_dir=tmp_path / "stages")
    send.assert_called_once()
    assert output["transcript_full"] == TRANSCRIPT
    assert "paid_tutor_output_limit" in output["report"]["warnings"]
    assert output["report"]["tutor"] is None
    assert (tmp_path / "stages" / "manifest.json").exists()


def test_stage_cache_invalidates_tutor_when_asr_evidence_changes(tmp_path):
    source = tmp_path / "synthetic.wav"
    source.write_bytes(b"synthetic audio")
    def asr(probability):
        return {"text": TRANSCRIPT, "words": [
            {"t0": i * 0.5, "t1": (i + 1) * 0.5, "text": word, "probability": probability}
            for i, word in enumerate(TRANSCRIPT.split())],
            "detected_language": "en", "language_probability": 0.99}
    def tutor(*_args, **kwargs):
        result = TutorFeedback.from_dict(payload(), TRANSCRIPT, kwargs["asr_words"])
        return result, json.dumps(payload())
    with mock.patch.object(assess_speaking, "transcribe", side_effect=[asr(0.99), asr(0.2)]) as speech, \
         mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 90.0, "pauses": []}), \
         mock.patch.object(assess_speaking, "generate_tutor", side_effect=tutor) as complete:
        args = dict(provider="openrouter", llm_model="google/gemini-3.8-flash", expected_language="en",
                    min_word_count=1, stage_cache_dir=tmp_path / "stages")
        first = assess_speaking.run_assessment(source, asr_compute_type="float32", **args)["report"]
        second = assess_speaking.run_assessment(source, asr_compute_type="int8", **args)["report"]
    assert speech.call_count == complete.call_count == 2
    assert first["tutor"]["errors"][0]["certainty"] == "sure"
    assert second["tutor"]["errors"][0]["certainty"] == "possible_asr_artifact"
    assert second["tutor"]["errors"][0]["listen_to_check"] is True


def test_stage_cache_freezes_history_context_across_resume(tmp_path):
    source = tmp_path / "synthetic.wav"
    source.write_bytes(b"synthetic audio")
    history = tmp_path / "history.csv"
    history.write_text("session_id,speaker_id,learning_language,report_path\n", encoding="utf-8")
    asr = {"text": TRANSCRIPT, "words": [{"text": word, "probability": 0.99}
        for word in TRANSCRIPT.split()], "detected_language": "en", "language_probability": 0.99}
    with mock.patch.object(assess_speaking, "transcribe", return_value=asr), \
         mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 90.0, "pauses": []}), \
         mock.patch.object(assess_speaking, "generate_tutor", return_value=(
             TutorFeedback.from_dict(payload(), TRANSCRIPT), json.dumps(payload()))) as complete:
        args = dict(provider="openrouter", llm_model="google/gemini-3.8-flash", expected_language="en",
                    speaker_id="learner", min_word_count=1, stage_cache_dir=tmp_path / "stages", history_path=history)
        first = assess_speaking.run_assessment(source, **args)["report"]
        saved = dict(first, session_id="later-prior")
        (tmp_path / "prior.json").write_text(json.dumps({"report": saved}), encoding="utf-8")
        history.write_text("session_id,speaker_id,learning_language,report_path\n"
                           f"{saved['session_id']},learner,en,prior.json\n", encoding="utf-8")
        assert recent_recurring_errors(history, speaker_id="learner", language="en")
        assess_speaking.run_assessment(source, **args)
    complete.assert_called_once()


def test_unfinished_job_reuses_frozen_reply_after_saved_history_becomes_doubtful(tmp_path):
    source = tmp_path / "synthetic.wav"
    source.write_bytes(b"synthetic audio")
    report = {"tutor": {"errors": [payload()["errors"][0]]}}
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"report": report}), encoding="utf-8")
    history = tmp_path / "history.csv"
    history.write_text("session_id,speaker_id,learning_language,report_path\nprior,learner,en,prior.json\n", encoding="utf-8")
    asr = {"text": TRANSCRIPT, "words": [{"text": word, "probability": 0.99}
        for word in TRANSCRIPT.split()], "detected_language": "en", "language_probability": 0.99}
    with mock.patch.object(assess_speaking, "transcribe", return_value=asr), \
         mock.patch.object(assess_speaking, "load_audio_features", return_value={"duration_sec": 90.0, "pauses": []}), \
         mock.patch.object(assess_speaking, "generate_tutor", return_value=(
             TutorFeedback.from_dict(payload(), TRANSCRIPT), json.dumps(payload()))) as complete:
        args = dict(provider="openrouter", llm_model="google/gemini-3.8-flash",
            expected_language="en", speaker_id="learner", min_word_count=1,
            stage_cache_dir=tmp_path / "stages", history_path=history)
        first = assess_speaking.run_assessment(source, **args)["report"]
        assert "I go → I went" in complete.call_args.kwargs["prompt"]
        report["tutor"]["errors"][0]["listen_to_check"] = True
        prior.write_text(json.dumps({"report": report}), encoding="utf-8")
        assert recent_recurring_errors(history, speaker_id="learner", language="en") == []
        resumed = assess_speaking.run_assessment(source, **args)["report"]
    assert complete.call_count == 1
    assert resumed["tutor"] == first["tutor"]
