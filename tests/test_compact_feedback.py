import json
from unittest import mock

import pytest

from assess_core.schemas import CompactFeedback, SchemaValidationError
from assessment_runtime import llm_client
from assessment_runtime.llm_client import LLMSchemaError, generate_coaching_summary
from assessment_runtime.output_validation import generation_json_schema, validate_compact_generation


TRANSCRIPT = "I goes to Rome and I visit a museum."
RUBRIC = {"recurring_grammar_errors": [{"examples": ["I goes to Rome"]}]}


def payload():
    return {
        "summary": "Your answer has a clear topic.",
        "fixes": [{"you_said": "I goes to Rome", "better": "I go to Rome.",
                   "why": "Use the base verb with I."}],
        "next_step": "Record a 90 seconds retry and use one clear opening sentence.",
        "feedback_language": "en",
        "practice_language": "en",
    }


def validate(data):
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=TRANSCRIPT,
                                feedback_language="en", practice_language="en",
                                target_duration_sec=90, rubric=RUBRIC)


def test_valid_compact_feedback_and_provider_schema():
    validate(payload())
    schema = generation_json_schema("coaching", feedback_language="en", practice_language="en")
    assert schema["additionalProperties"] is False
    assert schema["properties"]["fixes"]["maxItems"] == 3
    assert schema["properties"]["summary"]["maxLength"] == 160


def test_openrouter_gemini_retained_coaching_uses_json_mode():
    response = {"choices": [{"message": {"content": json.dumps(payload())}}]}
    with mock.patch.object(llm_client, "_post_json", return_value=response) as post:
        coaching, _ = generate_coaching_summary(
            "openrouter", "google/gemini-3.8-flash", "prompt",
            openrouter_api_key="test-placeholder", target_duration_sec=90,
            rubric=RUBRIC, transcript=TRANSCRIPT,
            feedback_language="en", practice_language="en",
        )
    assert len(coaching.fixes) == 1
    request_payload = post.call_args.args[1]
    assert request_payload["response_format"] == {"type": "json_object"}
    assert request_payload["provider"] == {"zdr": True, "data_collection": "deny"}


def test_local_ollama_keeps_grounded_fix_and_drops_unsupported_extra():
    data = payload()
    transcript = "I goes to Rome. I visit a museum."
    data["fixes"][0]["you_said"] = "I goes to Rome"
    data["fixes"][0]["better"] = "I go to Rome"
    data["fixes"].append({"you_said": "I visit a museum", "better": "I toured a museum.",
                          "why": "Use a different expression."})
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=RUBRIC, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert chat.call_count == 1
    assert [fix.better for fix in compact.fixes] == ["I go to Rome."]


def test_local_ollama_does_not_turn_partial_phrase_into_sentence():
    data = payload()
    data["fixes"][0]["you_said"] = "goes to Rome"
    data["fixes"][0]["better"] = "go to Rome"
    rubric = {"recurring_grammar_errors": [{"examples": ["goes to Rome"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=TRANSCRIPT,
                                               feedback_language="en", practice_language="en")
    assert compact.fixes == []


@pytest.mark.parametrize("you_said", ["I goes to Rome", "I goes to Rome."])
def test_local_ollama_does_not_add_punctuation_to_unchanged_fix(you_said):
    data = payload()
    data["fixes"][0].update(you_said=you_said, better="I goes to Rome")
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=RUBRIC, transcript="I goes to Rome.",
                                               feedback_language="en", practice_language="en")
    assert chat.call_count == 1
    assert compact.fixes == []


def test_local_ollama_replaces_acoustic_next_step():
    data = payload()
    data["next_step"] = "Record for 90 seconds and improve your pronunciation."
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=RUBRIC, transcript=TRANSCRIPT,
                                               feedback_language="en", practice_language="en")
    assert chat.call_count == 1
    assert "pronunciation" not in compact.next_step
    assert "90 seconds" in compact.next_step
    assert len(compact.fixes) == 1


def test_local_ollama_replaces_wrong_retry_duration():
    data = payload()
    data["next_step"] = "Record a 10 seconds retry with one clear opening."
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=RUBRIC, transcript=TRANSCRIPT,
                                               feedback_language="en", practice_language="en")
    assert compact.next_step == llm_client._safe_spoken_next_step("en", 90)


@pytest.mark.parametrize("language,summary", [
    ("en", "The answer has one clear detail."),
    ("it", "La risposta contiene un dettaglio chiaro."),
    ("de", "Die Antwort enthält ein klares Detail."),
    ("fr", "La réponse contient un détail clair."),
    ("es", "La respuesta contiene un detalle claro."),
])
def test_safe_spoken_next_step_obeys_five_ui_language_contracts(language, summary):
    report = CompactFeedback(summary=summary, fixes=[],
                             next_step=llm_client._safe_spoken_next_step(language, 90),
                             feedback_language=language, practice_language="en")
    validate_compact_generation(report, transcript="I go home.", feedback_language=language,
                                practice_language="en", target_duration_sec=90, rubric={})


@pytest.mark.parametrize("field", ["summary", "next_step"])
def test_overlong_text_is_rejected(field):
    data = payload()
    data[field] = "word " * 60
    with pytest.raises(SchemaValidationError, match="exceeds"):
        validate(data)


def test_overlong_fix_and_fourth_fix_are_rejected():
    data = payload()
    data["fixes"][0]["why"] = "because " * 30
    with pytest.raises(SchemaValidationError, match=r"fixes\[0\].why: exceeds"):
        validate(data)
    data = payload()
    data["fixes"] *= 4
    with pytest.raises(SchemaValidationError, match="at most 3"):
        validate(data)


@pytest.mark.parametrize("field", ["summary", "next_step", "fixes", "feedback_language"])
def test_missing_field_is_rejected(field):
    data = payload()
    del data[field]
    with pytest.raises(SchemaValidationError, match="missing keys"):
        validate(data)


def test_extra_fields_are_rejected_at_both_levels():
    data = payload()
    data["extra"] = "rambling"
    with pytest.raises(SchemaValidationError, match="extra keys"):
        validate(data)
    data = payload()
    data["fixes"][0]["extra"] = "rambling"
    with pytest.raises(SchemaValidationError, match="extra keys"):
        validate(data)


def test_wrong_explanation_and_example_languages_are_rejected():
    data = payload()
    data["summary"] = "Die Antwort ist klar und gut."
    with pytest.raises(SchemaValidationError, match="wrong language"):
        validate(data)
    data = payload()
    data["fixes"][0]["better"] = "Du gehst nach Rom mit dem Zug."
    with pytest.raises(SchemaValidationError, match="wrong language"):
        validate(data)
    data = payload()
    data["feedback_language"] = "de"
    with pytest.raises(SchemaValidationError, match="expected en"):
        validate(data)


@pytest.mark.parametrize("locale, summary, next_step, why", [
    ("en", "Your answer scores 3.5 on this scale.", "Record a 90 seconds retry with a clear opening.", "Use the base verb with I."),
    ("de", "Die Antwort hat z. B. eine klare Reihenfolge.", "Sprich 90 Sekunden und beginne mit einem Beispiel.", "Verwende z. B. die Grundform nach 'I'."),
    ("it", "La risposta del Sig. Rossi è chiara.", "Registra un nuovo tentativo di 90 secondi con un'apertura chiara.", "Usa la forma base dopo I."),
    ("fr", "La réponse est claire et vaut 3.5 points.", "Enregistre un nouvel essai de 90 secondes avec une ouverture claire.", "Utilise la forme de base après I."),
    ("es", "La respuesta conecta ideas, p. es. con ejemplos.", "Graba otro intento de 90 segundos con una frase inicial clara.", "Usa la forma base después de I."),
])
def test_valid_localized_feedback_and_sentence_abbreviations(locale, summary, next_step, why):
    data = payload()
    data.update(summary=summary, next_step=next_step, feedback_language=locale)
    data["fixes"][0]["why"] = why
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=TRANSCRIPT,
                                feedback_language=locale, practice_language="en",
                                target_duration_sec=90, rubric=RUBRIC)


@pytest.mark.parametrize("locale, summary, next_step", [
    ("en", "Your answer uses e.g. a clear opening.", "Record a 90 seconds retry with a clear opening."),
    ("fr", "La réponse ajoute p. ex. un détail.", "Enregistre un nouvel essai de 90 secondes avec un détail."),
    ("es", "La respuesta añade p. ej. un ejemplo.", "Graba otro intento de 90 segundos con un ejemplo."),
    ("it", "La risposta aggiunge ad es. un dettaglio.", "Registra un nuovo tentativo di 90 secondi con un dettaglio."),
])
def test_common_summary_abbreviations_are_not_sentence_breaks(locale, summary, next_step):
    data = payload()
    data.update(summary=summary, next_step=next_step, fixes=[], feedback_language=locale)
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=TRANSCRIPT,
                                feedback_language=locale, practice_language="en",
                                target_duration_sec=90, rubric=RUBRIC)


def test_practice_words_quoted_in_localized_explanation_are_not_language_evidence():
    data = payload()
    data.update(summary="La risposta è chiara.",
                next_step="Registra un nuovo tentativo di 90 secondi.",
                feedback_language="it")
    data["fixes"] = [{"you_said": "your the story", "better": "I like your story.",
                      "why": "Non usare 'the' dopo 'your'."}]
    transcript = "I like your the story."
    rubric = {"recurring_grammar_errors": [{"examples": ["your the story"]}]}
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                feedback_language="it", practice_language="en",
                                target_duration_sec=90, rubric=rubric)
    data["fixes"][0]["why"] = "Non usare l'articolo 'the' dopo 'your'."
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                feedback_language="it", practice_language="en",
                                target_duration_sec=90, rubric=rubric)
    data["fixes"][0]["why"] = "Use 'the' with 'your' because the phrase is clear."
    with pytest.raises(SchemaValidationError, match="wrong language"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                    feedback_language="it", practice_language="en",
                                    target_duration_sec=90, rubric=rubric)


def test_second_sentence_is_rejected():
    data = payload()
    data["summary"] = "Your answer has a clear topic. Add detail next."
    with pytest.raises(SchemaValidationError, match="one sentence"):
        validate(data)
    data["summary"] = "Your answer has a clear topic. add detail next."
    with pytest.raises(SchemaValidationError, match="one sentence"):
        validate(data)


def test_fix_explanation_allows_abbreviations_and_quoted_sentence_punctuation():
    data = payload()
    data["fixes"][0]["why"] = "Use 'I go.' instead of 'I goes'."
    validate(data)
    data["fixes"][0]["why"] = "Use e.g. the base verb after I."
    validate(data)
    data["fixes"][0]["why"] = "Use the base verb\nafter I."
    with pytest.raises(SchemaValidationError, match="must be one line"):
        validate(data)


def test_summary_cannot_contradict_retained_grammar_finding():
    data = payload()
    data["fixes"] = []
    data["summary"] = "Your grammar is error-free."
    with pytest.raises(SchemaValidationError, match="contradicts the retained grammar"):
        validate(data)


def test_compact_fix_cannot_promote_optional_style_to_error():
    data = payload()
    data["fixes"][0]["why"] = "Replace 'I visit' with 'I toured' to correct your style."
    rubric = {**RUBRIC, "style_suggestions": [{"original": "I visit", "suggestion": "I toured"}]}
    with pytest.raises(SchemaValidationError, match="optional style suggestion"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=TRANSCRIPT,
                                    feedback_language="en", practice_language="en",
                                    target_duration_sec=90, rubric=rubric)


def test_unsupported_practice_language_skips_provider_before_call():
    with mock.patch("assessment_runtime.llm_client._chat_completion") as completion:
        with pytest.raises(LLMSchemaError, match="unavailable for practice language de"):
            generate_coaching_summary("ollama", "fixture", "prompt", rubric=RUBRIC,
                                      transcript=TRANSCRIPT, target_duration_sec=90,
                                      feedback_language="en", practice_language="de")
    completion.assert_not_called()


def test_unsupported_feedback_language_skips_provider_before_call():
    with mock.patch("assessment_runtime.llm_client._chat_completion") as completion:
        with pytest.raises(LLMSchemaError, match="unavailable for feedback language nl"):
            generate_coaching_summary("ollama", "fixture", "prompt", rubric=RUBRIC,
                                      transcript=TRANSCRIPT, target_duration_sec=90,
                                      feedback_language="nl", practice_language="en")
    completion.assert_not_called()


@pytest.mark.parametrize("locale, summary, next_step", [
    ("en", "Your answer stays on topic.", "Tell the story again aloud for 90 seconds, adding one concrete example."),
    ("de", "Die Antwort bleibt beim Thema.", "Erzähle die Geschichte 90 Sekunden lang mit einem Beispiel."),
    ("it", "La risposta resta sul tema.", "Racconta la storia per 90 secondi con un esempio."),
    ("fr", "La réponse reste sur le sujet.", "Raconte l'histoire pendant 90 secondes avec un exemple."),
    ("es", "La respuesta sigue el tema.", "Cuenta la historia durante 90 segundos con un ejemplo."),
])
def test_other_spoken_retry_verbs_are_valid(locale, summary, next_step):
    data = payload()
    data.update(summary=summary, fixes=[], next_step=next_step, feedback_language=locale)
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=TRANSCRIPT,
                                feedback_language=locale, practice_language="en",
                                target_duration_sec=90, rubric=RUBRIC)


def test_quote_and_duration_are_grounded():
    data = payload()
    data["fixes"][0]["you_said"] = "I went to Rome"
    with pytest.raises(SchemaValidationError, match="quote the transcript"):
        validate(data)
    data = payload()
    data["next_step"] = "Record a 30 seconds retry."
    with pytest.raises(SchemaValidationError, match="configured full spoken retry"):
        validate(data)


def test_compact_fix_may_quote_a_grounded_phrase_from_a_long_rubric_example():
    data = payload()
    transcript = "Every summer I goes to Rome with my family, and we always visit the same small museum near the station before dinner."
    rubric = {"recurring_grammar_errors": [{"examples": [transcript]}]}
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                feedback_language="en", practice_language="en",
                                target_duration_sec=90, rubric=rubric)
    data["fixes"][0]["you_said"] = "I"
    with pytest.raises(SchemaValidationError, match="no supported rubric finding"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                    feedback_language="en", practice_language="en",
                                    target_duration_sec=90, rubric=rubric)


def test_unsupported_fix_and_nonspoken_step_are_rejected():
    data = payload()
    with pytest.raises(SchemaValidationError, match="no supported rubric finding"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=TRANSCRIPT,
                                    feedback_language="en", practice_language="en",
                                    target_duration_sec=90, rubric={})
    data["next_step"] = "Write a 90 seconds retry with one clear opening sentence."
    with pytest.raises(SchemaValidationError, match="spoken action"):
        validate(data)


def test_one_repair_only_then_fail_closed():
    bad = {**payload(), "summary": "x" * 200}
    with mock.patch("assessment_runtime.llm_client._chat_completion",
                    side_effect=[json.dumps(bad), json.dumps(payload())]) as completion:
        report, _ = generate_coaching_summary("ollama", "fixture", "prompt", rubric=RUBRIC,
                                              transcript=TRANSCRIPT, target_duration_sec=90,
                                              feedback_language="en", practice_language="en")
    assert report.summary == payload()["summary"]
    assert completion.call_count == 2
    assert "exceeds 160" in completion.call_args.args[2]
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(bad)) as completion:
        with pytest.raises(LLMSchemaError, match="exceeds 160"):
            generate_coaching_summary("ollama", "fixture", "prompt", rubric=RUBRIC,
                                      transcript=TRANSCRIPT, target_duration_sec=90,
                                      feedback_language="en", practice_language="en")
    assert completion.call_count == 2
