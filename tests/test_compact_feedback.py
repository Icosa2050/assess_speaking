import json
from unittest import mock

import pytest

from assess_core.schemas import CompactFeedback, CompactFix, SchemaValidationError
from assessment_runtime import llm_client
from assessment_runtime.llm_client import LLMSchemaError, generate_coaching_summary
from assessment_runtime.output_validation import (
    _false_avere_participle_agreement,
    generation_json_schema,
    validate_compact_generation,
)


TRANSCRIPT = "I goes to Rome and I visit a museum."
RUBRIC = {"recurring_grammar_errors": [{"category": "verb_conjugation_present", "examples": ["I goes to Rome"]}]}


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


def test_local_ollama_selects_grammar_fixes_before_supported_style_rewrite():
    transcript = ("Last summer I go to Brighton. My sister buyed a cake. "
                  "We walked along the coast to a small cafe.")
    rubric = {
        "recurring_grammar_errors": [{"category": "verb_conjugation_past", "examples": ["Last summer I go to Brighton", "My sister buyed a cake"]}],
        "lexical_gaps": [{"examples": ["We walked along the coast to a small cafe"]}],
    }
    data = payload()
    data["summary"] = "Your answer has one key grammar error."
    data["fixes"] = [
        {"you_said": "We walked along the coast to a small cafe",
         "better": "We strolled along the coast to a cozy cafe.",
         "why": "Use more descriptive words."},
        {"you_said": "Last summer I go to Brighton", "better": "Last summer I went to Brighton.",
         "why": "Use went for the past tense of go."},
        {"you_said": "My sister buyed a cake", "better": "My sister bought a cake.",
         "why": "Bought is the irregular past tense of buy."},
    ]
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["Last summer I went to Brighton.", "My sister bought a cake."]
    assert "one" not in compact.summary.lower()


def test_local_ollama_avoids_exact_one_error_claim_with_incomplete_rubric():
    data = payload()
    data["summary"] = "Your answer has one significant grammar error."
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=RUBRIC, transcript=TRANSCRIPT,
                                               feedback_language="en", practice_language="en")
    assert compact.summary == "Review the grammar in your answer."
    assert len(compact.fixes) == 1


def test_local_ollama_summary_describes_only_retained_fix_not_false_rubric_labels():
    transcript = ("Io ho prenduto un libro. Volevamo visitare il centro senza usare il telefono. "
                  "Mi è piaciuto camminare.")
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["Io ho prenduto un libro"]},
        {"category": "article_usage", "examples": ["senza usare il telefono"]},
        {"category": "tense_consistency", "examples": ["Mi è piaciuto camminare"]},
    ]}
    data = payload()
    data.update(practice_language="it",
                summary="Your answer has errors in verb conjugation, article usage, and tense consistency.",
                fixes=[{"you_said": "Io ho prenduto un libro", "better": "Io ho preso un libro.",
                        "why": "Preso is the irregular past participle of prendere; keep ho."}])
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert compact.summary == "Review the grammar in your answer."
    assert [fix.better for fix in compact.fixes] == ["Io ho preso un libro."]


def test_missing_grammar_examples_deduplicates_across_categories():
    report = CompactFeedback.from_dict(payload())
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["Last summer I go", "My sister buyed a cake"]},
        {"category": "verb_conjugation_past", "examples": ["My sister buyed a cake"]},
        {"category": "tense_consistency", "examples": ["mi è piaciuto camminare"]},
    ]}
    transcript = "Last summer I go to Brighton. My sister buyed a cake. mi è piaciuto camminare."
    assert llm_client._missing_grammar_examples(report, rubric, transcript) == [
        "Last summer I go", "My sister buyed a cake", "mi è piaciuto camminare"]


def test_local_ollama_merges_two_targeted_valid_grammar_corrections():
    transcript = ("Last summer I go to Brighton with my sister. "
                  "My sister buyed a cake and I ordered tea. There was many people.")
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["Last summer I go to Brighton", "My sister buyed a cake"]},
        {"category": "number_agreement", "examples": ["There was many people"]},
    ]}
    data = payload()
    data["fixes"] = [{"you_said": "There was many people", "better": "There were many people.",
                      "why": "People is plural, so use were."}]
    extras = [
        {"fixes": [{"you_said": '"Last summer I go to Brighton"', "better": '"Last summer I went to Brighton"',
                    "why": "Went is the past tense of go."}]},
        {"fixes": [{"you_said": "My sister buyed a cake", "better": "My sister bought a cake",
                    "why": "Bought is the irregular past tense of buy."}]},
    ]
    with mock.patch("assessment_runtime.llm_client._chat_completion",
                    side_effect=[json.dumps(data), *(json.dumps(item) for item in extras)]) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == [
        "There were many people.", "Last summer I went to Brighton with my sister.",
        "My sister bought a cake and I ordered tea."]
    assert compact.fixes[1].you_said == "Last summer I go to Brighton with my sister."
    assert chat.call_count == 3
    assert chat.call_args.kwargs["extra_payload"]["response_format"]["json_schema"]["schema"]["properties"]["fixes"]["maxItems"] == 1


def test_local_ollama_combines_two_corrections_in_one_source_sentence():
    transcript = "My sister buyed two cake."
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["buyed two cake"]},
        {"category": "number_agreement", "examples": ["two cake"]},
    ]}
    data = payload()
    data["fixes"] = []
    targeted = [
        {"fixes": [{"you_said": "My sister buyed two cake", "better": "My sister bought two cake.",
                    "why": "Bought is the irregular past tense of buy."}]},
        {"fixes": [{"you_said": "two cake", "better": "My sister buyed two cakes.",
                    "why": "Use cakes after two."}]},
    ]
    with mock.patch("assessment_runtime.llm_client._chat_completion",
                    side_effect=[json.dumps(data), *(json.dumps(item) for item in targeted)]) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert chat.call_count == 3
    assert len(compact.fixes) == 1
    assert compact.fixes[0].you_said == transcript
    assert compact.fixes[0].better == "My sister bought two cakes."
    assert "bought" in compact.fixes[0].why.lower() and "cakes" in compact.fixes[0].why.lower()


def test_missing_example_remains_when_previous_fix_keeps_that_error():
    report = CompactFeedback.from_dict({**payload(), "fixes": [
        {"you_said": "My sister buyed two cake.", "better": "My sister bought two cake.",
         "why": "Bought is the irregular past tense of buy."}]})
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["buyed two cake"]},
        {"category": "number_agreement", "examples": ["two cake"]},
    ]}
    assert llm_client._missing_grammar_examples(report, rubric, "My sister buyed two cake.") == ["two cake"]


def test_targeted_fix_does_not_consume_first_character_of_next_sentence():
    fix = CompactFix("My sister buyed a cake", "My sister bought a cake.",
                     "Bought is the irregular past tense of buy.")
    expanded = llm_client._expand_targeted_fix(fix, "My sister buyed a cake.She ordered tea.")
    assert expanded.you_said == "My sister buyed a cake."
    assert expanded.better == "My sister bought a cake."


def test_targeted_fix_restores_lowercase_when_spliced_after_comma():
    fix = CompactFix("there was many people", "There were many people.",
                     "Use were with plural people.")
    expanded = llm_client._expand_targeted_fix(
        fix, "When we arrived, there was many people on the beach.")
    assert expanded.you_said == "When we arrived, there was many people on the beach."
    assert expanded.better == "When we arrived, there were many people on the beach."


def test_local_ollama_preserves_source_case_in_full_sentence_fix():
    fix = CompactFix("When we arrived, there was many people on the beach.",
                     "When we arrived, There were many people on the beach.",
                     "Use were with plural people.")
    assert llm_client._preserve_unchanged_word_case(fix).better == (
        "When we arrived, there were many people on the beach.")


@pytest.mark.parametrize("transcript,quote,better,expected", [
    ("Yesterday I goes to Rome.", "I goes to Rome", "Yesterday I go to Rome.",
     "Yesterday I go to Rome."),
    ("I goes to Rome with my sister.", "I goes to Rome", "I go to Rome with my sister.",
     "I go to Rome with my sister."),
])
def test_targeted_fix_does_not_duplicate_context_already_in_replacement(transcript, quote, better, expected):
    fix = CompactFix(quote, better, "Use go with I.")
    expanded = llm_client._expand_targeted_fix(fix, transcript)
    assert expanded.you_said == transcript
    assert expanded.better == expected


def test_targeted_fix_does_not_expand_a_fragment_inside_a_source_word():
    transcript = "He goed to school."
    fragment = CompactFix("He go", "He went.", "Use went for the past tense.")
    assert llm_client._expand_targeted_fix(fragment, transcript) == fragment
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["He goed to school"]}]}
    data = payload()
    data["fixes"] = [{"you_said": fragment.you_said, "better": fragment.better, "why": fragment.why}]
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert compact.fixes == []


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_base_form_after_did_is_not_rejected_as_regular_past_rule(provider):
    said = "I did not walked home"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "I did not walk home.",
                      "why": "Regular verbs use the base form after did in the simple past."}]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["I did not walk home."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_italian_partitive_ne_allows_participle_agreement(provider):
    said = "Ne ho comprato due"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Ne ho comprati due.",
         "why": "The participle agrees with the quantity represented by ne."}])
    rubric = {"recurring_grammar_errors": [{"category": "number_agreement", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Ne ho comprati due."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_preposition_fix_survives_other_article_error_in_same_sentence(provider):
    said = "I bought book and went to home"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "I bought book and went home.",
                      "why": "Omit to before home."}]
    rubric = {"recurring_grammar_errors": [
        {"category": "article_usage", "examples": ["I bought book"]},
        {"category": "preposition_choice", "examples": ["went to home"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["I bought book and went home."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_auxiliary_scope_ignores_an_unedited_error_in_another_clause(provider):
    said = "Abbiamo andato al porto e siamo andato a cena"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Siamo andati al porto e siamo andato a cena.",
         "why": "Use siamo andati for the plural subject noi."}])
    rubric = {"recurring_grammar_errors": [
        {"category": "auxiliary_choice", "examples": ["Abbiamo andato al porto"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Siamo andati al porto e siamo andato a cena."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_senza_missing_auxiliary_accepts_perfect_infinitive_repair(provider):
    said = "Sono uscito senza mangiato"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Sono uscito senza aver mangiato.",
         "why": "Use aver before the participle mangiato after senza."}])
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Sono uscito senza aver mangiato."]


def test_local_ollama_drops_targeted_false_italian_rule():
    data = payload()
    data.update(summary="Review the grammar in your answer.", practice_language="it", fixes=[])
    transcript = "Io ho prenduto un libro."
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past",
                                            "examples": ["Io ho prenduto un libro"]}]}
    false_fix = {"fixes": [{"you_said": "Io ho prenduto un libro", "better": "Io ho preso un libro.",
                            "why": "The past participle must agree with the auxiliary avere."}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion",
                    side_effect=[json.dumps(data), json.dumps(false_fix)]) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 2
    assert compact.fixes == []


def test_local_ollama_drops_p3_italian_false_rule_in_english_ui():
    data = payload()
    data.update(summary="Your answer has a grammar point to review.", practice_language="it",
                fixes=[{"you_said": "Io ho prenduto un libro di fotografie per mia madre",
                        "better": "Ho preso un libro di fotografie per mia madre.",
                        "why": "The past participle 'preso' must agree with the direct object 'libro', not use 'ho'."}])
    transcript = "Io ho prenduto un libro di fotografie per mia madre."
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past",
                                            "examples": ["Io ho prenduto un libro di fotografie per mia madre"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []


def test_local_ollama_keeps_italian_plural_fix_and_drops_false_auxiliary_diagnosis():
    transcript = ("Io ho prenduto un libro di fotografie per mia madre. "
                  "Quando siamo arrivati, nella piazza c'era tante persone e faceva molto caldo. "
                  "Dopo pranzo siamo entrati in una piccola libreria.")
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["Io ho prenduto un libro di fotografie per mia madre"]},
        {"category": "article_usage", "examples": ["nella piazza c'era tante persone"]},
        {"category": "auxiliary_choice", "examples": ["Dopo pranzo siamo entrati in una piccola libreria"]},
    ]}
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Io ho prenduto un libro di fotografie per mia madre",
         "better": "Io ho preso un libro di fotografie per mia madre",
         "why": "The participle must agree with the auxiliary avere."},
        {"you_said": "nella piazza c'era tante persone",
         "better": "nella piazza c'erano tante persone",
         "why": "Persone is plural, so use c'erano."},
        {"you_said": "Dopo pranzo siamo entrati in una piccola libreria",
         "better": "Dopo pranzo siamo andati in una piccola libreria.",
         "why": "Entrati requires avere instead of essere."},
    ])
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert chat.call_count >= 1
    assert [fix.better for fix in compact.fixes] == [
        "Quando siamo arrivati, nella piazza c'erano tante persone e faceva molto caldo.",
    ]
    assert compact.fixes[0].why == "Persone is plural, so use c'erano."


def test_local_ollama_keeps_italian_andare_auxiliary_correction():
    transcript = "L'anno scorso ho andato a Verona con mia sorella."
    rubric = {"recurring_grammar_errors": [{"category": "auxiliary_choice",
                                            "examples": ["ho andato a Verona"]}]}
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": transcript, "better": "L'anno scorso sono andato a Verona con mia sorella.",
         "why": "Andare takes essere in the compound past."}])
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert compact.fixes[0].better == "L'anno scorso sono andato a Verona con mia sorella."
    assert compact.fixes[0].why == "Andare takes essere in the compound past."


def test_local_ollama_drops_false_due_agreement_rule():
    transcript = "Abbiamo comprato due gelato."
    rubric = {"recurring_grammar_errors": [{"category": "number_agreement",
                                            "examples": ["Abbiamo comprato due gelato"]}]}
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Abbiamo comprato due gelato", "better": "Abbiamo comprato due gelati.",
         "why": "The noun gelati must agree with the direct object due."}])
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []


def test_local_ollama_does_not_hide_false_avere_object_agreement():
    transcript = "Ho mangiato la pizza."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Ho mangiato la pizza", "better": "Ho mangiata la pizza.",
         "why": "The past participle must agree with the direct object 'pizza'."}])
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["Ho mangiato la pizza"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []


def test_local_ollama_keeps_preceding_clitic_participle_agreement():
    transcript = "Le ho visto."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Le ho visto", "better": "Le ho viste.",
         "why": "The participle agrees with the preceding direct object pronoun 'le'."}])
    rubric = {"recurring_grammar_errors": [
        {"category": "gender_agreement", "examples": ["Le ho visto"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Le ho viste."]


def test_local_ollama_rejects_extra_style_edit_inside_plural_fix():
    fix = CompactFix("nella piazza c'era tante persone",
                     "in quella piazza c'erano tante persone.",
                     "Use the plural form and a more descriptive place phrase.")
    rubric = {"recurring_grammar_errors": [{"category": "article_usage",
                                            "examples": ["nella piazza c'era tante persone"]}]}
    assert llm_client._unsupported_coaching_fix(fix, rubric, "it")
    clean = CompactFix(fix.you_said, "nella piazza c'erano tante persone.",
                       "Use c'erano for the plural subject.")
    assert not llm_client._unsupported_coaching_fix(clean, rubric, "it")


def test_local_ollama_drops_false_regular_buy_rule():
    transcript = "My sister buyed a cake."
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past",
                                            "examples": ["My sister buyed a cake"]}]}
    data = payload()
    data["fixes"] = [{"you_said": "My sister buyed a cake", "better": "My sister bought a cake.",
                      "why": "Regular verbs like buy form the past tense with -t, not -ed."}]
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert compact.fixes == []


def test_local_ollama_preserves_explanation_for_unrelated_edit():
    transcript = "I buyed a cake and my sister bought two cake."
    data = payload()
    data["fixes"] = [{"you_said": transcript,
                      "better": "I buyed a cake and my sister bought two cakes.",
                      "why": "Use cakes after two."}]
    rubric = {"recurring_grammar_errors": [
        {"category": "number_agreement", "examples": [transcript]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert compact.fixes[0].why == "Use cakes after two."


@pytest.mark.parametrize("said, better, category", [
    ("Ieri ho uscito con gli amici", "Ieri sono uscito con gli amici.", "auxiliary_choice"),
    ("Abbiamo andato al porto", "Siamo andati al porto.", "auxiliary_choice"),
    ("Il museo mi ha piaciuto molto", "Il museo mi è piaciuto molto.", "auxiliary_choice"),
    ("C'era molti turisti davanti al museo", "C'erano molti turisti davanti al museo.", "article_usage"),
    ("C'è molte persone qui", "Ci sono molte persone qui.", "article_usage"),
])
def test_local_ollama_supports_held_out_italian_constructions(said, better, category):
    fix = CompactFix(said, better, "Use the corrected form.")
    rubric = {"recurring_grammar_errors": [{"category": category, "examples": [said]}]}
    assert not llm_client._unsupported_coaching_fix(fix, rubric, "it")
    assert llm_client._supplementable_issue(rubric["recurring_grammar_errors"][0], said, "it")


@pytest.mark.parametrize("said,better,category,why,language", [
    ("Penso che lui è stanco", "Penso che lui sia stanco.", "mood_selection",
     "Use the subjunctive sia after penso che.", "it"),
    ("Sono andato in Roma", "Sono andato a Roma.", "preposition_choice",
     "Use a before the city name Roma.", "it"),
    ("I bought a apple", "I bought an apple.", "article_usage",
     "Use an before a vowel sound.", "en"),
])
def test_local_ollama_keeps_single_form_fix_in_any_grammar_category(said, better, category, why, language):
    data = payload()
    data.update(practice_language=language, fixes=[
        {"you_said": said, "better": better, "why": why}])
    rubric = {"recurring_grammar_errors": [{"category": category, "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language=language)
    assert chat.call_count == 1
    assert [fix.better for fix in compact.fixes] == [better]
    assert compact.fixes[0].why == why


def test_local_ollama_supplements_mood_fix_missing_from_first_pass():
    said = "Penso che lui è stanco"
    data = payload()
    data.update(practice_language="it", fixes=[])
    rubric = {"recurring_grammar_errors": [{"category": "mood_selection", "examples": [said]}]}
    targeted = {"fixes": [{"you_said": said, "better": "Penso che lui sia stanco.",
                            "why": "Use the subjunctive sia after penso che."}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion",
                    side_effect=[json.dumps(data), json.dumps(targeted)]) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 2
    assert [fix.better for fix in compact.fixes] == ["Penso che lui sia stanco."]


@pytest.mark.parametrize("said,better,category,why,language", [
    ("I bought book", "I bought a book.", "article_usage", "Add a before the singular noun book.", "en"),
    ("The life is hard", "Life is hard.", "article_usage", "Omit the article for life in general.", "en"),
    ("I went to home", "I went home.", "preposition_choice", "Home does not take to here.", "en"),
    ("Ho comprato libro", "Ho comprato un libro.", "article_usage", "Use un before libro.", "it"),
])
def test_local_ollama_keeps_bounded_function_word_insertion_or_deletion(
        said, better, category, why, language):
    data = payload()
    data.update(practice_language=language, fixes=[
        {"you_said": said, "better": better, "why": why}])
    rubric = {"recurring_grammar_errors": [{"category": category, "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language=language)
    assert [fix.better for fix in compact.fixes] == [better]


def test_local_ollama_rejects_content_word_insertion_as_article_fix():
    fix = CompactFix("I bought book", "I bought interesting book.", "Use a richer phrase.")
    rubric = {"recurring_grammar_errors": [
        {"category": "article_usage", "examples": [fix.you_said]}]}
    assert llm_client._unsupported_coaching_fix(fix, rubric, "en")


@pytest.mark.parametrize("said,better,category,why", [
    ("I bought book", "I bought a book.", "article_usage", "Add a before book."),
    ("I went to home", "I went home.", "preposition_choice", "Omit to before home."),
])
def test_local_ollama_supplements_function_word_fix(said, better, category, why):
    data = payload()
    data["fixes"] = []
    rubric = {"recurring_grammar_errors": [{"category": category, "examples": [said]}]}
    targeted = {"fixes": [{"you_said": said, "better": better, "why": why}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion",
                    side_effect=[json.dumps(data), json.dumps(targeted)]) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert chat.call_count == 2
    assert [fix.better for fix in compact.fixes] == [better]


def test_local_ollama_rejects_plural_auxiliary_with_singular_participle():
    fix = CompactFix("Abbiamo andato al porto", "Siamo andato al porto.", "Use essere.")
    rubric = {"recurring_grammar_errors": [
        {"category": "auxiliary_choice", "examples": ["Abbiamo andato al porto"]}]}
    assert llm_client._unsupported_coaching_fix(fix, rubric, "it")


def test_local_ollama_supports_habitual_imperfect_but_not_completed_event():
    habitual = CompactFix("Da bambino mi è piaciuto andare al mercato ogni sabato",
                          "Da bambino mi piaceva andare al mercato ogni sabato.",
                          "The imperfect expresses a repeated childhood habit.")
    completed = CompactFix("Alla fine mi è piaciuto camminare senza fretta",
                           "Alla fine mi piaceva camminare senza fretta.",
                           "The imperfect is more descriptive.")
    rubric = {"recurring_grammar_errors": [
        {"category": "tense_consistency", "examples": [habitual.you_said, completed.you_said]}]}
    assert not llm_client._unsupported_coaching_fix(habitual, rubric, "it")
    assert llm_client._unsupported_coaching_fix(completed, rubric, "it")
    short_quote = CompactFix("mi è piaciuto andare al mercato",
                             "Mi piaceva andare al mercato.", habitual.why)
    short_issue = {"category": "tense_consistency", "examples": [short_quote.you_said]}
    transcript = "Da bambino mi è piaciuto andare al mercato ogni sabato."
    assert not llm_client._unsupported_coaching_fix(
        short_quote, {"recurring_grammar_errors": [short_issue]}, "it")
    assert llm_client._supplementable_issue(short_issue, short_quote.you_said, "it", transcript)


@pytest.mark.parametrize("said,better,category,why,language", [
    ("He need help", "He needs help.", "verb_conjugation_present", "Use needs with he.", "en"),
    ("He feed the birds", "He feeds the birds.", "verb_conjugation_present", "Use feeds with he.", "en"),
    ("I didn't started the car", "I didn't start the car.", "verb_conjugation_past",
     "Use the base form start after didn't.", "en"),
    ("Now I lived here", "Now I live here.", "verb_conjugation_present",
     "Use present tense for the current state.", "en"),
    ("Tu gli dico la verità", "Tu gli dici la verità.", "verb_conjugation_present",
     "Use dici with tu.", "it"),
    ("Tu le scrivo ogni giorno", "Tu le scrivi ogni giorno.", "verb_conjugation_present",
     "Use scrivi with tu.", "it"),
    ("Voi le parla spesso", "Voi le parlate spesso.", "verb_conjugation_present",
     "Use parlate with voi.", "it"),
])
def test_local_ollama_keeps_correct_model_reason_outside_strict_template(said, better, category, why, language):
    data = payload()
    data.update(practice_language=language, fixes=[
        {"you_said": said, "better": better, "why": why}])
    rubric = {"recurring_grammar_errors": [{"category": category, "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language=language)
    assert len(compact.fixes) == 1
    assert compact.fixes[0].why == why


def test_local_ollama_drops_false_regular_rule_for_irregular_past():
    transcript = "Last summer I go to Brighton with my sister."
    data = payload()
    data["fixes"] = [{"you_said": transcript, "better": "Last summer I went to Brighton with my sister.",
                      "why": "Regular verbs need the -ed ending for simple past tense."}]
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": [transcript]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert compact.fixes == []


def test_local_ollama_drops_false_italian_tense_rewrite():
    transcript = "Volevamo passare una giornata insieme e visitare il centro senza usare il telefono."
    rubric = {"recurring_grammar_errors": [{"category": "tense_consistency", "examples": [transcript]}]}
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": transcript,
         "better": "Volevamo passare una giornata insieme e visitare il centro senza aver usato il telefono.",
         "why": "The infinitive must be changed to a past form."}])
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 2
    assert compact.fixes == []


def test_local_ollama_does_not_promote_italian_style_preference_to_fix():
    data = payload()
    data.update(summary="La risposta racconta un viaggio.",
                next_step="Registra un nuovo tentativo di 90 secondi con un dettaglio concreto.",
                feedback_language="it", practice_language="it",
                fixes=[{"you_said": "mi è piaciuto camminare senza fretta",
                        "better": "Mi piaceva camminare senza fretta.",
                        "why": "Usa una forma più descrittiva."}])
    transcript = "Alla fine mi è piaciuto camminare senza fretta."
    rubric = {"style_suggestions": [{"original": "mi è piaciuto camminare senza fretta",
                                      "suggestion": "mi piaceva camminare senza fretta"}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="it", practice_language="it")
    assert compact.fixes == []


def test_italian_piaceva_style_change_is_rejected_even_if_rubric_mislabels_it():
    data = payload()
    data.update(summary="La risposta racconta un viaggio.",
                next_step="Registra un nuovo tentativo di 90 secondi con un dettaglio concreto.",
                feedback_language="it", practice_language="it",
                fixes=[{"you_said": "mi è piaciuto camminare senza fretta",
                        "better": "Mi piaceva camminare senza fretta.",
                        "why": "Usa una forma più descrittiva."}])
    transcript = "Alla fine mi è piaciuto camminare senza fretta."
    rubric = {"recurring_grammar_errors": [{"examples": ["mi è piaciuto camminare senza fretta"],
                                            "category": "tense_consistency"}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="it", practice_language="it")
    assert compact.fixes == []


def test_local_ollama_expands_partial_phrase_into_supported_sentence():
    data = payload()
    data["fixes"][0]["you_said"] = "goes to Rome"
    data["fixes"][0]["better"] = "go to Rome"
    rubric = {"recurring_grammar_errors": [{"examples": ["goes to Rome"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=TRANSCRIPT,
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["I go to Rome and I visit a museum."]


def test_local_quote_expansion_keeps_decimal_quantity():
    transcript = "I bought 2.5 kilo of rice. Then I left."
    data = payload()
    data["fixes"] = [{"you_said": "kilo of rice", "better": "kilos of rice.",
                      "why": "Use plural kilos after the amount 2.5."}]
    rubric = {"recurring_grammar_errors": [{"category": "number_agreement",
                                             "examples": ["kilo of rice"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert [(fix.you_said, fix.better) for fix in compact.fixes] == [
        ("I bought 2.5 kilo of rice.", "I bought 2.5 kilos of rice.")]


def test_local_quote_expansion_deduplicates_prefix_with_changed_punctuation():
    transcript = "Yesterday, I goes to Rome."
    data = payload()
    data["fixes"] = [{"you_said": "I goes to Rome", "better": "Yesterday I go to Rome.",
                      "why": "Use go with I."}]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_present",
                                             "examples": ["I goes to Rome"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert [(fix.you_said, fix.better) for fix in compact.fixes] == [
        ("Yesterday, I goes to Rome.", "Yesterday I go to Rome.")]


def test_local_quote_expansion_leaves_partial_prefix_unspliced():
    transcript = "Ieri io ho andato al mare."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "ho andato al mare", "better": "Ieri sono andato al mare.",
         "why": "Andare takes essere in the compound past."}])
    rubric = {"recurring_grammar_errors": [{"category": "auxiliary_choice",
                                             "examples": ["ho andato al mare"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert [(fix.you_said, fix.better) for fix in compact.fixes] == [
        ("ho andato al mare", "Ieri sono andato al mare.")]


def test_local_quote_expansion_deduplicates_suffix_with_changed_punctuation():
    transcript = "I goes to Rome, then I leave."
    data = payload()
    data["fixes"] = [{"you_said": "I goes to Rome", "better": "I go to Rome then I leave.",
                      "why": "Use go with I."}]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_present",
                                             "examples": ["I goes to Rome"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert [(fix.you_said, fix.better) for fix in compact.fixes] == [
        ("I goes to Rome, then I leave.", "I go to Rome then I leave.")]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_false_avere_object_agreement_drops_only_the_wrong_fix(provider):
    transcript = "Ho mangiato la pizza. Ieri ho uscito con gli amici."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Ho mangiato la pizza", "better": "Ho mangiata la pizza.",
         "why": "Use mangiata as the participle here."},
        {"you_said": "Ieri ho uscito con gli amici", "better": "Ieri sono uscito con gli amici.",
         "why": "Uscire takes essere in the compound past."},
    ])
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["Ho mangiato la pizza"]},
        {"category": "auxiliary_choice", "examples": ["Ieri ho uscito con gli amici"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Ieri sono uscito con gli amici."]
    assert compact.fixes[0].why == "Uscire takes essere in the compound past."


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_preceding_italian_object_clitic_allows_participle_agreement(provider):
    said = "La pizza l'ho mangiato"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "La pizza l'ho mangiata.",
         "why": "The participle agrees with the preceding object pronoun."}])
    rubric = {"recurring_grammar_errors": [{"category": "gender_agreement", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["La pizza l'ho mangiata."]


@pytest.mark.parametrize("old,new", [("preso", "presa"), ("visto", "vista"),
                                           ("letto", "letta")])
def test_avere_guard_catches_irregular_participle_agreement(old, new):
    assert _false_avere_participle_agreement(
        CompactFix(f"Ho {old} la pizza", f"Ho {new} la pizza.", "Use the proposed form."))


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_avere_main_verb_does_not_block_adjective_agreement(provider):
    said = "Ho molto amici"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Ho molti amici.",
         "why": "Use molti with the plural noun amici."}])
    rubric = {"recurring_grammar_errors": [{"category": "number_agreement", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Ho molti amici."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
@pytest.mark.parametrize("said,better,why", [
    ("Io ho prenduto un libro", "Io ho preso un libro.",
     "Use 'preso' to agree with the auxiliary 'ho'."),
    ("Io ho prenduto un libro", "Io ho preso un libro.",
     "Use 'preso', not 'prenduto', to agree with the auxiliary 'ho'."),
    ("Avevo dimenticato la storia", "Ero dimenticata la storia.",
     "The completed memory requires the essere auxiliary."),
    ("Nella piazza c'era tante persone", "In piazza c'erano tante persone.",
     "Place names like piazza require the definite article la, and c'erano agrees with persone."),
    ("Abbiamo comprato due gelato", "Abbiamo comprato due gelati.",
     "The plural noun needs the article ending in -i."),
])
def test_italian_semantic_claim_filters_only_unsound_fix(provider, said, better, why):
    transcript = said + ". Ieri ho uscito con gli amici."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": better, "why": why},
        {"you_said": "Ieri ho uscito con gli amici", "better": "Ieri sono uscito con gli amici.",
         "why": "Uscire takes essere in the compound past."},
    ])
    rubric = {"recurring_grammar_errors": [
        {"category": "auxiliary_choice", "examples": [said]},
        {"category": "auxiliary_choice", "examples": ["Ieri ho uscito con gli amici"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Ieri sono uscito con gli amici."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
@pytest.mark.parametrize("said,better,why", [
    ("Avevo andato a Roma", "Ero andato a Roma.", "Andare takes essere in this compound past."),
    ("Ho arrivato la settimana scorsa", "Sono arrivato la settimana scorsa.",
     "Arrivare takes essere in the compound past."),
    ("Mi ho lavato le mani", "Mi sono lavato le mani.",
     "A reflexive verb takes essere in the compound past."),
    ("Vedo cane", "Vedo il cane.", "A specific noun requires the definite article il."),
    ("La pizza l'ho mangiato", "La pizza l'ho mangiata.",
     "The participle agrees with the preceding object pronoun."),
])
def test_italian_semantic_claim_guard_keeps_valid_grammar(provider, said, better, why):
    data = payload()
    data.update(practice_language="it", fixes=[{"you_said": said, "better": better, "why": why}])
    rubric = {"recurring_grammar_errors": [{"category": "auxiliary_choice", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == [better]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_italian_essere_switch_cannot_keep_a_following_object(provider):
    said = "Ho mangiato la pizza"
    data = payload()
    data.update(practice_language="it", fixes=[{
        "you_said": said, "better": "Sono mangiato la pizza.",
        "why": "Use essere for this compound past.",
    }])
    rubric = {"recurring_grammar_errors": [{"category": "auxiliary_choice", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_italian_false_compound_tense_label_drops_one_fix(provider):
    said = "Mia sorella mi ha raccontato una storia che avevo dimenticato"
    data = payload()
    data.update(practice_language="it", fixes=[{
        "you_said": said,
        "better": "Mia sorella mi ha raccontato una storia che ero dimenticata.",
        "why": "The memory requires passato prossimo ('ero dimenticata') rather than imperfetto.",
    }])
    rubric = {"recurring_grammar_errors": [{"category": "tense_consistency", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_italian_negated_auxiliary_agreement_explanation_is_kept(provider):
    said = "Ho prenduto un libro"
    better = "Ho preso un libro."
    data = payload()
    data.update(practice_language="it", fixes=[{
        "you_said": said, "better": better,
        "why": "The participle should not agree with the auxiliary 'ho'; preso is irregular.",
    }])
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == [better]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
@pytest.mark.parametrize("said,better,why,category", [
    ("Ho prenduto un libro", "Ho preso un libro.",
     "The past participle 'prenduto' needs to agree with the subject 'I'.", "verb_conjugation_past"),
    ("Ho prenduto un libro", "Ho preso un libro.",
     "Use the first-person singular past participle 'preso', not third-person 'prenduto'.",
     "verb_conjugation_past"),
    ("La storia che avevo dimenticato", "La storia che ero stato a dimenticare.",
     "The past participle 'dimenticato' should agree with subject 'io' as an adjective.",
     "tense_consistency"),
    ("La storia che avevo dimenticato", "La storia che ero andato a dimenticare.",
     "Use past historic 'ero andato' for this completed action.", "tense_consistency"),
    ("C'era molti turisti", "Ci erano molti turisti.",
     "Change c'era to ci erano for a plural subject.", "number_agreement"),
    ("Nella piazza c'era molte persone", "In piazza c'erano molte persone.",
     "Piazza uses 'in' instead of 'nella', and the verb agrees with persone.", "article_usage"),
    ("Abbiamo comprato due gelato", "Abbiamo comprato due gelati.",
     "The plural noun requires the indefinite article or plural form.", "number_agreement"),
])
def test_false_italian_grammar_claim_drops_only_that_fix(provider, said, better, why, category):
    transcript = said + ". Ieri ho uscito con gli amici."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": better, "why": why},
        {"you_said": "Ieri ho uscito con gli amici", "better": "Ieri sono uscito con gli amici.",
         "why": "Uscire takes essere in the compound past."},
    ])
    rubric = {"recurring_grammar_errors": [
        {"category": category, "examples": [said]},
        {"category": "auxiliary_choice", "examples": ["Ieri ho uscito con gli amici"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Ieri sono uscito con gli amici."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
@pytest.mark.parametrize("said,better,why,category", [
    ("Vado al Roma", "Vado a Roma.",
     "Roma does not require the definite article here.", "article_usage"),
    ("Abbiamo comprato due gelato", "Abbiamo comprato due gelati.",
     "The plural noun does not require an indefinite article; use gelati after due.",
     "number_agreement"),
    ("Ho prenduto un libro", "Ho preso un libro.",
     "The past participle does not have a first-person form; use preso.",
     "verb_conjugation_past"),
    ("Voglio lo vedere", "Voglio vederlo.",
     "The pronoun should not precede the verb; attach it to the infinitive.",
     "clitic_placement"),
])
def test_negated_italian_grammar_claim_keeps_valid_fix(provider, said, better, why, category):
    data = payload()
    data.update(practice_language="it", fixes=[{"you_said": said, "better": better, "why": why}])
    rubric = {"recurring_grammar_errors": [{"category": category, "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == [better]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_unchanged_word_resembling_infinitive_clitic_does_not_reject_proclisis(provider):
    said = "Mia madre parla e io ascolto la"
    better = "Mia madre parla e io la ascolto."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": better,
         "why": "The object pronoun must precede the conjugated verb."}])
    rubric = {"recurring_grammar_errors": [{"category": "clitic_placement", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == [better]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_new_infinitive_clitic_still_rejects_false_proclisis_rule(provider):
    said = "Voglio lo vedere"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Voglio vederlo.",
         "why": "The object pronoun must precede the conjugated verb."}])
    rubric = {"recurring_grammar_errors": [{"category": "clitic_placement", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_present_tense_regular_verb_explanation_is_kept(provider):
    said = "He walk to school"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "He walks to school.",
                      "why": "Regular verbs take -s with he in the present tense."}]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_present", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["He walks to school."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_valid_regular_vs_irregular_past_contrast_is_kept(provider):
    said = "She buyed milk"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "She bought milk.",
                      "why": "Regular verbs add -ed in the past tense, but buy is irregular: use bought."}]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["She bought milk."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_false_y_to_ought_rule_drops_only_that_fix(provider):
    transcript = "She buyed milk. He go home."
    data = payload()
    data["fixes"] = [
        {"you_said": "She buyed milk", "better": "She bought milk.",
         "why": "Verbs ending in 'y' change to 'ought' when adding '-ed', not just '-ed'."},
        {"you_said": "He go home", "better": "He went home.",
         "why": "Went is the irregular past tense of go."},
    ]
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["She buyed milk"]},
        {"category": "verb_conjugation_past", "examples": ["He go home"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["He went home."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_number_agreement_within_direct_object_is_kept(provider):
    said = "I have two cat"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "I have two cats.",
                      "why": "The noun must agree with two in the direct object."}]
    rubric = {"recurring_grammar_errors": [{"category": "number_agreement", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["I have two cats."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_regular_past_rule_with_separate_number_edit_is_kept(provider):
    said = "This boys walk home yesterday"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "These boys walked home yesterday.",
                      "why": "Use these with plural boys; regular verbs take -ed in the simple past."}]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["These boys walked home yesterday."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_past_form_explanation_must_name_form_in_correction(provider):
    transcript = "I writed a note. She go home."
    data = payload()
    data["fixes"] = [
        {"you_said": "I writed a note", "better": "I wrote a note.",
         "why": "The past tense of write is written, not writed."},
        {"you_said": "She go home", "better": "She went home.",
         "why": "The past tense of go is went."},
    ]
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["I writed a note"]},
        {"category": "verb_conjugation_past", "examples": ["She go home"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["She went home."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_never_present_perfect_keeps_its_aspect_without_past_time_cue(provider):
    said = "I never have seen the courtyard"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "I never saw the courtyard.",
                      "why": "Use simple past for a completed experience."}]
    rubric = {"recurring_grammar_errors": [{"category": "tense_consistency", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert compact.fixes == []


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_past_perfect_repair_retains_perfect_aspect(provider):
    said = "Until I moved there, I never have seen snow"
    better = "Until I moved there, I had never seen snow."
    data = payload()
    data["fixes"] = [{"you_said": said, "better": better,
                      "why": "Use the past perfect for an experience before the move."}]
    rubric = {"recurring_grammar_errors": [{"category": "tense_consistency", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == [better]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_unrelated_past_perfect_does_not_excuse_aspect_shift(provider):
    said = "I never have seen snow, but she had written about it"
    data = payload()
    data["fixes"] = [{"you_said": said,
                      "better": "I never saw snow, but she had written about it.",
                      "why": "Use simple past for the experience."}]
    rubric = {"recurring_grammar_errors": [{"category": "tense_consistency", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert compact.fixes == []


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_explicit_past_cue_allows_simple_past_after_never(provider):
    said = "Yesterday I never have seen the courtyard"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "Yesterday I never saw the courtyard.",
                      "why": "Yesterday requires the simple past."}]
    rubric = {"recurring_grammar_errors": [{"category": "tense_consistency", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["Yesterday I never saw the courtyard."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_possessive_have_is_not_mistaken_for_present_perfect(provider):
    said = "I never have a car as a child"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "I never had a car as a child.",
                      "why": "Use had for possession in the past."}]
    rubric = {"recurring_grammar_errors": [{"category": "tense_consistency", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["I never had a car as a child."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_essere_switch_allows_subject_agreement_explanation(provider):
    said = "Maria ha andato a casa"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Maria è andata a casa.",
         "why": "The past participle must agree with the subject when using essere."}])
    rubric = {"recurring_grammar_errors": [{"category": "auxiliary_choice", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Maria è andata a casa."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
@pytest.mark.parametrize("said,better,why,category", [
    ("Io ho prenduto un libro", "Ho preso un libro.",
     "Use the simple past 'preso' with the auxiliary avere.", "verb_conjugation_past"),
    ("Io ho prenduto un libro", "Ho preso un libro.",
     "Use auxiliary 'avere' instead of 'ho' for this verb.", "verb_conjugation_past"),
    ("Mi è piaciuto camminare", "Mi sono piaciute camminare.",
     "The participle agrees with the plural activities.", "number_agreement"),
    ("Nella piazza c'era tante persone", "In piazza c'erano tante persone.",
     "Place names like 'piazza' usually omit articles, and the verb agrees with persone.",
     "number_agreement"),
    ("La storia che avevo dimenticato", "La storia che ero stato a dimenticare.",
     "The auxiliary avere requires the past participle to agree with the subject.",
     "tense_consistency"),
    ("Nella piazza c'era tante persone", "In quella piazza c'erano tante persone.",
     "In replaces nella for location inside, and c'erano agrees with persone.",
     "number_agreement"),
    ("Abbiamo comprato due gelato", "Abbiamo comprato due gelati.",
     "The adjective 'gelati' must agree in number with due.", "number_agreement"),
])
def test_real_model_false_italian_rule_is_filtered(provider, said, better, why, category):
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": better, "why": why}])
    rubric = {"recurring_grammar_errors": [{"category": category, "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []


def test_cloud_keeps_quoted_suffix_explanation():
    said = "She buyed milk"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "She bought milk.",
                      "why": "Use 'bought' instead of adding 'ed' to buy."}]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("openrouter", "test", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["She bought milk."]


@pytest.mark.parametrize("said,better,category,why,language", [
    ("Gli ho detto la verità a Maria", "Le ho detto la verità a Maria.",
     "pronoun_usage", "Use le to refer to Maria.", "it"),
    ("Voglio lo vedere", "Lo voglio vedere.",
     "clitic_placement", "Put lo before the conjugated verb.", "it"),
    ("I never have seen it", "I have never seen it.",
     "word_order", "Place never after have.", "en"),
])
def test_local_default_keeps_other_rubric_grammar_categories(said, better, category, why, language):
    data = payload()
    data.update(practice_language=language, fixes=[
        {"you_said": said, "better": better, "why": why}])
    rubric = {"recurring_grammar_errors": [{"category": category, "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language=language)
    assert [fix.better for fix in compact.fixes] == [better]
    assert compact.fixes[0].why == why


def test_local_accepts_essere_to_avere_auxiliary_from_targeted_reply():
    said = "Sono mangiato la pizza"
    data = payload()
    data.update(practice_language="it", fixes=[])
    targeted = {"fixes": [{"you_said": said, "better": "Ho mangiato la pizza.",
                            "why": "Mangiare takes avere in the compound past."}]}
    rubric = {"recurring_grammar_errors": [{"category": "auxiliary_choice", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion",
                    side_effect=[json.dumps(data), json.dumps(targeted)]) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 2
    assert [fix.better for fix in compact.fixes] == ["Ho mangiato la pizza."]


def test_local_accepts_bounded_word_order_fix():
    said = "I know where is he"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "I know where he is.",
                      "why": "Use statement word order in an indirect question."}]
    rubric = {"recurring_grammar_errors": [{"category": "word_order", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["I know where he is."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_optional_lexical_substitution_is_not_shown_as_a_fix(provider):
    said = "Visitare il centro senza usare il telefono"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Visitare il centro senza usare il cellulare.",
         "why": "Cellulare is more specific and natural, though telefono is acceptable."}])
    rubric = {"lexical_gaps": [{"examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []
    assert "one" not in compact.summary.lower()


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_punctuation_only_asr_change_is_not_a_spoken_fix(provider):
    said = "A quiet afternoon can be special"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": said + ".",
                      "why": "Add a period to finish the sentence."}]
    rubric = {"lexical_gaps": [{"examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert compact.fixes == []


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_coordinated_number_agreement_edits_are_kept(provider):
    said = "This books is expensive"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "These books are expensive.",
                      "why": "Use these and are with the plural noun books."}]
    rubric = {"recurring_grammar_errors": [{"category": "number_agreement", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["These books are expensive."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_corrected_avere_auxiliary_allows_unrelated_essere_clause(provider):
    said = "Sono andato al negozio e sono comprato il pane"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Sono andato al negozio e ho comprato il pane.",
         "why": "Comprare requires avere instead of essere."}])
    rubric = {"recurring_grammar_errors": [{"category": "auxiliary_choice", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == ["Sono andato al negozio e ho comprato il pane."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_repeated_same_word_edit_does_not_change_other_occurrence(provider):
    said = "He go and I go"
    fix = {"you_said": said, "better": "He goes and I go.",
           "why": "Use goes with he."}
    data = payload()
    data["fixes"] = [fix, fix]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_present", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["He goes and I go."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_distinct_same_word_edits_merge_at_their_source_positions(provider):
    said = "He go and she go"
    data = payload()
    data["fixes"] = [
        {"you_said": said, "better": "He goes and she go.", "why": "Use goes with he."},
        {"you_said": said, "better": "He go and she goes.", "why": "Use goes with she."},
    ]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_present", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["He goes and she goes."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_negated_acceptability_does_not_drop_valid_grammar_fix(provider):
    said = "She buyed milk"
    data = payload()
    data["fixes"] = [{"you_said": said, "better": "She bought milk.",
                      "why": "Use bought because buyed is not acceptable."}]
    rubric = {"recurring_grammar_errors": [{"category": "verb_conjugation_past", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="en")
    assert [fix.better for fix in compact.fixes] == ["She bought milk."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_english_s_suffix_rule_is_not_applied_to_italian_clitic_fix(provider):
    said = "Voglio lo vedere domani"
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": said, "better": "Voglio vederlo domani.",
         "why": "The infinitive must remain in base form after volere, not take an -s ending."}])
    rubric = {"recurring_grammar_errors": [{"category": "clitic_placement", "examples": [said]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert compact.fixes == []


@pytest.mark.parametrize("you_said", ["I goes to Rome", "I goes to Rome."])
def test_local_ollama_does_not_add_punctuation_to_unchanged_fix(you_said):
    data = payload()
    data["fixes"][0].update(you_said=you_said, better="I goes to Rome")
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=RUBRIC, transcript="I goes to Rome.",
                                               feedback_language="en", practice_language="en")
    assert chat.call_count == 2  # A bounded targeted retry cannot validate the unchanged proposal either.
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


def test_summary_cannot_claim_one_error_when_rubric_quotes_two():
    data = payload()
    data["summary"] = "Your answer has only one key grammatical error."
    rubric = {"recurring_grammar_errors": [{"examples": ["I goes to Rome", "I visit a museum"]}]}
    with pytest.raises(SchemaValidationError, match="understates the grammar findings"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=TRANSCRIPT,
                                    feedback_language="en", practice_language="en",
                                    target_duration_sec=90, rubric=rubric)


@pytest.mark.parametrize("summary,feedback_language,next_step,transcript", [
    ("There is one tense error and one agreement error.", "en",
     "Record a 90 seconds retry and use one clear opening sentence.", TRANSCRIPT),
    ("There is only one tense error and one agreement error.", "en",
     "Record a 90 seconds retry and use one clear opening sentence.", TRANSCRIPT),
    ("Focus on one grammar error at a time.", "en",
     "Record a 90 seconds retry and use one clear opening sentence.", TRANSCRIPT),
    ("C'è un errore di accordo e un errore con l'ausiliare.", "it",
     "Registra una nuova risposta di 90 secondi con un verbo corretto.", "Io ho prenduto un libro."),
])
def test_cloud_summary_may_name_multiple_errors_or_one_practice_focus(summary, feedback_language,
                                                                        next_step, transcript):
    data = payload()
    data.update(summary=summary, next_step=next_step, feedback_language=feedback_language,
                practice_language="it" if feedback_language == "it" else "en",
                fixes=[])
    rubric = {"recurring_grammar_errors": [{"examples": ["Io ho prenduto", "un libro"]}
                                           if feedback_language == "it" else
                                           {"examples": ["I goes to Rome", "I visit a museum"]}]}
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                feedback_language=feedback_language,
                                practice_language=data["practice_language"],
                                target_duration_sec=90, rubric=rubric)
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language=feedback_language,
                                               practice_language=data["practice_language"])
    assert compact.summary == summary
    assert chat.call_count == 1


def test_italian_fix_rejects_explanation_that_drops_retained_auxiliary():
    data = payload()
    data.update(summary="La risposta contiene un errore grammaticale.",
                next_step="Registra un nuovo tentativo di 90 secondi con un verbo corretto.",
                feedback_language="it", practice_language="it",
                fixes=[{"you_said": "Io ho prenduto un libro", "better": "Io ho preso un libro.",
                        "why": "Non usare 'ho': il participio deve concordare con il nome libro."}])
    transcript = "Io ho prenduto un libro."
    rubric = {"recurring_grammar_errors": [{"examples": ["Io ho prenduto un libro"]}]}
    with pytest.raises(SchemaValidationError, match="contradicts the corrected wording"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                    feedback_language="it", practice_language="it",
                                    target_duration_sec=90, rubric=rubric)


def test_italian_avere_fix_rejects_false_object_agreement_rule():
    data = payload()
    data.update(summary="La risposta contiene un errore grammaticale.",
                next_step="Registra un nuovo tentativo di 90 secondi con un verbo corretto.",
                feedback_language="it", practice_language="it",
                fixes=[{"you_said": "Io ho prenduto un libro", "better": "Io ho preso un libro.",
                        "why": "Il participio passato 'preso' deve concordare con l'oggetto diretto libro."}])
    transcript = "Io ho prenduto un libro."
    rubric = {"recurring_grammar_errors": [{"examples": ["Io ho prenduto un libro"]}]}
    with pytest.raises(SchemaValidationError, match="false avere agreement rule"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                    feedback_language="it", practice_language="it",
                                    target_duration_sec=90, rubric=rubric)
    data["fixes"][0]["why"] = "Preso è il participio passato irregolare di prendere; ho resta l'ausiliare."
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                feedback_language="it", practice_language="it",
                                target_duration_sec=90, rubric=rubric)


def test_italian_avere_fix_rejects_false_auxiliary_agreement_rule_in_english():
    data = payload()
    data.update(summary="Your answer has a grammar point to review.", practice_language="it",
                fixes=[{"you_said": "Io ho prenduto un libro", "better": "Io ho preso un libro.",
                        "why": "The past participle must agree with the auxiliary 'avere' and object pronoun, not use 'prenduto'."}])
    transcript = "Io ho prenduto un libro."
    rubric = {"recurring_grammar_errors": [{"examples": ["Io ho prenduto un libro"]}]}
    with pytest.raises(SchemaValidationError, match="false auxiliary agreement rule"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                    feedback_language="en", practice_language="it",
                                    target_duration_sec=90, rubric=rubric)


def test_italian_avere_allows_agreement_with_preceding_object_pronoun():
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Le ho visto", "better": "Le ho viste.",
         "why": "The past participle must agree with the preceding direct object pronoun."}])
    validate_compact_generation(CompactFeedback.from_dict(data), transcript="Le ho visto.",
                                feedback_language="en", practice_language="it",
                                target_duration_sec=90,
                                rubric={"recurring_grammar_errors": [{"examples": ["Le ho visto"]}]})


def test_italian_essere_agreement_is_not_attributed_to_unrelated_avere_clause():
    transcript = "Ho detto che Maria è andato."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": transcript, "better": "Ho detto che Maria è andata.",
         "why": "The past participle must agree with its subject when the auxiliary is essere."}])
    validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                feedback_language="en", practice_language="it", target_duration_sec=90,
                                rubric={"recurring_grammar_errors": [{"examples": [transcript]}]})


@pytest.mark.parametrize("feedback_language, summary, next_step, why", [
    ("en", "Review the grammar in your answer.",
     "Record a 90 seconds retry and use one clear opening sentence.",
     "The past participle should not agree with the direct object after avere."),
    ("en", "Review the grammar in your answer.",
     "Record a 90 seconds retry and use one clear opening sentence.",
     "The past participle shouldn't agree with the direct object after avere."),
    ("en", "Review the grammar in your answer.",
     "Record a 90 seconds retry and use one clear opening sentence.",
     "The past participle shouldn’t agree with the direct object after avere."),
    ("it", "Rivedi la grammatica della tua risposta.",
     "Registra una nuova risposta di 90 secondi con un verbo corretto.",
     "Il participio passato non deve concordare con l'oggetto diretto dopo avere."),
])
def test_italian_avere_allows_negated_object_agreement_rule(feedback_language, summary, next_step, why):
    data = payload()
    data.update(summary=summary, next_step=next_step, feedback_language=feedback_language,
                practice_language="it", fixes=[
                    {"you_said": "Ho mangiata la pizza", "better": "Ho mangiato la pizza.", "why": why}])
    validate_compact_generation(CompactFeedback.from_dict(data), transcript="Ho mangiata la pizza.",
                                feedback_language=feedback_language, practice_language="it",
                                target_duration_sec=90,
                                rubric={"recurring_grammar_errors": [{"examples": ["Ho mangiata la pizza"]}]})


def test_local_ollama_retains_negated_italian_agreement_explanation():
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Ho mangiata la pizza", "better": "Ho mangiato la pizza.",
         "why": "The past participle should not agree with the direct object after avere."}])
    rubric = {"recurring_grammar_errors": [
        {"category": "gender_agreement", "examples": ["Ho mangiata la pizza"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary("ollama", "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript="Ho mangiata la pizza.",
                                               feedback_language="en", practice_language="it")
    assert compact.fixes[0].why == data["fixes"][0]["why"]


def test_fix_rejects_claim_that_corrected_auxiliary_is_absent():
    data = payload()
    data.update(summary="Your answer has a grammar point to review.", practice_language="it",
                fixes=[{"you_said": "Io ho prenduto un libro", "better": "Ho preso un libro.",
                        "why": "Use preso as the participle of prendere without a preceding 'ho'."}])
    transcript = "Io ho prenduto un libro."
    rubric = {"recurring_grammar_errors": [{"examples": ["Io ho prenduto un libro"]}]}
    with pytest.raises(SchemaValidationError, match="contradicts the corrected wording"):
        validate_compact_generation(CompactFeedback.from_dict(data), transcript=transcript,
                                    feedback_language="en", practice_language="it",
                                    target_duration_sec=90, rubric=rubric)


def test_unquoted_grammatical_description_is_not_a_prohibited_word():
    data = payload()
    data["fixes"] = [{"you_said": "There was a lot of people", "better": "There were a lot of people.",
                      "why": "Avoid a singular verb with a plural subject."}]
    validate_compact_generation(CompactFeedback.from_dict(data), transcript="There was a lot of people.",
                                feedback_language="en", practice_language="en",
                                target_duration_sec=90,
                                rubric={"recurring_grammar_errors": [{"examples": ["There was a lot of people"]}]})


def test_cloud_fix_may_remove_one_article_while_retaining_another():
    transcript = "The life is hard in the city."
    data = payload()
    data["fixes"] = [{"you_said": transcript, "better": "Life is hard in the city.",
                      "why": "Don't use 'the' with general nouns like life."}]
    rubric = {"recurring_grammar_errors": [{"examples": [transcript]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert chat.call_count == 1
    assert compact.fixes[0].better == "Life is hard in the city."


def test_italian_fix_may_remove_one_preposition_while_retaining_another():
    transcript = "Vado al Roma e al mercato."
    data = payload()
    data.update(summary="Rivedi la grammatica della tua risposta.",
                next_step="Registra una nuova risposta di 90 secondi con un verbo corretto.",
                feedback_language="it", practice_language="it", fixes=[
                    {"you_said": "Vado al Roma e al mercato", "better": "Vado a Roma e al mercato.",
                     "why": "Non usare 'al' davanti a Roma."}])
    rubric = {"recurring_grammar_errors": [{"examples": ["Vado al Roma e al mercato"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="it", practice_language="it")
    assert chat.call_count == 1
    assert compact.fixes[0].better == "Vado a Roma e al mercato."


def test_forbidden_form_still_present_at_same_count_is_filtered():
    transcript = "Vado al Roma ieri."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Vado al Roma ieri", "better": "Ieri vado al Roma.",
         "why": "Do not use 'al' before Roma."}])
    rubric = {"recurring_grammar_errors": [{"examples": ["Vado al Roma ieri"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 1
    assert compact.fixes == []
    assert compact.summary == "Review your answer before your next attempt."


def test_cloud_filters_one_false_rule_and_keeps_other_grammar_fix():
    transcript = "Ho mangiata la pizza. C'era molti turisti."
    data = payload()
    data.update(practice_language="it", summary="There is only one grammar error.", fixes=[
        {"you_said": "Ho mangiata la pizza", "better": "Ho mangiato la pizza.",
         "why": "The past participle must agree with the auxiliary avere."},
        {"you_said": "C'era molti turisti", "better": "C'erano molti turisti.",
         "why": "Use c'erano for the plural turisti."},
    ])
    rubric = {"recurring_grammar_errors": [
        {"category": "gender_agreement", "examples": ["Ho mangiata la pizza"]},
        {"category": "article_usage", "examples": ["C'era molti turisti"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 1
    assert len(compact.fixes) == 1
    assert compact.fixes[0].better == "C'erano molti turisti."
    assert compact.summary == "Review the grammar in your answer."


def test_cloud_accepts_rubric_supported_habitual_imperfect():
    transcript = "Da bambino mi è piaciuto giocare a calcio ogni giorno."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": "Da bambino mi è piaciuto giocare a calcio ogni giorno",
         "better": "Da bambino mi piaceva giocare a calcio ogni giorno.",
         "why": "The imperfect expresses a repeated childhood habit."}])
    rubric = {"recurring_grammar_errors": [
        {"category": "tense_consistency", "examples": ["Da bambino mi è piaciuto giocare a calcio ogni giorno"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 1
    assert compact.fixes[0].better == "Da bambino mi piaceva giocare a calcio ogni giorno."


@pytest.mark.parametrize("source", ["Se avrei più tempo", "Se avrai più tempo"])
def test_cloud_filters_conditional_time_shift_but_keeps_other_fix(source):
    transcript = f"{source}, resterei in città. C'era molti turisti."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": f"{source}, resterei in città", "better": "Se avessi avuto più tempo, resterei in città.",
         "why": "Use the past subjunctive."},
        {"you_said": "C'era molti turisti", "better": "C'erano molti turisti.",
         "why": "Use c'erano for the plural turisti."},
    ])
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_present", "examples": [source]},
        {"category": "article_usage", "examples": ["C'era molti turisti"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 1
    assert [fix.better for fix in compact.fixes] == ["C'erano molti turisti."]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_past_conditional_result_allows_past_counterfactual_fix(provider):
    said = "Se avrei più tempo ieri, sarei venuto"
    better = "Se avessi avuto più tempo ieri, sarei venuto."
    data = payload()
    data.update(practice_language="it", fixes=[{
        "you_said": said, "better": better,
        "why": "Use the pluperfect subjunctive with the past conditional result.",
    }])
    rubric = {"recurring_grammar_errors": [
        {"category": "mood_selection", "examples": ["Se avrei più tempo ieri"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == [better]


@pytest.mark.parametrize("provider", ["ollama", "openrouter"])
def test_past_condition_with_present_consequence_is_kept(provider):
    said = "Se avrei più tempo ieri, capirei meglio ora"
    better = "Se avessi avuto più tempo ieri, capirei meglio ora."
    data = payload()
    data.update(practice_language="it", fixes=[{
        "you_said": said, "better": better,
        "why": "Use a past counterfactual for yesterday while the result concerns now.",
    }])
    rubric = {"recurring_grammar_errors": [
        {"category": "mood_selection", "examples": ["Se avrei più tempo ieri"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)):
        compact, _ = generate_coaching_summary(provider, "qwen3.5:4b", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=said + ".",
                                               feedback_language="en", practice_language="it")
    assert [fix.better for fix in compact.fixes] == [better]


@pytest.mark.parametrize("source,why", [
    ("Se avrai più tempo", "Use 'avessi' instead of 'avrei' in the if clause."),
    ("Se avrei più tempo", "The past historic 'avrei' becomes 'avessi' here."),
])
def test_cloud_filters_false_conditional_explanation_but_keeps_other_fix(source, why):
    transcript = f"{source}, resterei in città. C'era molti turisti."
    data = payload()
    data.update(practice_language="it", fixes=[
        {"you_said": f"{source}, resterei in città", "better": "Se avessi più tempo, resterei in città.",
         "why": why},
        {"you_said": "C'era molti turisti", "better": "C'erano molti turisti.",
         "why": "Use c'erano for the plural turisti."},
    ])
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_present", "examples": [source]},
        {"category": "article_usage", "examples": ["C'era molti turisti"]},
    ]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="it")
    assert chat.call_count == 1
    assert [fix.better for fix in compact.fixes] == ["C'erano molti turisti."]


def test_cloud_accepts_quoted_suffix_in_valid_past_explanation():
    transcript = "She buyed milk."
    data = payload()
    data["fixes"] = [{"you_said": "She buyed milk", "better": "She bought milk.",
                      "why": "Use 'bought' instead of adding 'ed' to buy."}]
    rubric = {"recurring_grammar_errors": [
        {"category": "verb_conjugation_past", "examples": ["She buyed milk"]}]}
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(data)) as chat:
        compact, _ = generate_coaching_summary("openrouter", "fixture", "prompt", target_duration_sec=90,
                                               rubric=rubric, transcript=transcript,
                                               feedback_language="en", practice_language="en")
    assert chat.call_count == 1
    assert [fix.better for fix in compact.fixes] == ["She bought milk."]


def test_supported_lexical_fix_may_follow_a_grammar_fix_for_cloud_generation():
    data = payload()
    data["fixes"].append({"you_said": "I am happy", "better": "I am delighted.",
                          "why": "Delighted expresses strong pleasure."})
    rubric = {"recurring_grammar_errors": [{"examples": ["I goes to Rome"]}],
              "lexical_gaps": [{"examples": ["I am happy"]}]}
    validate_compact_generation(CompactFeedback.from_dict(data),
                                transcript="I goes to Rome. I am happy.", feedback_language="en",
                                practice_language="en", target_duration_sec=90, rubric=rubric)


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
    assert report.summary == "Review the grammar in your answer."
    assert completion.call_count == 2
    assert "exceeds 160" in completion.call_args.args[2]
    with mock.patch("assessment_runtime.llm_client._chat_completion", return_value=json.dumps(bad)) as completion:
        with pytest.raises(LLMSchemaError, match="exceeds 160"):
            generate_coaching_summary("ollama", "fixture", "prompt", rubric=RUBRIC,
                                      transcript=TRANSCRIPT, target_duration_sec=90,
                                      feedback_language="en", practice_language="en")
    assert completion.call_count == 2
