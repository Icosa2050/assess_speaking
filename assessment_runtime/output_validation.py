"""Generation-time checks; historical report loading intentionally stays lenient.

Grounding proves membership in ASR text, not grammatical correctness. Matching
allows NFC, case, whitespace and typographic apostrophe differences only; it
does not remove punctuation or use fuzzy matching.
"""

from __future__ import annotations

from collections import Counter
import math
import re
import unicodedata

from assess_core.coaching_taxonomy import (
    COACHING_CONFIDENCE_LEVELS, COHERENCE_ISSUE_CATEGORIES,
    GRAMMAR_ERROR_CATEGORIES, LEXICAL_GAP_CATEGORIES,
)
from assess_core.schemas import (COMPACT_LIMITS, UI_LANGUAGES, PRACTICE_LANGUAGES,
                                 CoachingSummary, CompactFeedback, RubricResult, SchemaValidationError)
from assessment_runtime.transcript_quality import finite_number
from assessment_runtime.feedback_claims import contains_example, validate_claim_text
from assessment_runtime.style_validation import validate_optional_explanation, validate_style_coaching

ABSENCE_COHERENCE_CATEGORIES = {
    "missing_sequence_markers", "insufficient_linking", "underdeveloped_detail",
}


class UncertainTranscriptEvidenceError(SchemaValidationError):
    """A claimed issue relies on observed uncertain or unaligned ASR evidence."""


def _bounded_text_pattern(text: str) -> re.Pattern:
    pattern = (r"(?<!\w)" if text[0].isalnum() else "") + re.escape(text)
    pattern += r"(?!\w)" if text[-1].isalnum() else ""
    return re.compile(pattern)


def _asr_quote_guard(source: str | None, quote: str, words: list[dict] | None, field: str) -> None:
    if not words:
        return
    probabilities = [finite_number(word.get("probability")) for word in words]
    if not any(value is not None and 0 <= value <= 1 for value in probabilities):
        return  # Missing confidence is unknown; it is not proof of uncertainty.
    if source is None:
        raise UncertainTranscriptEvidenceError(f"{field}: ASR evidence cannot be aligned without the transcript")
    spans = []
    cursor = 0
    for word, probability in zip(words, probabilities):
        token = normalize_evidence(str(word.get("text") or "").replace('"""', "'''").strip())
        if not token:
            continue
        match = _bounded_text_pattern(token).search(source, cursor)
        if match is None:
            # An unrelated alignment miss must not invalidate a confidently
            # aligned quote elsewhere. Per-quote coverage remains fail-closed.
            continue
        start, end = match.start(), match.end()
        spans.append((start, end, probability))
        cursor = end
    normalized_quote = normalize_evidence(quote)
    quote_pattern = _bounded_text_pattern(normalized_quote)
    quote_match = quote_pattern.search(source)
    if quote_match is None:
        raise UncertainTranscriptEvidenceError(f"{field}: quoted ASR fragment has no complete-word match")
    while quote_match is not None:
        quote_start, quote_end = quote_match.start(), quote_match.end()
        overlap = [(start, end, probability) for start, end, probability in spans
                   if start < quote_end and end > quote_start]
        # Every quoted lexical character needs an aligned word. Word confidence
        # can remain unknown, but gaps in the mapping cannot be called verified.
        if any(source[position].isalnum() and not any(start <= position < end for start, end, _ in overlap)
               for position in range(quote_start, quote_end)):
            raise UncertainTranscriptEvidenceError(f"{field}: quoted ASR evidence alignment is incomplete")
        if any(probability is not None and 0 <= probability < 0.5 for _, _, probability in overlap):
            raise UncertainTranscriptEvidenceError(f"{field}: claimed issue overlaps an observed low-confidence ASR word")
        # Repeated quotations are ambiguous: do not choose a confident occurrence
        # while silently ignoring an equally matching uncertain occurrence.
        quote_match = quote_pattern.search(source, quote_start + 1)
_DURATION = re.compile(
    r"(?<![\w.])(?P<number>\d+(?:[.,]\d+)?)\s*[-–]?\s*"
    r"(?P<unit>seconds?|secs?|second[oi]|secondes?|segundos?|sekunden?|sek|s|"
    r"minutes?|mins?|minut[oi]|minutos?|minuten?)\b\.?",
    re.IGNORECASE,
)
_COMPOUND_SEPARATOR = re.compile(r"\s*(?:(?:and|e|und|y|et)\s+)?", re.IGNORECASE)


def _instruction_durations(instruction: str) -> list[float]:
    matches = list(_DURATION.finditer(instruction))
    durations = []
    index = 0
    while index < len(matches):
        match = matches[index]
        value = float(match.group("number").replace(",", "."))
        minutes = match.group("unit").lower().startswith("min")
        seconds = value * 60 if minutes else value
        # Aggregate only an adjacent minutes + sub-minute seconds expression.
        # Separate instructions or '90 seconds ... 15 seconds' remain conflicts.
        if minutes and index + 1 < len(matches):
            following = matches[index + 1]
            following_value = float(following.group("number").replace(",", "."))
            gap = instruction[match.end():following.start()]
            if (not following.group("unit").lower().startswith("min")
                    and following_value < 60 and _COMPOUND_SEPARATOR.fullmatch(gap)):
                seconds += following_value
                index += 1
        durations.append(seconds)
        index += 1
    return durations


def generation_json_schema(kind: str, *, target_duration_sec: float | None = None,
                           feedback_language: str | None = None,
                           practice_language: str | None = None) -> dict:
    """Provider-side shape constraints complement authoritative local validation."""
    text = {"type": "string", "minLength": 1}
    texts = {"type": "array", "items": text}

    def object_schema(properties: dict) -> dict:
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    if kind == "rubric":
        properties = {field: {"type": "integer", "minimum": 1, "maximum": 5}
                      for field in ("fluency", "cohesion", "accuracy", "range", "overall", "topic_relevance_score")}
        properties.update({field: text for field in ("comments_fluency", "comments_cohesion",
                                                    "comments_accuracy", "comments_range", "overall_comment")})
        properties.update(on_topic={"type": "boolean"}, language_ok={"type": "boolean"},
                          evidence_quotes=texts, confidence={"type": "string", "enum": list(COACHING_CONFIDENCE_LEVELS)})
        properties["style_suggestions"] = {"type": "array", "items": object_schema({
            "original": text, "suggestion": text, "explanation": text,
        })}
        for field, categories in (("recurring_grammar_errors", GRAMMAR_ERROR_CATEGORIES),
                                  ("coherence_issues", COHERENCE_ISSUE_CATEGORIES),
                                  ("lexical_gaps", LEXICAL_GAP_CATEGORIES)):
            properties[field] = {"type": "array", "items": object_schema({
                "category": {"type": "string", "enum": list(categories)},
                "explanation": text, "examples": texts,
            })}
    elif kind == "coaching":
        def bounded(field: str) -> dict:
            return {"type": "string", "minLength": 1, "maxLength": COMPACT_LIMITS[field]}
        properties = {
            "summary": bounded("summary"),
            "fixes": {"type": "array", "minItems": 0, "maxItems": 3,
                      "items": object_schema({key: bounded(key) for key in ("you_said", "better", "why")})},
            "next_step": bounded("next_step"),
            "feedback_language": {"type": "string", "enum": [feedback_language] if feedback_language else list(UI_LANGUAGES)},
            "practice_language": {"type": "string", "enum": [practice_language] if practice_language else list(PRACTICE_LANGUAGES)},
        }
    else:
        raise ValueError(f"Unknown generation schema '{kind}'")
    return object_schema(properties)


def _nonblank(text: str, field: str) -> None:
    if not text.strip():
        raise SchemaValidationError(f"{field}: must contain nonblank text")


def normalize_evidence(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).replace("’", "'").casefold().split())


_LANGUAGE_MARKERS = {
    # Shared articles/prepositions are deliberately absent. A short explanation
    # cannot be identified reliably from words such as Spanish/Italian la/con.
    "en": {"you", "your", "the", "this", "that", "with", "because", "speak", "record"},
    "de": {"du", "dein", "deine", "der", "die", "das", "dem", "ist", "und", "nach", "mit", "weil", "sprich", "nimm"},
    "it": {"tuo", "tua", "perché", "parla", "registra", "ripeti", "aggiungi", "questo", "questa"},
    "fr": {"ton", "avec", "parce", "parle", "enregistre", "répète", "utilise", "ajoute"},
    "es": {"tú", "los", "las", "porque", "habla", "graba", "repite", "añade", "respuesta", "ejemplos"},
}
_SPEECH_ACTIONS = {
    "en": {"record", "speak", "say", "repeat", "tell", "retell", "describe", "narrate"},
    "de": {"nimm", "sprich", "sage", "wiederhole", "erzähle", "beschreibe", "schildere"},
    "it": {"registra", "parla", "ripeti", "racconta", "descrivi", "narra"},
    "fr": {"enregistre", "parle", "dis", "répète", "raconte", "décris"},
    "es": {"graba", "habla", "repite", "cuenta", "describe", "narra"},
}


_QUOTED_WORDING = re.compile(
    r'''(?<!\w)['‘]([^'’\n]+)['’](?!\w)|["“«„]([^"”»“\n]+)["”»“]'''
)


def _check_language(text: str, expected: str, field: str,
                    quote_sources: tuple[str, ...] = ()) -> None:
    """Catch clear language swaps; ambiguous short text is not guessed at."""
    if quote_sources:
        def remove_grounded_quote(match: re.Match) -> str:
            quoted = match.group(1) or match.group(2)
            return " " if any(contains_example(source, quoted) for source in quote_sources) else match.group()

        text = _QUOTED_WORDING.sub(remove_grounded_quote, text)
    words = set(re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE))
    own = len(words & _LANGUAGE_MARKERS[expected])
    foreign = max((len(words & markers) for code, markers in _LANGUAGE_MARKERS.items() if code != expected), default=0)
    if foreign >= 2 and foreign > own:
        raise SchemaValidationError(f"{field}: appears to be in the wrong language; expected {expected}")


_ABBREVIATION = re.compile(
    r"\b(?:z\.\s*B\.|p\.\s*(?:es|ej|ex)\.|Sig\.|e\.g\.|i\.e\.|ad\s+es\.|bzw\.|d\.\s*h\.)",
    re.IGNORECASE,
)


def _one_sentence(text: str) -> bool:
    if "\n" in text or text[-1] not in ".!?":
        return False
    checked = _ABBREVIATION.sub("abbrev", text)
    checked = re.sub(r"(?<=\d)\.(?=\d)", "", checked)
    return re.search(r"[.!?][\"'”’]?\s*\S", checked[:-1]) is None


_ONE_ERROR = re.compile(
    r"\b(?:one|a single|just one)\s+(?!of\b)(?:[\w-]+\s+){0,4}"
    r"(?:errors?|mistakes?|fix(?:es)?)\b|"
    r"\b(?:un|uno)\s+(?:(?:solo|unico|importante|principale|grammaticale)\s+)*errore\b|"
    r"\bun\s+solo\s+errore\b",
    re.IGNORECASE,
)
_EXCLUSIVE_ONE_ERROR = re.compile(
    r"\b(?:only|just)\s+one\s+(?:[\w-]+\s+){0,4}(?:errors?|mistakes?|fix(?:es)?)\b|"
    r"\ba\s+single\s+(?:[\w-]+\s+){0,4}(?:errors?|mistakes?|fix(?:es)?)\b|"
    r"\b(?:un|uno)\s+(?:solo|unico)\s+(?:[\w-]+\s+){0,3}errore\b|"
    r"\b(?:solo|soltanto)\s+(?:un|uno)\s+(?:[\w-]+\s+){0,3}errore\b",
    re.IGNORECASE,
)


def summary_claims_one_error(summary: str) -> bool:
    return bool(_ONE_ERROR.search(summary))


def _summary_claims_exclusive_error_count(summary: str) -> bool:
    if not _EXCLUSIVE_ONE_ERROR.search(summary):
        return False
    # "Only one tense error and one agreement error" enumerates two findings;
    # it does not claim the whole answer has a single error.
    return len(list(_ONE_ERROR.finditer(summary))) == 1


_FORBID_WORD = re.compile(
    r"\b(?:not\s+(?:to\s+)?use|do\s+not\s+use|don't\s+use|avoid|"
    r"non\s+usare|evita(?:re)?|no\s+usar|ne\s+pas\s+utiliser|nicht\s+verwenden)\s+"
    r"['‘\"“`]([\wÀ-ÿ]+)['’\"”`]", re.IGNORECASE,
)
_WITHOUT_PRECEDING_WORD = re.compile(
    r"\b(?:without|senza)\s+(?:(?:a|the|un|una)\s+)?(?:preceding|prior|precedente)\s+"
    r"['‘\"“]?([\wÀ-ÿ]+)", re.IGNORECASE,
)
_PARTICIPLE = re.compile(r"\b(?:particip(?:le|io|e)|partizip)\b", re.IGNORECASE)
_MUST_AGREE = re.compile(r"\b(?:must|should|has to|deve|doit|muss|debe)(?:n['’]t)?\b.{0,30}"
                         r"\b(?:agree|concord\w*|accord\w*|übereinstimm\w*)\b", re.IGNORECASE)
_AGREEMENT_NEGATION = re.compile(r"\b(?:not|never|non|mai|no|nunca|ne|pas|jamais|nicht|niemals)\b|n['’]t\b", re.IGNORECASE)
_FALSE_AVERE_AGREEMENT_TARGET = re.compile(
    r"\b(?:avere|auxiliar\w*|ausiliar\w*|direct object(?!\s+pronoun)|"
    r"oggetto diretto(?!\s+pronome)|objet direct(?!\s+pronom)|"
    r"objeto directo(?!\s+pronombre)|direkte[srn]? objekt(?!\s+pronomen))\b", re.IGNORECASE,
)
_ITALIAN_IF_NONPAST = re.compile(r"\bse\s+(?:avrei|avrai)\b", re.IGNORECASE)
_ITALIAN_IF_PAST_PERFECT = re.compile(r"\bse\s+avessi\s+avut[oaie]\b", re.IGNORECASE)
_ITALIAN_PRESENT_CONDITIONAL = re.compile(r"\b\w+rei\b", re.IGNORECASE)
_ITALIAN_PAST_TIME_CUE = re.compile(
    r"\b(?:ieri|avantieri|scors[oaie]|passat[oaie]|prima|allora|"
    r"da\s+bambin[oa]|tempo\s+fa)\b|\bnel\s+\d{4}\b", re.IGNORECASE,
)
_ITALIAN_CONDITIONAL_PARTICIPLE = re.compile(
    r"\s+(?:(?:\w+mente|già|mai|sempre)\s+)?"
    r"(?:\w+(?:at|ut|it)[oaie]|fatt[oaie]|dett[oaie]|lett[oaie]|pres[oaie]|"
    r"vist[oaie]|scritt[oaie]|chius[oaie]|apert[oaie]|mess[oaie]|scelt[oaie]|"
    r"rott[oaie]|mort[oaie]|success[oaie])\b", re.IGNORECASE,
)
_INSTEAD_OF_QUOTED_SOURCE = re.compile(
    r"\binstead\s+of\s+['‘\"“`]([\wÀ-ÿ]+)['’\"”`]", re.IGNORECASE,
)
_PAST_HISTORIC_QUOTED_FORM = re.compile(
    r"\b(?:past\s+historic|passato\s+remoto)\b[^;,.!?\n]{0,40}?['‘\"“`]([\wÀ-ÿ]+)['’\"”`]",
    re.IGNORECASE,
)
_ITALIAN_CONDITIONAL_ENDING = re.compile(r"(?:rei|resti|rebbe|remmo|reste|rebbero)$", re.IGNORECASE)
_AGREE_WITH_AUXILIARY = re.compile(
    r"\b(?:agree|concord\w*|accord\w*)\s+(?:with|con|col|al|alla)\s+"
    r"(?:the\s+)?(?:auxiliary|ausiliar\w*)\b", re.IGNORECASE,
)
_REQUIRES_DEFINITE_ARTICLE = re.compile(
    r"\b(?:requires?|needs?|richiede|serve)\b[^.!?]{0,45}"
    r"\b(?:the\s+)?(?:definite\s+article|articolo\s+determinativo)\b", re.IGNORECASE,
)
_ARTICLE_ENDING_CLAIM = re.compile(
    r"\b(?:article|articolo)\b[^.!?]{0,35}\b(?:ending|ends?|termin\w*)\s+"
    r"(?:in|with|con)\s+['‘\"“]?-?[aioue]\b", re.IGNORECASE,
)
_FALSE_Y_TO_OUGHT_RULE = re.compile(
    r"\bverbs?\s+ending\s+(?:in|with)\s+['‘\"“]?-?y['’\"”]?\s+"
    r"(?:change|become|turn)\s+to\s+['‘\"“]?-?ought\b", re.IGNORECASE,
)
_ITALIAN_PARTICIPLE_PERSON_CLAIM = re.compile(
    r"\b(?:first|second|third)[- ]person(?:\s+(?:singular|plural))?\s+"
    r"(?:past\s+)?participle\b|\b(?:past\s+)?participle\b[^.!?]{0,30}"
    r"\b(?:first|second|third)[- ]person\b", re.IGNORECASE,
)
_ITALIAN_PARTICIPLE_SUBJECT_AGREEMENT = re.compile(
    r"\b(?:past\s+)?participle\b[^;.!?]{0,80}"
    r"\b(?:must|should|needs?(?:\s+to)?|has\s+to|to)\s+agree\b"
    r"[^;.!?]{0,55}\b(?:subject|soggetto)\b", re.IGNORECASE,
)
_ITALIAN_PAST_HISTORIC_COMPOUND = re.compile(
    r"\b(?:past historic|passato remoto)\b[^.!?]{0,45}"
    r"\b(?:ero|eri|era|eravamo|eravate|erano|ho|hai|ha|abbiamo|avete|hanno|"
    r"sono|sei|è|siamo|siete)\s+\w+(?:at|ut|it)[oaie]\b", re.IGNORECASE,
)
_ITALIAN_PROCLITIC_CLAIM = re.compile(
    r"\bpronoun\b[^.!?]{0,45}\b(?:must|should|needs?(?:\s+to)?)\b"
    r"[^.!?]{0,25}\bprecede\b[^.!?]{0,20}\bverb\b", re.IGNORECASE,
)
_ITALIAN_INFINITIVE_WITH_CLITIC = re.compile(
    r"\b\w+(?:ar|er|ir)(?:lo|la|li|le|mi|ti|ci|vi|ne)\b", re.IGNORECASE,
)


def _introduced_infinitive_clitic(fix) -> bool:
    source = Counter(match.group().casefold()
                     for match in _ITALIAN_INFINITIVE_WITH_CLITIC.finditer(fix.you_said))
    replacement = Counter(match.group().casefold()
                          for match in _ITALIAN_INFINITIVE_WITH_CLITIC.finditer(fix.better))
    return any(count > source[token] for token, count in replacement.items())


_ITALIAN_IN_OVER_NELLA_CLAIM = re.compile(
    r"\buses?\s+['‘\"“]?in['’\"”]?\s+instead\s+of\s+['‘\"“]?nella\b|"
    r"\b(?:place names?|locations?)\b[^.!?]{0,55}\b(?:omit|drop|avoid)\s+(?:the\s+)?articles?\b",
    re.IGNORECASE,
)
_ITALIAN_PIACERE_WITH_INFINITIVE = re.compile(
    r"\b(è|sono|sei|siamo|siete)\s+(piaciut[oaie])\s+"
    r"[a-zà-ÿ]+(?:are|ere|ire)\b", re.IGNORECASE,
)
_ITALIAN_NELLA_TO_DEMONSTRATIVE = re.compile(
    r"\b(nel|nello|nella|nei|negli|nelle)\s+([a-zà-ÿ]\w*)\b", re.IGNORECASE,
)
_ITALIAN_ADJECTIVE_LABEL = re.compile(
    r"\badjective\s+['‘\"“`]([a-zà-ÿ]+)['’\"”`]", re.IGNORECASE,
)
_ITALIAN_AVERE_FORMS = {
    "ho", "hai", "ha", "abbiamo", "avete", "hanno", "avevo", "avevi",
    "aveva", "avevamo", "avevate", "avevano",
}
_ITALIAN_INDEFINITE_ARTICLES = {"un", "uno", "una", "dei", "degli", "delle"}
_PAST_FORM_CLAIM = re.compile(
    r"\b(?:past tense|past form|simple past)\s+of\s+['‘\"“]?[a-z]+['’\"”]?\s+"
    r"(?:is|becomes)\s+['‘\"“]?([a-z]+)\b", re.IGNORECASE,
)
_EN_COMPLETED_TIME_CUE = re.compile(
    r"\b(?:yesterday|ago|last\s+(?:night|week|month|year|summer|winter|spring|"
    r"autumn|fall|monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b|"
    r"\bin\s+\d{4}\b", re.IGNORECASE,
)
_EN_NEVER_PERFECT_AUXILIARY = re.compile(
    r"\bnever\s+(?:have|has)\s+([a-z]+)\b", re.IGNORECASE,
)
_EN_PAST_PERFECT_AUXILIARY = re.compile(
    r"\bhad\s+(?:never\s+)?([a-z]+)\b", re.IGNORECASE,
)
_EN_IRREGULAR_PARTICIPLES = {
    "been", "begun", "bought", "brought", "built", "caught", "chosen",
    "come", "done", "driven", "eaten", "fallen", "felt", "found",
    "given", "gone", "got", "had", "heard", "kept", "known", "left",
    "lost", "made", "met", "paid", "read", "said", "seen", "sent",
    "slept", "spoken", "spent", "stood", "taken", "taught", "thought",
    "told", "understood", "won", "written",
}
_FALSE_PASSATO_PROSSIMO_LABEL = re.compile(
    r"\bpassato prossimo\s*\(\s*['‘\"“`]?"
    r"(?:ero|eri|era|eravamo|eravate|erano)\s+\w+(?:at|ut|it)[oaie]\b",
    re.IGNORECASE,
)
_ITALIAN_DEFINITE_ARTICLES = {
    "il", "lo", "la", "l", "i", "gli", "le", "al", "allo", "alla", "ai", "agli",
    "alle", "dal", "dallo", "dalla", "dai", "dagli", "dalle", "del", "dello",
    "della", "dei", "degli", "delle", "nel", "nello", "nella", "nei", "negli",
    "nelle", "sul", "sullo", "sulla", "sui", "sugli", "sulle",
}
_ITALIAN_DIRECT_OBJECT_DETERMINERS = {
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "questo",
    "questa", "questi", "queste", "quel", "quello", "quella", "quei", "quelle",
}
_ITALIAN_IRREGULAR_PARTICIPLES = {
    "acceso", "aperto", "chiuso", "corso", "detto", "fatto", "letto", "messo",
    "morto", "nascosto", "perso", "preso", "reso", "rimasto", "risposto",
    "rotto", "scelto", "scritto", "spento", "visto",
}
_ITALIAN_AVERE_TRANSITIVE_PARTICIPLES = {
    "bevuto", "cercato", "chiamato", "comprato", "detto", "dimenticato",
    "fatto", "lavato", "letto", "mangiato", "ordinato", "preso",
    "raccontato", "scritto", "trovato", "veduto", "visitato", "visto",
}


def _avere_edited_form(fix) -> str | None:
    """Find avere immediately before the corrected form, not in another clause."""
    said = re.findall(r"\w+(?:['’]\w+)?", fix.you_said)
    better = re.findall(r"\w+(?:['’]\w+)?", fix.better)
    if said and said[0].casefold() == "io" and (not better or better[0].casefold() != "io"):
        said = said[1:]
    if len(said) != len(better):
        return None
    changed = [index for index, (old, new) in enumerate(zip(said, better))
               if normalize_evidence(old) != normalize_evidence(new)]
    if (len(changed) == 1 and changed[0] > 0
            and better[changed[0] - 1].casefold() in {"ho", "hai", "ha", "abbiamo", "avete", "hanno"}):
        return better[changed[0]]
    return None


def _corrects_essere_to_avere(fix) -> bool:
    token = r"\w+(?:['’]\w+)?"
    said = re.findall(token, normalize_evidence(fix.you_said))
    better = re.findall(token, normalize_evidence(fix.better))
    if len(said) != len(better):
        return False
    essere = {"sono", "sei", "è", "siamo", "siete"}
    avere = {"ho", "hai", "ha", "abbiamo", "avete", "hanno"}
    return any(old in essere and new in avere for old, new in zip(said, better))


def _false_avere_participle_agreement(fix) -> bool:
    """Reject agreement with a following object, but allow a preceding clitic."""
    token = r"\w+(?:['’]\w+)?"
    said = re.findall(token, fix.you_said.casefold())
    better = re.findall(token, fix.better.casefold())
    if len(said) != len(better):
        return False
    auxiliaries = {"ho", "hai", "ha", "abbiamo", "avete", "hanno"}
    clitics = {"lo", "la", "li", "le", "l", "ne"}
    for index, (old, new) in enumerate(zip(said, better)):
        if (index == 0 or old == new or len(old) < 4 or old[:-1] != new[:-1]
                or not old.endswith("o")
                or not (old.endswith(("ato", "uto", "ito")) or old in _ITALIAN_IRREGULAR_PARTICIPLES)
                or new[-1:] not in {"a", "i", "e"}):
            continue
        auxiliary = said[index - 1]
        if auxiliary in auxiliaries:
            if better[index - 1] in {"sono", "sei", "è", "siamo", "siete"}:
                continue  # The edit changed avere to essere, which requires agreement.
            if index < 2 or said[index - 2] not in clitics:
                return True
        elif re.fullmatch(r"l['’](?:ho|hai|ha|abbiamo|avete|hanno)", auxiliary):
            continue
    return False


def _essere_switch_keeps_direct_object(fix) -> bool:
    """Reject known transitive avere verbs switched to essere with their object."""
    token = r"\w+(?:['’]\w+)?"
    said = re.findall(token, normalize_evidence(fix.you_said))
    better = re.findall(token, normalize_evidence(fix.better))
    if said and said[0] == "io" and (not better or better[0] != "io"):
        said = said[1:]
    if len(said) != len(better):
        return False
    auxiliary_pairs = {
        "ho": "sono", "hai": "sei", "ha": "è", "abbiamo": "siamo",
        "avete": "siete", "hanno": "sono", "avevo": "ero", "avevi": "eri",
        "aveva": "era", "avevamo": "eravamo", "avevate": "eravate",
        "avevano": "erano",
    }
    for index, (old, new) in enumerate(zip(said[:-1], better[:-1])):
        if auxiliary_pairs.get(old) != new:
            continue
        if any(word in {"mi", "ti", "si", "ci", "vi", "me", "te", "se", "ce", "ve"}
               for word in said[max(0, index - 2):index]):
            continue  # Reflexive verbs take essere and may retain their object.
        if (index + 2 < len(better)
                and said[index + 1] in _ITALIAN_AVERE_TRANSITIVE_PARTICIPLES
                and better[index + 2] in _ITALIAN_DIRECT_OBJECT_DETERMINERS):
            return True
    return False


def _false_italian_article_claim(fix) -> bool:
    said = re.findall(r"\w+(?:['’]\w+)?", normalize_evidence(fix.you_said))
    better = re.findall(r"\w+(?:['’]\w+)?", normalize_evidence(fix.better))
    old_articles = sum(word in _ITALIAN_DEFINITE_ARTICLES for word in said)
    new_articles = sum(word in _ITALIAN_DEFINITE_ARTICLES for word in better)
    if (new_articles < old_articles and any(
            not _negated_grammar_claim(fix.why, match)
            for match in _REQUIRES_DEFINITE_ARTICLE.finditer(fix.why))):
        return True
    if any(not _negated_grammar_claim(fix.why, match)
           for match in _ARTICLE_ENDING_CLAIM.finditer(fix.why)):
        edited_articles = (len(said) == len(better) and any(
            old != new and (old in _ITALIAN_DEFINITE_ARTICLES or new in _ITALIAN_DEFINITE_ARTICLES)
            for old, new in zip(said, better)
        ))
        if not edited_articles and new_articles <= old_articles:
            return True
    indefinite_claims = re.finditer(
        r"\brequires?\b[^;.!?]{0,40}\b(?:the|an?)\s+indefinite article\b",
        fix.why, re.IGNORECASE,
    )
    if any(not _negated_grammar_claim(fix.why, match) for match in indefinite_claims):
        edited_articles = (len(said) == len(better) and any(
            old != new and (old in _ITALIAN_INDEFINITE_ARTICLES
                            or new in _ITALIAN_INDEFINITE_ARTICLES)
            for old, new in zip(said, better)
        ))
        if not edited_articles and len(said) == len(better):
            return True
    return False


def _negated_grammar_claim(explanation: str, match: re.Match[str]) -> bool:
    if _AGREEMENT_NEGATION.search(match.group()):
        return True
    clause_start = max(explanation.rfind(mark, 0, match.start()) for mark in ",;.!?") + 1
    prefix = explanation[max(clause_start, match.start() - 24):match.start()]
    return bool(re.search(r"(?:\b(?:not|never|non|mai)\b|n['’]t\b)[^,;.!?]{0,20}$",
                          prefix, re.IGNORECASE))


def _edited_avere_participle(fix) -> bool:
    token = r"\w+(?:['’]\w+)?"
    said = re.findall(token, normalize_evidence(fix.you_said))
    better = re.findall(token, normalize_evidence(fix.better))
    for index in range(1, min(len(said), len(better))):
        old, new = said[index], better[index]
        if (old == new or said[index - 1] not in _ITALIAN_AVERE_FORMS
                or not (old.endswith(("ato", "uto", "ito"))
                        or old in _ITALIAN_IRREGULAR_PARTICIPLES)):
            continue
        if (better[index - 1] in {"sono", "sei", "è", "siamo", "siete", "ero",
                                 "eri", "era", "eravamo", "eravate", "erano"}
                and old[:-1] == new[:-1]):
            continue  # The corrected essere construction licenses subject agreement.
        return True
    return False


def _perfect_participles(text: str, pattern: re.Pattern[str]) -> set[str]:
    forms = (match.group(1).casefold() for match in pattern.finditer(text))
    return {form for form in forms
            if form.endswith(("ed", "en")) or form in _EN_IRREGULAR_PARTICIPLES}


def _false_italian_rule_claim(fix) -> bool:
    if any(not _negated_grammar_claim(fix.why, match)
           for match in _ITALIAN_PARTICIPLE_PERSON_CLAIM.finditer(fix.why)):
        return True  # Participles never inflect for grammatical person.
    if _edited_avere_participle(fix):
        for match in _ITALIAN_PARTICIPLE_SUBJECT_AGREEMENT.finditer(fix.why):
            if not _AGREEMENT_NEGATION.search(match.group()):
                return True  # With avere, the participle does not agree with the subject.
    if any(not _negated_grammar_claim(fix.why, match)
           for match in _ITALIAN_PAST_HISTORIC_COMPOUND.finditer(fix.why)):
        return True  # Passato remoto is not an auxiliary-plus-participle tense.
    if (re.search(r"\bc['’]era\b", fix.you_said, re.IGNORECASE)
            and re.search(r"\bci\s+erano\b", fix.better, re.IGNORECASE)):
        return True  # The existential plural form is c'erano.
    if (_introduced_infinitive_clitic(fix)
            and any(not _negated_grammar_claim(fix.why, match)
                    for match in _ITALIAN_PROCLITIC_CLAIM.finditer(fix.why))):
        return True
    if _ITALIAN_IN_OVER_NELLA_CLAIM.search(fix.why):
        for match in re.finditer(r"\b[Nn]ella\s+([a-zà-ÿ]\w*)", fix.you_said):
            if re.search(r"\bin\s+" + re.escape(match.group(1)) + r"\b",
                         fix.better, re.IGNORECASE):
                return True  # Both forms can be valid before a common place noun.


def _false_italian_word_class_or_article_edit(fix) -> bool:
    for match in _ITALIAN_NELLA_TO_DEMONSTRATIVE.finditer(fix.you_said):
        noun = match.group(2)
        if re.search(r"\bin\s+(?:quel|quello|quella|quei|quegli|quelle)\s+"
                     + re.escape(noun) + r"\b", fix.better, re.IGNORECASE):
            return True  # Adding a demonstrative changes the learner's meaning.
    for match in _ITALIAN_ADJECTIVE_LABEL.finditer(fix.why):
        form = match.group(1)
        # A numeral followed by this changed word alone forms a noun phrase;
        # it is not an adjective modifying a later noun.
        phrase = re.search(r"\b(?:due|tre|quattro|cinque|sei|sette|otto|nove|dieci|"
                           r"venti|trenta|cento|mille)\s+" + re.escape(form)
                           + r"\b(?=\s*(?:$|[.,;!?]|e\b|ma\b|poi\b))",
                           fix.better, re.IGNORECASE)
        if phrase:
            return True
    return False
    return False


def _distinct_grammar_examples(issues: list[dict]) -> list[str]:
    distinct: list[str] = []
    seen: set[str] = set()
    for issue in issues:
        for example in issue.get("examples", []):
            key = normalize_evidence(example)
            if key not in seen:
                distinct.append(example)
                seen.add(key)
    return distinct


def _asserts_required_agreement(explanation: str) -> bool:
    for match in _MUST_AGREE.finditer(explanation):
        # A negation may sit after the modal ("should not agree") or just
        # before it ("non deve concordare"). Neither states the false rule.
        preceding = re.findall(r"\b[\w']+\b", explanation[:match.start()])
        if (_AGREEMENT_NEGATION.search(match.group()) or
                preceding and _AGREEMENT_NEGATION.fullmatch(preceding[-1])):
            continue
        return True
    return False


def _has_present_conditional_result(sentence: str) -> bool:
    for match in _ITALIAN_PRESENT_CONDITIONAL.finditer(sentence):
        if (match.group().casefold() in {"avrei", "sarei"}
                and _ITALIAN_CONDITIONAL_PARTICIPLE.match(sentence, match.end())):
            continue
        return True
    return False


def _validate_fix_explanation(fix, index: int, practice_language: str) -> None:
    said_words = re.findall(r"\w+(?:['’]\w+)?", normalize_evidence(fix.you_said))
    better_words = re.findall(r"\w+(?:['’]\w+)?", normalize_evidence(fix.better))
    if said_words == better_words:
        raise SchemaValidationError(f"fixes[{index}].better: changes only punctuation or casing")
    if practice_language == "en" and _FALSE_Y_TO_OUGHT_RULE.search(fix.why):
        raise SchemaValidationError(f"fixes[{index}].why: false English past-tense rule")
    if practice_language == "en" and len(said_words) == len(better_words):
        new_forms = {new for old, new in zip(said_words, better_words) if old != new}
        if any(match.group(1).casefold() not in new_forms
               for match in _PAST_FORM_CLAIM.finditer(fix.why)):
            raise SchemaValidationError(f"fixes[{index}].why: past-form claim mismatches the edit")
    source_perfect = (_perfect_participles(fix.you_said, _EN_NEVER_PERFECT_AUXILIARY)
                      if practice_language == "en" else set())
    if (source_perfect
            and not re.search(r"\b(?:have|has)\b", fix.better, re.IGNORECASE)
            and not (source_perfect & _perfect_participles(
                fix.better, _EN_PAST_PERFECT_AUXILIARY))
            and not _EN_COMPLETED_TIME_CUE.search(fix.you_said)):
        raise SchemaValidationError(f"fixes[{index}].better: needless present-perfect shift")
    if (practice_language == "it" and re.search(
            r"(?<!\w)-s\s+ending\b|\bthird.person\s+(?:singular\s+)?-s\b",
            fix.why, re.IGNORECASE)):
        raise SchemaValidationError(f"fixes[{index}].why: applies an English suffix rule to Italian")
    if practice_language == "it" and _false_avere_participle_agreement(fix):
        raise SchemaValidationError(f"fixes[{index}].better: false avere participle agreement")
    if practice_language == "it" and _false_italian_word_class_or_article_edit(fix):
        raise SchemaValidationError(f"fixes[{index}].why: unsupported Italian article or word-class claim")
    if practice_language == "it" and any(
            (match.group(1).casefold(), match.group(2).casefold()) != ("è", "piaciuto")
            for match in _ITALIAN_PIACERE_WITH_INFINITIVE.finditer(fix.better)):
        raise SchemaValidationError(f"fixes[{index}].better: piacere disagrees with infinitive subject")
    if practice_language == "it" and _essere_switch_keeps_direct_object(fix):
        raise SchemaValidationError(f"fixes[{index}].better: essere auxiliary keeps a direct object")
    if (practice_language == "it" and _FALSE_PASSATO_PROSSIMO_LABEL.search(fix.why)):
        raise SchemaValidationError(f"fixes[{index}].why: mislabels an imperfect auxiliary")
    if practice_language == "it" and _false_italian_article_claim(fix):
        raise SchemaValidationError(f"fixes[{index}].why: contradicts the article edit")
    if practice_language == "it" and _false_italian_rule_claim(fix):
        raise SchemaValidationError(f"fixes[{index}].why: false Italian grammar rule")
    if (practice_language == "it" and _avere_edited_form(fix)
            and re.search(r"\b(?:simple past|past simple)\b", fix.why, re.IGNORECASE)):
        raise SchemaValidationError(f"fixes[{index}].why: mislabels a compound past participle")
    if practice_language == "it":
        for match in _AGREE_WITH_AUXILIARY.finditer(fix.why):
            clause_start = max(fix.why.rfind(mark, 0, match.start()) for mark in ",;.!?") + 1
            if not _AGREEMENT_NEGATION.search(fix.why[clause_start:match.start()]):
                raise SchemaValidationError(f"fixes[{index}].why: false auxiliary agreement rule")
    if (re.search(r"\bregular verbs?\b", fix.why, re.IGNORECASE)
            and re.search(r"\b(?:past tense|past form|simple past)\b", fix.why, re.IGNORECASE)
            and not re.search(r"\birregular\b", fix.why, re.IGNORECASE)):
        if re.search(r"\bnot\s+-?ed\b", fix.why, re.IGNORECASE):
            raise SchemaValidationError(f"fixes[{index}].why: false regular past rule")
        if re.search(r"\b(?:add|need|take|require|form)\b[^.!?]{0,45}-ed\b",
                     fix.why, re.IGNORECASE):
            old = re.findall(r"\w+", fix.you_said.casefold())
            new = re.findall(r"\w+", fix.better.casefold())
            if (len(old) == len(new) and any(a != b for a, b in zip(old, new))
                    and not any(a != b and b.endswith("ed") for a, b in zip(old, new))):
                raise SchemaValidationError(f"fixes[{index}].why: false regular past rule")
    if re.search(r"\bnoun\b[^.!?]{0,30}\bagree(?:s)?\b\s+(?:with|to)\s+"
                 r"(?:the\s+)?direct object\b", fix.why, re.IGNORECASE):
        raise SchemaValidationError(f"fixes[{index}].why: false noun agreement rule")
    if (practice_language == "it"
            and re.search(r"requires? avere instead of essere", fix.why, re.IGNORECASE)
            and not _corrects_essere_to_avere(fix)
            and re.search(r"\b(?:sono|sei|è|siamo|siete)\b", fix.better, re.IGNORECASE)):
        raise SchemaValidationError(f"fixes[{index}].why: contradicts the corrected auxiliary")
    # Do not silently change a present hypothetical condition into a past
    # condition while leaving its present conditional result in place.
    source_condition = re.split(r"[,;]", fix.you_said, maxsplit=1)[0]
    if (practice_language == "it" and _ITALIAN_IF_NONPAST.search(fix.you_said)
            and not re.search(r"\bse\s+(?:avrei|avrai)\s+avuto\b", fix.you_said, re.IGNORECASE)
            and _ITALIAN_IF_PAST_PERFECT.search(fix.better)
            and _has_present_conditional_result(fix.better)
            and not _ITALIAN_PAST_TIME_CUE.search(source_condition)):
        raise SchemaValidationError(f"fixes[{index}].better: changes the conditional time frame")
    for match in _INSTEAD_OF_QUOTED_SOURCE.finditer(fix.why):
        quoted = match.group(1)
        quoted_token = re.compile(r"(?<!\w)" + re.escape(quoted) + r"(?!\w)", re.IGNORECASE)
        old_count = len(quoted_token.findall(fix.you_said))
        if not old_count:
            raise SchemaValidationError(f"fixes[{index}].why: names a source form not spoken")
        if len(quoted_token.findall(fix.better)) >= old_count:
            raise SchemaValidationError(f"fixes[{index}].why: contradicts the corrected wording")
    if practice_language == "it":
        for match in _PAST_HISTORIC_QUOTED_FORM.finditer(fix.why):
            if _ITALIAN_CONDITIONAL_ENDING.search(match.group(1)):
                raise SchemaValidationError(f"fixes[{index}].why: mislabels a conditional form")
    for match in (*_FORBID_WORD.finditer(fix.why), *_WITHOUT_PRECEDING_WORD.finditer(fix.why)):
        word = match.group(1)
        token = re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.IGNORECASE)
        if (len(token.findall(fix.better)) > 0
                and len(token.findall(fix.better)) >= len(token.findall(fix.you_said))):
            raise SchemaValidationError(f"fixes[{index}].why: contradicts the corrected wording")
    edited_form = _avere_edited_form(fix) if practice_language == "it" else None
    if (edited_form and (_PARTICIPLE.search(fix.why) or
            re.search(r"(?<!\w)" + re.escape(edited_form) + r"(?!\w)", fix.why, re.IGNORECASE))
            and _asserts_required_agreement(fix.why)
            and _FALSE_AVERE_AGREEMENT_TARGET.search(fix.why)):
        raise SchemaValidationError(f"fixes[{index}].why: false avere agreement rule")


def validate_compact_generation(report: CompactFeedback, *, transcript: str | None,
                                feedback_language: str, practice_language: str,
                                target_duration_sec: float | None,
                                rubric: dict | None = None) -> None:
    if report.feedback_language != feedback_language:
        raise SchemaValidationError(f"feedback_language: expected {feedback_language}")
    if report.practice_language != practice_language:
        raise SchemaValidationError(f"practice_language: expected {practice_language}")
    if not _one_sentence(report.summary):
        raise SchemaValidationError("summary: must be one sentence ending with punctuation")
    _check_language(report.summary, feedback_language, "summary")
    _check_language(report.next_step, feedback_language, "next_step")
    if "\n" in report.next_step:
        raise SchemaValidationError("next_step: must be one line")
    action_words = set(re.findall(r"[^\W\d_]+", report.next_step.casefold(), flags=re.UNICODE))
    if not action_words & _SPEECH_ACTIONS[feedback_language]:
        raise SchemaValidationError("next_step: ask for one spoken action")
    seen: set[str] = set()
    issues = (rubric or {}).get("recurring_grammar_errors") or []
    grammar_examples = [q for issue in issues for q in issue.get("examples", [])]
    if _summary_claims_exclusive_error_count(report.summary) and max(len(report.fixes), len(_distinct_grammar_examples(issues))) > 1:
        raise SchemaValidationError("summary: understates the grammar findings")
    supported_examples = [example for name in ("recurring_grammar_errors", "coherence_issues", "lexical_gaps")
                          for issue in (rubric or {}).get(name, []) for example in issue.get("examples", [])]
    known_quotes = (rubric or {}).get("evidence_quotes", []) + supported_examples
    styles = (rubric or {}).get("style_suggestions") or []
    for field in ("summary", "next_step"):
        value = getattr(report, field)
        validate_claim_text(value, field, grammar_errors=bool(issues),
                            known_quotes=known_quotes, grammar_examples=grammar_examples)
        validate_style_coaching(value, field, styles)
    for index, fix in enumerate(report.fixes):
        quote = normalize_evidence(fix.you_said)
        if not transcript or not contains_example(transcript, fix.you_said):
            raise SchemaValidationError(f"fixes[{index}].you_said: must quote the transcript exactly")
        # The rubric may quote a whole sentence while the compact report quotes
        # just the relevant phrase. A subquote needs at least two words, so a
        # generic one-word overlap cannot justify a correction on its own.
        if rubric is not None and not any(
            contains_example(fix.you_said, example) or
            (len(quote.split()) >= 2 and contains_example(example, fix.you_said))
            for example in supported_examples
        ):
            raise SchemaValidationError(f"fixes[{index}].you_said: no supported rubric finding for this fix")
        if quote in seen:
            raise SchemaValidationError(f"fixes[{index}].you_said: duplicate fix")
        seen.add(quote)
        if normalize_evidence(fix.better) == quote:
            raise SchemaValidationError(f"fixes[{index}].better: must change the quoted wording")
        if "\n" in fix.better or fix.better[-1] not in ".!?":
            raise SchemaValidationError(f"fixes[{index}].better: must be one complete sentence")
        _check_language(fix.better, practice_language, f"fixes[{index}].better")
        _check_language(fix.why, feedback_language, f"fixes[{index}].why",
                        quote_sources=(fix.you_said, fix.better))
        if "\n" in fix.why:
            raise SchemaValidationError(f"fixes[{index}].why: must be one line")
        _validate_fix_explanation(fix, index, practice_language)
        validate_claim_text(fix.why, f"fixes[{index}].why", grammar_errors=bool(issues),
                            known_quotes=known_quotes, grammar_examples=grammar_examples)
        validate_style_coaching(fix.why, f"fixes[{index}].why", styles, priority=True)
    if target_duration_sec is not None:
        durations = _instruction_durations(report.next_step)
        if len(durations) != 1 or not math.isclose(durations[0], target_duration_sec, abs_tol=0.01):
            raise SchemaValidationError("next_step: state the configured full spoken retry duration once")


def validate_rubric_generation(rubric: RubricResult, transcript: str | None, asr_words: list[dict] | None = None) -> None:
    grammar_examples = [q for issue in rubric.recurring_grammar_errors for q in issue.examples]
    error_examples = grammar_examples + [q for issue in rubric.lexical_gaps for q in issue.examples]
    known_quotes = rubric.evidence_quotes + [style.original for style in rubric.style_suggestions or []] + [q for name in ("recurring_grammar_errors", "coherence_issues", "lexical_gaps") for issue in getattr(rubric, name) for q in issue.examples]
    for field in ("comments_fluency", "comments_cohesion", "comments_accuracy",
                  "comments_range", "overall_comment"):
        _nonblank(getattr(rubric, field), field)
        validate_claim_text(getattr(rubric, field), field, grammar_errors=bool(rubric.recurring_grammar_errors), known_quotes=known_quotes, grammar_examples=grammar_examples)
    # This is the same escaping used in rubric_prompt, not a fuzzy alternative.
    source = normalize_evidence(transcript.replace('"""', "'''").strip()) if transcript is not None else None

    def quote_check(quote: str, field: str) -> None:
        _nonblank(quote, field)
        if source is not None and _bounded_text_pattern(normalize_evidence(quote)).search(source) is None:
            raise SchemaValidationError(f"{field}: quote is not present as complete-word evidence in the transcript")

    for index, style in enumerate(rubric.style_suggestions or []):
        path = f"style_suggestions[{index}]"
        quote_check(style.original, f"{path}.original")
        _asr_quote_guard(source, style.original, asr_words, f"{path}.original")
        for field in ("suggestion", "explanation"):
            _nonblank(getattr(style, field), f"{path}.{field}")
        # Replacement wording is speech/topic content, not an acoustic diagnosis.
        validate_claim_text(style.explanation, f"{path}.explanation", known_quotes=[style.original, style.suggestion])
        validate_optional_explanation(style.explanation, f"{path}.explanation", content_quotes=[style.original, style.suggestion])
        if normalize_evidence(style.original) == normalize_evidence(style.suggestion):
            raise SchemaValidationError(f"{path}.suggestion: must offer a different optional expression")
        original = normalize_evidence(style.original)
        if source is not None and _bounded_text_pattern(original).search(source) is None:
            raise SchemaValidationError(f"{path}.original: quote must use complete words")
        overlaps = any(contains_example(original, q) or contains_example(q, original) for q in error_examples)
        if source is not None:
            style_spans = list(_bounded_text_pattern(original).finditer(source))
            error_spans = [match for quote in error_examples
                           if normalize_evidence(quote)
                           for match in _bounded_text_pattern(normalize_evidence(quote)).finditer(source)]
            overlaps = overlaps or any(a.start() < b.end() and b.start() < a.end() for a in style_spans for b in error_spans)
        if overlaps:
            raise SchemaValidationError(f"{path}.original: cannot label overlapping evidence as both a grammar error or lexical gap and optional style")
    for index, quote in enumerate(rubric.evidence_quotes):
        quote_check(quote, f"evidence_quotes[{index}]")
    for field in ("recurring_grammar_errors", "coherence_issues", "lexical_gaps"):
        for index, issue in enumerate(getattr(rubric, field)):
            path = f"{field}[{index}]"
            _nonblank(issue.explanation, f"{path}.explanation")
            validate_claim_text(issue.explanation, f"{path}.explanation", known_quotes=known_quotes)
            may_describe_absence = field == "coherence_issues" and issue.category in ABSENCE_COHERENCE_CATEGORIES
            if not issue.examples and not may_describe_absence:
                raise SchemaValidationError(f"{path}.examples: at least one transcript quote is required")
            for quote_index, quote in enumerate(issue.examples):
                quote_check(quote, f"{path}.examples[{quote_index}]")
                _asr_quote_guard(source, quote, asr_words, f"{path}.examples[{quote_index}]")


def validate_coaching_generation(coaching: CoachingSummary, target_duration_sec: float | None, rubric: dict | None = None) -> None:
    for field in ("next_focus", "next_exercise", "coach_summary"):
        _nonblank(getattr(coaching, field), field)
    for field in ("strengths", "top_3_priorities"):
        for index, text in enumerate(getattr(coaching, field)):
            _nonblank(text, f"{field}[{index}]")
    if coaching.next_attempt_instruction is not None:
        _nonblank(coaching.next_attempt_instruction, "next_attempt_instruction")
    issues = (rubric or {}).get("recurring_grammar_errors") or []
    texts = [coaching.next_focus, coaching.next_exercise, coaching.coach_summary,
             *coaching.strengths, *coaching.top_3_priorities]
    if coaching.next_attempt_instruction:
        texts.append(coaching.next_attempt_instruction)
    grammar_examples = [q for issue in issues for q in issue.get("examples", [])]
    known_quotes = (rubric or {}).get("evidence_quotes", []) + [q for name in ("recurring_grammar_errors", "coherence_issues", "lexical_gaps") for issue in (rubric or {}).get(name, []) for q in issue.get("examples", [])]
    for index, text in enumerate(texts):
        validate_claim_text(text, f"coaching[{index}]", grammar_errors=bool(issues), known_quotes=known_quotes, grammar_examples=grammar_examples)
    priorities = [normalize_evidence(text) for text in coaching.top_3_priorities]
    styles = (rubric or {}).get("style_suggestions") or []
    for index, text in enumerate(texts):
        validate_style_coaching(text, f"coaching[{index}]", styles)
    for index, text in enumerate(coaching.top_3_priorities):
        validate_style_coaching(text, f"top_3_priorities[{index}]", styles, priority=True)
    for index, issue in enumerate(issues):
        examples = issue.get("examples") or []
        if not any(contains_example(priority, example) for example in examples for priority in priorities):
            raise SchemaValidationError(f"top_3_priorities: reference a quoted example from grammar finding {index}")
    if target_duration_sec is None:
        return
    target = float(target_duration_sec)
    if not math.isfinite(target) or target <= 0:
        raise SchemaValidationError("target_duration_sec: must be finite and positive")
    duration = coaching.retry_duration_sec
    if duration is None or not math.isclose(duration, target, abs_tol=0.01):
        raise SchemaValidationError("retry_duration_sec: must equal the configured task duration")
    instruction = coaching.next_attempt_instruction
    if instruction is None:
        raise SchemaValidationError("next_attempt_instruction: explicit full-task retry is required")
    _nonblank(instruction, "next_attempt_instruction")
    durations = _instruction_durations(instruction)
    if not durations or any(not math.isclose(value, target, abs_tol=0.01) for value in durations):
        raise SchemaValidationError("next_attempt_instruction: state only the configured retry duration using digits and seconds/minutes")
