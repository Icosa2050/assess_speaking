from pathlib import Path
from unittest import mock

import assess_speaking


def test_local_handoff_transcribes_without_calling_a_tutor(monkeypatch):
    words = [{'t0': float(i), 't1': float(i + 1), 'text': 'practice'} for i in range(50)]
    asr = {'text': ' '.join(word['text'] for word in words), 'words': words,
           'detected_language': 'en', 'language_probability': 0.99,
           'compute_type_used': 'default', 'compute_fallback_used': False}
    monkeypatch.setattr(assess_speaking, 'load_audio_features', lambda *args, **kwargs: {'duration_sec': 60.0, 'pauses': []})
    transcribe = mock.Mock(return_value=asr)
    monkeypatch.setattr(assess_speaking, 'transcribe', transcribe)
    tutor = mock.Mock(side_effect=AssertionError('Tutor must not run'))
    monkeypatch.setattr(assess_speaking, 'generate_tutor', tutor)

    result = assess_speaking.run_assessment(Path('fixture.wav'), provider='chatgpt_handoff', llm_model='',
                                            expected_language='en', target_cefr='B1')
    transcribe.assert_called_once()
    tutor.assert_not_called()
    assert result['transcript_full'] == asr['text']
    assert result['report']['input']['provider'] == 'chatgpt_handoff'
    assert result['report']['input']['analysis_local'] is True
    assert 'llm_skipped_manual_handoff' in result['report']['warnings']
