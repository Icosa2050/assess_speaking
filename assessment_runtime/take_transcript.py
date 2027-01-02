"""One local transcription per retained recording, independent of later model defaults."""
import hashlib
import json

LOCAL_ASR_DECODING_POLICY = "local_v2"


class OutdatedTranscript(RuntimeError):
    """Stored words have valid integrity but require current decoding settings."""


class SnapshotChanged(RuntimeError):
    """The learner must confirm a new text or context before sending."""


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def transcript_record(audio_sha256, language, model, result):
    data = dict(audio_sha256=audio_sha256, language=language, model=model,
                policy=LOCAL_ASR_DECODING_POLICY, result=result)
    return dict(data, checksum=_digest(data))


def read_transcript(audio, audio_sha256, language, *, expected_checksum=None):
    path = audio.parent / 'transcript.json'
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
            return None
        data = json.loads(path.read_bytes())
        checksum = data.pop('checksum')
        result = data['result']
        if (data['audio_sha256'] == audio_sha256 and data['language'] == language
                and data['model']
                and isinstance(result['text'], str) and isinstance(result['words'], list)
                and checksum == _digest(data)):
            if data['policy'] != LOCAL_ASR_DECODING_POLICY:
                raise OutdatedTranscript()
            if expected_checksum and expected_checksum != checksum:
                raise SnapshotChanged('Review the changed transcript before sending.')
            return data['model'], result
    except (AttributeError, FileNotFoundError, KeyError, TypeError, RecursionError, ValueError):
        pass
    return None
