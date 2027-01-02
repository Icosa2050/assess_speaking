"""Explicit, local-only work on a saved take. No job is scheduled on startup."""
from contextlib import ExitStack
from datetime import datetime, UTC
from multiprocessing import get_context
from threading import Event, Lock, Thread
from time import monotonic
from typing import Literal

from fastapi import Header, HTTPException

from app_backend.jobs import _local_asr_timeout_sec
from app_core.cloud_policy import atomic_json
from app_core.state import DEFAULT_WHISPER_MODEL
from assessment_runtime.recording_policy import RecordingTooShortError, require_review_duration
from assessment_runtime.take_transcript import OutdatedTranscript, read_transcript, transcript_record
from assessment_runtime.transcript_quality import transcript_quality


def _worker(sender, audio, language, model):
    from assessment_runtime import asr
    loaded = False

    def ready():
        nonlocal loaded
        loaded = True

    try:
        result = asr.transcribe(audio, model, language=language, asr_provider=asr.DEFAULT_ASR_PROVIDER,
                                cached_only=True, on_model_ready=ready)
    except (OSError, ValueError, RuntimeError, MemoryError):
        status = 'failed' if loaded else 'model' if asr.mark_unusable_snapshot(model) else 'load'
        sender.send((status, None))
    except Exception:  # quality: allow[broad-except] never print a decoder traceback containing private paths
        sender.send(('failed', None))
    else:
        sender.send(('ready', result))


def view(result):
    if not result['text'].strip():
        return {'status': 'no_speech'}
    return dict(status='ready', text=result['text'], uncertain=transcript_quality(result)['status'] == 'uncertain')


class Transcriptions:
    def __init__(self, takes):
        self.takes = takes
        self.lock = Lock()
        self.active = None
        self.thread = None
        self.stop = Event()
        self.outcomes = {}

    def _status(self, key):
        if self.active == key:
            return dict(status='stopping' if self.stop.is_set() else 'transcribing', started_at=self.started_at)
        record = self.takes.read(key)
        path = self.takes.audio_file(key, record)
        if (path.parent / 'transcript.json').exists():
            try:
                stored = read_transcript(self.takes.audio(key, record), record['sha256'],
                                         record['context']['setup']['learningLanguage'])
            except OutdatedTranscript:
                return dict(status=self.outcomes.get(key, 'idle'))
            if stored:
                return view(stored[1])
            return dict(status='failed')
        return dict(status=self.outcomes.get(key, 'idle'))

    def status(self, key: str):
        with self.lock:
            return self._status(key)

    def start(self, key: str, audio_route: Literal['local'] = Header(alias='X-Vostavo-Audio-Route')):
        with self.lock, ExitStack() as lease:
            current = self._status(key)
            if self.active == key or current['status'] in ('ready', 'no_speech'):
                return current
            if self.active:
                raise HTTPException(409, 'Wait for the other transcription to finish.')
            audio = lease.enter_context(self.takes.using(key))
            record = self.takes.read(key)
            try:
                require_review_duration(record['duration'])
            except RecordingTooShortError as error:
                raise HTTPException(400, str(error)) from None
            self.stop.clear()
            self.active = key
            self.started_at = datetime.now(UTC).isoformat()
            held = lease.pop_all()
            self.thread = Thread(target=self._run, args=(held, audio, record), daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self.active = None
                held.close()
                raise
            return self._status(key)

    def cancel(self, key: str):
        with self.lock:
            if self.active == key:
                self.stop.set()
            return self._status(key)

    def shutdown(self):
        with self.lock:
            self.stop.set()
            thread = self.thread
        if thread:
            thread.join(5)

    def _run(self, held, audio, record):
        language = record['context']['setup']['learningLanguage']
        model = DEFAULT_WHISPER_MODEL
        status = 'failed'
        try:
            status, result = self._decode(audio, language, model, record['duration'])
        except (OSError, RuntimeError, EOFError, ValueError):
            pass
        finally:
            # Publication and cancellation have one winner. The lease spans both
            # the process exit and the atomic write, including a failed write.
            with self.lock:
                try:
                    if self.stop.is_set():
                        status = 'cancelled'
                    elif status == 'ready':
                        data = transcript_record(record['sha256'], language, model, result)
                        atomic_json(audio.parent / 'transcript.json', data)
                except OSError:
                    status = 'storage'
                except (ValueError, TypeError):
                    status = 'failed'
                finally:
                    try:
                        held.close()
                    finally:
                        self.active = None
                        if status == 'ready':
                            self.outcomes.pop(record['id'], None)
                        else:
                            self.outcomes[record['id']] = status

    def _decode(self, audio, language, model, duration):
        ctx = get_context('spawn')
        reader, writer = ctx.Pipe(duplex=False)
        with reader, writer:
            child = ctx.Process(target=_worker, args=(writer, audio, language, model), daemon=True)
            child.start()
            writer.close()
            try:
                deadline = monotonic() + _local_asr_timeout_sec(duration)
                answer = None
                while not self.stop.is_set() and monotonic() < deadline:
                    if answer is None and reader.poll(.05):
                        try:
                            answer = reader.recv()
                        except EOFError:
                            answer = ('failed', None)
                    child.join(.05)
                    if not child.is_alive():
                        if child.exitcode == -9:
                            return 'load', None
                        if child.exitcode != 0:
                            return 'failed', None
                        return answer or reader.recv()
                return 'cancelled' if self.stop.is_set() else 'failed', None
            finally:
                if child.is_alive():
                    child.terminate()
                    child.join(1)
                    if child.is_alive():
                        child.kill()
                child.join()
                child.close()
