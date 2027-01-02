"""Local, immutable practice takes. Only a published directory is a recording."""
from contextlib import ExitStack, contextmanager
from datetime import UTC
import hashlib
import os
from pathlib import Path
import re
import shutil

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from starlette.formparsers import MultiPartException

from assessment_runtime.cloud_transport import DispatchBlocked
from app_backend.contracts import TakeContext
from app_backend.journal import digest, read_json
from app_backend.uploads import UploadRejected, ensure_copy_space, parse_upload, validate_audio_duration
from app_core.app_data import TAKES_DIRNAME
from app_core.cloud_policy import atomic_json, locked_file
from app_core.journal_lock import JournalMaintenanceError, journal_guard

ID = re.compile('[a-f0-9]{32}')
FORMATS = {'wav', 'flac', 'mp3', 'mp4', 'm4a', 'aac', 'aiff', 'aif', 'webm', 'ogg', 'opus'}
FILES = {'audio.' + ext for ext in FORMATS} | {'take.json', 'transcript.json', 'feedback.json', '.maintenance.lock', '.DS_Store'}


def sync(directory):
    if hasattr(os, 'O_DIRECTORY'):
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def managed(directory):
    return not directory.is_symlink() and directory.is_dir() and all(
        not p.is_symlink() and p.is_file() and (p.name in FILES or re.fullmatch(r'\.(take|transcript|feedback)\.json[a-z0-9_]{8}', p.name))
        for p in directory.iterdir())


class Takes:
    def __init__(self, recordings):
        self.root = recordings / TAKES_DIRNAME
        # A PUT may still be parsing its upload when DELETE acquires the lock.
        # Those requests cannot survive a backend restart.
        self.retired = set()
        if self.root.is_dir() and not self.root.is_symlink() and not recordings.is_symlink():
            try:
                with self.lock():
                    for path in self.root.iterdir():
                        if re.fullmatch(r'\.(writing|deleting)-[a-f0-9]{32}', path.name) and managed(path):
                            shutil.rmtree(path)
            except OSError:
                return  # Incomplete work stays hidden until storage is accessible again.

    def lock(self):
        if self.root.is_symlink() or self.root.parent.is_symlink() or (self.root / '.lock').is_symlink():
            raise OSError('Recording storage unavailable')
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        return locked_file(self.root / '.lock')

    def path(self, key):
        if (not ID.fullmatch(key) or self.root.is_symlink() or self.root.parent.is_symlink()
                or (self.root / key).is_symlink()):
            raise HTTPException(404, 'Recording not found.')
        return self.root / key

    def read(self, key):
        path = self.path(key) / 'take.json'
        if not path.is_symlink() and path.is_file() and path.stat().st_size <= 128 * 1024:
            try:
                record = read_json(path)
                if (isinstance(record, dict) and record['id'] == key and record['format'] in FORMATS and isinstance(record['utc'], str)
                        and re.fullmatch('[a-f0-9]{64}', record['sha256'])):
                    TakeContext.model_validate(record['context'])
                    return record
            except (TypeError, KeyError, ValueError, RecursionError):
                pass
        raise HTTPException(404, 'Recording unavailable. Check your saved copy.')

    def listing(self):
        records = []
        if self.root.is_dir() and not self.root.is_symlink() and not self.root.parent.is_symlink():
            for path in self.root.iterdir():
                if ID.fullmatch(path.name):
                    entry = {'id': path.name}
                    try:
                        entry = self.read(path.name)
                        self.audio_file(path.name, entry)
                    except (HTTPException, OSError):
                        entry['unavailable'] = True
                    records.append(entry)
        return sorted(records, key=lambda row: row.get('utc', ''), reverse=True)

    def audio_file(self, key, record):
        path = self.path(key) / ('audio.' + record['format'])
        if path.is_symlink() or not path.is_file():
            raise HTTPException(404, 'Recording unavailable. Check your saved copy.')
        return path

    def audio(self, key, record=None):
        record = record or self.read(key)
        path = self.audio_file(key, record)
        if digest(path) != record['sha256']:
            raise HTTPException(404, 'Recording unavailable. Check your saved copy.')
        return path

    def verified(self, key: str):
        record = self.read(key)
        self.audio(key, record)
        return record

    @contextmanager
    def using(self, key):
        """Hold for the full lifetime of analysis, including later transcription."""
        with ExitStack() as lease:
            with self.lock():
                path = self.audio(key)
                lease.enter_context(journal_guard(path.parent))
            yield path

    def save(self, key, file, context):
        folder = self.path(key)
        ext = Path(file.filename or '').suffix.lower().lstrip('.')
        if ext not in FORMATS:
            raise HTTPException(400, 'Choose a supported audio file.')
        snapshot = context.model_dump(mode='json')
        with self.lock():
            if key in self.retired:
                raise HTTPException(409, 'This recording has been discarded.')
            if folder.exists():
                existing = self.read(key)
                if (existing['context'] != snapshot or existing['format'] != ext
                        or hashlib.file_digest(file.file, 'sha256').hexdigest() != existing['sha256']):
                    raise HTTPException(409, 'This recording already exists with different audio or exercise details.')
                self.audio(key)
                sync(self.root)
                return existing
            ensure_copy_space(self.root, file.size)
            sync(self.root.parent)
            stage = self.root / ('.writing-' + key)
            stage.mkdir(mode=0o700)
            try:
                audio = stage / ('audio.' + ext)
                with audio.open('xb') as output:
                    audio.chmod(0o600)
                    shutil.copyfileobj(file.file, output)
                    output.flush()
                    os.fsync(output.fileno())
                duration = validate_audio_duration(audio, input_method=context.inputMethod, storage_only=True)
                record = dict(id=key, context=snapshot, duration=duration, format=ext, sha256=digest(audio),
                              localDate=context.recordedAt.date().isoformat(),
                              utc=context.recordedAt.astimezone(UTC).isoformat())
                atomic_json(stage / 'take.json', record)
                stage.rename(folder)
                sync(self.root)
                return record
            finally:
                if stage.exists():
                    shutil.rmtree(stage)

    def delete(self, key):
        folder = self.path(key)
        with self.lock():
            trash = self.root / ('.deleting-' + key)
            if folder.exists():
                if not managed(folder):
                    raise HTTPException(409, 'Recording contains unexpected files. Check your saved copy.')
                try:
                    with journal_guard(folder, exclusive=True):
                        folder.rename(trash)
                except JournalMaintenanceError:
                    raise HTTPException(409, 'Wait for analysis to finish before deleting this recording.') from None
            self.retired.add(key)
            if on_deleted := getattr(self, 'on_deleted', None):
                on_deleted(key)
            if trash.exists():
                if not managed(trash):
                    raise HTTPException(409, 'Recording cleanup incomplete. Check your saved copy.')
                shutil.rmtree(trash)
            sync(self.root)
            return {'id': key}


def link_feedback(audio, job_id, request, *, previous, accepted_at=None, outcome=None, accepted_max_usd=None):
    # The report can outlive job metadata. No extra copy of the recording or text.
    if outcome is not None:
        from app_backend.take_dispatch import receipt
        with receipt(audio, job_id, request['request_id']) as (link, path):
            link['outcome'] = outcome
            atomic_json(path, link)
        return
    prior_ids = previous.get('prior_ids', [])
    if previous.get('request_id') and previous['assessment_id'] != job_id:
        prior_ids = [*prior_ids, previous['request_id']]
    with locked_file(audio.parent.parent / '.lock'):
        atomic_json(audio.parent / 'feedback.json', dict(take_id=request['audio_id'], assessment_id=job_id,
            request_id=request['request_id'], fingerprint=request['sharing_fingerprint'], outcome=None,
            prior_ids=prior_ids, earlier_unknown=previous.get('earlier_unknown', False),
            accepted_at=accepted_at, dispatched_at=None, last_dispatched_at=None,
            cancel_requested=False, billable_sent=False,
            route=dict(provider=request['provider'], model=request['llm_model'], connection_id=request['llm_connection_id']),
            accepted_max_usd=accepted_max_usd, reservation_id=None))


def feedback_outcome(status, payload, error):
    if status == 'cancelled':
        return dict(status='cancelled')
    if error == 'feedback_interrupted':
        return dict(status='interrupted')
    report = (payload or {}).get('report') or {}
    if status == 'completed' and report.get('rubric'):
        return dict(status='completed', report_id=report['session_id'])
    reasons = {'llm_unavailable', 'llm_invalid_schema', 'llm_context_too_long', 'paid_tutor_output_limit',
               'paid_tutor_format_unsupported', 'paid_tutor_invalid_answer', 'llm_skipped_language_mismatch',
               'llm_skipped_low_word_count'}
    reason = error or next((w for w in report.get('warnings', []) if w in reasons), 'runtime_error')
    outcome = dict(status='failed', error=reason, cost_usd=None)
    for route in report.get('input', {}).get('cloud_routes', []):
        if route.get('failure') == reason and route.get('cost_usd') is not None:
            outcome['cost_usd'] = route['cost_usd']
    return outcome


def remember_outcome(audio, job_id, outcome, request_id):
    # A worker can finish after cancellation or a retry. Only update its own link.
    try:
        path = audio.parent / 'feedback.json'
        if path.is_symlink() or not path.is_file():
            return
        link = read_json(path)
        if (link.get('assessment_id') == job_id and link.get('request_id') == request_id and link.get('take_id') == audio.parent.name
                and link.get('outcome') != outcome):
            link_feedback(audio, job_id, dict(audio_id=link['take_id'], request_id=link['request_id'],
                          sharing_fingerprint=link['fingerprint']), previous=link, outcome=outcome)
    except (OSError, ValueError, KeyError, AttributeError, RecursionError, DispatchBlocked):
        import logging
        logging.getLogger(__name__).warning("Could not update the saved feedback link.")


def local(request: Request):
    if request.url.hostname not in {'localhost', '127.0.0.1', '::1'} or request.headers.get('X-Vostavo-Client') != 'desktop':
        raise HTTPException(403, 'Use the local app.')


def install_takes(app, config):
    store = app.state.takes = Takes(config.app_data.recordings_dir)
    router = APIRouter(prefix='/v1/takes', dependencies=[Depends(local)], tags=['local-support'])

    @router.put('/{key}')
    async def put(key: str, request: Request):
        try:
            form, file = await parse_upload(request, config.app_data.recordings_dir, context=True,
                                            replay=store.path(key).is_dir())
            try:
                return await run_in_threadpool(store.save, key, file, TakeContext.model_validate_json(form['context']))
            finally:
                await form.close()
        except UploadRejected as error:
            raise HTTPException(error.status, error.message) from None
        except (ValueError, MultiPartException, RecursionError):
            raise HTTPException(400, 'Check the exercise details and choose playable audio.') from None

    @router.get('/{key}/audio')
    def playback(key: str):
        return FileResponse(store.audio(key), headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})

    router.add_api_route('', store.listing, methods=['GET'])
    router.add_api_route('/{key}', store.verified, methods=['GET'])
    router.add_api_route('/{key}', store.delete, methods=['DELETE'])
    from app_backend.take_transcription import Transcriptions
    jobs = app.state.transcriptions = Transcriptions(store)
    router.add_api_route('/{key}/transcript', jobs.status, methods=['GET'])
    router.add_api_route('/{key}/transcript', jobs.start, methods=['POST'])
    router.add_api_route('/{key}/transcript/cancel', jobs.cancel, methods=['POST'])
    app.include_router(router)
