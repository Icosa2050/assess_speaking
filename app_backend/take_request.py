"""One reviewed, local-only text snapshot per saved-take assessment."""
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from multiprocessing.connection import wait
from pathlib import Path
from typing import Literal
import threading

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from app_backend.contracts import AssessmentCreateRequest
from app_backend.jobs import AssessmentBusyError, AssessmentIdentityConflictError, SHARING_CHANGED, _coerce_timestamp
from app_backend.sharing import _fingerprint
from app_backend.takes import feedback_outcome, local
from app_core.cloud_policy import CloudPolicyError, SpendingLedger, locked_file
from app_core.openrouter_cloud import PAID_TUTOR_TOTAL_DEADLINE_SEC
from app_core.tutor_billing import tutor_request_may_bill
from app_core.preference_lock import PREFERENCES_LOCK
from assessment_runtime.recording_policy import RecordingTooShortError, require_review_duration
from assessment_runtime.take_transcript import OutdatedTranscript, read_transcript, transcript_record, _digest


class PreviewLedger(SpendingLedger):
    def check_budget(self, budget: float) -> None:
        # Atomic snapshots suffice for display. This route cannot authorize a paid send.
        self._checked_spending(datetime.now(UTC).strftime('%Y-%m'), budget)


class Acceptance(BaseModel, extra='forbid'):
    request_id: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,128}$')
    fingerprint: str = Field(pattern=r'^[a-f0-9]{64}$')


class FeedbackLink(Acceptance):
    take_id: str
    assessment_id: str = Field(pattern=r'^asmt_[0-9a-f]{32}$')
    prior_ids: list[str] = Field(default_factory=list)
    earlier_unknown: bool = False
    outcome: dict | None = None
    accepted_at: str | None = None
    dispatched_at: str | None = None
    last_dispatched_at: str | None = None
    cancel_requested: bool = False
    billable_sent: bool = False
    route: dict | None = None
    accepted_max_usd: str | None = None
    reservation_id: str | None = None


@dataclass
class TakeInput:
    audio: Path
    lease: ExitStack
    checks: dict
    recorded_at: str
    previous: dict

    def launched(self, process):
        # The pipe can close before the worker finishes saving its report.
        held = self.lease.pop_all()

        def release():
            with held:
                wait([process.sentinel])

        try:
            threading.Thread(target=release, daemon=True).start()
        except RuntimeError:
            process.terminate()
            release()
            raise


def snapshot(record, audio, route, reports):
    import assess_speaking as engine
    setup = record['context']['setup']
    language = setup['learningLanguage']
    try:
        require_review_duration(record['duration'])
        stored = read_transcript(audio, record['sha256'], language)
    except RecordingTooShortError:
        return {'status': 'too_short'}
    except OutdatedTranscript:
        stored = None
    if not stored:
        return {'status': 'transcribe_first'}
    model, result = stored
    if not result['text'].strip():
        return {'status': 'no_speech'}
    reason = engine.transcript_blocker(result, language, record['duration'])
    if reason:
        return {'status': reason}
    if not route['available']:
        return dict(status='blocked', route=route)
    recent = engine.recent_recurring_errors(reports / 'history.csv', speaker_id=setup['speakerId'], language=language)
    checks = dict(transcript=transcript_record(record['sha256'], language, model, result)['checksum'],
                  history=_digest(recent))
    dest = route['analysis']
    # Until per-text approval is available, even free online routes are external.
    forwards = dest['model'].strip().lower().endswith(('-cloud', ':cloud'))
    local_only = (not forwards and route['audio']['provider'] == 'local' and not route['fallback'] and dest['local']
                  and dest['provider'] in ('ollama', 'lmstudio', 'openai_compatible') and not dest['mode'])
    fingerprint = _fingerprint(dict(record=record, checks=checks, route=route['fingerprint'],
                                    price={'mode': dest['mode'], 'local': local_only}))
    return dict(status='ready' if local_only else 'approval_required', route=route,
                fingerprint=fingerprint, model=model, checks=checks)


def assessment(record, preview, request_id):
    context = record['context']
    setup = context['setup']
    dest = preview['route']['analysis']
    return AssessmentCreateRequest(request_id=request_id, sharing_fingerprint=preview['fingerprint'],
        audio_id=record['id'], input_method=context['inputMethod'], cached_only=True, whisper=preview['model'],
        provider=dest['provider'], llm_model=dest['model'], expected_language=setup['learningLanguage'],
        feedback_language=context['uiLocale'], speaker_id=setup['speakerId'], theme=setup['themeLabel'],
        task_family=setup['taskFamily'], target_duration_sec=setup['durationSec'], target_cefr=setup['cefrLevel'],
        prompt_id=setup['promptId'], prompt_text=setup['promptText'], retry_of_session_id=setup['retryOfSessionId'],
        label=setup['labelInput'])


def possible_charge(route):
    # Only for a damaged receipt. Intact receipts always describe the original route.
    for dest in (route['analysis'], route['fallback']):
        if dest and not dest['local'] and tutor_request_may_bill(
                dest['provider'], dest['model'], 'https://' + dest['host']):
            return True
    return False


def charge(root, link, outcome):
    cost = outcome.get('cost_usd')
    reservation = link.get('reservation_id')
    # A single ledger entry cannot replace the total across multiple completions.
    outcome.pop('multiple_completions', None)
    if reservation and not (link.get('outcome') or {}).get('multiple_completions'):
        ledger = SpendingLedger(root)
        try:
            with locked_file(ledger.lock):
                row = ledger._read()['requests'].get(reservation)
            if row and row['status'] == 'reported':
                cost = float(row['amount'])
        except (OSError, CloudPolicyError):
            pass  # An unreadable record is never evidence of a zero charge.
    if cost is not None:
        outcome['cost_usd'] = cost
    outcome['may_have_charged'] = bool(link.get('billable_sent', link.get('accepted_max_usd') is not None)
                                       and cost != 0)


def earlier_unknown(link, previous):
    # Only an explicit null on the receipt proves no dispatch. Older receipts
    # lack the field and the public outcome normalizes both cases to null.
    unsent = 'dispatched_at' in link and link['dispatched_at'] is None
    return link.get('earlier_unknown', False) or (previous.get('status') == 'interrupted' and not unsent)


def install_take_feedback(app, sharing, runtime, history_payload):
    store = app.state.takes
    manager = app.state.job_manager
    reports = app.state.runtime_config.app_data.reports_dir
    router = APIRouter(prefix='/v1/takes', dependencies=[Depends(local)], tags=['local-support'])

    def link_for(audio):
        path = audio.parent / 'feedback.json'
        try:
            if not path.is_symlink():
                link = FeedbackLink.model_validate_json(path.read_bytes())
                outcome = link.outcome
                if outcome is not None and (outcome.get('status') not in ('failed', 'cancelled', 'interrupted', 'completed')
                        or (outcome['status'] == 'completed' and not outcome.get('report_id'))):
                    return {'earlier_unknown': True}
                if link.take_id == audio.parent.name:
                    return link.model_dump(exclude_unset=True)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            pass
        return {'earlier_unknown': True}

    def job_outcome(link):
        if not (job_id := link.get('assessment_id')):
            return {}
        job = manager.peek_take_job(job_id, link['take_id'])
        first = link.get('dispatched_at')
        latest = link.get('last_dispatched_at') or first
        if job and job['status'] in ('queued', 'running'):
            running = dict(status='running', assessment_id=job_id, accepted_at=link.get('accepted_at') or job.get('created_at'),
                           dispatched_at=first, last_dispatched_at=latest)
            if first and link.get('cancel_requested'):
                running['cancel_requested'] = True
            return running
        if job:
            outcome = feedback_outcome(job['status'], job.get('payload'), (job.get('error') or {}).get('code'))
            if 'cost_usd' in (link.get('outcome') or {}):
                outcome['cost_usd'] = link['outcome']['cost_usd']
        else:
            outcome = dict(link.get('outcome') or dict(status='interrupted'))
        if outcome['status'] == 'completed' and not history_payload(outcome['report_id']):
            return {}
        if outcome['status'] in ('failed', 'cancelled', 'interrupted'):
            # History can commit before the final journal append or worker exit.
            report_id = job_id.removeprefix('asmt_')
            if history_payload(report_id):
                completed = dict(status='completed', report_id=report_id)
                cost = outcome.get('cost_usd')
                if cost is None:
                    cost = (link.get('outcome') or {}).get('cost_usd')
                if cost is not None:
                    completed['cost_usd'] = cost
                return completed
        if outcome['status'] == 'interrupted':
            outcome.update(dispatched_at=first, last_dispatched_at=latest)
        return outcome

    def last(link):
        outcome = job_outcome(link)
        if outcome:
            charge(app.state.runtime_config.app_data.root, link, outcome)
        if outcome.get('status') == 'interrupted':
            stamp = _coerce_timestamp(outcome['last_dispatched_at'])
            age = (datetime.now(UTC) - stamp).total_seconds() if stamp else -1
            outcome['can_retry'] = not (outcome['may_have_charged'] and 0 <= age < PAID_TUTOR_TOTAL_DEADLINE_SEC + 5)
        return outcome

    def check(key, record, audio):
        speech = app.state.transcriptions
        with speech.lock:
            if speech.active == key:
                return {'status': 'transcribe_first'}
            return snapshot(record, audio, sharing(), reports)

    @router.get('/{key}/feedback')
    def preview(key: str):
        record = store.read(key)
        audio = store.audio(key, record)
        with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            link = link_for(audio)
            previous = last(link)
            if link.get('request_id'):
                previous['request_id'] = link['request_id']
            if previous.get('status') in ('running', 'completed'):
                data = previous
            else:
                data = check(key, record, audio)
                data.pop('checks', None)
                if data['status'] == 'ready':
                    data.update(previous)
                else:
                    data.update({k: previous[k] for k in ('request_id', 'may_have_charged', 'cost_usd', 'can_retry',
                                                          'dispatched_at', 'last_dispatched_at') if k in previous})
                if link.get('earlier_unknown') and 'route' in data and not previous:
                    data['may_have_charged'] = possible_charge(data['route'])
            if earlier_unknown(link, previous):
                data['earlier_unknown'] = True
            return data

    @router.post('/{key}/feedback')
    def submit(key: str, body: Acceptance, audio_route: Literal['local'] = Header(alias='X-Vostavo-Audio-Route')):
        with ExitStack() as lease, app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            audio = lease.enter_context(store.using(key))
            link = link_for(audio)
            result = last(link)
            if result.get('can_retry') is False:
                raise HTTPException(409, {'code': 'busy'})
            previous = result.get('status')
            if body.request_id in link.get('prior_ids', []) or (
                    body.request_id == link.get('request_id') and previous not in ('running', 'completed')):
                raise HTTPException(409, {'code': 'stale_request'})
            if previous == 'running' and body.request_id != link.get('request_id'):
                raise HTTPException(409, {'code': 'busy'})
            if previous == 'completed':
                if link.get('request_id') == body.request_id and link.get('fingerprint') == body.fingerprint:
                    return dict(status='completed', assessment_id=link['assessment_id'])
                raise HTTPException(409, {'code': 'completed'})
            record = store.read(key)
            data = check(key, record, audio)
            if data['status'] != 'ready':
                raise HTTPException(409, {'code': data['status']})
            if data['fingerprint'] != body.fingerprint:
                raise HTTPException(409, {'code': 'sharing_changed'})
            request = assessment(record, data, body.request_id)

            def verify():
                with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
                    try:
                        fresh = snapshot(store.verified(key), audio, sharing(), reports)
                    except (OSError, HTTPException):
                        raise CloudPolicyError(SHARING_CHANGED) from None
                    if fresh['status'] == 'transcribe_first':
                        raise OutdatedTranscript()
                    if fresh.get('fingerprint') != body.fingerprint:
                        raise CloudPolicyError(SHARING_CHANGED)
                    return runtime().api_key

            try:
                return manager.submit(request.model_copy(update={'llm_base_url': runtime().base_url}),
                    llm_connection_id=data['route']['analysis']['connection_id'], direct_key_reader=verify,
                    take=TakeInput(audio, lease, data['checks'], record['context']['recordedAt'], link))
            except AssessmentIdentityConflictError:
                raise HTTPException(409, {'code': 'sharing_changed'}) from None
            except AssessmentBusyError:
                raise HTTPException(409, {'code': 'busy'}) from None

    app.include_router(router)
