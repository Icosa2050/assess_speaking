"""One reviewed, local-only text snapshot per saved-take assessment."""
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, UTC
from decimal import Decimal, ROUND_CEILING
from multiprocessing.connection import wait
from pathlib import Path
from typing import Literal
import csv
import threading
import time

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from app_backend.contracts import AssessmentCreateRequest, AssessmentCreateResponse
from app_backend.jobs import AssessmentBusyError, AssessmentIdentityConflictError, SHARING_CHANGED, _coerce_timestamp
from app_backend.journal import read_history, read_json
from app_backend.sharing import _fingerprint
from app_backend.takes import feedback_outcome, local
from app_core.cloud_policy import CloudPolicyError, SpendingLedger, SpendingLimitError, locked_file, read_settings, tutor_fallback_possible
from app_core.openrouter_cloud import PAID_TUTOR_TOTAL_DEADLINE_SEC, OpenRouterError, OpenRouterLimitError, quote_paid_tutor
from app_core.preference_lock import PREFERENCES_LOCK
from app_core.runtime_providers import runtime_base_url
from app_core.tutor_billing import tutor_request_may_bill, tutor_price_bound
from assessment_runtime.recording_policy import RecordingTooShortError, require_review_duration
from assessment_runtime.take_transcript import OutdatedTranscript, read_transcript, transcript_record, _digest
from assessment_runtime.tutor import tutor_prompt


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


class Approval(Acceptance):
    accepted_max_usd: str | None


@dataclass
class TakeInput:
    audio: Path
    lease: ExitStack
    checks: dict
    recorded_at: str
    previous: dict
    accepted_max_usd: str | None = None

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
    # Keep the saved route fingerprint, but disclose and price only destinations
    # that the worker can actually use for this first Tutor request.
    if route['fallback'] and route['analysis'] and not tutor_fallback_possible(
            route['analysis']['provider'], route['analysis']['mode']):
        route = {**route, 'fallback': None}
    if not route['available']:
        return dict(status='blocked', route=route)
    recent = engine.recent_recurring_errors(reports / 'history.csv', speaker_id=setup['speakerId'], language=language)
    checks = dict(transcript=transcript_record(record['sha256'], language, model, result)['checksum'],
                  history=_digest(recent))
    prompt_inputs = dict(transcript=result['text'], language=language,
                         feedback_language=record['context']['uiLocale'], target_cefr=setup['cefrLevel'],
                         theme=setup['themeLabel'], target_duration_sec=setup['durationSec'], recent_errors=recent)
    prompt = tutor_prompt(**prompt_inputs)
    dest = route['analysis']
    # Until per-text approval is available, even free online routes are external.
    forwards = dest['model'].strip().lower().endswith(('-cloud', ':cloud'))
    local_only = (not forwards and route['audio']['provider'] == 'local' and not route['fallback'] and dest['local']
                  and dest['provider'] in ('ollama', 'lmstudio', 'openai_compatible') and not dest['mode'])
    fingerprint = _fingerprint(dict(record=record, checks=checks, route=route['fingerprint'],
                                    price={'mode': dest['mode'], 'local': local_only}))
    return dict(status='ready' if local_only else 'approval_required', route=route,
                fingerprint=fingerprint, model=model, checks=checks, _prompt=prompt,
                shared_text={**prompt_inputs, 'transcript': result['text'].replace('"""', "'''")})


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
                dest['provider'], dest['model'], route_endpoint(dest)):
            return True
    return False


def route_endpoint(dest):
    host = dest['host']
    if ':' in host and not host.startswith('['):
        host = f'[{host}]'
    return (runtime_base_url(dest['provider'], None) if dest['provider'] in {'groq', 'chatgpt', 'xai'}
            else 'https://' + host)


def charge(root, link, outcome):
    cost = outcome.get('cost_usd')
    reservation = link.get('reservation_id')
    # A single ledger entry cannot replace the total across multiple completions.
    multiple = bool(outcome.get('multiple_completions') or (link.get('outcome') or {}).get('multiple_completions'))
    outcome.pop('multiple_completions', None)
    if reservation and not multiple:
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


def priced_snapshot(data, root, account_for):
    if data['status'] != 'approval_required':
        return data
    estimates = []
    recipient = data['route']['analysis']['provider']
    for dest in (data['route']['analysis'], data['route']['fallback']):
        if not dest:
            continue
        provider, model = dest['provider'], dest['model']
        endpoint = route_endpoint(dest)
        if tutor_request_may_bill(provider, model, endpoint) and provider == 'openrouter' and dest['mode'] != 'paid':
            return {**data, 'status': 'price_unavailable', 'reason': 'connect_openrouter'}
        try:
            def managed_quote():
                account, key = account_for(dest['connection_id'])
                settings = read_settings(root)
                if (account is None or account.provider_kind != provider or account.default_model != model or
                        settings.openrouter_modes.get(dest['connection_id']) != 'paid'):
                    raise OpenRouterError('The selected price route changed.')
                return quote_paid_tutor(root=root, connection=account, api_key=key,
                                        read_key=lambda: account_for(dest['connection_id'])[1],
                                        settings=settings, prompt=data['_prompt'])

            bound = tutor_price_bound(provider, model, endpoint, dest['mode'], managed_quote)
        except (OpenRouterLimitError, SpendingLimitError):
            return {**data, 'status': 'price_unavailable', 'reason': 'review_limit'}
        except (OpenRouterError, CloudPolicyError, OSError, ValueError):
            return {**data, 'status': 'price_unavailable', 'reason': 'price_unavailable'}
        if bound.status == 'unknown':
            return {**data, 'status': 'price_unavailable', 'reason': 'choose_tutor'}
        if bound.maximum_usd is not None:
            estimates.append(bound.maximum_usd)
            recipient = 'OpenRouter'
    exact = max(estimates, default=Decimal(0))
    shown = exact.quantize(Decimal('0.001'), rounding=ROUND_CEILING) if estimates else None
    return {**data, 'quote': dict(max_usd=str(shown) if shown is not None else None,
                                  recipient=recipient, status='verified' if estimates else 'no_charge')}


def install_take_feedback(app, sharing, runtime, history_payload, account_for, cloud_for_take):
    store = app.state.takes
    manager = app.state.job_manager
    reports = app.state.runtime_config.app_data.reports_dir
    root = app.state.runtime_config.app_data.root
    approvals = {}  # One process, short-lived, and never restored after app restart.
    app.state.take_approvals = approvals
    store.on_deleted = lambda key: approvals.pop(key, None)
    router = APIRouter(prefix='/v1/takes', dependencies=[Depends(local)], tags=['local-support'])

    def current(key, audio, audio_route='local'):
        speech = app.state.transcriptions
        with speech.lock:
            data = ({'status': 'transcribe_first'} if speech.active == key else
                    snapshot(store.read(key), audio, sharing({}, audio_route), reports))
        return data, read_settings(root).model_dump(mode='json')

    def existing(audio, body):
        link = link_for(audio)
        result = last(link)
        if result.get('status') == 'storage_error':
            raise HTTPException(409, {'code': 'storage_error'})
        if (result.get('status') in ('running', 'completed') and
                link.get('request_id') == body.request_id and link.get('fingerprint') == body.fingerprint):
            if result['status'] == 'completed':
                # The saved report outlives a failed or pruned job receipt.
                return dict(status='completed', assessment_id=link['assessment_id'])
            job = manager.peek_take_job(link['assessment_id'], link['take_id'])
            if job:
                return AssessmentCreateResponse(assessment_id=link['assessment_id'], status=job['status'])
        if body.request_id in link.get('prior_ids', []) or (body.request_id == link.get('request_id') and
                result.get('status') not in ('running', 'completed')):
            raise HTTPException(409, {'code': 'stale_request'})
        if result.get('can_retry') is False or (result.get('status') == 'running' and
                                                body.request_id != link.get('request_id')):
            raise HTTPException(409, {'code': 'busy'})
        if result.get('status') == 'completed':
            raise HTTPException(409, {'code': 'completed'})
        return None

    def valid_approval(key, request_id):
        accepted = approvals.get(key)
        now = time.time()
        if (not accepted or accepted['request_id'] != request_id or
                accepted['expires_at'] <= time.monotonic() or
                now < accepted['issued_at_wall'] or now >= accepted['expires_at_wall']):
            raise HTTPException(409, {'code': 'approval_required'})
        return accepted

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
            report_id = outcome['report_id']
            # A purged report may be requested again. A report still indexed in
            # history but unreadable must never be replaced by a second send.
            try:
                fields, rows = read_history(reports / 'history.csv')
                archived = read_json(app.state.journal.directory / 'trash.json', {})
                if ((reports / 'history.csv').exists() and 'session_id' not in fields) or not isinstance(archived, dict):
                    raise ValueError('Saved report index cannot be read')
                indexed = any(row.get('session_id') == report_id for row in rows) or report_id in archived
                if job and job.get('report_path') and Path(job['report_path']).exists():
                    indexed = True
            except (OSError, ValueError, UnicodeDecodeError, csv.Error):
                indexed = True
            outcome = {k: value for k, value in outcome.items() if k == 'cost_usd'}
            outcome.update(status='storage_error' if indexed else 'failed',
                           error='storage_error' if indexed else 'report_deleted')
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

    @router.get('/{key}/feedback')
    def preview(key: str):
        audio = store.audio(key)
        with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            link = link_for(audio)
            previous = last(link)
            if previous.get('status') in ('running', 'completed', 'storage_error') or previous.get('can_retry') is False:
                if link.get('request_id'):
                    previous['request_id'] = link['request_id']
                if previous.get('can_retry') is False and link.get('fingerprint'):
                    previous['fingerprint'] = link['fingerprint']
                if earlier_unknown(link, previous):
                    previous['earlier_unknown'] = True
                return previous
            first, settings = current(key, audio)
        # Price and key-limit lookups can take seconds. Never hold a take or
        # preferences lock across network I/O.
        data = priced_snapshot(first, root, account_for)
        audio = store.audio(key)
        with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            fresh, fresh_settings = current(key, audio)
            if (fresh.get('fingerprint') != first.get('fingerprint') or fresh['status'] != first['status'] or
                    fresh_settings != settings):
                raise HTTPException(409, {'code': 'sharing_changed'})
            link = link_for(audio)
            previous = last(link)
            if link.get('request_id'):
                previous['request_id'] = link['request_id']
            if previous.get('status') in ('running', 'completed', 'storage_error') or previous.get('can_retry') is False:
                if previous.get('can_retry') is False and link.get('fingerprint'):
                    previous['fingerprint'] = link['fingerprint']
                if earlier_unknown(link, previous):
                    previous['earlier_unknown'] = True
                return previous
            data.pop('checks', None)
            data.pop('_prompt', None)
            if data['status'] == 'ready':
                data.update(previous)
            else:
                data.update({k: previous[k] for k in ('request_id', 'may_have_charged', 'cost_usd', 'can_retry',
                                                      'dispatched_at', 'last_dispatched_at') if k in previous})
                if previous.get('status') in ('failed', 'cancelled', 'interrupted'):
                    data['earlier'] = {k: previous[k] for k in ('status', 'error') if k in previous}
                if link.get('earlier_unknown') and 'route' in data and not previous:
                    data['may_have_charged'] = possible_charge(data['route'])
            if earlier_unknown(link, previous):
                data['earlier_unknown'] = True
            return data

    @router.post('/{key}/feedback/approve')
    def approve(key: str, body: Approval):
        audio = store.audio(key)
        prior = last(link_for(audio))
        if prior.get('status') in ('running', 'completed', 'storage_error') or prior.get('can_retry') is False:
            raise HTTPException(409, {'code': 'storage_error' if prior.get('status') == 'storage_error'
                                      else 'completed' if prior.get('status') == 'completed' else 'busy'})
        with store.using(key) as audio, app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            link = link_for(audio)
            previous = last(link)
            if previous.get('status') in ('running', 'completed', 'storage_error') or previous.get('can_retry') is False:
                raise HTTPException(409, {'code': 'storage_error' if previous.get('status') == 'storage_error'
                                          else 'completed' if previous.get('status') == 'completed' else 'busy'})
            first, settings = current(key, audio)
            if first['status'] != 'approval_required' or first['fingerprint'] != body.fingerprint:
                raise HTTPException(409, {'code': first['status'] if first['status'] != 'approval_required'
                                          else 'sharing_changed'})
        data = priced_snapshot(first, root, account_for)
        with store.using(key) as audio, app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            link = link_for(audio)
            previous = last(link)
            if previous.get('status') in ('running', 'completed', 'storage_error') or previous.get('can_retry') is False:
                raise HTTPException(409, {'code': 'storage_error' if previous.get('status') == 'storage_error'
                                          else 'completed' if previous.get('status') == 'completed' else 'busy'})
            fresh, fresh_settings = current(key, audio)
            if (fresh['status'] != first['status'] or fresh.get('fingerprint') != first['fingerprint'] or
                    fresh_settings != settings):
                raise HTTPException(409, {'code': 'sharing_changed'})
            if data['status'] != 'approval_required' or data['fingerprint'] != body.fingerprint:
                raise HTTPException(409, {'code': data['status'] if data['status'] != 'approval_required'
                                          else 'sharing_changed'})
            if body.accepted_max_usd != data['quote']['max_usd']:
                raise HTTPException(409, {'code': 'price_changed'})
            now = time.time()
            approvals[key] = dict(request_id=body.request_id, fingerprint=body.fingerprint,
                                  accepted_max_usd=body.accepted_max_usd,
                                  route=data['route']['fingerprint'], expires_at=time.monotonic() + 600,
                                  issued_at_wall=now, expires_at_wall=now + 600)
            return {'request_id': body.request_id, 'expires_in_sec': 600}

    @router.post('/{key}/feedback')
    def submit(key: str, body: Acceptance, audio_route: Literal['local'] = Header(alias='X-Vostavo-Audio-Route')):
        replay = existing(store.audio(key), body)
        if replay is not None:
            return replay
        with store.using(key) as audio, app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
            replay = existing(audio, body)
            if replay is not None:
                return replay
            first, settings = current(key, audio, audio_route)
            if first['status'] == 'approval_required':
                valid_approval(key, body.request_id)
            elif first['status'] != 'ready':
                raise HTTPException(409, {'code': first['status']})
            if first['fingerprint'] != body.fingerprint:
                raise HTTPException(409, {'code': 'sharing_changed'})
        data = priced_snapshot(first, root, account_for) if first['status'] == 'approval_required' else first
        with ExitStack() as lease:
            audio = lease.enter_context(store.using(key))
            with app.state.chatgpt_auth.lock, PREFERENCES_LOCK:
                replay = existing(audio, body)
                if replay is not None:
                    return replay
                fresh, fresh_settings = current(key, audio, audio_route)
                if (fresh['status'] != first['status'] or fresh.get('fingerprint') != first['fingerprint'] or
                        fresh_settings != settings):
                    raise HTTPException(409, {'code': 'sharing_changed'})
                accepted_max = None
                if first['status'] == 'approval_required':
                    accepted = valid_approval(key, body.request_id)
                    if data['status'] != 'approval_required':
                        raise HTTPException(409, {'code': data['status']})
                    accepted_max = accepted['accepted_max_usd']
                    if accepted['fingerprint'] != body.fingerprint or accepted['route'] != data['route']['fingerprint']:
                        raise HTTPException(409, {'code': 'sharing_changed'})
                    if data['quote']['max_usd'] is not None and (accepted_max is None or
                            Decimal(data['quote']['max_usd']) > Decimal(accepted_max)):
                        raise HTTPException(409, {'code': 'price_changed'})
                record = store.read(key)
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
                    dest = data['route']['analysis']
                    if dest['provider'] in ('chatgpt', 'xai', 'groq') or (dest['provider'] == 'openrouter' and dest['mode']):
                        result = manager.submit(request, cloud_runtime=cloud_for_take(verify),
                                                take=TakeInput(audio, lease, data['checks'], record['context']['recordedAt'],
                                                               link_for(audio), accepted_max))
                    else:
                        result = manager.submit(request.model_copy(update={'llm_base_url': runtime().base_url}),
                            llm_connection_id=dest['connection_id'], direct_key_reader=verify,
                            take=TakeInput(audio, lease, data['checks'], record['context']['recordedAt'],
                                           link_for(audio), accepted_max))
                    approvals.pop(key, None)
                    return result
                except AssessmentIdentityConflictError:
                    raise HTTPException(409, {'code': 'sharing_changed'}) from None
                except AssessmentBusyError:
                    raise HTTPException(409, {'code': 'busy'}) from None

    app.include_router(router)
