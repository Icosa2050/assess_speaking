"""Real API, spawned assessment, private broker, validation and report persistence."""
import csv
import json
import os
from pathlib import Path

import pytest

from tests.helpers.cloud_harness import backend


@pytest.mark.parametrize('mode', ['timeout-paid', 'server-paid', 'refusal-content-paid',
                                  'credits-charged-paid', 'no-choices-paid'])
@pytest.mark.parametrize('language', ['en', 'it'])
def test_failed_paid_tutor_request_retains_take_and_charge_context(tmp_path, mode, language):
    from app_core.cloud_policy import SpendingLedger
    with backend(tmp_path, mode, language) as app:
        _, paid = app.configure()
        app.request('POST', f'/v1/runtime/settings/connections/{paid}/default')
        status = app.wait(app.submit(language=language, paid=True))
        assert status['status'] == 'completed'
        assert status['payload']['transcript_full']
        report = status['payload']['report']
        assert 'llm_unavailable' in report['warnings'] and report['tutor'] is None
        failure = report['input']['cloud_routes'][-1]
        assert {key: failure[key] for key in ('provider', 'model', 'failure')} == {
            'provider': 'openrouter', 'model': 'vendor/paid', 'failure': 'llm_unavailable'}
        expected_cost = {'no-choices-paid': .01, 'server-paid': .021,
                         'refusal-content-paid': .014, 'credits-charged-paid': .005}.get(mode)
        assert failure['cost_usd'] == expected_cost
        if failure['cost_usd'] is not None:
            assert SpendingLedger(tmp_path / 'app').summary()['spent_usd'] == failure['cost_usd']
        assert len([item for item in app.dispatches() if item['phase'] == 'tutor']) == 1
        assert app.api.get(f"/v1/history/{report['session_id']}/audio").is_success


@pytest.mark.parametrize('mode', ['refusal-paid', 'credits-paid', 'guardrail-paid', 'connect-paid'])
@pytest.mark.parametrize('language', ['en', 'it'])
def test_rejected_paid_tutor_request_shows_no_charge_claim(tmp_path, mode, language):
    from app_core.cloud_policy import SpendingLedger
    with backend(tmp_path, mode, language) as app:
        _, paid = app.configure()
        app.request('POST', f'/v1/runtime/settings/connections/{paid}/default')
        status = app.wait(app.submit(language=language, paid=True))
        assert status['status'] == 'completed'
        report = status['payload']['report']
        assert 'llm_unavailable' in report['warnings'] and report['tutor'] is None
        assert not any(route.get('failure') == 'llm_unavailable' for route in report['input']['cloud_routes'])
        assert SpendingLedger(tmp_path / 'app').summary()['spent_usd'] == 0
        assert len([item for item in app.dispatches() if item['phase'] == 'tutor']) == 1
        if mode == 'guardrail-paid':
            assert 'guardrail' in ' '.join(report['errors']).lower()
        if mode == 'credits-paid':
            assert 'insufficient credits' in ' '.join(report['errors']).lower()


@pytest.mark.parametrize('mode', ['free', 'paid-fallback', 'disabled', 'auth', 'schema', 'unknown', 'resume', 'chatgpt'])
def test_real_cloud_pipeline(tmp_path, mode):
    with backend(tmp_path, mode) as app:
        app.configure(chatgpt=mode == 'chatgpt', fallback=mode == 'paid-fallback')
        identity = app.submit(chatgpt=mode == 'chatgpt')
        status = app.wait(identity)
        assert status['status'] == 'completed', status.get('error')
        job = json.loads((tmp_path / 'app/jobs' / (identity + '.json')).read_text())
        report = job['payload']
        calls = app.dispatches()
        assert sum(c['phase'] == 'asr' for c in calls) == 1
        guard_pids = {json.loads(line)['pid'] for line in (tmp_path / 'guards.jsonl').read_text().splitlines()}
        assert app.process.pid in guard_pids
        assert job['worker_pid'] in guard_pids
        assert report['report']['input']['asr_provider'] != 'groq'
        sid = report['report']['session_id']
        assert app.api.get(f'/v1/history/{sid}/audio').status_code == 200
        history = app.request('GET', '/v1/history')
        assert len(history['items']) == 1
        assert Path(job['report_path']).is_file()
        assert 'fixture-analysis' not in json.dumps(job)
        generations = [c for c in calls if c['phase'] == 'tutor']
        if mode in ('disabled', 'auth', 'schema', 'unknown', 'resume'):
            assert all(c['route'] == 'free' for c in generations)
            assert report['report'].get('tutor') is None
            assert report['report']['scores']['llm'] is None
        else:
            assert report['report'].get('tutor'), report['report'].get('warnings')
            assert report['report'].get('coaching')
        if mode == 'paid-fallback':
            assert [(c['phase'], c['route']) for c in generations] == [('tutor', 'free'), ('tutor', 'paid')]
            assert all(c.get('reserved_before_post') for c in generations if c['route'] == 'paid')
            spending = app.request('GET', '/v1/runtime/cloud')['spending']
            assert spending['spent_usd'] == .01 and spending['reserved_usd'] == 0
        if mode == 'resume':
            old_path = Path(job['report_path'])
            old_timestamp = report['meta']['timestamp']
            before = [(c['phase'], c['route']) for c in calls]
            app.set_scenario('free')
            new = app.request('POST', f'/v1/assessments/{identity}/resume', json={'request_id': 'fixture-resume', 'cloud_feedback_consent': True})
            resumed = app.wait(new['assessment_id'])
            assert resumed['status'] == 'completed'
            final = json.loads((tmp_path / 'app/jobs' / (new['assessment_id'] + '.json')).read_text())['payload']
            assert final['report']['session_id'] == sid
            assert final['meta']['timestamp'] == old_timestamp
            assert final['report'].get('tutor')
            after = app.dispatches()[len(before):]
            assert [(c['phase'], c['route']) for c in after if c['phase'] != 'other'] == [('tutor', 'free')]
            assert old_path.is_file()
            assert len(app.request('GET', '/v1/history')['items']) == 1


@pytest.mark.parametrize('language', ['en', 'it'])
def test_paid_cutoff_keeps_reported_charge_with_retained_take(tmp_path, language):
    from app_core.cloud_policy import SpendingLedger
    with backend(tmp_path, 'cutoff-paid', language) as app:
        _, paid = app.configure()
        app.request('POST', f'/v1/runtime/settings/connections/{paid}/default')
        status = app.wait(app.submit(language=language, paid=True))
        assert status['status'] == 'completed'
        assert status['payload']['transcript_full']
        report = status['payload']['report']
        assert 'paid_tutor_output_limit' in report['warnings'] and report['tutor'] is None
        assert report['input']['cloud_routes'][-1]['cost_usd'] == .063
        assert report['input']['cloud_routes'][-1]['failure'] == 'paid_tutor_output_limit'
        assert report['input']['cloud_routes'][-1]['provider'] == 'openrouter'
        assert report['input']['cloud_routes'][-1]['model'] == 'vendor/paid'
        assert SpendingLedger(tmp_path / 'app').summary()['spent_usd'] == .063
        assert len([item for item in app.dispatches() if item['phase'] == 'tutor']) == 1
        assert app.api.get(f"/v1/history/{report['session_id']}/audio").is_success
        app.set_scenario('free', language)
        retry = app.request('POST', f"/v1/assessments/{status['assessment_id']}/resume", json={
            'request_id': 'fixture-fresh-consent', 'cloud_feedback_consent': True})
        recovered = app.wait(retry['assessment_id'])
        assert recovered['payload']['report']['tutor']
        assert [item['phase'] for item in app.dispatches() if item['phase'] in {'asr', 'tutor'}] == [
            'asr', 'tutor', 'tutor']


@pytest.mark.parametrize('language', ['en', 'it'])
@pytest.mark.parametrize('groq_asr', [False, True])
@pytest.mark.parametrize('invalid_mode', ['schema', 'plain-paid', 'broken-paid', 'empty-paid'])
def test_invalid_paid_reply_requires_fresh_consent_without_retranscribing(tmp_path, language, groq_asr, invalid_mode):
    with backend(tmp_path, invalid_mode, language) as app:
        _, paid = app.configure(groq_asr=groq_asr)
        app.request('POST', f'/v1/runtime/settings/connections/{paid}/default')
        identity = app.submit(language=language, paid=True)
        status = app.wait(identity)
        assert status['status'] == 'completed'
        report = status['payload']['report']
        assert report['tutor'] is None and 'paid_tutor_invalid_answer' in report['warnings']
        assert status['payload']['transcript_full']
        assert app.api.get(f"/v1/history/{report['session_id']}/audio").is_success
        assert report['input']['cloud_routes'][-1]['cost_usd'] == .01
        assert report['input']['cloud_routes'][-1]['failure'] == 'paid_tutor_invalid_answer'
        assert report['input']['cloud_routes'][-1]['provider'] == 'openrouter'
        assert report['input']['cloud_routes'][-1]['model'] == 'vendor/paid'
        before = app.dispatches()
        assert len([item for item in before if item['phase'] == 'tutor']) == 1
        route = app.request('GET', f'/v1/assessments/{identity}/resume-route')
        refused = app.api.post(f'/v1/assessments/{identity}/resume', json={
            'request_id': 'fixture-no-consent', 'sharing_fingerprint': route['fingerprint'],
            'cloud_feedback_consent': False})
        assert refused.status_code == 400
        assert app.dispatches() == before
        app.set_scenario('free', language)
        retry = app.request('POST', f'/v1/assessments/{identity}/resume', json={
            'request_id': 'fixture-fresh-consent', 'cloud_feedback_consent': True})
        recovered = app.wait(retry['assessment_id'])
        assert recovered['payload']['report']['tutor']
        assert [item['phase'] for item in app.dispatches() if item['phase'] in {'asr', 'tutor'}] == [
            'asr', 'tutor', 'tutor']


def test_invalid_paid_fallback_answer_does_not_send_repair(tmp_path):
    with backend(tmp_path, 'paid-fallback-schema') as app:
        app.configure(fallback=True)
        status = app.wait(app.submit())
        report = status['payload']['report']
        assert report['tutor'] is None and 'paid_tutor_invalid_answer' in report['warnings']
        sends = [item['route'] for item in app.dispatches() if item['phase'] == 'tutor']
        assert sends == ['free', 'paid']


def test_cutoff_paid_fallback_reports_actual_model_and_one_charge(tmp_path):
    from app_core.cloud_policy import SpendingLedger
    with backend(tmp_path, 'cutoff-paid-fallback') as app:
        app.configure(fallback=True)
        status = app.wait(app.submit())
        report = status['payload']['report']
        assert report['tutor'] is None and 'paid_tutor_output_limit' in report['warnings']
        assert report['input']['cloud_routes'][-1] == {
            'provider': 'openrouter', 'model': 'vendor/paid',
            'cost_usd': .063, 'failure': 'paid_tutor_output_limit'}
        assert SpendingLedger(tmp_path / 'app').summary()['spent_usd'] == .063
        assert [item['route'] for item in app.dispatches() if item['phase'] == 'tutor'] == ['free', 'paid']


@pytest.mark.parametrize('language', ['en', 'it'])
def test_manual_paid_format_refusal_keeps_take_and_does_not_retry(tmp_path, language):
    with backend(tmp_path, 'format-refusal', language) as app:
        _, paid = app.configure(groq_asr=True)
        app.request('POST', f'/v1/runtime/settings/connections/{paid}/default')
        settings = app.request('GET', '/v1/runtime/cloud')['settings']
        settings['openrouter_modes'].pop(paid)
        app.request('PUT', '/v1/runtime/cloud', json=settings)
        status = app.wait(app.submit(language=language, paid=True))
        assert status['status'] == 'completed'
        report = status['payload']['report']
        assert status['payload']['transcript_full'] and report['tutor'] is None
        assert 'paid_tutor_format_unsupported' in report['warnings']
        assert report['input']['llm_connection_id'] == paid
        assert [item['phase'] for item in app.dispatches() if item['phase'] in {'asr', 'tutor'}] == [
            'asr', 'tutor']
        assert app.api.get(f"/v1/history/{report['session_id']}/audio").is_success


def test_legacy_cloud_resume_requires_consent_in_current_request(tmp_path):
    with backend(tmp_path, 'resume') as app:
        app.configure()
        identity = app.submit()
        assert app.wait(identity)['status'] == 'completed'
        job_path = tmp_path / 'app/jobs' / (identity + '.json')
        prior = json.loads(job_path.read_text())
        prior['request'].pop('cloud_feedback_consent')
        job_path.write_text(json.dumps(prior))
        route = app.api.get(f'/v1/assessments/{identity}/resume-route').json()
        body = {'request_id': 'fixture-legacy-resume', 'sharing_fingerprint': route['fingerprint']}
        refused = app.api.post(f'/v1/assessments/{identity}/resume', json=body)
        assert refused.status_code == 400
        assert 'Confirm cloud Tutor sharing' in refused.text
        app.set_scenario('free')
        created = app.request('POST', f'/v1/assessments/{identity}/resume', json={**body, 'cloud_feedback_consent': True})
        assert app.wait(created['assessment_id'])['payload']['report'].get('tutor')


def test_groq_language_uncertainty_withholds_grade_and_positive_coaching(tmp_path):
    with backend(tmp_path, 'free') as app:
        _, paid = app.configure(groq_asr=True)
        app.request('POST', f'/v1/runtime/settings/connections/{paid}/default')
        identity = app.submit(paid=True)
        status = app.wait(identity)
        assert status['status'] == 'completed', status.get('error')
        report = status['payload']['report']
        assert report['input']['asr_provider'] == 'groq'
        assert 'cloud_asr_preview' in report['warnings']
        assert report['requires_human_review']
        assert report['eligibility']['state'] == 'content_unverified'
        assert status['summary']['score_overall'] is None
        assert not any(c['phase'] == 'coaching' for c in app.dispatches())
        assert report['checks']['language_pass'] is None


def test_free_tutor_keeps_audio_local_when_groq_asr_was_saved(tmp_path):
    with backend(tmp_path, 'free') as app:
        app.configure(groq_asr=True)
        identity = app.submit()
        status = app.wait(identity)
        assert status['status'] == 'completed', status.get('error')
        report = status['payload']['report']
        assert report['input']['asr_provider'] == 'faster_whisper'
        assert {c['route'] for c in app.dispatches() if c['phase'] == 'asr'} == {'local'}


@pytest.mark.parametrize('language', ['en', 'it'])
@pytest.mark.parametrize('fallback', [False, True])
def test_limit_after_ready_keeps_take_and_recovery_action(tmp_path, language, fallback):
    scenario = 'paid-fallback' if fallback else 'free'
    with backend(tmp_path, scenario) as app:
        app.set_scenario(scenario, language)
        _, paid = app.configure(fallback=fallback)
        if not fallback:
            app.request('POST', f'/v1/runtime/settings/connections/{paid}/default')
        settings = app.request('GET', '/v1/runtime/cloud')['settings']
        app.request('PUT', '/v1/runtime/cloud', json={**settings, 'monthly_budget_usd': 0.001})
        assert app.request('GET', '/v1/readiness')['tutor']['can_request']
        identity = app.submit(language=language, paid=not fallback)
        status = app.wait(identity)
        assert status['status'] == 'failed' and status['error']['code'] == 'review_limit'
        assert not app.request('GET', '/v1/history')['items']
        assert [c['route'] for c in app.dispatches() if c['phase'] == 'tutor'] == (['free'] if fallback else [])
        app.request('PUT', '/v1/runtime/cloud', json={**settings, 'monthly_budget_usd': 5})
        retry = app.request('POST', f'/v1/assessments/{identity}/resume', json={'cloud_feedback_consent': True})
        resumed = app.wait(retry['assessment_id'])
        assert resumed['status'] == 'completed' and resumed['payload']['transcript_full']
        report = resumed['payload']['report']
        assert report['tutor'] and app.api.get(f"/v1/history/{report['session_id']}/audio").is_success
        assert sum(c['phase'] == 'asr' for c in app.dispatches()) == 1
        assert [c['route'] for c in app.dispatches() if c['phase'] == 'tutor'] == (['free', 'free', 'paid'] if fallback else ['paid'])


@pytest.mark.parametrize('unreadable', [False, True])
@pytest.mark.parametrize('chatgpt', [False, True])
def test_unusable_paid_budget_does_not_block_primary(tmp_path, unreadable, chatgpt):
    from app_core.cloud_policy import SpendingLedger

    with backend(tmp_path, 'chatgpt' if chatgpt else 'free') as app:
        _, paid = app.configure(chatgpt=chatgpt, fallback=True)
        ledger = SpendingLedger(tmp_path / 'app')
        if unreadable:
            ledger.path.write_text('{')
        else:
            ledger.reserve(5, 5, paid)
        assert app.request('GET', '/v1/readiness')['tutor']['can_request']
        route = app.request('GET', '/v1/runtime/sharing')
        assert route['available'] and route['fallback']['connection_id'] == paid
        status = app.wait(app.submit(chatgpt=chatgpt))
        assert status['status'] == 'completed' and status['payload']['report']['tutor']
        assert [c['route'] for c in app.dispatches() if c['phase'] == 'tutor'] == ['free']


@pytest.mark.parametrize('language', ['en', 'it'])
@pytest.mark.parametrize('paid', [False, True])
def test_lookup_outage_keeps_assessment_without_limit_action(tmp_path, language, paid):
    with backend(tmp_path, 'free') as app:
        _, account = app.configure()
        if paid:
            app.request('POST', f'/v1/runtime/settings/connections/{account}/default')
        app.set_scenario('key-outage' if paid else 'lookup-outage', language)
        status = app.wait(app.submit(language=language, paid=paid))
        assert status['status'] == 'completed' and status['payload']['transcript_full']
        report = status['payload']['report']
        assert not report.get('tutor') and 'llm_unavailable' in report['warnings']
        assert not any(route.get('failure') == 'llm_unavailable' for route in report['input']['cloud_routes'])
        assert 'review_limit' not in report.get('errors', [])
        assert app.api.get(f"/v1/history/{report['session_id']}/audio").is_success
        assert any(c.get('path', '').endswith('/key' if paid else '/models') for c in app.dispatches())
        assert not any(c['phase'] in {'tutor', 'rubric', 'coaching'} for c in app.dispatches())
        assert not app.request('GET', '/v1/runtime/cloud')['spending']['reserved_usd']


def test_unreadable_spending_keeps_settings_editable_and_blocks_paid_fallback(tmp_path):
    with backend(tmp_path, 'paid-fallback') as app:
        app.configure(fallback=True)
        path = tmp_path / 'app/cloud-spending.json'
        route = '/v1/runtime/cloud'
        settings = app.request('GET', route)['settings']
        malformed = {'month': '2000-01', 'amount': '0', 'connection_id': 'source', 'status': 'lost'}
        for damage in ['{', '{"version":2,"requests":{}}',
                       json.dumps({'version': 1, 'requests': {'a' * 32: malformed}})]:
            path.write_text(damage)
            settings['monthly_budget_usd'] += 1
            for reply in [app.request('GET', route), app.request('PUT', route, json=settings)]:
                assert reply['spending'] == {'status': 'unreadable'}
            assert app.request('GET', route)['settings'] == settings and path.read_text() == damage
        status = app.wait(app.submit())
        assert status['error']['code'] == 'review_limit'
        assert [c['route'] for c in app.dispatches() if c['phase'] == 'tutor'] == ['free']
        assert path.read_text() == damage
