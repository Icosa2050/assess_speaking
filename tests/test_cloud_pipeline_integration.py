"""Real API, spawned assessment, private broker, validation and report persistence."""
import csv
import json
import os
from pathlib import Path

import pytest

from tests.helpers.cloud_harness import backend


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
def test_limit_after_ready_keeps_take_and_recovery_action(tmp_path, language):
    with backend(tmp_path, 'free') as app:
        app.set_scenario('free', language)
        _, paid = app.configure()
        app.request('POST', f'/v1/runtime/settings/connections/{paid}/default')
        settings = app.request('GET', '/v1/runtime/cloud')['settings']
        app.request('PUT', '/v1/runtime/cloud', json={**settings, 'monthly_budget_usd': 0.001})
        assert app.request('GET', '/v1/readiness')['tutor']['can_request']
        status = app.wait(app.submit(language=language, paid=True))
        assert status['status'] == 'completed'
        report = status['payload']['report']
        assert 'review_limit' in report['errors'] and 'llm_unavailable' in report['warnings']
        assert status['payload']['transcript_full']
        assert app.api.get(f"/v1/history/{report['session_id']}/audio").is_success
        assert not any(c['phase'] == 'tutor' for c in app.dispatches())
