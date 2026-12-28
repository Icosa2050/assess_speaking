"""Saved selection and explicit intent at the local account boundary."""
from decimal import Decimal
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app_backend.app import _load_persisted_state, create_app
from app_backend.config import build_backend_runtime_config
from app_core.cloud_policy import CloudSettings, SpendingLedger, read_settings, write_settings
from app_core.secret_store import delete_secret, get_secret, set_secret
from assessment_runtime.theme_library import load_workspace_prefs, save_workspace_prefs
from scripts.journey_keyring import MemoryKeyring


MODELS = [{'slug': 'one'}, {'slug': 'two'}]
ACCOUNT = {'connection_id': 'chat', 'secret_ref': 'chat-ref'}
CHAT = {**ACCOUNT, 'provider_kind': 'chatgpt', 'default_model': 'one', 'auth_mode': 'bearer'}
ROUTER = {'connection_id': 'router', 'provider_kind': 'openrouter', 'default_model': 'vendor/model',
          'auth_mode': 'bearer', 'secret_ref': 'router-ref', 'provider_metadata': {'auth': 'openrouter-pkce'}}
HEADERS = {'X-Vostavo-Client': 'desktop'}


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(MemoryKeyring, '_secrets', {})
    monkeypatch.setattr('keyring.core._keyring_backend', MemoryKeyring())
    monkeypatch.setattr('app_core.secret_store._SESSION_SECRETS', {})
    monkeypatch.delenv('VOSTAVO_DEV_LOCAL_TUTOR', raising=False)
    monkeypatch.setattr('app_core.chatgpt_auth.cached_access_token', lambda _: 'fixture')
    config = build_backend_runtime_config(app_data_dir=tmp_path / 'app', cache_dir=tmp_path / 'cache', port=8765)
    _load_persisted_state(config)
    set_secret('router-ref', 'fixture')
    return config


def seed(config, active, connections):
    save_workspace_prefs(config.app_data.reports_dir, {
        'connections': connections, 'active_connection_id': active, 'tutor_intent': 'local', 'tutor_revision': 5,
    })


@pytest.mark.parametrize('flow', ['openrouter', 'chatgpt-new', 'chatgpt-reconnect'])
@pytest.mark.parametrize('case', ['none', 'usable', 'no-key', 'no-model', 'disabled', 'unsupported',
                                  'test-failed', 'limit', 'missing-access', 'unavailable-model'])
def test_sign_in_keeps_a_usable_active_account(config, flow, case):
    active = dict(ROUTER)
    if case == 'no-key':
        active['secret_ref'] = 'absent'
    elif case == 'no-model':
        active['default_model'] = ''
    elif case == 'disabled':
        active.update(provider_kind='ollama', base_url='http://localhost:11434', is_local=True, auth_mode='none')
    elif case == 'unsupported':
        active['provider_kind'] = 'unsupported'
    elif case == 'test-failed':
        active['last_test_status'] = 'failed'
    connections = [] if case == 'none' else [active]
    if flow == 'chatgpt-reconnect':
        connections.append(CHAT)
    seed(config, '__missing__' if case == 'none' else 'router', connections)
    modes = {} if case in {'none', 'missing-access'} else {'router': 'free' if case == 'unavailable-model' else 'paid'}
    cloud = CloudSettings(openrouter_modes=modes, monthly_budget_usd=1)
    write_settings(config.app_data.root, cloud)
    if case == 'limit':
        SpendingLedger(config.app_data.root).reserve(Decimal('1'), 1, 'router')
    app = create_app(config)
    if flow == 'openrouter':
        identity, activated = app.state.openrouter_auth.publish('fixture')
    else:
        identity = 'chat'
        activated = app.state.chatgpt_auth.on_connected(ACCOUNT, MODELS, True)
    replace = case in {'none', 'no-key', 'no-model', 'disabled', 'unsupported'}
    prefs = load_workspace_prefs(config.app_data.reports_dir)
    assert prefs['active_connection_id'] == (identity if replace else 'router')
    assert activated is replace
    assert prefs['tutor_intent'] == 'local'
    assert read_settings(config.app_data.root) == cloud
    assert sum(c['connection_id'] == identity for c in prefs['connections']) == 1


@pytest.mark.parametrize('flow', ['openrouter', 'chatgpt', 'manual'])
def test_first_unchanged_save_preserves_selection_revision(config, monkeypatch, flow):
    app = create_app(config)
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'ready')
    with TestClient(app, base_url='http://127.0.0.1:8765', headers=HEADERS) as api:
        path = '/v1/runtime/settings'
        if flow == 'chatgpt':
            assert app.state.chatgpt_auth.on_connected(ACCOUNT, MODELS, True)
        elif flow == 'openrouter':
            identity, _ = app.state.openrouter_auth.publish('fixture')
            result = api.post(f'/v1/runtime/cloud/openrouter/connections/{identity}/access',
                              json={'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1})
            assert result.status_code == 200
        else:
            assert api.put(path, json={'connection': {'provider_choice': 'openrouter', 'label': 'Manual',
                'model': 'vendor/model', 'base_url': 'https://openrouter.ai/api/v1', 'api_key': 'fixture'}}).status_code == 200

        before = api.get(path).json()
        account = next(c for c in before['connections'] if c['connection_id'] == before['active_connection_id'])
        draft = {key: account[key] for key in ('connection_id', 'provider_choice', 'label', 'base_url', 'model',
                                               'openrouter_http_referer', 'openrouter_app_title')}
        result = api.put(path, json={'connection': draft})
        assert result.status_code == 200
        assert result.json()['tutor_revision'] == before['tutor_revision']
        assert result.json()['connections'] == before['connections']
        assert 'needs_test' not in account['provider_metadata']
        if flow == 'openrouter':
            renamed = api.put(path, json={'connection': dict(draft, label='Renamed')})
            assert renamed.json()['tutor_revision'] == before['tutor_revision'] + 1
            assert 'needs_test' not in renamed.json()['connections'][0]['provider_metadata']


# ChatGPT edits go through the live model picker. Its other account fields aren't editable.
ROUTER_EDITS = ('unchanged', 'label', 'model', 'referer', 'title', 'replace', 'clear', 'clear-then-type', 'endpoint')
SAVE_CASES = [(kind, edit) for kind in ('signed', 'tested', 'untested') for edit in ROUTER_EDITS]
SAVE_CASES += [('chatgpt', edit) for edit in ('unchanged', 'model', 'model-failed')]


@pytest.mark.parametrize('kind,edit', SAVE_CASES)
def test_save_evidence_table(config, monkeypatch, kind, edit):
    app = create_app(config)
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'ready')
    monkeypatch.setattr('app_backend.chatgpt_routes.access_token', lambda _: 'fixture')
    monkeypatch.setattr('app_backend.app.cached_access_token', lambda _: 'fixture')
    monkeypatch.setattr('app_backend.chatgpt_routes.account_models', lambda _: MODELS)
    path = '/v1/runtime/settings'
    with TestClient(app, base_url='http://127.0.0.1:8765', headers=HEADERS) as api:
        if kind == 'chatgpt':
            app.state.chatgpt_auth.on_connected(ACCOUNT, MODELS, True)
            if edit.startswith('model'):
                assert api.put('/v1/runtime/chatgpt/connections/chat/model', json={'model': 'two'}).status_code == 200
        elif kind == 'signed':
            identity, _ = app.state.openrouter_auth.publish('fixture')
            assert api.post(f'/v1/runtime/cloud/openrouter/connections/{identity}/access',
                            json={'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1}).status_code == 200
        else:
            assert api.put(path, json={'connection': {'provider_choice': 'openrouter', 'label': 'Manual',
                'model': 'vendor/model', 'api_key': 'fixture'}, 'last_test_status': 'passed' if kind == 'tested' else ''}).status_code == 200
        account = api.get(path).json()['connections'][0]
        draft = {key: account[key] for key in ('connection_id', 'provider_choice', 'label', 'base_url', 'model',
                                               'openrouter_http_referer', 'openrouter_app_title')}
        if kind != 'chatgpt':
            draft.update({'label': {'label': 'New'}, 'model': {'model': 'vendor/changed'},
                          'referer': {'openrouter_http_referer': 'https://example.test/other'},
                          'title': {'openrouter_app_title': 'New title'},
                          'endpoint': {'base_url': 'https://example.test/api/v1'}}.get(edit, {}))
        # Changing endpoint also drops the old credential. Pending clear is cancelled by typing in the UI.
        missing = edit in ('clear', 'endpoint')
        needs_test = kind == 'signed' and edit not in ('unchanged', 'label')
        status = 'passed' if kind == 'tested' and edit in ('unchanged', 'label') else 'failed' if edit == 'model-failed' else ''

        def save(expected, present=True, typed=False, **options):
            result = api.put(path, json={'connection': dict(draft, api_key='replacement' if typed else ''), **options})
            assert result.status_code == 200
            current = result.json()['connections'][0]
            assert current['has_api_key'] is present
            assert current['last_test_status'] == expected
            assert current['provider_metadata'].get('needs_test') is (True if needs_test else None)
            return result.json()['tutor_revision']

        first = save(status, not missing, edit in ('replace', 'clear-then-type'), clear_saved_secret=edit == 'clear',
                     **({'last_test_status': 'failed'} if status == 'failed' else {}))
        assert save(status, not missing) == first
        if missing:
            save('', typed=True)
        save('passed', last_test_status='passed', last_tested_at='2026-04-27T18:00:00Z')
        save('passed')


def test_chatgpt_ordinary_save_rejects_direct_edits(config):
    app = create_app(config)
    with TestClient(app, base_url='http://127.0.0.1:8765', headers=HEADERS) as api:
        app.state.chatgpt_auth.on_connected(ACCOUNT, MODELS, True)
        path = '/v1/runtime/settings'
        before = api.get(path).json()
        draft = {key: before['connections'][0][key] for key in ('connection_id', 'provider_choice', 'label', 'base_url', 'model')}
        for changes, clear in [({'model': 'two'}, False), ({'api_key': 'replacement'}, False), ({}, True)]:
            response = api.put(path, json={'connection': {**draft, **changes}, 'clear_saved_secret': clear})
            assert response.status_code == 400
        assert api.get(path).json()['connections'] == before['connections']


def test_legacy_sign_in_without_headers_keeps_passing_test(config):
    app = create_app(config)
    identity, _ = app.state.openrouter_auth.publish('fixture')
    prefs = load_workspace_prefs(config.app_data.reports_dir)
    account = next(c for c in prefs['connections'] if c['connection_id'] == identity)
    account.update(last_test_status='passed', last_tested_at='2026-04-27T18:00:00Z', default_model='vendor/model')
    account['provider_metadata'] = {'auth': 'openrouter-pkce'}
    save_workspace_prefs(config.app_data.reports_dir, prefs)
    with TestClient(app, base_url='http://127.0.0.1:8765', headers=HEADERS) as api:
        path = '/v1/runtime/settings'
        before = api.get(path).json()
        draft = {key: before['connections'][0][key] for key in ('connection_id', 'provider_choice', 'label',
                 'base_url', 'model', 'openrouter_http_referer', 'openrouter_app_title')}
        for _ in range(2):
            saved = api.put(path, json={'connection': draft}).json()
            assert saved['connections'][0]['last_test_status'] == 'passed'
            assert 'needs_test' not in saved['connections'][0]['provider_metadata']
            assert saved['tutor_revision'] == before['tutor_revision']


def test_legacy_clear_and_new_key_together_keeps_replacement(config):
    seed(config, 'router', [ROUTER])
    with TestClient(create_app(config), base_url='http://127.0.0.1:8765', headers=HEADERS) as api:
        draft = {'connection_id': 'router', 'provider_choice': 'openrouter', 'label': 'Router', 'model': 'vendor/model',
                 'api_key': 'replacement'}
        response = api.put('/v1/runtime/settings', json={'connection': draft, 'clear_saved_secret': True})
        assert response.status_code == 200
        assert response.json()['connections'][0]['has_api_key']
        connection = _load_persisted_state(config).prefs.connections[0]
        replaced = get_secret(connection.secret_ref) == 'replacement'
        assert replaced


def test_replacing_sign_in_key_keeps_managed_access_without_sign_in_evidence(config, monkeypatch):
    app = create_app(config)
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', lambda _: 'ready')
    path = '/v1/runtime/settings'
    choice = {'mode': 'paid', 'model': 'google/gemini-4-hydrogen', 'monthly_budget_usd': 1}
    with TestClient(app, base_url='http://127.0.0.1:8765', headers=HEADERS) as api:
        identity, _ = app.state.openrouter_auth.publish('fixture')
        access = f'/v1/runtime/cloud/openrouter/connections/{identity}/access'
        assert api.post(access, json=choice).status_code == 200
        initial = api.get(path).json()
        draft = {key: initial['connections'][0][key] for key in ('connection_id', 'provider_choice', 'label',
                 'base_url', 'model', 'openrouter_http_referer', 'openrouter_app_title')}
        changed = api.put(path, json={'connection': dict(draft, api_key='replacement')}).json()
        assert changed['tutor_revision'] == initial['tutor_revision'] + 1
        metadata = changed['connections'][0]['provider_metadata']
        assert metadata['auth'] == 'openrouter-pkce'
        assert metadata['needs_test'] is True
        assert changed['connections'][0]['last_test_status'] == ''
        assert api.put(path, json={'connection': draft}).json() == changed
        draft['label'] = 'Renamed'
        renamed = api.put(path, json={'connection': draft}).json()
        assert renamed['tutor_revision'] == changed['tutor_revision'] + 1
        assert renamed['connections'][0]['provider_metadata'] == metadata

        def assert_selection_unchanged(response):
            assert response.status_code == 200
            current = response.json()
            assert current['active_connection_id'] == identity
            assert current['tutor_revision'] == renamed['tutor_revision']
            assert current['connections'] == renamed['connections']

        assert_selection_unchanged(api.get(path))
        assert_selection_unchanged(api.post(f'{path}/connections/{identity}/default'))

    restarted = create_app(config)
    with TestClient(restarted, base_url='http://127.0.0.1:8765', headers=HEADERS) as api:
        assert_selection_unchanged(api.get(path))
        assert_selection_unchanged(api.put(path, json={'connection': draft}))
        fresh, _ = restarted.state.openrouter_auth.publish('fixture')
        accounts = {c['connection_id']: c for c in api.get(path).json()['connections']}
        assert 'needs_test' not in accounts[fresh]['provider_metadata']
        assert accounts[identity]['provider_metadata'] == metadata
        monkeypatch.setattr('app_backend.cloud_routes.gate_passed_free_tutor_models', lambda: ['fixture:free'])
        monkeypatch.setattr('app_backend.cloud_routes.free_tutor_model_available', lambda: True)
        assert api.post(access, json={**choice, 'mode': 'free', 'model': 'fixture:free'}).status_code == 200
        assert next(c for c in api.get(path).json()['connections'] if c['connection_id'] == identity)['provider_metadata'] == metadata
        assert api.post(access, json=choice).status_code == 200
        active = next(c for c in api.get(path).json()['connections'] if c['connection_id'] == identity)
        assert 'needs_test' not in active['provider_metadata']
        assert active['provider_metadata']['auth'] == 'openrouter-pkce'


@pytest.mark.parametrize('active, lose_key', [('chat', False), ('router', False), ('router', True)])
def test_chatgpt_reconnect_restart_and_model_preserve_selection(config, monkeypatch, active, lose_key):
    seed(config, active, [CHAT, ROUTER])
    app = create_app(config)
    auth = app.state.chatgpt_auth
    assert auth.on_connected(ACCOUNT, MODELS, True) is (active == 'chat')
    auth.records['accounts']['chat'] = {**ACCOUNT, 'models': MODELS, 'pending_publish': True}
    auth._save()
    restarted = create_app(config)
    assert _load_persisted_state(config).prefs.active_connection_id == active
    if lose_key:
        delete_secret('router-ref')
    monkeypatch.setattr('app_backend.chatgpt_routes.access_token', lambda _: 'fixture')
    monkeypatch.setattr('app_backend.chatgpt_routes.account_models', lambda _: MODELS)
    with TestClient(restarted, base_url='http://127.0.0.1:8765', headers=HEADERS) as client:
        assert client.put('/v1/runtime/chatgpt/connections/chat/model', json={'model': 'two'}).status_code == 200
        saved = client.get('/v1/runtime/settings').json()
        assert saved['active_connection_id'] == ('chat' if lose_key else active)
        assert saved['tutor_intent'] == 'local'
        assert next(c for c in saved['connections'] if c['connection_id'] == 'chat')['model'] == 'two'


@pytest.mark.parametrize('case', ['legacy', 'current', 'stale', 'raced', 'failed-write', 'intent-only'])
def test_access_and_intent_commit_together(config, monkeypatch, case):
    from app_core import services
    model = 'google/gemini-4-hydrogen'
    same = case == 'intent-only'
    seed(config, 'router' if same else 'chat', [CHAT, dict(ROUTER, default_model=model if same else 'old')])
    root = config.app_data.root
    before = CloudSettings(openrouter_modes={'router': 'paid' if same else 'free'}, monthly_budget_usd=2 if same else 1)
    write_settings(root, before)
    prefs = config.app_data.reports_dir / 'workspace_prefs.json'
    original = prefs.read_bytes()
    writes = []

    def check(_):
        if case == 'raced':
            current = load_workspace_prefs(config.app_data.reports_dir)
            save_workspace_prefs(config.app_data.reports_dir, dict(current, connections=[CHAT], tutor_revision=6))
        return 'ready'

    check_key = Mock(side_effect=check)
    monkeypatch.setattr('app_backend.cloud_routes.paid_key_limit_status', check_key)
    if case == 'failed-write':
        write = services.save_workspace_prefs

        def fail(directory, value):
            write(directory, value)
            writes.append((value['active_connection_id'], value['tutor_intent'], value['tutor_revision']))
            raise OSError()

        monkeypatch.setattr(services, 'save_workspace_prefs', fail)
    body = {'mode': 'paid', 'model': model, 'monthly_budget_usd': 2}
    if case != 'legacy':
        body.update(tutor_intent='tutor', expected_revision=4 if case == 'stale' else 5)
    with TestClient(create_app(config), base_url='http://127.0.0.1:8765', headers=HEADERS, raise_server_exceptions=False) as api:
        result = api.post('/v1/runtime/cloud/openrouter/connections/router/access', json=body)
        if result.status_code == 200:
            settings = api.get('/v1/runtime/settings').json()
            for field in ('tutor_intent', 'tutor_revision'):
                assert result.json()[field] == settings[field]
    assert result.status_code == {'stale': 409, 'raced': 409, 'failed-write': 500}.get(case, 200)
    assert check_key.call_count == (0 if case == 'stale' else 1)
    if case == 'failed-write':
        assert writes == [('router', 'tutor', 6)]
    saved = load_workspace_prefs(config.app_data.reports_dir)
    if result.status_code == 200:
        assert saved['active_connection_id'] == 'router'
        assert saved['tutor_intent'] == ('local' if case == 'legacy' else 'tutor')
        assert saved['tutor_revision'] == 6
        assert read_settings(root).openrouter_modes == {'router': 'paid'}
        assert read_settings(root).monthly_budget_usd == 2
    else:
        assert read_settings(root) == before
        if case == 'raced':
            assert saved['active_connection_id'] == 'chat' and len(saved['connections']) == 1
        else:
            assert prefs.read_bytes() == original
