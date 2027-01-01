"""A drip-fed OpenRouter body must not extend a Tutor request indefinitely."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from threading import Thread
from time import sleep
from unittest import mock
from urllib.error import HTTPError, URLError

import pytest

from app_core.cloud_policy import CloudSettings
from app_core.openrouter_cloud import OpenRouterError, complete
from app_core.state import ProviderConnection
from assessment_runtime.llm_client import LLMClientError, PaidTutorRequestError, _chat_completion
from assessment_runtime.cloud_transport import track_request_dispatched


@contextmanager
def padding_server():
    sends = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path.endswith('/models'):
                body = {'data': [{'id': model, 'pricing': {'prompt': '0' if model.endswith(':free') else '0.000001',
                                                      'completion': '0' if model.endswith(':free') else '0.000001'},
                                  'supported_parameters': ['response_format']}
                                 for model in ('vendor/paid', 'vendor/free:free')]}
            else:
                body = {'data': {'limit': 5, 'limit_remaining': 5}}
            encoded = json.dumps(body).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self):
            sends.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            try:
                for _ in range(25):
                    self.wfile.write(b'1\r\n \r\n')
                    self.wfile.flush()
                    sleep(.01)
                body = json.dumps({'choices': [{'message': {'content': '{}'}}]}).encode()
                self.wfile.write(f'{len(body):x}\r\n'.encode() + body + b'\r\n0\r\n\r\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', sends
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


@pytest.mark.parametrize(('paid', 'error_type'), [(False, OpenRouterError), (True, PaidTutorRequestError)])
def test_managed_tutor_has_total_body_deadline(tmp_path, monkeypatch, paid, error_type):
    import app_core.openrouter_cloud as openrouter
    model = 'vendor/paid' if paid else 'vendor/free:free'
    monkeypatch.setattr(openrouter, 'FREE_TUTOR_TOTAL_DEADLINE_SEC', .06)
    monkeypatch.setattr(openrouter, 'PAID_TUTOR_TOTAL_DEADLINE_SEC', .06)
    connection = ProviderConnection(connection_id='source', provider_kind='openrouter', default_model=model,
                                    secret_ref='fixture')
    with padding_server() as (base, sends):
        monkeypatch.setattr(openrouter, 'BASE', base)
        with pytest.raises(error_type):
            complete(root=tmp_path, connection=connection, api_key='fixture', mode='paid' if paid else 'free',
                     settings=CloudSettings().model_copy(update={'max_output_tokens': 16384 if paid else 8192}),
                     prompt='Tutor', schema=None,
                     timeout=1, json_object=True, tutor_request=True)
    assert len(sends) == 1


@pytest.mark.parametrize(('paid', 'error_type'), [(False, LLMClientError), (True, PaidTutorRequestError)])
def test_manual_key_tutor_has_total_body_deadline(paid, error_type):
    model = 'vendor/paid' if paid else 'vendor/free:free'
    with padding_server() as (base, sends):
        with pytest.raises(error_type):
            _chat_completion('openrouter', model, 'Tutor', .06, None, api_key='fixture', base_url=base,
                             require_json_object=True, tutor_request=True)
    assert len(sends) == 1


def test_nested_send_markers_chain_and_presend_failure_marks_neither():
    with track_request_dispatched() as outer:
        with track_request_dispatched() as inner:
            with pytest.raises(LLMClientError, match='OPENROUTER_API_KEY is not set'):
                _chat_completion('openrouter', 'vendor/paid', 'Tutor', 1, None,
                                 api_key='', tutor_request=True)
            assert not inner['dispatched']
        assert not outer['dispatched']
        with track_request_dispatched() as inner:
            with mock.patch('assessment_runtime.llm_client.request.urlopen',
                            side_effect=HTTPError('https://fixture.invalid', 500, 'error', {}, BytesIO(b'{}'))):
                with pytest.raises(PaidTutorRequestError):
                    _chat_completion('openrouter', 'vendor/paid', 'Tutor', 1, None,
                                     api_key='fixture', tutor_request=True)
            assert inner['dispatched']
        assert outer['dispatched']


def test_total_deadline_thread_notifies_enclosing_send_marker():
    with padding_server() as (base, sends):
        with track_request_dispatched() as outer:
            with pytest.raises(PaidTutorRequestError):
                _chat_completion('openrouter', 'vendor/paid', 'Tutor', .06, None,
                                 api_key='fixture', base_url=base, tutor_request=True)
            assert outer['dispatched']
    assert len(sends) == 1


@pytest.mark.parametrize(('kind', 'error_type', 'status', 'text', 'cost'), [
    ('401', LLMClientError, 401, 'saved key', None),
    ('402', LLMClientError, 402, 'insufficient credits', None),
    ('403', LLMClientError, 403, 'denied', None),
    ('404', LLMClientError, 404, 'guardrail', None),
    ('429', LLMClientError, 429, 'request limit', None),
    ('connect', LLMClientError, None, 'could not be reached', None),
    ('408', PaidTutorRequestError, None, 'may be unknown', None),
    ('502', PaidTutorRequestError, None, 'may be unknown', None),
    ('200-refusal', PaidTutorRequestError, None, 'charge of \\$0.014', .014),
    ('402-cost', PaidTutorRequestError, None, 'charge of \\$0.005', .005),
    ('200-refusal-zero', LLMClientError, None, 'reported no charge', None),
])
def test_manual_paid_rejection_keeps_charge_classification(kind, error_type, status, text, cost):
    def respond(req, timeout):
        del timeout
        if kind == 'connect':
            raise URLError(ConnectionRefusedError('fixture connection refused'))
        if kind in {'200-refusal', '200-refusal-zero'}:
            return BytesIO(json.dumps({'usage': {'cost': .014 if kind == '200-refusal' else 0}, 'choices': [
                {'message': {'refusal': 'cannot answer', 'content': None}}]}).encode())
        code = 402 if kind == '402-cost' else int(kind)
        body = ({'error': {'message': 'No endpoints matching your guardrail restrictions and data policy',
                           'metadata': {'ineligibility_reasons': [{'reason': 'guardrail_blocked'}]}}}
                if code == 404 else {'error': 'insufficient credits' if code == 402 else 'temporary',
                                     **({'usage': {'cost': .005}} if kind == '402-cost' else {})})
        raise HTTPError(req.full_url, code, 'fixture', {}, BytesIO(json.dumps(body).encode()))

    with mock.patch('assessment_runtime.llm_client.request.urlopen', side_effect=respond):
        with pytest.raises(error_type, match=text) as failure:
            _chat_completion('openrouter', 'vendor/paid', 'Tutor', 1, None, api_key='fixture',
                             base_url='https://openrouter.ai/api/v1', require_json_object=True,
                             tutor_request=True)
    assert getattr(failure.value, 'status', None) == status
    assert getattr(failure.value, 'cost_usd', None) == cost
    if kind in {'401', '402', '403', '404', '429', 'connect', '200-refusal-zero'}:
        assert not isinstance(failure.value, PaidTutorRequestError)
