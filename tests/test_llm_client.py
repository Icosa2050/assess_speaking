import io
import errno
import json
import socket
import ssl
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from urllib import error, request

from assess_core.schemas import SchemaValidationError
from assessment_runtime import llm_client
from assessment_runtime.llm_client import LLMClientError
from assessment_runtime.tutor import tutor_prompt


VALID_JSON = """
{
  "fluency": 4,
  "cohesion": 4,
  "accuracy": 3,
  "range": 4,
  "overall": 4,
  "comments_fluency": "ok",
  "comments_cohesion": "ok",
  "comments_accuracy": "ok",
  "comments_range": "ok",
  "overall_comment": "ok",
  "on_topic": true,
  "topic_relevance_score": 4,
  "language_ok": true,
  "recurring_grammar_errors": [],
  "coherence_issues": [],
  "lexical_gaps": [],
  "evidence_quotes": ["ok"],
  "confidence": "medium"
}
"""


class LlmClientTests(unittest.TestCase):
    def test_post_transport_matches_sharing_endpoint(self):
        for host in ("localhost", "localhost.", "127.0.0.2", "[::1]", "localhost.example.invalid"):
            with self.subTest(host=host), mock.patch.object(llm_client, "open_local_request") as direct, \
                    mock.patch.object(llm_client, "open_remote_request") as normal:
                used, unused = (normal, direct) if host.endswith(".invalid") else (direct, normal)
                used.return_value = io.BytesIO(b"{}")
                llm_client._post_json(f"https://{host}/v1/chat/completions", {}, {}, 3)
                used.assert_called_once_with(mock.ANY, timeout=3)
                unused.assert_not_called()

    def test_loopback_requests_ignore_proxy_and_refuse_redirects(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.command, self.path))
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path.endswith("/redirect"):
                    self.send_response(302)
                    self.send_header("Location", "/elsewhere")
                else:
                    self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            do_GET = do_POST

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            base = f"http://127.0.0.1:{server.server_port}"
            thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
            thread.start()
            try:
                # This same listener sees absolute URLs if used as a proxy.
                with mock.patch.object(request, "_opener", None), \
                        mock.patch.object(request, "getproxies", return_value={"http": base}), \
                        mock.patch.object(request, "proxy_bypass", return_value=False):
                    self.assertEqual(llm_client._post_json(base + "/chat", {"prompt": "fixture"}, {}, 2), {})
                    self.assertEqual(seen, [("POST", "/chat")])
                    with self.assertRaisesRegex(LLMClientError, "HTTP 302"):
                        llm_client._post_json(base + "/redirect", {"prompt": "fixture"}, {}, 2)
                    self.assertEqual(llm_client._get_json(base + "/tags", {}, 2), {})
                    with self.assertRaisesRegex(LLMClientError, "HTTP 302"):
                        llm_client._get_json(base + "/redirect", {}, 2)
                    self.assertEqual(seen, [("POST", "/chat"), ("POST", "/redirect"),
                                            ("GET", "/tags"), ("GET", "/redirect")])
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_remote_get_and_post_never_follow_redirects(self):
        received = []
        source_received = []

        class Destination(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append((self.command, self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            do_POST = do_GET

            def log_message(self, *_args):
                pass

        class Source(BaseHTTPRequestHandler):
            def do_GET(self):
                source_received.append((self.command, self.path))
                self.send_response(int(self.path.removeprefix("/")))
                self.send_header("Location", destination_url)
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.do_GET()

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Destination) as destination, \
                ThreadingHTTPServer(("127.0.0.1", 0), Source) as source:
            destination_url = f"http://127.0.0.1:{destination.server_port}/target"
            source_url = f"http://127.0.0.1:{source.server_port}"
            threads = [threading.Thread(target=server.serve_forever, daemon=True)
                       for server in (destination, source)]
            for thread in threads:
                thread.start()
            try:
                with mock.patch.object(llm_client, "is_local_tutor_endpoint", return_value=False), \
                        mock.patch.object(request, "getproxies", return_value={}):
                    for code in (301, 302, 303, 307, 308):
                        for method in ("GET", "POST"):
                            for authenticated in (False, True):
                                with self.subTest(code=code, method=method, authenticated=authenticated):
                                    headers = {"Authorization": "Bearer secret"} if authenticated else {}
                                    with self.assertRaises(LLMClientError) as caught:
                                        if method == "GET":
                                            llm_client._get_json(f"{source_url}/{code}", headers, 2)
                                        else:
                                            llm_client._post_json(f"{source_url}/{code}",
                                                                  {"prompt": "learner text"}, headers, 2)
                                    self.assertEqual(caught.exception.status, code)
                                    self.assertIn("Check the server address in Settings", str(caught.exception))
                                    self.assertEqual(received, [])
                                    self.assertEqual(source_received[-1], (method, f"/{code}"))
                                    self.assertEqual(len(source_received),
                                                     (301, 302, 303, 307, 308).index(code) * 4 +
                                                     ("GET", "POST").index(method) * 2 + int(authenticated) + 1)
            finally:
                for server in (destination, source):
                    server.shutdown()
                for thread in threads:
                    thread.join(timeout=2)

    def test_remote_request_uses_configured_system_proxy(self):
        seen = []

        class Proxy(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as proxy:
            thread = threading.Thread(target=proxy.serve_forever, daemon=True)
            thread.start()
            try:
                proxy_url = f"http://127.0.0.1:{proxy.server_port}"
                with mock.patch.object(request, "getproxies", return_value={"http": proxy_url}), \
                        mock.patch.object(request, "proxy_bypass", return_value=False):
                    result = llm_client._get_json("http://provider.example.invalid/v1/models",
                                                  {"Authorization": "Bearer fixture"}, 2)
                self.assertEqual(result, {})
                self.assertEqual(seen, [("http://provider.example.invalid/v1/models", "Bearer fixture")])
            finally:
                proxy.shutdown()
                thread.join(timeout=2)

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_paid_tutor_redirect_keeps_charge_uncertainty_and_address_guidance(self, post):
        def redirected(*_args):
            from assessment_runtime.cloud_transport import mark_request_dispatched
            mark_request_dispatched()
            raise LLMClientError("HTTP 307: redirected", status=307, safe_detail=True)

        post.side_effect = redirected
        with self.assertRaises(llm_client.PaidTutorRequestError) as caught:
            llm_client.generate_tutor("openai_compatible", "vendor/paid", "prompt",
                                      transcript="recorded text", base_url="https://api.example.test/v1",
                                      api_key="fixture-key", max_validation_retries=1)
        self.assertIn("charge may be unknown", str(caught.exception))
        self.assertIn("Check the server address in Settings", str(caught.exception))
        post.assert_called_once()

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_ollama_requests_bounded_json_without_thinking(self, mock_post):
        mock_post.return_value = {"message": {"content": VALID_JSON}, "done": True, "done_reason": "stop"}
        rubric, _raw = llm_client.generate_rubric(
            provider="ollama", model="qwen3.5:4b", prompt="rubric", timeout_sec=12,
        )
        self.assertEqual(rubric.overall, 4)
        url, payload, _headers, timeout = mock_post.call_args.args
        self.assertEqual(url, "http://localhost:11434/api/chat")
        self.assertEqual(timeout, 12)
        self.assertIs(payload["think"], False)
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["format"], llm_client.generation_json_schema("rubric"))
        self.assertNotIn("provider", payload)
        self.assertEqual(payload["options"], {"temperature": 0.2, "num_ctx": 8192, "num_predict": 2048})
        self.assertIs(payload["truncate"], False)
        self.assertIs(payload["shift"], False)

    def test_native_ollama_context_grows_for_long_english_and_italian_prompts(self):
        tutor = llm_client._generation_payload("ollama", "tutor")
        for prompt in ("A learner describes a long journey. " * 200,
                       "La città era bellissima e l'attività interessante. " * 160):
            payload = llm_client._ollama_native_payload("model", prompt, tutor, True)
            options = payload["options"]
            self.assertEqual(payload["messages"][0]["content"], prompt)
            self.assertGreater(options["num_ctx"], 8192)
            self.assertLessEqual(len(prompt.encode("utf-8")) + 1024 + options["num_predict"],
                                 options["num_ctx"])
            self.assertEqual(options["num_predict"], 6144)

    def test_native_ollama_context_uses_two_sizes_and_clamps_over_byte_cap(self):
        tutor = llm_client._generation_payload("ollama", "tutor")
        self.assertEqual(llm_client._ollama_native_payload("model", "a" * 1024, tutor, True)
                         ["options"]["num_ctx"], 8192)
        self.assertEqual(llm_client._ollama_native_payload("model", "a" * 1025, tutor, True)
                         ["options"]["num_ctx"], 16384)
        self.assertEqual(llm_client._ollama_native_payload("model", "a" * 20000, tutor, True)
                         ["options"]["num_ctx"], 16384)

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_over_byte_cap_still_sends_for_non_tutor_schema(self, mock_post):
        mock_post.return_value = {"message": {"content": "{}"}, "done": True,
                                  "done_reason": "stop", "prompt_eval_count": 5000}
        coaching = llm_client._generation_payload("ollama", "coaching")
        llm_client._chat_completion("ollama", "model", "a" * (16384 - 2048 - 1024 + 1),
                                    12, None, extra_payload=coaching)
        self.assertEqual(mock_post.call_args.args[1]["options"]["num_ctx"], 16384)

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_sends_long_english_and_italian_tutor_transcripts(self, mock_post):
        mock_post.return_value = {"message": {"content": "{}"}, "done": True,
                                  "done_reason": "stop", "prompt_eval_count": 3600}
        for language, sentence in (
            ("en", "Last summer I visited my family and we talked about the journey. "),
            ("it", "La scorsa estate ho visitato la città e ho parlato con la famiglia. "),
        ):
            transcript = sentence * 145
            prompt = tutor_prompt(transcript, language=language, feedback_language=language,
                                  target_cefr="B1", theme="A trip", target_duration_sec=600)
            self.assertGreater(len(prompt.encode("utf-8")), 16384 - 6144 - 1024)
            result = llm_client._chat_completion("ollama", "model", prompt, 12, None,
                                                 extra_payload=llm_client._generation_payload("ollama", "tutor"))
            self.assertEqual(result, "{}")
            payload = mock_post.call_args.args[1]
            self.assertEqual(payload["messages"][0]["content"], prompt)
            self.assertEqual(payload["options"]["num_ctx"], 16384)
            self.assertIs(payload["truncate"], False)
            self.assertIs(payload["shift"], False)
        self.assertEqual(mock_post.call_count, 2)

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_tutor_repair_prompt_gets_its_own_context(self, mock_post):
        mock_post.return_value = {"message": {"content": "{}"}, "done": True, "done_reason": "stop"}
        with self.assertRaises(llm_client.LLMSchemaError):
            llm_client.generate_tutor("ollama", "model", "a" * 5000,
                                      transcript="Learner recording", max_validation_retries=1)
        self.assertEqual(mock_post.call_count, 2)
        first = mock_post.call_args_list[0].args[1]
        repair = mock_post.call_args_list[1].args[1]
        self.assertIn("previous JSON failed", repair["messages"][0]["content"])
        self.assertEqual(repair["options"]["num_ctx"], first["options"]["num_ctx"])

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_rubric_repair_keeps_initial_context_size(self, mock_post):
        mock_post.side_effect = [
            {"message": {"content": "{}"}, "done": True, "done_reason": "stop"},
            {"message": {"content": VALID_JSON}, "done": True, "done_reason": "stop"},
        ]
        llm_client.generate_rubric("ollama", "model", "a" * 5000, max_validation_retries=1)
        first, repair = (call.args[1] for call in mock_post.call_args_list)
        self.assertEqual(first["options"]["num_ctx"], repair["options"]["num_ctx"])

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_coaching_repair_keeps_initial_context_size(self, mock_post):
        mock_post.return_value = {"message": {"content": "{}"}, "done": True, "done_reason": "stop"}
        with self.assertRaises(llm_client.LLMSchemaError):
            llm_client.generate_coaching_summary("ollama", "model", "a" * 5000,
                                                 rubric={}, max_validation_retries=1)
        self.assertEqual(mock_post.call_count, 2)
        first, repair = (call.args[1] for call in mock_post.call_args_list)
        self.assertEqual(first["options"]["num_ctx"], repair["options"]["num_ctx"])

    def test_extract_json_object_ignores_think_block_before_json(self):
        payload = llm_client.extract_json_object('<think>{"wrong": true}</think>\n{"overall": 4}')
        self.assertEqual(payload, {"overall": 4})

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_remote_ollama_keeps_compatible_chat_path(self, mock_post):
        mock_post.return_value = {"choices": [{"message": {"content": VALID_JSON}}]}
        llm_client._chat_completion("ollama", "model", "prompt", 12, None,
                                    base_url="https://ollama.example/v1", require_json_object=True)
        url, payload, _headers, _timeout = mock_post.call_args.args
        self.assertEqual(url, "https://ollama.example/v1/chat/completions")
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("think", payload)

    def test_ollama_inference_profile_distinguishes_changed_local_options(self):
        self.assertEqual(llm_client.ollama_inference_profile("http://localhost:11434/v1"),
                         "ollama_native_schema_no_thinking_v4")
        self.assertEqual(llm_client.ollama_inference_profile("https://ollama.com/v1"),
                         "ollama_native_schema_no_thinking_v3")

    def test_native_ollama_rejects_truncated_response(self):
        for result in ({"message": {"content": "{}"}, "done_reason": "length"},
                       {"message": {"content": "{}"}, "done": False}):
            with self.assertRaisesRegex(LLMClientError, "truncated"):
                llm_client._extract_ollama_native_text(result)

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_accepts_complete_reply_past_reserved_output_room(self, mock_post):
        mock_post.return_value = {"message": {"content": "{}"}, "done": True,
                                  "done_reason": "stop", "prompt_eval_count": 6200}
        self.assertEqual(llm_client._chat_completion("ollama", "model", "short prompt", 12, None), "{}")

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_accepts_complete_tutor_reply_past_reserved_room(self, mock_post):
        mock_post.return_value = {"message": {"content": "{}"}, "done": True,
                                  "done_reason": "stop", "prompt_eval_count": 11000, "eval_count": 1500}
        self.assertEqual(llm_client._chat_completion("ollama", "model", "a" * 6000, 12, None,
                         extra_payload=llm_client._generation_payload("ollama", "tutor")), "{}")

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_length_stop_needs_window_evidence_for_shorter_recording_advice(self, mock_post):
        mock_post.return_value = {"message": {"content": "{}"}, "done": True,
                                  "done_reason": "length", "prompt_eval_count": 7000, "eval_count": 1192}
        with self.assertRaisesRegex(llm_client.OllamaContextTooLongError, "shorter recording"):
            llm_client._chat_completion("ollama", "model", "prompt", 12, None)
        mock_post.return_value = {"message": {"content": "{}"}, "done": True,
                                  "done_reason": "length", "prompt_eval_count": 6000, "eval_count": 1000}
        with self.assertRaisesRegex(LLMClientError, "truncated"):
            llm_client._chat_completion("ollama", "model", "prompt", 12, None)

    @mock.patch("assessment_runtime.llm_client._chat_completion")
    def test_repair_validation_error_is_bounded_without_trimming_original_prompt(self, completion):
        completion.side_effect = ["{}", VALID_JSON, "{}", "{}"]
        huge_error = SchemaValidationError("é" * 2000)
        with mock.patch.object(llm_client.RubricResult, "from_dict", side_effect=[huge_error, llm_client.RubricResult.from_dict(json.loads(VALID_JSON))]):
            llm_client.generate_rubric("ollama", "model", "learner transcript", max_validation_retries=1)
        repair = completion.call_args_list[1].args[2]
        self.assertTrue(repair.startswith("learner transcript"))
        self.assertLessEqual(len(repair.split("Error: ", 1)[1].split("\nReturn", 1)[0].encode("utf-8")), 600)
        completion.reset_mock(side_effect=True)
        completion.side_effect = ["{}", "{}"]
        with mock.patch.object(llm_client.CompactFeedback, "from_dict", side_effect=huge_error):
            with self.assertRaises(llm_client.LLMSchemaError):
                llm_client.generate_coaching_summary("ollama", "model", "learner transcript", rubric={})
        repair = completion.call_args_list[1].args[2]
        self.assertTrue(repair.startswith("learner transcript"))
        self.assertLessEqual(len(repair.split("Error: ", 1)[1].split("\nReturn", 1)[0].encode("utf-8")), 600)

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_native_ollama_maps_server_context_error_to_clear_advice(self, mock_post):
        mock_post.side_effect = LLMClientError(
            'HTTP 400: {"error":"the prompt is longer than the context length currently available to the model; '
            'shorten the prompt, adjust the context length in settings, or use a model with a longer context length"}'
        )
        with self.assertRaisesRegex(llm_client.OllamaContextTooLongError, "shorter recording") as caught:
            llm_client._chat_completion("ollama", "model", "a long prompt", 12, None)
        self.assertEqual(str(caught.exception), llm_client.OLLAMA_TOO_LONG_MESSAGE)

    def test_extract_json_object_accepts_dict_input(self):
        payload = {"overall": 4}
        self.assertIs(llm_client.extract_json_object(payload), payload)

    def test_extract_json_object_rejects_non_string_content(self):
        with self.assertRaises(SchemaValidationError) as ctx:
            llm_client.extract_json_object(123)
        self.assertIn("neither string nor JSON object", str(ctx.exception))

    def test_extract_json_object_rejects_empty_fenced_block(self):
        with self.assertRaises(SchemaValidationError) as ctx:
            llm_client.extract_json_object("```json\n```")
        self.assertIn("empty", str(ctx.exception))

    def test_extract_json_object_accepts_fenced_json(self):
        payload = f"```json\n{VALID_JSON}\n```"
        parsed = llm_client.extract_json_object(payload)
        self.assertEqual(parsed["overall"], 4)

    def test_extract_json_object_handles_trailing_text_with_braces(self):
        payload = f"prefix {VALID_JSON} suffix }}"
        parsed = llm_client.extract_json_object(payload)
        self.assertEqual(parsed["comments_fluency"], "ok")

    @mock.patch("assessment_runtime.llm_client._chat_completion", return_value=VALID_JSON)
    def test_generate_rubric_returns_valid_rubric(self, _mock_chat):
        rubric, raw = llm_client.generate_rubric(provider="ollama", model="x", prompt="p")
        self.assertEqual(rubric.overall, 4)
        self.assertIn('"overall": 4', raw)

    @mock.patch("assessment_runtime.llm_client.open_remote_request")
    def test_post_json_maps_http_error_detail(self, mock_urlopen):
        mock_urlopen.side_effect = error.HTTPError(
            "https://example.invalid",
            401,
            "Unauthorized",
            hdrs=None,
            fp=io.BytesIO(b'{"detail":"bad auth"}'),
        )

        with self.assertRaises(LLMClientError) as ctx:
            llm_client._post_json(
                "https://example.invalid",
                {"x": 1},
                {"Content-Type": "application/json"},
                timeout_sec=3.0,
            )

        self.assertIn("HTTP 401", str(ctx.exception))
        self.assertIn("Check the account, model or connection", str(ctx.exception))
        self.assertNotIn("bad auth", str(ctx.exception))

    @mock.patch("assessment_runtime.llm_client.open_remote_request")
    def test_paid_openrouter_404_explains_private_route_and_action(self, mock_urlopen):
        body = {"error": {"message": "0 endpoints out of 1 requested are available matching your guardrail restrictions and data policy.",
                          "metadata": {"ineligibility_reasons": [{"reason": "zdr-violation-by-guardrail"}]}}}
        mock_urlopen.side_effect = error.HTTPError(
            "https://openrouter.ai/api/v1/chat/completions", 404, "Not Found", hdrs=None,
            fp=io.BytesIO(json.dumps(body).encode()),
        )
        with self.assertRaises(LLMClientError) as caught:
            llm_client._post_json("https://openrouter.ai/api/v1/chat/completions",
                                  {"model": "vendor/paid", "provider": {"zdr": True, "data_collection": "deny"}},
                                  {"Content-Type": "application/json"}, timeout_sec=3)
        self.assertIn("No private (zero-retention) endpoint", str(caught.exception))
        self.assertIn("vendor/paid", str(caught.exception))
        self.assertIn("Choose another model in Vostavo", str(caught.exception))

    @mock.patch("assessment_runtime.llm_client.open_remote_request")
    def test_post_json_rejects_non_object_json(self, mock_urlopen):
        response = mock.Mock()
        response.read.return_value = b'["not", "an", "object"]'
        mock_urlopen.return_value.__enter__.return_value = response

        with self.assertRaises(LLMClientError) as ctx:
            llm_client._post_json(
                "https://example.invalid",
                {"x": 1},
                {"Content-Type": "application/json"},
                timeout_sec=3.0,
            )

        self.assertIn("expected object, got list", str(ctx.exception))

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_chat_completion_openrouter_requests_json_object(self, mock_post):
        mock_post.return_value = {"choices": [{"message": {"content": VALID_JSON}}]}
        with mock.patch.dict(
            llm_client.os.environ,
            {
                "OPENROUTER_HTTP_REFERER": "http://localhost:8503",
                "OPENROUTER_APP_TITLE": "Vostavo",
            },
            clear=False,
        ):
            llm_client._chat_completion(
                provider="openrouter",
                model="google/gemini-3.1-pro-preview",
                prompt="p",
                timeout_sec=3.0,
                openrouter_api_key="key",
                require_json_object=True,
            )
        payload = mock_post.call_args.args[1]
        headers = mock_post.call_args.args[2]
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["provider"], {"zdr": True, "data_collection": "deny"})
        self.assertEqual(headers["Authorization"], "Bearer key")
        self.assertEqual(headers["HTTP-Referer"], "http://localhost:8503")
        self.assertEqual(headers["X-OpenRouter-Title"], "Vostavo")

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_chat_completion_openrouter_defaults_to_vostavo_metadata(self, mock_post):
        mock_post.return_value = {"choices": [{"message": {"content": VALID_JSON}}]}
        with mock.patch.dict(llm_client.os.environ, {}, clear=True):
            llm_client._chat_completion(
                provider="openrouter",
                model="google/gemini-3.1-pro-preview",
                prompt="p",
                timeout_sec=3.0,
                openrouter_api_key="key",
            )

        headers = mock_post.call_args.args[2]
        self.assertEqual(headers["HTTP-Referer"], "http://localhost:8503")
        self.assertEqual(headers["X-OpenRouter-Title"], "Vostavo")
        self.assertEqual(headers["X-Title"], "Vostavo")

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_chat_completion_openrouter_falls_back_without_response_format(self, mock_post):
        mock_post.side_effect = [
            LLMClientError("HTTP 400: response_format is not supported"),
            {"choices": [{"message": {"content": VALID_JSON}}]},
        ]
        result = llm_client._chat_completion(
            provider="openrouter",
            model="google/gemini-3.1-pro-preview",
            prompt="p",
            timeout_sec=3.0,
            openrouter_api_key="key",
            require_json_object=True,
        )
        self.assertIn('"overall"', result)
        first_payload = mock_post.call_args_list[0].args[1]
        second_payload = mock_post.call_args_list[1].args[1]
        self.assertIn("response_format", first_payload)
        self.assertNotIn("response_format", second_payload)
        self.assertEqual(first_payload["provider"], {"zdr": True, "data_collection": "deny"})
        self.assertEqual(second_payload["provider"], first_payload["provider"])

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_unmanaged_free_openrouter_fallback_keeps_provider_policy_unset(self, mock_post):
        mock_post.side_effect = [
            LLMClientError("HTTP 400: response_format is not supported"),
            {"choices": [{"message": {"content": VALID_JSON}}]},
        ]
        llm_client._chat_completion(
            provider="openrouter", model="vendor/model:free", prompt="p", timeout_sec=3,
            openrouter_api_key="fixture-key", require_json_object=True,
        )
        self.assertEqual(mock_post.call_count, 2)
        for call in mock_post.call_args_list:
            self.assertNotIn("provider", call.args[1])

    def test_chat_completion_requires_openrouter_api_key(self):
        with self.assertRaises(LLMClientError) as ctx:
            llm_client._chat_completion(
                provider="openrouter",
                model="google/gemini-3.1-pro-preview",
                prompt="p",
                timeout_sec=3.0,
                openrouter_api_key=None,
            )

        self.assertIn("OPENROUTER_API_KEY", str(ctx.exception))

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_chat_completion_accepts_content_parts_array(self, mock_post):
        mock_post.return_value = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "OK"},
                            {"type": "output_text", "text": "!"},
                        ]
                    }
                }
            ]
        }

        result = llm_client._chat_completion(
            provider="openrouter",
            model="google/gemini-3.1-pro-preview",
            prompt="p",
            timeout_sec=3.0,
            openrouter_api_key="key",
        )

        self.assertEqual(result, "OK!")

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_chat_completion_raises_clear_error_for_null_assistant_text(self, mock_post):
        mock_post.return_value = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "reasoning": None,
                        "refusal": None,
                    }
                }
            ]
        }

        with self.assertRaises(LLMClientError) as ctx:
            llm_client._chat_completion(
                provider="openrouter",
                model="google/gemini-3.1-pro-preview",
                prompt="p",
                timeout_sec=3.0,
                openrouter_api_key="key",
            )

        self.assertIn("returned no assistant text", str(ctx.exception))

    def test_extract_assistant_message_text_rejects_reasoning_only(self):
        result = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "refusal": None,
                        "reasoning": None,
                        "reasoning_content": [
                            {"content": "Think"},
                            {"text": " later"},
                        ],
                    }
                }
            ]
        }

        with self.assertRaisesRegex(llm_client.LLMClientError, "no assistant text"):
            llm_client._extract_assistant_message_text(result)

    def test_extract_assistant_message_text_rejects_non_mapping_message(self):
        with self.assertRaises(LLMClientError) as ctx:
            llm_client._extract_assistant_message_text({"choices": [{"message": "nope"}]})

        self.assertIn("Unexpected chat completion payload", str(ctx.exception))

    @mock.patch("assessment_runtime.llm_client._post_json", return_value=None)
    def test_chat_completion_raises_clear_error_for_null_payload(self, mock_post):
        with self.assertRaises(LLMClientError) as ctx:
            llm_client._chat_completion(
                provider="openai_compatible",
                model="local-model",
                prompt="p",
                timeout_sec=3.0,
                openrouter_api_key=None,
                base_url="http://localhost:9999/v1",
            )
        self.assertIn("Unexpected chat completion payload", str(ctx.exception))
        mock_post.assert_called_once()

    @mock.patch("assessment_runtime.llm_client.open_local_request")
    def test_get_json_rejects_null_payload(self, mock_urlopen):
        response = mock.Mock()
        response.read.return_value = b"null"
        mock_urlopen.return_value.__enter__.return_value = response
        with self.assertRaises(LLMClientError) as ctx:
            llm_client._get_json("http://localhost:11434/api/tags", {}, timeout_sec=3.0)
        self.assertIn("expected object, got NoneType", str(ctx.exception))

    @mock.patch("assessment_runtime.llm_client.open_local_request", side_effect=error.URLError("offline"))
    def test_get_json_maps_network_error(self, _mock_urlopen):
        with self.assertRaises(LLMClientError) as ctx:
            llm_client._get_json("http://localhost:11434/api/tags", {}, timeout_sec=3.0)
        self.assertIn("Network error: offline", str(ctx.exception))

    def test_generate_rubric_retries_then_fails(self):
        with mock.patch("assessment_runtime.llm_client._chat_completion", return_value='{"overall": 4}'):
            with self.assertRaises(llm_client.LLMSchemaError):
                llm_client.generate_rubric(provider="ollama", model="x", prompt="p", max_validation_retries=1)

    @mock.patch("assessment_runtime.llm_client.open_remote_request", side_effect=socket.timeout("slow"))
    def test_post_json_maps_timeout_to_llm_client_error(self, _mock_urlopen):
        with self.assertRaises(LLMClientError) as ctx:
            llm_client._post_json(
                "https://example.invalid",
                {"x": 1},
                {"Content-Type": "application/json"},
                timeout_sec=3.0,
            )
        self.assertIn("timed out", str(ctx.exception))

    def test_paid_manual_key_clear_connection_failures_are_not_charged(self):
        failures = [ConnectionRefusedError("refused"), socket.gaierror("unknown host"),
                    OSError(errno.ENETUNREACH, "unreachable"), OSError(errno.EHOSTUNREACH, "host unreachable"),
                    OSError(errno.ENETDOWN, "network down"),
                    ssl.SSLCertVerificationError("certificate verify failed")]
        for reason in failures:
            with self.subTest(reason=type(reason).__name__), mock.patch(
                "assessment_runtime.llm_client.open_remote_request", side_effect=error.URLError(reason)
            ) as send:
                with self.assertRaises(LLMClientError) as caught:
                    llm_client._chat_completion("openrouter", "vendor/paid", "prompt", 12, "fixture-key",
                                                require_json_object=True, tutor_request=True)
                self.assertTrue(caught.exception.not_sent)
                self.assertNotIsInstance(caught.exception, llm_client.PaidTutorRequestError)
                send.assert_called_once()

    @mock.patch("assessment_runtime.llm_client.open_remote_request",
                side_effect=error.URLError(TimeoutError("connect or partial send timed out")))
    def test_paid_manual_key_url_timeout_keeps_charge_unknown(self, send):
        with self.assertRaises(llm_client.PaidTutorRequestError) as caught:
            llm_client._chat_completion("openrouter", "vendor/paid", "prompt", 12, "fixture-key",
                                        require_json_object=True, tutor_request=True)
        self.assertIsNone(caught.exception.cost_usd)
        send.assert_called_once()

    def test_paid_responses_route_preserves_clear_refusal_status(self):
        from assessment_runtime.responses_client import ResponsesError
        with mock.patch("assessment_runtime.responses_client.complete",
                        side_effect=ResponsesError("Provider allowance exhausted", status=402)):
            with self.assertRaises(LLMClientError) as caught:
                llm_client._chat_completion("xai", "grok-test", "prompt", 12, None, api_key="fixture-key",
                                            tutor_request=True)
        self.assertEqual(caught.exception.status, 402)

    def test_paid_manual_key_timeout_after_server_reads_post_has_unknown_charge(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(1)
        accepted = threading.Event()
        finish = threading.Event()

        def read_without_reply():
            try:
                connection, _ = listener.accept()
            except socket.timeout:
                return
            with connection:
                connection.settimeout(1)
                try:
                    connection.recv(65536)
                except socket.timeout:
                    return
                accepted.set()
                finish.wait(2)

        worker = threading.Thread(target=read_without_reply)
        worker.start()
        try:
            with mock.patch("urllib.request.proxy_bypass", return_value=True), \
                 self.assertRaisesRegex(LLMClientError, "timed out") as caught:
                llm_client._post_json(f"http://127.0.0.1:{listener.getsockname()[1]}/chat/completions",
                                      {"model": "vendor/paid"}, {"Content-Type": "application/json"}, 0.05)
            self.assertTrue(accepted.wait(1))
            self.assertFalse(caught.exception.not_sent)
        finally:
            finish.set()
            listener.close()
            worker.join(2)
            self.assertFalse(worker.is_alive())

    @mock.patch("assessment_runtime.llm_client._get_json")
    def test_list_models_supports_lmstudio_with_optional_bearer_token(self, mock_get):
        mock_get.return_value = {"data": [{"id": "qwen2.5"}]}
        payload = llm_client.list_models(
            provider="lmstudio",
            base_url="http://localhost:1234/v1",
            api_key="token-123",
        )
        self.assertEqual(payload["data"][0]["id"], "qwen2.5")
        self.assertEqual(mock_get.call_args.args[0], "http://localhost:1234/v1/models")
        headers = mock_get.call_args.args[1]
        self.assertEqual(headers["Authorization"], "Bearer token-123")

    @mock.patch("assessment_runtime.llm_client._get_json")
    def test_list_models_openrouter_uses_env_api_key_and_headers(self, mock_get):
        mock_get.return_value = {"data": [{"id": "google/gemini-3.1-pro-preview"}]}
        with mock.patch.dict(
            llm_client.os.environ,
            {
                "OPENROUTER_API_KEY": "env-key",
                "OPENROUTER_HTTP_REFERER": "http://localhost:8503",
                "OPENROUTER_APP_TITLE": "Vostavo",
            },
            clear=False,
        ):
            payload = llm_client.list_models(
                provider="openrouter",
                base_url="https://openrouter.ai/api/v1",
            )

        self.assertEqual(payload["data"][0]["id"], "google/gemini-3.1-pro-preview")
        self.assertEqual(mock_get.call_args.args[0], "https://openrouter.ai/api/v1/models")
        headers = mock_get.call_args.args[1]
        self.assertEqual(headers["Authorization"], "Bearer env-key")
        self.assertEqual(headers["HTTP-Referer"], "http://localhost:8503")
        self.assertEqual(headers["X-OpenRouter-Title"], "Vostavo")
        self.assertEqual(headers["X-Title"], "Vostavo")

    @mock.patch("assessment_runtime.llm_client._get_json")
    def test_health_check_uses_native_ollama_tags_endpoint(self, mock_get):
        mock_get.return_value = {"models": [{"name": "llama3"}]}
        payload = llm_client.health_check(
            provider="ollama",
            base_url="http://localhost:11434",
        )
        self.assertEqual(payload["endpoint"], "http://localhost:11434/api/tags")
        self.assertEqual(payload["payload"]["models"][0]["name"], "llama3")
        self.assertEqual(mock_get.call_args.args[0], "http://localhost:11434/api/tags")

    @mock.patch("assessment_runtime.llm_client._get_json")
    def test_local_health_check_accepts_base_url_variants(self, mock_get):
        mock_get.return_value = {"models": []}
        cases = (
            ("ollama", "http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/api/tags"),
            ("ollama", "http://[::1]:11434/api", "http://[::1]:11434/api/tags"),
            ("lmstudio", "http://localhost:1234", "http://localhost:1234/v1/models"),
            ("lmstudio", "http://[::1]:1234/v1", "http://[::1]:1234/v1/models"),
        )
        for provider, base_url, endpoint in cases:
            with self.subTest(provider=provider, base_url=base_url):
                payload = llm_client.health_check(provider=provider, base_url=base_url)
                self.assertEqual(payload["endpoint"], endpoint)
                self.assertEqual(mock_get.call_args.args[0], endpoint)

    @mock.patch("assessment_runtime.llm_client._get_json")
    def test_health_check_openrouter_uses_models_endpoint_and_env_headers(self, mock_get):
        mock_get.return_value = {"data": [{"id": "google/gemini-3.1-pro-preview"}]}
        with mock.patch.dict(
            llm_client.os.environ,
            {
                "OPENROUTER_API_KEY": "env-key",
                "OPENROUTER_HTTP_REFERER": "http://localhost:8503",
                "OPENROUTER_APP_TITLE": "Vostavo",
            },
            clear=False,
        ):
            payload = llm_client.health_check(
                provider="openrouter",
                base_url="https://openrouter.ai/api/v1",
            )

        self.assertEqual(payload["endpoint"], "https://openrouter.ai/api/v1/models")
        headers = mock_get.call_args.args[1]
        self.assertEqual(headers["Authorization"], "Bearer env-key")
        self.assertEqual(headers["HTTP-Referer"], "http://localhost:8503")
        self.assertEqual(headers["X-OpenRouter-Title"], "Vostavo")

    @mock.patch("assessment_runtime.llm_client._chat_completion", return_value='{"ok": true}')
    def test_test_connection_reports_preview(self, mock_chat):
        payload = llm_client.test_connection(
            provider="openai_compatible",
            model="local-model",
            base_url="http://localhost:9999/v1",
            api_key="abc",
        )
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["base_url"], "http://localhost:9999/v1")
        self.assertIn('"ok": true', payload["content_preview"])
        self.assertEqual(mock_chat.call_args.kwargs["api_key"], "abc")

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_test_connection_openrouter_uses_tutor_json_mode(self, mock_post):
        def echo_probe(_url, request_payload, _headers, _timeout):
            example = request_payload["messages"][0]["content"].split("exactly: ", 1)[1]
            return {"choices": [{"message": {"content": example}}]}

        mock_post.side_effect = echo_probe

        payload = llm_client.test_connection(
            provider="openrouter",
            model="google/gemini-3.8-flash",
            base_url="https://openrouter.ai/api/v1",
            api_key="abc",
        )

        self.assertTrue(payload["ok"])
        request_payload = mock_post.call_args.args[1]
        self.assertEqual(request_payload["response_format"], {"type": "json_object"})
        self.assertEqual(request_payload["provider"], {"zdr": True, "data_collection": "deny"})
        self.assertEqual(request_payload["max_tokens"], 1024)

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_paid_openrouter_connection_accepts_authenticated_output_cutoff(self, mock_post):
        mock_post.return_value = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        result = llm_client.test_connection(provider="openrouter", model="vendor/paid", api_key="fixture-key")
        self.assertTrue(result["ok"])
        self.assertTrue(result["output_cutoff"])
        self.assertEqual(result["content_preview"], "")
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(mock_post.call_args.args[1]["max_tokens"], 1024)

    @mock.patch("assessment_runtime.llm_client._post_json")
    def test_free_openrouter_connection_does_not_accept_output_cutoff(self, mock_post):
        mock_post.return_value = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        with self.assertRaisesRegex(llm_client.LLMClientError, "truncated"):
            llm_client.test_connection(provider="openrouter", model="vendor/model:free", api_key="fixture-key")

    @mock.patch("assessment_runtime.llm_client._chat_completion", return_value="")
    def test_paid_openrouter_connection_does_not_accept_empty_normal_reply(self, _mock_chat):
        with self.assertRaises(llm_client.LLMSchemaError):
            llm_client.test_connection(provider="openrouter", model="vendor/paid", api_key="fixture-key")

    @mock.patch("assessment_runtime.llm_client._chat_completion", return_value=VALID_JSON)
    def test_test_connection_rejects_rubric_reply_for_tutor(self, _mock_chat):
        with self.assertRaises(llm_client.LLMSchemaError) as ctx:
            llm_client.test_connection(provider="openrouter", model="google/gemini-3.8-flash", api_key="abc")
        self.assertIn("capability probe", str(ctx.exception))

    @mock.patch("assessment_runtime.llm_client._chat_completion", return_value=None)
    def test_test_connection_rejects_null_content(self, mock_chat):
        with self.assertRaises(LLMClientError) as ctx:
            llm_client.test_connection(
                provider="openrouter",
                model="google/gemini-3.1-pro-preview",
                base_url="https://openrouter.ai/api/v1",
                api_key="abc",
            )

        self.assertIn("expected text, got NoneType", str(ctx.exception))
        self.assertEqual(mock_chat.call_args.kwargs["api_key"], "abc")

    def test_list_ollama_models_wraps_failures(self):
        with mock.patch("assessment_runtime.llm_client.list_models", side_effect=RuntimeError("boom")):
            payload = json.loads(llm_client.list_ollama_models())

        self.assertEqual(payload["error"], "ollama_tags_failed")
        self.assertIn("boom", payload["detail"])


if __name__ == "__main__":
    unittest.main()
