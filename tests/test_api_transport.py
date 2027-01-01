"""Offline checks for exact API Sheet selection at the HTTP boundary."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
from PIL import Image
from urllib3.exceptions import ReadTimeoutError

from review_engine import api_transport as api


def reply(data=None, status=200, mime="application/json"):
    response = requests.Response()
    response.status_code = status
    response.headers["Content-Type"] = mime
    response._content = (data if isinstance(data, str) else json.dumps(data)).encode()
    response._content_consumed = True
    return response


class ApiTransportTest(unittest.TestCase):
    def setUp(self):
        self.entry = {"name": "Selected", "id": "second", "provider": "custom",
                      "url": "https://relay.test", "api": "fake-secret-2", "model": "model-2"}
        self.post = self.enterContext(patch.object(api.requests, "post"))
        self.cancel = self.enterContext(patch.object(api.cancel_manager, "check_cancelled"))

    def test_chat_uses_exact_key_and_model_once(self):
        self.post.return_value = reply({"choices": [{"message": {"content": " Answer "}}]})
        result = api.call_api_entry(self.entry, "Question", system_prompt="System")
        self.assertEqual(result, "Answer")
        self.post.assert_called_once()
        args, kw = self.post.call_args
        self.assertEqual(args, ("https://relay.test/v1/chat/completions",))
        self.assertEqual(kw["headers"]["Authorization"], "Bearer fake-secret-2")
        self.assertFalse(kw["allow_redirects"])
        self.assertEqual(kw["json"], {"model": "model-2", "messages": [
            {"role": "system", "content": "System"}, {"role": "user", "content": "Question"}]})

    def test_analysis_read_timeout_for_text_and_vision_json_and_sse(self):
        for images, connect in ((None, 15), (["data:image/png;base64,YWJj"], 45)):
            for streaming in (False, True):
                with self.subTest(vision=bool(images), streaming=streaming):
                    self.post.reset_mock()
                    entry = dict(self.entry, provider="xingchi") if streaming else self.entry
                    self.post.return_value = (reply(
                        'data: {"type":"response.completed","response":{"output_text":"OK"}}\n',
                        mime="text/event-stream") if streaming else reply({"output_text": "OK"}))
                    self.assertEqual(api.call_api_entry(entry, "Question", images), "OK")
                    self.post.assert_called_once()
                    kw = self.post.call_args.kwargs
                    self.assertEqual(kw["timeout"], (connect, 600))
                    self.assertEqual(kw["json"].get("stream", False), streaming)

    def test_explicit_timeout_and_short_probes_keep_their_own_limits(self):
        image = ["data:image/png;base64,YWJj"]
        for images, timeout, probe, expected in (
            (None, 75, False, (15, 75)), (image, 75, False, (45, 75)),
            (image, 7.5, False, (7.5, 7.5)), (image, 30, True, (15, 30)),
            (None, 8, True, (8, 8)),
        ):
            with self.subTest(vision=bool(images), timeout=timeout, probe=probe):
                self.post.reset_mock()
                self.post.return_value = reply({"output_text": "OK"})
                api.call_api_entry(self.entry, "Question", images, timeout=timeout, _probe=probe)
                self.post.assert_called_once()
                self.assertEqual(self.post.call_args.kwargs["timeout"], expected)

    def test_catalog_uses_get_only_same_host_and_exact_key(self):
        for path in ("", "/v1/", "/v1/chat/completions", "/v1/responses"):
            with patch.object(api.requests, "get", return_value=reply({"data": [
                    {"id": "sol"}, {"id": "astra"}, {"id": "sol"}, {"id": "bad,model"},
                    {"id": self.entry["api"]}]})) as get:
                self.assertEqual(api.fetch_api_models(self.entry["url"] + path, self.entry["api"]), ["sol", "astra"])
                get.assert_called_once()
                self.assertEqual(get.call_args.args[0], "https://relay.test/v1/models")
                self.assertFalse(get.call_args.kwargs["allow_redirects"])
                self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer fake-secret-2")
        self.post.assert_not_called()

    def test_messages_catalog_and_no_redirect_or_secret_exposure(self):
        with patch.object(api.requests, "get", return_value=reply(self.entry["api"], status=302)) as get:
            with self.assertRaisesRegex(RuntimeError, "302") as error:
                api.fetch_api_models("https://relay.test/v1/messages", self.entry["api"])
            self.assertNotIn(self.entry["api"], str(error.exception))
            self.assertEqual(get.call_args.kwargs["headers"]["x-api-key"], self.entry["api"])
            get.assert_called_once()
        self.post.assert_not_called()

    def test_local_netrc_cannot_override_selected_key(self):
        self.post.side_effect = lambda url, **kw: requests.request("POST", url, **kw)
        with patch("requests.sessions.get_netrc_auth", return_value=("local", "other")), \
                patch("requests.sessions.Session.send", return_value=reply({"output_text": "OK"})) as send:
            api.call_api_entry(self.entry, "Question")
        self.assertEqual(send.call_args.args[0].headers["Authorization"], "Bearer fake-secret-2")

    def test_agentrouter_default_protocol_follows_model(self):
        for model, endpoint in [("deepseek-v4.1-flash", "chat/completions"), ("gpt-example", "responses")]:
            with self.subTest(model=model):
                self.post.return_value = reply({"output_text": "done"})
                entry = dict(self.entry, provider="agentrouter", url="https://agentrouter.org/v1/", model=model)
                api.call_api_entry(entry, "Question", ["data:image/jpeg;base64,YWJj"])
                self.assertEqual(self.post.call_args.args[0], "https://agentrouter.org/v1/" + endpoint)
                body = self.post.call_args.kwargs["json"]
                self.assertEqual(body["model"], model)
                self.assertIn("data:image/jpeg;base64,YWJj", json.dumps(body))

    def test_custom_gpt6_uses_responses_streaming_for_vision(self):
        entry = dict(self.entry, provider="custom", url="https://a6api.test/v1", model="gpt-6.2-sol")
        self.post.return_value = reply(
            'data: {"type":"response.output_text.delta","delta":"Red"}\n'
            'data: {"type":"response.completed","response":{"output_text":"Red"}}\n',
            mime="text/event-stream",
        )
        result = api.call_api_entry(
            entry, "What color?", ["data:image/png;base64,YWJj"], system_prompt="System",
        )
        self.assertEqual(result, "Red")
        self.post.assert_called_once()
        args, kw = self.post.call_args
        self.assertEqual(args[0], "https://a6api.test/v1/responses")
        body = kw["json"]
        self.assertEqual(body["model"], "gpt-6.2-sol")
        self.assertEqual(body["instructions"], "System")
        self.assertTrue(body["stream"])
        self.assertFalse(body["store"])
        self.assertEqual(body["reasoning"], {"effort": "low"})
        parts = body["input"][0]["content"]
        self.assertEqual(parts[0], {"type": "input_image", "image_url": "data:image/png;base64,YWJj"})
        self.assertEqual(parts[-1], {"type": "input_text", "text": "What color?"})

    def test_custom_gpt6_responses_missing_route_falls_back_to_chat(self):
        entry = dict(self.entry, provider="custom", url="https://a6api.test/v1", model="gpt-6.2-sol")
        self.post.side_effect = [
            reply('{"error":{"message":"Invalid URL (POST /v1/responses)","code":"api_route_not_found"}}', 400),
            reply({"choices": [{"message": {"content": "OK"}}]}),
        ]
        self.assertEqual(api.call_api_entry(entry, "Question"), "OK")
        self.assertEqual([c.args[0] for c in self.post.call_args_list], [
            "https://a6api.test/v1/responses", "https://a6api.test/v1/chat/completions",
        ])

    def test_xingchi_stream_exact_model_and_vision(self):
        entry = dict(self.entry, provider="xingchi", url="https://api.xingchiapi.com/v1", model="gpt-6.1-sol")
        self.post.return_value = reply(
            'data: {"type":"response.output_text.delta","delta":"OK"}\n'
            'data: {"type":"response.completed","response":{"output_text":"OK"}}\n',
            mime="text/event-stream",
        )
        with tempfile.TemporaryDirectory() as folder:
            for i in range(10):
                Image.new("RGB", (4, 4), (i * 20, 0, 0)).save(Path(folder) / f"shot_sheet_{i}.jpg")
            Path(folder, "shot_timeline.txt").write_text("Timeline", encoding="utf-8")
            result = api.call_api_entry(entry, "Question", folder, system_prompt="System")
        self.assertEqual(result, "OK")
        self.post.assert_called_once()
        args, kw = self.post.call_args
        self.assertEqual(args[0], "https://api.xingchiapi.com/v1/responses")
        body = kw["json"]
        self.assertTrue(kw["stream"] and body["stream"])
        self.assertFalse(body["store"])
        self.assertEqual(body["model"], "gpt-6.1-sol")
        self.assertEqual(body["instructions"], "System")
        parts = body["input"][0]["content"]
        self.assertEqual(len(parts), 7)
        self.assertTrue(all(part["image_url"].startswith("data:image/jpeg;base64,") for part in parts[:-1]))
        self.assertIn("Timeline", parts[-1]["text"])

    def test_xingchi_clean_eof_after_explicit_text_done_preserves_answer(self):
        self.post.return_value = reply(
            'data: {"type":"response.output_text.done","text":"complete"}\n', mime='text/event-stream')
        self.assertEqual(api.call_api_entry(dict(self.entry, provider='xingchi'), 'Question'), 'complete')
        self.post.assert_called_once()

    def test_explicit_messages_endpoint_overrides_provider_default(self):
        entry = dict(self.entry, url="https://relay.test/custom/v1/messages", provider="xingchi")
        self.post.return_value = reply({"content": [{"type": "text", "text": "Answer"}]})
        result = api.call_api_entry(entry, "Question", ["data:image/png;base64,YWJj"], system_prompt="System")
        self.assertEqual(result, "Answer")
        args, kw = self.post.call_args
        self.assertEqual(args[0], entry["url"])
        self.assertNotIn("Authorization", kw["headers"])
        self.assertEqual(kw["headers"]["x-api-key"], entry["api"])
        self.assertEqual(kw["json"]["system"], "System")
        image = kw["json"]["messages"][0]["content"][0]
        self.assertEqual(image["source"], {"type": "base64", "media_type": "image/png", "data": "YWJj"})

    def test_missing_route_retries_protocol_on_same_host_only(self):
        self.post.side_effect = [reply("Not Found", 404), reply({"output": [
            {"content": [{"type": "output_text", "text": "Answer"}]}]})]
        self.assertEqual(api.call_api_entry(self.entry, "Question"), "Answer")
        self.assertEqual([c.args[0] for c in self.post.call_args_list], [
            "https://relay.test/v1/chat/completions", "https://relay.test/v1/responses"])
        for call in self.post.call_args_list:
            self.assertEqual(call.kwargs["json"]["model"], self.entry["model"])
            self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer fake-secret-2")

    def test_explicit_endpoint_disables_protocol_retry(self):
        entry = dict(self.entry, url="https://relay.test/custom/responses")
        self.post.return_value = reply("Not Found", 404)
        with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            api.call_api_entry(entry, "Question")
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.args[0], entry["url"])

    def test_failures_do_not_retry_or_expose_key(self):
        for status in (307, 400, 401, 403, 404, 429, 503):
            with self.subTest(status=status):
                self.post.reset_mock()
                self.post.return_value = reply("model_not_found fake-secret-2", status)
                with self.assertRaisesRegex(RuntimeError, f"HTTP {status}") as err:
                    api.call_api_entry(self.entry, "Question")
                self.post.assert_called_once()
                self.assertNotIn(self.entry["api"], str(err.exception))

    def test_network_errors_do_not_expose_key(self):
        self.post.side_effect = requests.ConnectionError(self.entry["api"])
        with self.assertRaises(RuntimeError) as err:
            api.call_api_entry(self.entry, "Question")
        self.assertNotIn(self.entry["api"], str(err.exception))
        self.post.assert_called_once()

    def test_connect_and_read_timeouts_report_the_correct_limit_before_headers(self):
        for exc, images, message in (
            (requests.ConnectTimeout, None, "kết nối.*15"),
            (requests.ConnectTimeout, ["data:image/png;base64,YWJj"], "kết nối.*45"),
            (requests.ReadTimeout, None, "Hết thời gian chờ API.*600"),
        ):
            with self.subTest(exc=exc.__name__, vision=bool(images)):
                self.post.reset_mock()
                self.post.side_effect = exc(self.entry["api"])
                with self.assertRaisesRegex(api.ApiCallError, message) as err:
                    api.call_api_entry(self.entry, "Question", images)
                self.assertEqual(err.exception.kind, "transient")
                self.assertNotIn(self.entry["api"], str(err.exception))
                self.post.assert_called_once()

    def test_wrapped_read_timeout_uses_the_active_limit_while_reading_json_or_sse(self):
        for mime, reader, phase in (("application/json", "json", "HTTP"),
                                    ("text/event-stream", "iter_lines", "SSE")):
            for options, limit in (({}, 600), ({"timeout": 37}, 37)):
                with self.subTest(reader=reader, limit=limit):
                    self.post.reset_mock()
                    self.post.return_value = reply("", mime=mime)
                    wrapped = requests.ConnectionError(ReadTimeoutError(None, "/", self.entry["api"]))
                    with patch.object(self.post.return_value, reader, side_effect=wrapped), \
                            self.assertRaisesRegex(api.ApiCallError, f"Hết thời gian chờ API.*{phase}.*{limit}") as err:
                        api.call_api_entry(self.entry, "Question", **options)
                    self.assertEqual(err.exception.kind, "transient")
                    self.assertNotIn(self.entry["api"], str(err.exception))
                    self.post.assert_called_once()

    def test_upstream_http_timeout_status_is_not_a_local_read_timeout(self):
        for status in (408, 504):
            with self.subTest(status=status):
                self.post.reset_mock()
                self.post.return_value = reply("Read timed out. " + self.entry["api"], status, mime="text/plain")
                with self.assertRaisesRegex(api.ApiCallError, f"HTTP {status}") as err:
                    api.call_api_entry(dict(self.entry, provider="xingchi"), "Question")
                self.assertEqual(err.exception.kind, "transient")
                self.assertNotIn("Hết thời gian chờ API", str(err.exception))
                self.assertNotIn(self.entry["api"], str(err.exception))
                self.post.assert_called_once()

    def test_safe_diagnostics_distinguish_upload_timeout_and_sse_connection_loss(self):
        self.post.side_effect = requests.ConnectionError('The write operation timed out ' + self.entry['api'])
        with self.assertRaisesRegex(api.ApiCallError, 'gửi dữ liệu') as err:
            api.call_api_entry(self.entry, 'Question')
        self.assertTrue(err.exception.reduce_images)
        self.assertNotIn(self.entry['api'], str(err.exception))
        self.post.side_effect = None
        self.post.return_value = reply('', mime='text/event-stream')
        with patch.object(self.post.return_value, 'iter_lines', side_effect=requests.ConnectionError(self.entry['api'])), \
                self.assertRaisesRegex(api.ApiCallError, 'nhận luồng SSE') as err:
            api.call_api_entry(self.entry, 'Question')
        self.assertTrue(err.exception.reduce_images)
        self.assertNotIn(self.entry['api'], str(err.exception))

    def test_http_failure_kinds_without_body_or_key(self):
        cases = [
            (400, 'context_length_exceeded', 'request'), (400, 'invalid_request_error', 'request'),
            (400, 'model_not_found', 'unavailable'), (400, 'unsupported_image_input', 'capability'),
            (401, '', 'account'), (402, '', 'account'), (403, 'forbidden', 'request'),
            (403, 'invalid_api_key', 'account'), (403, 'content_policy_violation', 'request'),
            (404, '', 'unavailable'), (408, '', 'transient'), (413, '', 'request'),
            (429, 'rate_limit_exceeded', 'transient'), (429, 'insufficient_quota', 'account'),
            (500, '', 'transient'), (502, '', 'transient'), (503, '', 'transient'), (504, '', 'transient'),
        ]
        entry = dict(self.entry, url='https://relay.test/v1/responses')
        for status, code, expected in cases:
            with self.subTest(status=status, code=code):
                self.post.reset_mock()
                self.post.return_value = reply({'error': {'code': code, 'message': 'secret ' + entry['api']}}, status)
                with self.assertRaisesRegex(api.ApiCallError, f'HTTP {status}') as err:
                    api.call_api_entry(entry, 'Question')
                self.assertEqual(err.exception.kind, expected)
                self.assertNotIn('secret', str(err.exception))
                self.post.assert_called_once()

    def test_sse_error_overrides_partial_text_and_classifies_nested_reason(self):
        cases = [
            ({'type': 'response.failed', 'response': {'error': {'code': 'insufficient_quota'}}}, 'account'),
            ({'type': 'response.failed', 'response': {'error': {'code': 'model_not_found'}}}, 'unavailable'),
            ({'type': 'response.incomplete', 'response': {'incomplete_details': {'reason': 'max_output_tokens'}}},
             'request'),
            ({'type': 'error', 'code': 'upstream_error'}, 'transient'),
            ({'type': 'error', 'message': 'Model does not support image inputs.'}, 'capability'),
            ({'type': 'response.failed', 'response': {'error': {'message': self.entry['api']}}}, 'response'),
            ({'type': 'response.incomplete'}, 'response'), ({'type': 'response.cancelled'}, 'response'),
            ({'type': 'response.completed', 'response': {'status': 'cancelled'}}, 'response'),
        ]
        for event, expected in cases:
            with self.subTest(event=event):
                self.post.return_value = reply(
                    'data: {"type":"response.output_text.delta","delta":"part"}\n'
                    f'data: {json.dumps(event)}\ndata: [DONE]\n', mime='text/event-stream')
                with self.assertRaises(api.ApiCallError) as err:
                    api.call_api_entry(self.entry, 'Question')
                self.assertEqual(err.exception.kind, expected)
                self.assertNotIn(self.entry['api'], str(err.exception))

    def test_malformed_envelopes_are_distinct_from_network_failures(self):
        for response in (reply('{'), reply([]), reply({}), reply({'output_text': ''}),
                         reply('data: {bad}\n', mime='text/event-stream'), reply('', mime='text/event-stream')):
            self.post.return_value = response
            with self.assertRaises(api.ApiCallError) as err:
                api.call_api_entry(self.entry, 'Question')
            self.assertEqual(err.exception.kind, 'response')
        self.post.return_value = reply('data: {"type":"response.output_text.delta","delta":"part"}\n',
                                       mime='text/event-stream')
        with self.assertRaises(api.ApiCallError) as err:
            api.call_api_entry(self.entry, 'Question')
        self.assertEqual(err.exception.kind, 'transient')

    def test_read_timeout_and_broken_connections_are_safe_and_retryable(self):
        for exc, message in ((requests.ConnectionError('Read timed out.'), 'Hết thời gian chờ API.*600'),
                             (requests.ReadTimeout(), 'Hết thời gian chờ API.*600'),
                             (requests.exceptions.ChunkedEncodingError(), 'ngắt luồng'),
                             (requests.ConnectionError(), 'Mất kết nối')):
            with self.subTest(exc=type(exc)):
                self.post.reset_mock()
                self.post.return_value = reply('', mime='text/event-stream')
                exc.args = (*exc.args, self.entry['api'])
                with patch.object(self.post.return_value, 'iter_lines', side_effect=exc), \
                        self.assertRaisesRegex(api.ApiCallError, message) as err:
                    api.call_api_entry(self.entry, 'Question')
                self.assertEqual(err.exception.kind, 'transient')
                self.assertNotIn(self.entry['api'], str(err.exception))
                self.post.assert_called_once()

    def test_local_errors_do_not_mark_provider_unavailable(self):
        for change in ({'url': 'http://wrong.test'}, {'url': 'https://['}, {'model': 'a,b'}, {'api': ''}):
            with self.assertRaises(api.ApiCallError) as err:
                api.call_api_entry(dict(self.entry, **change), 'Question')
            self.assertEqual(err.exception.kind, 'request')
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(api.ApiCallError) as err:
            api.call_api_entry(self.entry, 'Question', [Path(folder) / 'missing.png'])
        self.assertEqual(err.exception.kind, 'request')
        self.post.assert_not_called()

    def test_stop_during_sse_is_never_reclassified_as_transport_failure(self):
        def interrupted_stream():
            # Signal Stop during the stream, independently of the number of earlier cancellation checks.
            self.cancel.side_effect = InterruptedError('stopped')
            yield b'data: {"type":"response.output_text.delta","delta":"partial"}'
            self.fail('The client kept reading after Stop')

        self.post.return_value = reply('', mime='text/event-stream')
        with patch.object(self.post.return_value, 'iter_lines', side_effect=interrupted_stream), \
                self.assertRaises(InterruptedError):
            api.call_api_entry(self.entry, 'Question')
        self.post.assert_called_once()

    def test_rejects_bad_urls_before_sending_key(self):
        for url in ("http://relay.test", "https://token@relay.test", "https://relay.test/?token=abc"):
            with self.assertRaises(RuntimeError):
                api.call_api_entry(dict(self.entry, url=url), "Question")
        self.post.assert_not_called()

    def test_empty_failed_and_partial_responses_are_errors(self):
        for response in (reply({}), reply({"error": {"message": "fake-secret-2"}}),
                         reply('data: {"type":"response.output_text.delta","delta":"part"}\n',
                               mime="text/event-stream")):
            self.post.return_value = response
            with self.assertRaises(RuntimeError) as err:
                api.call_api_entry(self.entry, "Question")
            self.assertNotIn(self.entry["api"], str(err.exception))

    def test_cancel_stops_job_but_not_manual_gui_test(self):
        self.cancel.side_effect = InterruptedError("Stopped")
        with self.assertRaises(InterruptedError):
            api.call_api_entry(self.entry, "Question")
        self.post.assert_not_called()
        self.post.return_value = reply({"output_text": "remote reply with fake-secret-2"})
        self.assertEqual(api.test_api_entry(self.entry), "OK")
        self.post.assert_called_once()
        self.assertEqual(self.post.call_args.kwargs["timeout"], (15, 30))


if __name__ == "__main__":
    unittest.main()
