"""Offline end-to-end checks from the persisted GUI selection to the request."""

import copy
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests
from PIL import Image

from core import cancel_manager
from core.antigravity_processor import AntigravityProcessor
from review_engine.ai_preflight import preflight_ai_route_for_job
from review_engine import ai_preflight as pf
from review_engine import api_transport as transport
from review_engine import llm_client as lc


def row(rid, model="chosen", url="https://site.test/v1"):
    return dict(id=rid, name="Test " + rid, provider="custom", api="fake-key-" + rid,
                url=url, model=model)


def response(status=200, error_code=""):
    resp = requests.Response()
    resp.status_code = status
    resp.headers["Content-Type"] = "application/json"
    resp._content = b'{"choices":[{"message":{"content":"OK"}}]}'
    if error_code:
        resp._content = json.dumps({"error": {"code": error_code}}).encode()
    resp._content_consumed = True
    return resp


class TestGuiPriority(unittest.TestCase):
    def setUp(self):
        cancel_manager.reset_cancel()
        self.addCleanup(cancel_manager.reset_cancel)
        pf.clear_cache()
        self.addCleanup(pf.clear_cache)
        self.cfg = dict(ai_backend="codex", codex_provider="custom", agy_preferred_model="auto:carbon",
                        api_pool_selected_id="B", api_pool_records=[
                            row("a", "other", "https://another.test/v1"), row("B"), row("c")])
        self.enterContext(patch.object(lc, "load_config", side_effect=lambda: copy.deepcopy(self.cfg)))
        self.enterContext(patch.object(pf, "_load_cfg", side_effect=lambda: copy.deepcopy(self.cfg)))
        self.enterContext(patch("core.config_manager.save_config", side_effect=AssertionError("no writes")))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("no live HTTP")))
        self.post = self.enterContext(patch("requests.post", side_effect=lambda *a, **kw: response()))
        self.pause = self.enterContext(patch.object(lc, "_retry_pause"))
        self.probe_agy = self.enterContext(patch.object(pf, "_probe_agy", return_value=pf.ProbeResult("agy", True, "ok")))
        self.client = lc.LLMClient()
        self.agy = self.enterContext(patch.object(self.client, "_call_agy_direct", return_value="AGY"))
        self.pipe = SimpleNamespace(llm=self.client)

    def job(self):
        return preflight_ai_route_for_job(self.pipe, self.cfg["ai_backend"], force=True)

    def ask(self, **kw):
        return self.client.ask_text("system", "user", job_dir="", **kw)

    def keys(self):
        return [c.kwargs["headers"]["Authorization"] for c in self.post.call_args_list]

    def select_xingchi(self, mode="strict"):
        # Existing GUI picks may still refer to the Sol row, listed before Astra.
        sol = dict(row("sol", "gpt-6.2-sol", "https://api.xingchiapi.com/v1"), provider="xingchi")
        astra = dict(sol, id="astra", name="Test Astra", model="gpt-6.3-astra")
        other = dict(astra, id="other", api="fake-key-other")
        self.cfg.update(codex_provider="xingchi", ai_fallback_mode=mode, api_pool_selected_id="sol",
                        api_pool_records=[other, sol, astra])

    def models(self):
        return [c.kwargs["json"]["model"] for c in self.post.call_args_list]

    def test_xingchi_strict_uses_sol_when_astra_is_down_and_rechecks_astra_next_job(self):
        self.select_xingchi()
        self.post.side_effect = [response(404, "model_not_found"), response(), response(), response(),
                                 response(), response(), response()]
        self.assertEqual(self.job().routes, dict(text="pool:sol", vision="pool:sol"))
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.job().routes, dict(text="pool:astra", vision="pool:astra"))
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.models(), ["gpt-6.3-astra"] + ["gpt-6.2-sol"] * 3 + ["gpt-6.3-astra"] * 3)
        self.assertEqual(self.keys(), ["Bearer fake-key-sol"] * 7)
        self.assertEqual(self.cfg["api_pool_selected_id"], "sol")

    def test_xingchi_strict_replays_on_sol_mid_job_and_stops_before_another_key(self):
        self.select_xingchi()
        session = self.job()
        self.assertEqual(session.text_provider, "pool:astra")
        self.post.reset_mock()
        self.post.side_effect = [response(404, "model_not_found"), response(), response(404, "model_not_found")]
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(session.text_provider, "pool:sol")
        with self.assertRaisesRegex(RuntimeError, "Strict"):
            self.ask()
        self.assertEqual(self.models(), ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.2-sol"])
        self.assertEqual(self.keys(), ["Bearer fake-key-sol"] * 3)
        self.agy.assert_not_called()
        self.probe_agy.assert_not_called()

    def test_xingchi_keeps_astra_for_text_when_only_sol_supports_vision(self):
        self.select_xingchi()
        self.post.side_effect = [response(), response(400, "unsupported_image_input"), response(), response(),
                                 response(), response()]
        self.assertEqual(self.job().routes, dict(text="pool:astra", vision="pool:sol"))
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (2, 2)).save(Path(folder) / "shot_sheet_01.jpg")
            self.assertEqual(self.ask(sheets_dir=folder), "OK")
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.models()[-2:], ["gpt-6.2-sol", "gpt-6.3-astra"])

    def test_agy_fallback_without_preflight_uses_ranked_xingchi_group_first(self):
        self.select_xingchi(mode="auto")
        self.cfg["ai_backend"] = "agy"
        self.agy.side_effect = RuntimeError("quota")
        self.post.side_effect = [response(404, "model_not_found"), response()]
        self.assertEqual(self.ask(), "OK")
        self.agy.assert_called_once()
        self.probe_agy.assert_not_called()
        self.assertEqual(self.models(), ["gpt-6.3-astra", "gpt-6.2-sol"])
        self.assertEqual(self.keys(), ["Bearer fake-key-sol"] * 2)

    def test_success_calls_only_gui_row_even_for_vision_and_next_job(self):
        session = self.job()
        self.assertEqual(list(session.results), ["pool:B"])
        self.assertEqual(self.ask(), "OK")
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (2, 2)).save(Path(folder) / "shot_sheet_01.jpg")
            self.assertEqual(self.ask(sheets_dir=folder), "OK")
        parts = self.post.call_args.kwargs["json"]["messages"][-1]["content"]
        self.assertEqual(parts[0]["type"], "image_url")
        self.job()
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 6)
        self.assertTrue(all(c.kwargs["json"]["model"] == "chosen" for c in self.post.call_args_list))
        self.assertNotIn("fake-key", str(session.summary_lines()))
        self.probe_agy.assert_not_called()
        self.agy.assert_not_called()

    def test_agy_precedes_every_api_and_next_job_restarts_on_agy(self):
        self.cfg["ai_backend"] = "agy"
        self.assertEqual(self.job().primary, "agy")
        self.assertEqual(self.ask(), "AGY")
        self.assertEqual(self.agy.call_args.kwargs["preferred_model"], "auto:carbon")
        self.post.assert_not_called()
        self.agy.side_effect = RuntimeError("quota")
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 2)
        self.assertEqual(self.agy.call_count, 2)
        self.assertEqual(self.job().text_provider, "agy")
        self.assertEqual(self.cfg["ai_backend"], "agy")

    def test_preflight_stops_at_first_success_and_runtime_advances_past_failures(self):
        # Each healthy pool probe checks text then a tiny vision request.
        self.post.side_effect = [response(401), response(), response(), response(402), response(), response(), response()]
        session = self.job()
        self.probe_agy.assert_not_called()
        self.assertEqual(session.text_provider, "pool:c")
        self.assertEqual(session.vision_provider, "pool:c")
        self.assertEqual(self.ask(), "OK")
        self.agy.assert_not_called()
        self.assertEqual(session.vision_provider, "pool:a")
        self.assertEqual(self.job().text_provider, "pool:B")
        self.assertEqual(self.keys(), ["Bearer fake-key-" + x for x in ("B", "c", "c", "c", "a", "B", "B")])
        self.assertEqual(self.cfg["api_pool_selected_id"], "B")

    def test_same_key_other_model_then_other_site_then_agy(self):
        from core.api_pool import apply_api_pool_entries

        with patch("core.api_pool.save_config"):
            self.cfg = apply_api_pool_entries([
                row("other", "external", "https://another.test/v1"), row("B", "chosen, alternate"),
            ], self.cfg)
        self.post.side_effect = [response(402), response(402), response(402)]
        self.assertEqual(self.ask(), "AGY")
        self.assertEqual(self.keys(), ["Bearer fake-key-B", "Bearer fake-key-B", "Bearer fake-key-other"])
        self.assertEqual([c.kwargs["json"]["model"] for c in self.post.call_args_list],
                         ["chosen", "alternate", "external"])
        self.agy.assert_called_once()

    def test_missing_entry_never_uses_legacy_or_silently_rewrites_id(self):
        self.cfg.update(api_pool_selected_id="missing", codex_api_key="stale-key")
        self.assertEqual(self.job().text_provider, "pool:a")
        self.assertEqual(self.cfg["api_pool_selected_id"], "missing")
        self.assertEqual(self.keys(), ["Bearer fake-key-a", "Bearer fake-key-a"])
        self.cfg["ai_fallback_mode"] = "strict"
        with self.assertRaisesRegex(RuntimeError, "Strict"):
            self.job()
        self.probe_agy.assert_not_called()

    def test_strict_never_tries_even_an_equivalent_key(self):
        self.cfg["ai_fallback_mode"] = "strict"
        self.post.side_effect = [response(), response(), response(429), response(429)]
        self.job()
        with self.assertRaisesRegex(RuntimeError, "Strict"):
            self.ask()
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 4)
        self.agy.assert_not_called()
        self.probe_agy.assert_not_called()

    def test_switch_same_site_model_or_key_without_extra_probes(self):
        self.ask()
        self.cfg["api_pool_selected_id"] = "c"
        self.ask()
        self.cfg["api_pool_records"][2].update(model="updated", api="rotated")
        self.ask()
        self.assertEqual(self.keys(), ["Bearer fake-key-B", "Bearer fake-key-c", "Bearer rotated"])
        self.assertEqual(self.post.call_args.kwargs["json"]["model"], "updated")
        self.cfg["ai_backend"] = "agy"
        self.assertEqual(self.ask(), "AGY")
        self.probe_agy.assert_not_called()

    def test_previous_failure_cache_cannot_bypass_selection(self):
        self.post.side_effect = [response(401), response(), response()]
        self.assertFalse(pf.probe_provider("pool:B", self.cfg).ok)
        self.assertEqual(pf.plan_routes(self.cfg).text_provider, "pool:B")
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 3)

    def test_cancel_does_not_switch_provider_or_retry_json(self):
        self.post.side_effect = InterruptedError("stopped")
        with self.assertRaises(InterruptedError):
            self.client.ask_json("sys", "user", job_dir="")
        self.post.assert_called_once()
        self.agy.assert_not_called()
        self.assertEqual(self.client.get_route_session().text_provider, "pool:B")

    def test_long_text_and_vision_keep_first_request_and_report_wait(self):
        self.cfg["api_pool_records"][1].update(provider="xingchi", model="gpt-6.3-astra")
        session = self.job()
        self.assertEqual([c.kwargs["timeout"][1] for c in self.post.call_args_list], [30, 30])
        self.post.reset_mock()
        release = threading.Event()

        def slow_answer(url, **kw):
            if kw["timeout"][1] < 156:
                raise requests.ReadTimeout()
            self.assertTrue(release.wait(4), "No progress was logged while waiting for AI")
            return response()

        self.post.side_effect = slow_answer
        with tempfile.TemporaryDirectory() as folder, patch.object(transport, "_PROGRESS_INTERVAL", 0.01):
            Image.new("RGB", (2, 2)).save(Path(folder) / "shot_sheet_01.jpg")
            for mode, sheets in (("TEXT", ""), ("VISION", folder)):
                release.clear()
                with self.subTest(mode=mode), self.assertLogs("LLMClient", level="INFO") as logs:
                    original = transport.logger.info

                    def progress(*args):
                        original(*args)
                        if "Đang chờ AI" in args[0]:
                            release.set()

                    with patch.object(transport.logger, "info", side_effect=progress):
                        self.assertEqual(self.ask(sheets_dir=sheets, prefer_tier="max"), "OK")
                self.assertIn(mode + " · Đang chờ AI", str(logs.output))
                self.assertIn("600 giây", str(logs.output))
                self.assertNotIn("fake-key", str(logs.output))
        self.assertEqual([c.kwargs["timeout"] for c in self.post.call_args_list], [(15, 600), (45, 600)])
        self.assertEqual(session.routes, dict(text="pool:B", vision="pool:B"))
        self.pause.assert_not_called()
        self.agy.assert_not_called()

    def test_stop_during_wait_discards_late_response_before_protocol_retry(self):
        release = threading.Event()
        closed = threading.Event()
        late = response(404)
        late.close = closed.set

        def blocked_request(*args, **kw):
            cancel_manager.request_cancel()
            if not release.wait(4):
                raise AssertionError("Stop waited for the network call")
            return late

        self.post.side_effect = blocked_request
        try:
            with self.assertRaises(InterruptedError):
                self.ask()
        finally:
            cancel_manager.reset_cancel()
            release.set()
        self.assertTrue(closed.wait(2))
        self.post.assert_called_once()
        self.pause.assert_not_called()
        self.agy.assert_not_called()
        self.assertEqual(self.client.get_route_session().routes, dict(text="pool:B", vision="pool:B"))

    def test_http_refusal_does_not_wait_for_slow_error_body_or_retry(self):
        release = threading.Event()
        closed = threading.Event()
        refused = response(403)
        refused.close = closed.set

        def slow_error_body():
            if not release.wait(4):
                raise AssertionError("Ignored the HTTP refusal while waiting for its body")
            return {"error": {"message": "fake-key-B"}}

        refused.json = slow_error_body
        self.post.side_effect = [refused]
        try:
            with patch.object(transport, "_ERROR_DETAIL_TIMEOUT", 0.01), self.assertRaisesRegex(RuntimeError, "HTTP 403"):
                self.client.ask_json("system", "user", job_dir="")
        finally:
            release.set()
        self.assertTrue(closed.wait(2))
        self.post.assert_called_once()
        self.pause.assert_not_called()
        self.agy.assert_not_called()

    def test_invalid_json_stays_on_selected_model_after_corrections(self):
        with patch("review_engine.api_transport.call_api_entry", side_effect=["bad", "bad", '{"ok": true}']) as call:
            with self.assertRaisesRegex(RuntimeError, "JSON không hợp lệ"):
                self.client.ask_json("sys", "user", job_dir="")
            self.assertEqual(self.client.ask_json("sys", "next", job_dir=""), {"ok": True})
        self.assertEqual([c.args[0]["id"] for c in call.call_args_list], ["B", "B", "B"])
        self.assertIn("The previous response was invalid JSON", call.call_args_list[1].args[1])
        self.assertFalse(self.client.get_route_session().failed)
        self.agy.assert_not_called()

    def test_xingchi_stream_break_replays_same_model_and_prompt_without_switch(self):
        self.cfg["api_pool_records"][1].update(provider="xingchi", model="gpt-6.3-astra")
        session = self.job()
        final = response()
        final._content = b'{"output_text":"{\\"approved\\":true}"}'
        self.post.side_effect = [requests.exceptions.ChunkedEncodingError("fake-key-B"), final]
        with self.assertLogs("LLMClient", level="INFO") as logs:
            result = self.client.ask_json("system", "critique Part 2", job_dir="", prefer_tier="high")
        self.assertEqual(result, {"approved": True})
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 4)
        a, b = self.post.call_args_list[-2:]
        self.assertEqual(a, b)
        self.assertEqual(a.kwargs["json"]["model"], "gpt-6.3-astra")
        self.assertEqual(a.kwargs["json"]["input"][0]["content"][0]["text"], "critique Part 2")
        self.assertNotIn("fake-key-B", str(logs.output))
        self.assertEqual(session.routes, dict(text="pool:B", vision="pool:B"))
        self.pause.assert_called_once()
        self.agy.assert_not_called()

    def test_probe_ok_retries_original_once_no_switch_even_if_it_still_fails(self):
        self.post.side_effect = [response(503), requests.Timeout(), response(), response(503), response()]
        with self.assertRaisesRegex(RuntimeError, "sau 3 lần"):
            self.client.ask_json("system", "critique", job_dir="")
        self.assertEqual(self.post.call_count, 4)
        self.assertEqual([call.kwargs["json"]["messages"][-1]["content"] for call in self.post.call_args_list],
                         ["critique", "critique", "Reply with only OK.", "critique"])
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 5)
        self.assertEqual(self.client.get_route_session().routes, dict(text="pool:B", vision="pool:B"))
        self.agy.assert_not_called()

    def test_confirmed_text_outage_advances_only_text(self):
        session = self.job()
        self.post.reset_mock()
        self.post.side_effect = [requests.Timeout(), response(503), response(503), response(), response(), response()]
        self.assertEqual(self.ask(), "OK")
        self.assertEqual(self.ask(), "OK")
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (2, 2)).save(Path(folder) / "shot_sheet_01.jpg")
            self.assertEqual(self.ask(sheets_dir=folder), "OK")
        self.assertEqual(self.keys(), ["Bearer fake-key-" + i for i in "BBBccB"])
        self.assertEqual(session.routes, dict(text="pool:c", vision="pool:B"))
        self.assertFalse(session.failed)
        self.assertEqual(session.failed_by_capability["text"], {"pool:B"})
        self.agy.assert_not_called()

    def test_failed_vision_probe_contains_only_synthetic_image_and_preserves_text(self):
        self.post.side_effect = [response(503), response(503), requests.Timeout(), response(), response()]
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (4, 4)).save(Path(folder) / "shot_sheet_01.jpg")
            self.assertEqual(self.ask(sheets_dir=folder), "OK")
        self.assertEqual(self.ask(), "OK")
        probe = self.post.call_args_list[2].kwargs["json"]["messages"]
        self.assertEqual(len(probe), 1)
        self.assertEqual(probe[0]["content"][0]["image_url"]["url"], pf._VISION_PROBE_IMAGE)
        self.assertEqual(self.keys(), ["Bearer fake-key-" + i for i in "BBBcB"])
        self.assertEqual(self.client.get_route_session().routes, dict(text="pool:B", vision="pool:c"))


    def test_strict_vision_reduces_only_transport_or_413_without_failing_selected_route(self):
        self.cfg['ai_fallback_mode'] = 'strict'
        with tempfile.TemporaryDirectory() as folder:
            Image.new('RGB', (2, 2)).save(Path(folder) / 'shot_sheet_01.jpg')
            for errors in ([response(413)], [requests.Timeout(), requests.Timeout()]):
                self.post.reset_mock()
                self.post.side_effect = errors
                with self.assertRaises(lc.VisionBatchError):
                    self.client.ask_json('sys', 'rows', '', sheets_dir=folder, adaptive_vision=True)
                self.assertEqual(self.keys(), ['Bearer fake-key-B'] * len(errors))
                self.assertEqual(self.client.get_route_session().vision_provider, 'pool:B')
            self.post.side_effect = [response(400)]
            with self.assertRaisesRegex(RuntimeError, 'HTTP 400') as raised:
                self.client.ask_json('sys', 'rows', '', sheets_dir=folder, adaptive_vision=True)
            self.assertNotIsInstance(raised.exception, lc.VisionBatchError)
        self.agy.assert_not_called()

    def test_bad_request_never_sends_content_to_backups_or_rewrites_prompt(self):
        for status in (400, 403, 413, 422):
            with self.subTest(status=status):
                self.post.reset_mock()
                self.post.side_effect = [response(status)]
                with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                    self.client.ask_json("system", "user", job_dir="")
                self.assertEqual(self.keys(), ["Bearer fake-key-B"])
                self.assertEqual(self.client.get_route_session().routes, dict(text="pool:B", vision="pool:B"))
        self.agy.assert_not_called()

    def test_local_error_and_unknown_verification_do_not_trigger_failover(self):
        with patch.object(self.client, "_call_provider_for_route", side_effect=FileNotFoundError("image")) as call:
            with self.assertRaisesRegex(RuntimeError, "Giữ nguyên AI"):
                self.client.ask_json("system", "user", job_dir="")
            call.assert_called_once()
        self.post.side_effect = [requests.Timeout(), response(502), response(400)]
        with self.assertRaisesRegex(RuntimeError, "Chưa xác định"):
            self.ask()
        self.assertEqual(self.keys(), ["Bearer fake-key-B"] * 3)
        self.assertEqual(self.client.get_route_session().routes, dict(text="pool:B", vision="pool:B"))

    def test_cancel_during_retry_backoff_stops_before_confirmation(self):
        self.pause.side_effect = cancel_manager.request_cancel
        self.post.side_effect = requests.Timeout()
        with self.assertRaises(InterruptedError):
            self.client.ask_json("system", "user", job_dir="")
        self.post.assert_called_once()
        self.assertEqual(self.client.get_route_session().routes, dict(text="pool:B", vision="pool:B"))

    def test_stale_environment_cannot_override_selected_agy_model(self):
        with patch.dict(os.environ, {"AGY_MODEL": "old-model"}), \
                patch.object(AntigravityProcessor, "discover_available_models", return_value=[]):
            profiles = AntigravityProcessor.get_candidate_profiles(preferred_model="new-model")
            self.assertEqual(profiles[0]["model"], "new-model")
            self.assertEqual(pf._agy_probe_profile(self.cfg)[0], "gemini-4-carbon-low")

    def test_legacy_profile_retries_selected_ai_when_small_probe_succeeds(self):
        self.cfg["ai_backend"] = "agy"
        self.agy.side_effect = [RuntimeError("CLI timeout"), RuntimeError("CLI timeout"), "ok"]
        self.assertEqual(self.ask(), "ok")
        self.assertEqual(self.agy.call_count, 3)
        for call in self.agy.call_args_list:
            self.assertEqual(call.kwargs["preferred_model"], "auto:carbon")
            self.assertEqual(call.kwargs["max_attempts"], 1)
        self.probe_agy.assert_called_once()
        self.post.assert_not_called()

    def test_legacy_preflight_rechecks_timeout_before_trying_other_models(self):
        self.cfg["ai_backend"] = "agy"
        self.probe_agy.side_effect = [pf.ProbeResult("agy", False, error_code="timeout"),
                                      pf.ProbeResult("agy", True, "ok")]
        self.assertEqual(self.job().text_provider, "agy")
        self.assertEqual(self.probe_agy.call_count, 2)
        self.post.assert_not_called()

    def test_legacy_bad_request_does_not_rotate_keys_or_change_provider(self):
        self.cfg = dict(ai_backend="codex", codex_provider="agentrouter", agentrouter_api_keys=["one", "two"])
        with patch.object(self.client, "_call_agentrouter_responses",
                          side_effect=RuntimeError("HTTP 400 invalid request")) as http:
            with self.assertRaisesRegex(RuntimeError, "Giữ nguyên AI"):
                self.ask()
            http.assert_called_once()
            self.assertEqual(http.call_args.kwargs["api_key"], "one")
        self.assertEqual(self.client.get_route_session().text_provider, "agentrouter")
        self.agy.assert_not_called()

    def test_incomplete_agy_catalogue_does_not_preempt_selected_family(self):
        with patch.object(AntigravityProcessor, "discover_available_models",
                          return_value=[("gemini-4-hydrogen-low", "Hydrogen")]):
            profiles = AntigravityProcessor.get_candidate_profiles(
                preferred_model="auto:carbon", prefer_tier="low",
            )
        self.assertEqual([p["model"] for p in profiles], ["gemini-4-carbon-low", "gemini-4-hydrogen-low"])

    def test_legacy_xingchi_honors_explicit_key_and_model_without_autodetection(self):
        self.cfg = dict(ai_backend="codex", codex_provider="xingchi", codex_api_key="picked",
                        codex_api_keys=["first", "picked"], codex_preferred_model="chosen",
                        codex_key_models={"picked": "stale-model"})
        with patch.object(self.client, "_detect_codex_model_for_key") as detect, \
                patch.object(self.client, "_call_xingchi_responses_http", return_value="ok") as http:
            self.job()
            self.assertEqual(self.post.call_args.kwargs["json"]["model"], "chosen")
            self.assertEqual(self.keys(), ["Bearer picked"])
            self.ask()
            self.ask()
            self.assertEqual([c.kwargs["api_key"] for c in http.call_args_list], ["picked"] * 2)
            self.assertEqual(http.call_args.kwargs["model_name"], "chosen")
            http.side_effect = RuntimeError("404 model not supported")
            self.assertEqual(self.ask(), "AGY")
            detect.assert_not_called()
