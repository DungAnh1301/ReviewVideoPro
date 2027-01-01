# -*- coding: utf-8 -*-
"""Mock/unit tests for AI preflight + job-scoped sticky routing.

All tests use in-memory temp configs, fake subprocesses and fake HTTP responses.
They never read/write production data (config.json, data/bkt_studio.db, ...).
Run: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.antigravity_processor import AntigravityProcessor  # noqa: E402
from core.config_manager import DEFAULT_CONFIG  # noqa: E402
from review_engine import ai_preflight as worker_mod  # noqa: E402
from review_engine import ai_preflight as pf  # noqa: E402
from review_engine import llm_client as lc  # noqa: E402


class FakeResp:
    def __init__(self, status_code=200, json_data=None, text="", lines=None, headers=None):
        self.status_code = status_code
        self._json = json_data
        self.text = text
        self._lines = list(lines or [])
        self.headers = headers if headers is not None else {}

    def json(self):
        if isinstance(self._json, Exception):
            raise self._json
        return self._json

    def iter_lines(self, decode_unicode=False):
        for ln in self._lines:
            yield ln.encode("utf-8") if isinstance(ln, str) else ln

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def sse_lines(text: str) -> list[str]:
    ev = {"type": "response.output_text.delta", "delta": text}
    return [
        "event: response.output_text.delta",
        "data: " + json.dumps(ev),
        "",
        "data: [DONE]",
    ]


def make_cfg(**over) -> dict:
    cfg = {
        "ai_backend": "codex",
        "codex_provider": "agentrouter",
        "ai_fallback_mode": "auto",
        "agy_preferred_model": "auto:neon",
        "agentrouter_base_url": "https://agentrouter.test/v1",
        "agentrouter_model": "deepseek-v4.1-flash",
        "agentrouter_api_key": "",
        "agentrouter_api_keys": ["sk-ar-key111111"],
        "codex_base_url": "https://xingchi.test/v1",
        "codex_preferred_model": "gpt-6.3-astra",
        "codex_api_key": "",
        "codex_api_keys": ["sk-xc-key111111"],
        "codex_key_models": {},
    }
    cfg.update(over)
    return cfg


def ok_result(provider: str, **over) -> pf.ProbeResult:
    data = dict(
        provider=provider,
        ok=True,
        status="ok",
        latency_ms=100,
        model="test-model",
        detail="OK",
        capabilities=pf.CAPABILITIES.get(provider, ()),
    )
    data.update(over)
    return pf.ProbeResult(**data)


def fail_result(provider: str, detail: str = "HTTP 503 server lỗi", code: str = "server_error") -> pf.ProbeResult:
    return pf.ProbeResult(
        provider=provider,
        ok=False,
        status="fail",
        latency_ms=100,
        detail=detail,
        error_code=code,
        capabilities=pf.CAPABILITIES.get(provider, ()),
    )


def healthy_all() -> dict[str, pf.ProbeResult]:
    return {p: ok_result(p) for p in pf.PROVIDERS}


class PreflightTestBase(unittest.TestCase):
    def setUp(self):
        pf.clear_cache()
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No live HTTP in offline tests")))
        self.cfg = make_cfg()
        self._tmp = tempfile.TemporaryDirectory(prefix="rvp_ai_test_")
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(pf.clear_cache)
        try:
            from core import cancel_manager

            cancel_manager.reset_cancel()
        except Exception:
            pass

    def make_session(self, cfg: dict | None = None, results: dict | None = None, strict: bool | None = None):
        return pf.plan_routes(
            cfg=cfg or self.cfg,
            results=results if results is not None else healthy_all(),
            strict=strict,
        )

    def make_client(self, session, cfg: dict | None = None, backend: str = "codex", hot: bool = False):
        cfg = cfg or self.cfg
        with patch.object(lc, "load_config", return_value=cfg):
            return lc.LLMClient(backend=backend, allow_hot_switch=hot, route_session=session)


# ===========================================================================
# AGY probe (fake CLI / fake quota)
# ===========================================================================
class TestAgyProbe(PreflightTestBase):
    def test_success_real_prompt_and_quota(self):
        completed = subprocess.CompletedProcess(
            args=["agy"], returncode=0,
            stdout=json.dumps({"status": "SUCCESS", "response": '{"ok": true}'}),
            stderr="",
        )
        with patch.object(AntigravityProcessor, "executable", return_value=r"C:\fake\agy.exe"), \
             patch.object(AntigravityProcessor, "get_quota_status", return_value={
                 "ok": True, "gemini_5h": 80, "gemini_week": 60, "rows": [],
             }), \
             patch("review_engine.ai_preflight.subprocess.run", return_value=completed) as mock_run:
            res = pf._probe_agy(self.cfg, timeout=8)
        self.assertTrue(res.ok)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.icon, "🟢")
        self.assertEqual(res.model, "gemini-4-neon-low")
        self.assertIn("5h 80%", res.quota)
        self.assertIn("week 60%", res.detail)
        cmd = mock_run.call_args.args[0]
        self.assertIn("--print-timeout", cmd)
        self.assertIn("--output-format", cmd)

    def test_probe_uses_live_candidate_profile_model(self):
        """Regression: auto:neon must probe the same fallback model the pipeline will really use."""
        completed = subprocess.CompletedProcess(
            args=["agy"], returncode=0,
            stdout=json.dumps({"status": "SUCCESS", "response": '{"ok": true}'}),
            stderr="",
        )
        profiles = [{"model": "gemini-4-hydrogen-low", "effort": "", "label": "Gemini Hydrogen (Low)"}]
        with patch.object(AntigravityProcessor, "executable", return_value=r"C:\fake\agy.exe"), \
             patch.object(AntigravityProcessor, "get_candidate_profiles", return_value=profiles) as mock_prof, \
             patch.object(AntigravityProcessor, "get_quota_status", return_value={"ok": False, "rows": []}), \
             patch("review_engine.ai_preflight.subprocess.run", return_value=completed) as mock_run:
            res = pf._probe_agy(self.cfg, timeout=8)
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(res.model, "gemini-4-hydrogen-low")
        cmd = mock_run.call_args.args[0]
        self.assertIn("gemini-4-hydrogen-low", cmd)
        self.assertEqual(mock_prof.call_args.kwargs.get("prefer_tier"), "low")
        self.assertEqual(mock_prof.call_args.kwargs.get("preferred_model"), "auto:neon")

    def test_low_quota_is_warn_but_still_ok(self):
        completed = subprocess.CompletedProcess(
            args=["agy"], returncode=0,
            stdout=json.dumps({"status": "SUCCESS", "response": '{"ok": true}'}), stderr="",
        )
        with patch.object(AntigravityProcessor, "executable", return_value=r"C:\fake\agy.exe"), \
             patch.object(AntigravityProcessor, "get_quota_status", return_value={
                 "ok": True, "gemini_5h": 4, "gemini_week": 80, "rows": [],
             }), \
             patch("review_engine.ai_preflight.subprocess.run", return_value=completed):
            res = pf._probe_agy(self.cfg, timeout=8)
        self.assertTrue(res.ok)
        self.assertEqual(res.status, "warn")
        self.assertEqual(res.icon, "🟡")
        self.assertIn("quota thấp", res.detail)

    def test_missing_cli_fails_without_running_subprocess(self):
        with patch.object(AntigravityProcessor, "executable", return_value=""), \
             patch("review_engine.ai_preflight.subprocess.run") as mock_run:
            res = pf._probe_agy(self.cfg, timeout=8)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "missing_cli")
        self.assertEqual(res.icon, "🔴")
        mock_run.assert_not_called()

    def test_login_failure_classified(self):
        completed = subprocess.CompletedProcess(
            args=["agy"], returncode=1, stdout="",
            stderr="Not logged in. Please run agy login first.",
        )
        with patch.object(AntigravityProcessor, "executable", return_value=r"C:\fake\agy.exe"), \
             patch.object(AntigravityProcessor, "get_quota_status", return_value={"ok": False, "rows": []}), \
             patch("review_engine.ai_preflight.subprocess.run", return_value=completed):
            res = pf._probe_agy(self.cfg, timeout=8)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "not_logged_in")
        self.assertIn("Not logged in", res.detail)

    def test_timeout_classified(self):
        with patch.object(AntigravityProcessor, "executable", return_value=r"C:\fake\agy.exe"), \
             patch.object(AntigravityProcessor, "get_quota_status", return_value={"ok": False, "rows": []}), \
             patch("review_engine.ai_preflight.subprocess.run",
                   side_effect=subprocess.TimeoutExpired(cmd=["agy"], timeout=14)):
            res = pf._probe_agy(self.cfg, timeout=8)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "timeout")
        self.assertIn("timeout", res.detail.lower())

    def test_error_envelope_classified(self):
        completed = subprocess.CompletedProcess(
            args=["agy"], returncode=0,
            stdout=json.dumps({"status": "ERROR", "error": "quota exceeded for today"}), stderr="",
        )
        with patch.object(AntigravityProcessor, "executable", return_value=r"C:\fake\agy.exe"), \
             patch.object(AntigravityProcessor, "get_quota_status", return_value={"ok": False, "rows": []}), \
             patch("review_engine.ai_preflight.subprocess.run", return_value=completed):
            res = pf._probe_agy(self.cfg, timeout=8)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "agy_error")
        self.assertIn("quota exceeded", res.detail)


# ===========================================================================
# AgentRouter probe
# ===========================================================================
class TestAgentRouterProbe(PreflightTestBase):
    def test_key_rotation_on_401_429_then_success(self):
        self.cfg["agentrouter_api_keys"] = [
            "sk-ar-key111111", "sk-ar-key222222", "sk-ar-key333333",
        ]
        responses = [
            FakeResp(401, text="unauthorized"),
            FakeResp(429, text="rate limit exceeded"),
            FakeResp(200, json_data={"choices": [{"message": {"content": '{"ok": true}'}}]}),
        ]
        with patch("requests.post", side_effect=responses) as mock_post:
            res = pf._probe_agentrouter(self.cfg, timeout=10)
        self.assertTrue(res.ok)
        self.assertEqual(mock_post.call_count, 3)
        self.assertIn("Key #3/3", res.detail)
        self.assertEqual(res.capabilities, ("text", "vision"))
        # Probe phải gửi kèm ảnh để xác nhận AgentRouter thực sự nhận Vision.
        payload = mock_post.call_args.kwargs.get("json") or {}
        content = payload["messages"][0]["content"]
        self.assertTrue(any(p.get("type") == "image_url" for p in content if isinstance(p, dict)))

    def test_402_key_error_rotation_exhausted(self):
        self.cfg["agentrouter_api_keys"] = ["sk-ar-key111111", "sk-ar-key222222"]
        with patch("requests.post", side_effect=[
            FakeResp(402, text="insufficient balance"),
            FakeResp(402, text="insufficient balance"),
        ]) as mock_post:
            res = pf._probe_agentrouter(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "key_error")
        self.assertEqual(mock_post.call_count, 2)

    def test_content_blocked_does_not_rotate_keys(self):
        self.cfg["agentrouter_api_keys"] = ["sk-ar-key111111", "sk-ar-key222222", "sk-ar-key333333"]
        with patch("requests.post", return_value=FakeResp(400, text='{"error":"content-blocked"}')) as mock_post:
            res = pf._probe_agentrouter(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "content_blocked")
        self.assertEqual(mock_post.call_count, 1)

    def test_server_500_fails_fast_without_key_rotation(self):
        self.cfg["agentrouter_api_keys"] = ["sk-ar-key111111", "sk-ar-key222222"]
        with patch("requests.post", return_value=FakeResp(500, text="upstream exploded")) as mock_post:
            res = pf._probe_agentrouter(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "server_error")
        self.assertEqual(mock_post.call_count, 1)

    def test_model_404_fails_fast_without_key_rotation(self):
        self.cfg["agentrouter_api_keys"] = ["sk-ar-key111111", "sk-ar-key222222"]
        with patch("requests.post", return_value=FakeResp(404, text='{"error":"model not found"}')) as mock_post:
            res = pf._probe_agentrouter(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "model_error")
        self.assertEqual(mock_post.call_count, 1)

    def test_empty_response_fails_fast(self):
        self.cfg["agentrouter_api_keys"] = ["sk-ar-key111111", "sk-ar-key222222"]
        body = {"choices": [{"message": {"content": ""}}]}
        with patch("requests.post", return_value=FakeResp(200, json_data=body)) as mock_post:
            res = pf._probe_agentrouter(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "empty_response")
        self.assertEqual(mock_post.call_count, 1)

    def test_network_error_fails_fast_and_redacts_key(self):
        self.cfg["agentrouter_api_keys"] = ["sk-ar-supersecret999", "sk-ar-key222222"]
        with patch("requests.post", side_effect=ConnectionError("proxy failed for sk-ar-supersecret999")) as mock_post:
            res = pf._probe_agentrouter(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "network_error")
        self.assertEqual(mock_post.call_count, 1)
        self.assertNotIn("sk-ar-supersecret999", res.detail)
        self.assertIn("sk-***", res.detail)

    def test_no_key_returns_skip(self):
        self.cfg["agentrouter_api_keys"] = []
        res = pf._probe_agentrouter(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "skip")
        self.assertEqual(res.icon, "⚪")
        self.assertEqual(res.error_code, "no_key")


# ===========================================================================
# XingchiAPI probe
# ===========================================================================
class TestXingchiProbe(PreflightTestBase):
    def test_success_sse_uses_configured_model(self):
        self.cfg["codex_api_keys"] = ["sk-xc-key111111", "sk-xc-key222222"]
        get_resp = FakeResp(200, json_data={"data": [
            {"id": "claude-x"}, {"id": "gpt-6.3-astra"}, {"id": "gpt-6.3-mini"},
        ]})
        post_resp = FakeResp(
            200, lines=sse_lines('{"ok": true}'),
            headers={"Content-Type": "text/event-stream"},
        )
        with patch("requests.get", return_value=get_resp) as mock_get, \
             patch("requests.post", return_value=post_resp) as mock_post:
            res = pf._probe_xingchi(self.cfg, timeout=10)
        self.assertTrue(res.ok)
        self.assertEqual(res.model, "gpt-6.3-astra")
        mock_get.assert_not_called()
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], "gpt-6.3-astra")
        self.assertEqual(res.capabilities, ("text", "vision"))

    def test_503_fails_fast_no_key_rotation(self):
        self.cfg["codex_api_keys"] = ["sk-xc-key111111", "sk-xc-key222222"]
        get_resp = FakeResp(200, json_data={"data": [{"id": "gpt-6.3-astra"}]})
        with patch("requests.get", return_value=get_resp) as mock_get, \
             patch("requests.post", return_value=FakeResp(
                 503, text="Service temporarily unavailable",
             )) as mock_post:
            res = pf._probe_xingchi(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "server_error")
        self.assertEqual(mock_post.call_count, 1)
        mock_get.assert_not_called()

    def test_key_error_rotates_then_succeeds(self):
        self.cfg["codex_api_keys"] = ["sk-xc-key111111", "sk-xc-key222222"]
        get_resp = FakeResp(200, json_data={"data": [{"id": "gpt-6.3-astra"}]})
        posts = [
            FakeResp(401, text="unauthorized"),
            FakeResp(200, lines=sse_lines('{"ok": true}'), headers={"Content-Type": "text/event-stream"}),
        ]
        with patch("requests.get", return_value=get_resp) as mock_get, \
             patch("requests.post", side_effect=posts) as mock_post:
            res = pf._probe_xingchi(self.cfg, timeout=10)
        self.assertTrue(res.ok)
        self.assertIn("Key #2/2", res.detail)
        self.assertEqual(mock_post.call_count, 2)
        # Connectivity uses the configured model without scanning a catalogue.
        mock_get.assert_not_called()

    def test_all_keys_key_error(self):
        self.cfg["codex_api_keys"] = ["sk-xc-key111111", "sk-xc-key222222"]
        get_resp = FakeResp(200, json_data={"data": [{"id": "gpt-6.3-astra"}]})
        with patch("requests.get", return_value=get_resp), \
             patch("requests.post", side_effect=[
                 FakeResp(402, text="insufficient balance"),
                 FakeResp(401, text="invalid_api_key"),
             ]) as mock_post:
            res = pf._probe_xingchi(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "key_error")
        self.assertEqual(mock_post.call_count, 2)

    def test_json_response_fallback(self):
        get_resp = FakeResp(200, json_data={"data": [{"id": "gpt-6.3-astra"}]})
        post_resp = FakeResp(
            200,
            json_data={"output": [{"content": [{"type": "output_text", "text": '{"ok": true}'}]}]},
            headers={"Content-Type": "application/json"},
        )
        with patch("requests.get", return_value=get_resp), \
             patch("requests.post", return_value=post_resp):
            res = pf._probe_xingchi(self.cfg, timeout=10)
        self.assertTrue(res.ok)
        self.assertIn('{"ok": true}', res.detail)

    def test_sse_error_event_is_server_error(self):
        get_resp = FakeResp(200, json_data={"data": [{"id": "gpt-6.3-astra"}]})
        err_ev = json.dumps({"type": "error", "error": {"code": "server_error", "message": "overloaded"}})
        post_resp = FakeResp(
            200, lines=["data: " + err_ev],
            headers={"Content-Type": "text/event-stream"},
        )
        with patch("requests.get", return_value=get_resp), \
             patch("requests.post", return_value=post_resp):
            res = pf._probe_xingchi(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "server_error")

    def test_empty_response_fails_fast(self):
        self.cfg["codex_api_keys"] = ["sk-xc-key111111", "sk-xc-key222222"]
        get_resp = FakeResp(200, json_data={"data": [{"id": "gpt-6.3-astra"}]})
        post_resp = FakeResp(
            200, lines=["data: [DONE]"],
            headers={"Content-Type": "text/event-stream"},
        )
        with patch("requests.get", return_value=get_resp), \
             patch("requests.post", return_value=post_resp) as mock_post:
            res = pf._probe_xingchi(self.cfg, timeout=10)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "empty_response")
        self.assertEqual(mock_post.call_count, 1)


# ===========================================================================
# Cache TTL / fingerprint
# ===========================================================================
class TestProbeCache(PreflightTestBase):
    def test_cache_hit_expiry_and_key_change(self):
        calls = {"n": 0}

        def fake_raw(provider, cfg, timeout, include_quota=True):
            calls["n"] += 1
            return ok_result(provider, latency_ms=10)

        with patch.object(pf, "_probe_provider_raw", side_effect=fake_raw) as mock_raw:
            r1 = pf.probe_provider("agentrouter", self.cfg)
            r2 = pf.probe_provider("agentrouter", self.cfg)
            self.assertFalse(r1.from_cache)
            self.assertTrue(r2.from_cache)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(mock_raw.call_count, 1)

            ck = pf._cache_key("agentrouter", self.cfg)
            pf._CACHE[ck].checked_at = time.time() - pf.CACHE_TTL_SEC - 1
            r3 = pf.probe_provider("agentrouter", self.cfg)
            self.assertFalse(r3.from_cache)
            self.assertEqual(calls["n"], 2)

            cfg2 = dict(self.cfg)
            cfg2["agentrouter_api_key"] = "sk-ar-different999"
            r4 = pf.probe_provider("agentrouter", cfg2)
            self.assertFalse(r4.from_cache)
            self.assertEqual(calls["n"], 3)

    def test_cached_result_expires_and_cached_results_subset(self):
        with patch.object(pf, "_probe_provider_raw", return_value=ok_result("agy")) as mock_raw:
            pf.probe_provider("agy", self.cfg)
            self.assertIsNotNone(pf.cached_result("agy", self.cfg))
            self.assertIn("agy", pf.cached_results(self.cfg))
            ck = pf._cache_key("agy", self.cfg)
            pf._CACHE[ck].checked_at = time.time() - pf.CACHE_TTL_SEC - 1
            self.assertIsNone(pf.cached_result("agy", self.cfg))
            self.assertNotIn("agy", pf.cached_results(self.cfg))
            self.assertEqual(mock_raw.call_count, 1)


# ===========================================================================
# Route planning
# ===========================================================================
class TestPlanRoutes(PreflightTestBase):
    def test_auto_primary_agy_failover_uses_agentrouter_for_text_and_vision(self):
        cfg = make_cfg(ai_backend="agy")
        results = {
            "agy": fail_result("agy", "agy lỗi đăng nhập", "not_logged_in"),
            "agentrouter": ok_result("agentrouter"),
            "xingchi": ok_result("xingchi"),
        }
        sess = pf.plan_routes(cfg, results=results, strict=False)
        self.assertTrue(sess.ok)
        self.assertEqual(sess.primary, "agy")
        self.assertEqual(sess.order, ["agy", "agentrouter", "xingchi"])
        self.assertEqual(sess.text_provider, "agentrouter")
        self.assertEqual(sess.vision_provider, "agentrouter")
        summary = "\n".join(sess.summary_lines())
        self.assertIn("Chế độ=AUTO", summary)
        self.assertIn("TEXT=AgentRouter (DeepSeek)", summary)
        self.assertIn("VISION=AgentRouter (DeepSeek)", summary)
        self.assertIn("AI đã chọn", summary)
        self.assertIn("tự chuyển TEXT sang AgentRouter (DeepSeek)", summary)

    def test_auto_all_healthy_primary_agentrouter_uses_agentrouter_for_vision(self):
        sess = self.make_session(cfg=make_cfg(ai_backend="codex", codex_provider="agentrouter"))
        self.assertTrue(sess.ok)
        self.assertEqual(sess.order, ["agentrouter", "xingchi", "agy"])
        self.assertEqual(sess.text_provider, "agentrouter")
        self.assertEqual(sess.vision_provider, "agentrouter")

    def test_auto_all_healthy_primary_xingchi(self):
        sess = self.make_session(cfg=make_cfg(ai_backend="codex", codex_provider="xingchi"))
        self.assertEqual(sess.order, ["xingchi", "agentrouter", "agy"])
        self.assertEqual(sess.text_provider, "xingchi")
        self.assertEqual(sess.vision_provider, "xingchi")

    def test_strict_selected_agy_down_returns_no_routes(self):
        cfg = make_cfg(ai_backend="agy", ai_fallback_mode="strict")
        results = {
            "agy": fail_result("agy", "timeout", "timeout"),
            "agentrouter": ok_result("agentrouter"),
            "xingchi": ok_result("xingchi"),
        }
        sess = pf.plan_routes(cfg, results=results)
        self.assertFalse(sess.ok)
        self.assertTrue(sess.strict)
        self.assertEqual(sess.routes, {"text": "", "vision": ""})
        self.assertIn("Chế độ Strict: AI đã chọn (AGY (Gemini)) không khả dụng", sess.error)

    def test_strict_agentrouter_uses_own_vision_when_agy_down(self):
        cfg = make_cfg(ai_backend="codex", codex_provider="agentrouter", ai_fallback_mode="strict")
        results = {
            "agy": fail_result("agy"),
            "agentrouter": ok_result("agentrouter"),
            "xingchi": ok_result("xingchi"),
        }
        sess = pf.plan_routes(cfg, results=results)
        self.assertTrue(sess.ok)
        self.assertEqual(sess.text_provider, "agentrouter")
        self.assertEqual(sess.vision_provider, "agentrouter")

    def test_strict_mark_failed_never_falls_back(self):
        cfg = make_cfg(ai_backend="agy", ai_fallback_mode="strict")
        sess = pf.plan_routes(cfg, results=healthy_all())
        self.assertTrue(sess.ok)
        changes = sess.mark_failed("agy", "mid-job failure")
        self.assertEqual(changes, [("text", "agy", ""), ("vision", "agy", "")])
        self.assertFalse(sess.ok)
        self.assertEqual(sess.routes, {"text": "", "vision": ""})

    def test_auto_mark_failed_advances_once_and_locks(self):
        cfg = make_cfg(ai_backend="agy", ai_fallback_mode="auto")
        results = {
            "agy": fail_result("agy", "preflight failed"),
            "agentrouter": ok_result("agentrouter"),
            "xingchi": ok_result("xingchi"),
        }
        sess = pf.plan_routes(cfg, results=results)
        self.assertEqual(sess.text_provider, "agentrouter")
        self.assertEqual(sess.vision_provider, "agentrouter")
        changes = sess.mark_failed("agentrouter")
        self.assertEqual(
            changes,
            [("text", "agentrouter", "xingchi"), ("vision", "agentrouter", "xingchi")],
        )
        self.assertEqual(sess.text_provider, "xingchi")
        self.assertEqual(sess.vision_provider, "xingchi")
        # Retrying the same dead provider is a no-op (already routed away).
        self.assertEqual(sess.mark_failed("agentrouter"), [])
        self.assertEqual(sess.text_provider, "xingchi")
        self.assertEqual(sess.vision_provider, "xingchi")

    def test_auto_agentrouter_carries_both_text_and_vision_when_others_down(self):
        cfg = make_cfg(ai_backend="agy")
        results = {
            "agy": fail_result("agy", "agy down", "agy_error"),
            "agentrouter": ok_result("agentrouter"),
            "xingchi": fail_result("xingchi", "HTTP 503", "server_error"),
        }
        sess = pf.plan_routes(cfg, results=results)
        self.assertTrue(sess.ok)
        self.assertEqual(sess.text_provider, "agentrouter")
        self.assertEqual(sess.vision_provider, "agentrouter")

    def test_auto_all_providers_down_reports_missing_text_and_vision(self):
        cfg = make_cfg(ai_backend="agy")
        results = {
            "agy": fail_result("agy", "agy down", "agy_error"),
            "agentrouter": fail_result("agentrouter", "HTTP 503", "server_error"),
            "xingchi": fail_result("xingchi", "HTTP 503", "server_error"),
        }
        sess = pf.plan_routes(cfg, results=results)
        self.assertFalse(sess.ok)
        self.assertEqual(sess.routes, {"text": "", "vision": ""})
        self.assertIn("Thiếu AI cho TEXT", sess.error)
        self.assertIn("Thiếu AI cho VISION", sess.error)

    def test_legacy_backend_skips_probing(self):
        cfg = make_cfg(ai_backend="gemini")
        with patch.object(pf, "probe_all") as mock_probe:
            sess = pf.plan_routes(cfg)
        mock_probe.assert_not_called()
        self.assertTrue(sess.ok)
        self.assertEqual(sess.primary, "gemini")
        self.assertEqual(sess.order, ["gemini"])
        self.assertEqual(sess.routes, {"text": "gemini", "vision": "gemini"})

    def test_force_flag_and_results_reuse(self):
        with patch.object(pf, "probe_provider", side_effect=lambda provider, cfg, **kw: ok_result(provider)) as mock_probe:
            sess = pf.plan_routes(self.cfg, force=True)
        self.assertTrue(sess.ok)
        mock_probe.assert_called_once()
        self.assertIs(mock_probe.call_args.args[1], self.cfg)
        self.assertIs(mock_probe.call_args.kwargs["force"], True)
        with patch.object(pf, "probe_all") as mock_probe2:
            sess2 = pf.plan_routes(self.cfg, results=healthy_all())
        mock_probe2.assert_not_called()
        self.assertTrue(sess2.ok)


# ===========================================================================
# LLMClient sticky route integration
# ===========================================================================
class TestLLMRouting(PreflightTestBase):
    def test_sticky_failover_no_repeated_primary(self):
        session = self.make_session()
        self.assertEqual(session.text_provider, "agentrouter")
        client = self.make_client(session)
        calls = []

        def fake_call(provider, session, live_cfg, **kw):
            cap = "vision" if (kw.get("sheets_dir") and os.path.isdir(kw["sheets_dir"])) else "text"
            calls.append((provider, cap))
            if provider == "agentrouter":
                raise RuntimeError("AgentRouter HTTP 402: insufficient balance")
            return '{"ok": true}'

        with patch.object(lc, "load_config", return_value=self.cfg), \
             patch.object(client, "_call_provider_for_route", side_effect=fake_call):
            r1 = client.ask_text("sys", "usr", job_dir=self.tmp)
            self.assertEqual(r1, '{"ok": true}')
            self.assertEqual(session.text_provider, "xingchi")
            self.assertEqual(client.backend, "codex")
            r2 = client.ask_text("sys", "usr", job_dir=self.tmp)
            self.assertEqual(r2, '{"ok": true}')

        self.assertEqual(calls, [("agentrouter", "text"), ("xingchi", "text"), ("xingchi", "text")])
        self.assertEqual(session.vision_provider, "xingchi")

    def test_vision_request_falls_over_to_next_api(self):
        session = self.make_session()  # text=agentrouter, vision=agentrouter
        self.assertEqual(session.vision_provider, "agentrouter")
        client = self.make_client(session)
        sheets = os.path.join(self.tmp, "shot_sheets")
        os.makedirs(sheets, exist_ok=True)
        calls = []

        def fake_call(provider, session, live_cfg, **kw):
            cap = "vision" if (kw.get("sheets_dir") and os.path.isdir(kw["sheets_dir"])) else "text"
            calls.append((provider, cap))
            if provider == "agentrouter":
                raise RuntimeError("AgentRouter HTTP 402: insufficient balance")
            return '{"ok": true}'

        with patch.object(lc, "load_config", return_value=self.cfg), \
             patch.object(client, "_call_provider_for_route", side_effect=fake_call):
            r1 = client.ask_text("sys", "usr", job_dir=self.tmp, sheets_dir=sheets)
            r2 = client.ask_text("sys", "usr", job_dir=self.tmp, sheets_dir=sheets)

        self.assertEqual(r1, '{"ok": true}')
        self.assertEqual(r2, '{"ok": true}')
        self.assertEqual(calls, [("agentrouter", "vision"), ("xingchi", "vision"), ("xingchi", "vision")])
        self.assertEqual(session.vision_provider, "xingchi")
        self.assertEqual(session.text_provider, "xingchi")

    def test_agentrouter_vision_route_passes_sheets_dir(self):
        session = self.make_session()
        client = self.make_client(session)
        sheets = os.path.join(self.tmp, "shot_sheets")
        os.makedirs(sheets, exist_ok=True)
        with patch.object(client, "_call_agentrouter_responses", return_value='{"ok": true}') as mock_ar:
            out = client._call_provider_for_route(
                provider="agentrouter",
                session=session,
                live_cfg=self.cfg,
                system_prompt="sys",
                user_prompt="usr",
                job_dir=self.tmp,
                sheets_dir=sheets,
            )
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(mock_ar.call_args.kwargs.get("sheets_dir"), sheets)

    def test_strict_midjob_failure_raises_without_fallback(self):
        cfg = make_cfg(ai_backend="codex", codex_provider="agentrouter", ai_fallback_mode="strict")
        session = self.make_session(cfg=cfg)
        client = self.make_client(session, cfg=cfg)
        calls = []

        def fake_call(provider, session, live_cfg, **kw):
            calls.append(provider)
            raise RuntimeError("AgentRouter HTTP 401: invalid_api_key")

        with patch.object(lc, "load_config", return_value=cfg), \
             patch.object(client, "_call_provider_for_route", side_effect=fake_call):
            with self.assertRaises(RuntimeError) as cm:
                client.ask_text("sys", "usr", job_dir=self.tmp)

        self.assertIn("Chế độ Strict", str(cm.exception))
        self.assertEqual(calls, ["agentrouter"])
        self.assertEqual(session.text_provider, "")

    def test_strict_primary_agy_midjob_vision_failure_no_fallback(self):
        cfg = make_cfg(ai_backend="agy", ai_fallback_mode="strict")
        session = self.make_session(cfg=cfg)
        client = self.make_client(session, cfg=cfg, backend="agy")
        sheets = os.path.join(self.tmp, "shot_sheets")
        os.makedirs(sheets, exist_ok=True)
        calls = []

        def fake_call(provider, session, live_cfg, **kw):
            calls.append(provider)
            raise RuntimeError("agy CLI timeout")

        with patch.object(lc, "load_config", return_value=cfg), \
             patch.object(client, "_call_provider_for_route", side_effect=fake_call):
            with self.assertRaises(RuntimeError) as cm:
                client.ask_text("sys", "usr", job_dir=self.tmp, sheets_dir=sheets)

        self.assertIn("Chế độ Strict", str(cm.exception))
        self.assertEqual(calls, ["agy"])
        self.assertEqual(session.routes, {"text": "", "vision": ""})

    def test_route_passes_limited_agy_internal_attempts(self):
        cfg_auto = make_cfg(ai_backend="agy", ai_fallback_mode="auto")
        sess_auto = self.make_session(cfg=cfg_auto)
        client = self.make_client(sess_auto, cfg=cfg_auto, backend="agy")
        with patch.object(client, "_call_agy_direct", return_value="ok") as mock_agy:
            out = client._call_provider_for_route(
                provider="agy", session=sess_auto, live_cfg=cfg_auto,
                system_prompt="s", user_prompt="u", job_dir=self.tmp,
            )
        self.assertEqual(out, "ok")
        self.assertEqual(mock_agy.call_args.kwargs["max_attempts"], 1)

        cfg_strict = make_cfg(ai_backend="agy", ai_fallback_mode="strict")
        sess_strict = self.make_session(cfg=cfg_strict)
        client2 = self.make_client(sess_strict, cfg=cfg_strict, backend="agy")
        with patch.object(client2, "_call_agy_direct", return_value="ok") as mock_agy2:
            client2._call_provider_for_route(
                provider="agy", session=sess_strict, live_cfg=cfg_strict,
                system_prompt="s", user_prompt="u", job_dir=self.tmp,
            )
        self.assertEqual(mock_agy2.call_args.kwargs["max_attempts"], 1)

    def test_route_agentrouter_single_attempt_per_key(self):
        session = self.make_session()  # text=agentrouter
        client = self.make_client(session)
        with patch.object(client, "_call_agentrouter_responses", return_value="ok") as mock_ar:
            out = client._call_provider_for_route(
                provider="agentrouter", session=session, live_cfg=self.cfg,
                system_prompt="s", user_prompt="u", job_dir=self.tmp,
            )
        self.assertEqual(out, "ok")
        self.assertEqual(mock_ar.call_args.kwargs["max_attempts"], 1)
        self.assertEqual(mock_ar.call_args.kwargs["model_name"], "deepseek-v4.1-flash")

    def test_hot_switch_reprobes_and_replaces_session(self):
        cfg_old = make_cfg(ai_backend="codex", codex_provider="xingchi")
        old_session = self.make_session(cfg=cfg_old)
        self.assertEqual(old_session.text_provider, "xingchi")
        client = self.make_client(old_session, cfg=cfg_old, backend="codex", hot=True)
        cfg_new = make_cfg(ai_backend="agy")
        new_session = self.make_session(cfg=cfg_new)
        self.assertEqual(new_session.text_provider, "agy")
        calls = []

        def fake_call(provider, session, live_cfg, **kw):
            calls.append(provider)
            return '{"ok": true}'

        with patch.object(lc, "load_config", return_value=cfg_new), \
             patch.object(lc, "plan_routes", return_value=new_session) as mock_plan, \
             patch.object(client, "_call_provider_for_route", side_effect=fake_call):
            res = client.ask_text("sys", "usr", job_dir=self.tmp)

        self.assertEqual(res, '{"ok": true}')
        mock_plan.assert_called_once()
        self.assertIs(mock_plan.call_args.args[0], cfg_new)
        self.assertIs(client.get_route_session(), new_session)
        self.assertEqual(calls, ["agy"])
        self.assertEqual(client.backend, "agy")

    def test_hot_switch_not_triggered_when_config_unchanged(self):
        cfg = make_cfg(ai_backend="codex", codex_provider="agentrouter")
        session = self.make_session(cfg=cfg)
        client = self.make_client(session, cfg=cfg, backend="codex", hot=True)
        calls = []

        def fake_call(provider, session, live_cfg, **kw):
            calls.append(provider)
            return '{"ok": true}'

        with patch.object(lc, "load_config", return_value=cfg), \
             patch.object(lc, "plan_routes") as mock_plan, \
             patch.object(client, "_call_provider_for_route", side_effect=fake_call):
            client.ask_text("sys", "usr", job_dir=self.tmp)

        mock_plan.assert_not_called()
        self.assertEqual(calls, ["agentrouter"])

    def test_xingchi_cooldown_respected_without_outage_fallback(self):
        session = self.make_session()
        client = self.make_client(session)
        old_cd = lc.LLMClient._xingchi_503_cooldown_until
        lc.LLMClient._xingchi_503_cooldown_until = time.time() + 120.0
        try:
            with patch.object(client, "_call_xingchi_responses_http") as mock_http:
                with self.assertRaises(RuntimeError) as cm:
                    client._call_xingchi_direct_with_rotation(
                        "sys", "usr", live_cfg=self.cfg, job_dir=self.tmp,
                        sheets_dir="", prefer_tier="low", allow_outage_fallback=False,
                    )
            self.assertIn("Circuit Breaker", str(cm.exception))
            mock_http.assert_not_called()
        finally:
            lc.LLMClient._xingchi_503_cooldown_until = old_cd

    def test_route_xingchi_preflight_success_clears_stale_cooldown(self):
        cfg = make_cfg(ai_backend="codex", codex_provider="xingchi")
        session = self.make_session(cfg=cfg)
        client = self.make_client(session, cfg=cfg, backend="codex")
        old_cd = lc.LLMClient._xingchi_503_cooldown_until
        lc.LLMClient._xingchi_503_cooldown_until = time.time() + 120.0
        try:
            with patch.object(client, "_call_xingchi_direct_with_rotation", return_value="ok"):
                out = client._call_provider_for_route(
                    provider="xingchi", session=session, live_cfg=cfg,
                    system_prompt="s", user_prompt="u", job_dir=self.tmp,
                )
            self.assertEqual(out, "ok")
            self.assertEqual(lc.LLMClient._xingchi_503_cooldown_until, 0.0)
        finally:
            lc.LLMClient._xingchi_503_cooldown_until = old_cd


# ===========================================================================
# AgentRouter WAF retry fix + config default
# ===========================================================================
class TestAgentRouterClientFixes(PreflightTestBase):
    def test_preclean_waf_uses_configured_model(self):
        client = self.make_client(self.make_session())
        hit = []
        resp = FakeResp(200, json_data={"choices": [{"message": {"content": '{"ok": true}'}}]})
        with patch.object(lc, "load_config", return_value=self.cfg), \
             patch("requests.post", return_value=resp) as mock_post:
            out = client._call_agentrouter_responses(
                system_prompt="sys", user_prompt="usr", api_key="sk-ar-key111111",
                model_name="deepseek-custom-v9", base_url="https://agentrouter.test/v1",
                pre_clean_waf=True, on_waf_hit=lambda: hit.append(True),
            )
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(mock_post.call_args.kwargs["json"]["model"], "deepseek-custom-v9")
        self.assertEqual(len(hit), 1)

    def test_content_blocked_retry_uses_configured_model(self):
        client = self.make_client(self.make_session())
        hit = []
        responses = [
            FakeResp(400, text='{"error":"content-blocked"}'),
            FakeResp(200, json_data={"choices": [{"message": {"content": "CLEANED"}}]}),
        ]
        with patch.object(lc, "load_config", return_value=self.cfg), \
             patch("requests.post", side_effect=responses) as mock_post:
            out = client._call_agentrouter_responses(
                system_prompt="sys", user_prompt="usr", api_key="sk-ar-key111111",
                model_name="deepseek-custom-v9", base_url="https://agentrouter.test/v1",
                on_waf_hit=lambda: hit.append(True),
            )
        self.assertEqual(out, "CLEANED")
        self.assertEqual(mock_post.call_count, 2)
        for call in mock_post.call_args_list:
            self.assertEqual(call.kwargs["json"]["model"], "deepseek-custom-v9")
        self.assertEqual(len(hit), 1)

    def test_401_fails_fast_without_sleep_retry(self):
        client = self.make_client(self.make_session())
        with patch.object(lc, "load_config", return_value=self.cfg), \
             patch("requests.post", return_value=FakeResp(401, text="unauthorized")) as mock_post, \
             patch.object(lc.time, "sleep") as mock_sleep:
            with self.assertRaises(RuntimeError):
                client._call_agentrouter_responses(
                    system_prompt="sys", user_prompt="usr", api_key="sk-ar-key111111",
                    model_name="deepseek-custom-v9", base_url="https://agentrouter.test/v1",
                )
        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_not_called()

    def test_500_single_attempt_fails_fast_without_sleep(self):
        client = self.make_client(self.make_session())
        with patch.object(lc, "load_config", return_value=self.cfg), \
             patch("requests.post", return_value=FakeResp(500, text="server exploded")) as mock_post, \
             patch.object(lc.time, "sleep") as mock_sleep:
            with self.assertRaises(RuntimeError):
                client._call_agentrouter_responses(
                    system_prompt="sys", user_prompt="usr", api_key="sk-ar-key111111",
                    model_name="deepseek-custom-v9", base_url="https://agentrouter.test/v1",
                    max_attempts=1,
                )
        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_not_called()

    def test_vision_timeout_shrinks_sheets_and_retries_without_sleep(self):
        from PIL import Image
        client = self.make_client(self.make_session())
        with tempfile.TemporaryDirectory(prefix="rvp_ar_sheets_") as td:
            for i in range(1, 9):
                Image.new("RGB", (64, 36), (30 * i % 255, 20, 40)).save(
                    os.path.join(td, f"shot_sheet_{i:02d}.jpg"), "JPEG", quality=70,
                )
            ok = FakeResp(200, json_data={"choices": [{"message": {"content": '{"ok": true}'}}]})
            with patch.object(lc, "load_config", return_value=self.cfg), \
                 patch("requests.post", side_effect=[OSError("read timed out"), ok]) as mock_post, \
                 patch.object(lc.time, "sleep") as mock_sleep:
                out = client._call_agentrouter_responses(
                    system_prompt="sys", user_prompt="usr", api_key="sk-ar-key111111",
                    model_name="deepseek-custom-v9", base_url="https://agentrouter.test/v1",
                    sheets_dir=td, max_attempts=1,
                )
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(mock_post.call_count, 2)
        mock_sleep.assert_not_called()
        counts = []
        for call in mock_post.call_args_list:
            content = call.kwargs["json"]["messages"][0]["content"]
            counts.append(sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url"))
        self.assertEqual(counts, [8, 6])

    def test_vision_401_fails_fast_without_shrink_retry(self):
        from PIL import Image
        client = self.make_client(self.make_session())
        with tempfile.TemporaryDirectory(prefix="rvp_ar_sheets_") as td:
            for i in range(1, 5):
                Image.new("RGB", (64, 36), (20, 30 * i % 255, 40)).save(
                    os.path.join(td, f"shot_sheet_{i:02d}.jpg"), "JPEG", quality=70,
                )
            with patch.object(lc, "load_config", return_value=self.cfg), \
                 patch("requests.post", return_value=FakeResp(401, text="unauthorized")) as mock_post:
                with self.assertRaises(RuntimeError):
                    client._call_agentrouter_responses(
                        system_prompt="sys", user_prompt="usr", api_key="sk-ar-key111111",
                        model_name="deepseek-custom-v9", base_url="https://agentrouter.test/v1",
                        sheets_dir=td, max_attempts=1,
                    )
        self.assertEqual(mock_post.call_count, 1)

    def test_xingchi_429_fails_fast_for_key_rotation(self):
        client = self.make_client(self.make_session(), cfg=make_cfg(ai_backend="codex", codex_provider="xingchi"))
        with patch.object(lc, "load_config", return_value=self.cfg), \
             patch("requests.post", return_value=FakeResp(429, text="rate_limit exceeded")) as mock_post, \
             patch.object(lc.time, "sleep") as mock_sleep:
            with self.assertRaises(RuntimeError) as cm:
                client._call_xingchi_responses_http(
                    system_prompt="sys", user_prompt="usr", api_key="sk-xc-key111111",
                    model_name="gpt-6.3-astra", base_url="https://xingchi.test/v1",
                    prefer_tier="low", fast_fail_503=True,
                )
        self.assertIn("429", str(cm.exception))
        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_not_called()

    def test_default_config_has_auto_fallback_mode(self):
        self.assertEqual(DEFAULT_CONFIG.get("ai_fallback_mode"), "auto")


# ===========================================================================
# AntigravityProcessor internal retry cap
# ===========================================================================
class TestAntigravityRetryCap(PreflightTestBase):
    def test_analyze_prompt_max_attempts_limits_internal_retries(self):
        profiles = [
            {"model": "m1", "effort": "", "label": "M1"},
            {"model": "m2", "effort": "", "label": "M2"},
            {"model": "m3", "effort": "", "label": "M3"},
        ]

        class FakeProc:
            returncode = 1

            def communicate(self, timeout=None):
                return "", "login failed"

            def poll(self):
                return 1

            def terminate(self):
                pass

            def kill(self):
                pass

            def wait(self, timeout=None):
                return 1

        popen_calls = []

        def fake_popen(cmd, **kw):
            popen_calls.append(cmd)
            return FakeProc()

        with tempfile.TemporaryDirectory(prefix="rvp_agy_test_") as td, \
             patch.object(AntigravityProcessor, "ensure_installed", return_value=r"C:\fake\agy.exe"), \
             patch.object(AntigravityProcessor, "get_candidate_profiles", return_value=profiles), \
             patch("core.antigravity_processor.subprocess.Popen", side_effect=fake_popen), \
             patch("core.cancel_manager.check_cancelled", lambda: None), \
             patch("core.cancel_manager.register_proc", lambda p: None), \
             patch("core.cancel_manager.unregister_proc", lambda p: None):
            with self.assertRaises(RuntimeError):
                AntigravityProcessor.analyze_prompt(
                    "sys", "usr", job_dir=td, prefer_tier="low", max_attempts=1,
                )
        self.assertEqual(len(popen_calls), 1)


# ===========================================================================
# Worker preflight helper (Strict fail-fast before download/AI)
# ===========================================================================
class FakeLLM:
    def __init__(self):
        self.sessions = []

    def set_route_session(self, session, backend=""):
        self.sessions.append((session, backend))


class FakePipe:
    def __init__(self):
        self.llm = FakeLLM()


class TestWorkerPreflight(PreflightTestBase):
    def test_healthy_route_attached_and_logged(self):
        cfg = make_cfg(ai_backend="codex", codex_provider="agentrouter")
        session = self.make_session(cfg=cfg)
        pipe = FakePipe()
        logs = []
        with patch.object(worker_mod, "plan_routes", return_value=session) as mock_plan:
            out = worker_mod.preflight_ai_route_for_job(pipe, "codex", logs.append, force=True)
        self.assertIs(out, session)
        mock_plan.assert_called_once()
        self.assertIs(mock_plan.call_args.kwargs["force"], True)
        self.assertEqual(pipe.llm.sessions, [(session, "codex")])
        joined = "\n".join(logs)
        self.assertIn("🧪 [AI Preflight]", joined)
        self.assertIn("TEXT=AgentRouter", joined)

    def test_strict_failure_raises_fast_without_attaching(self):
        cfg = make_cfg(ai_backend="agy", ai_fallback_mode="strict")
        results = {
            "agy": fail_result("agy", "agy chưa login", "not_logged_in"),
            "agentrouter": ok_result("agentrouter"),
            "xingchi": ok_result("xingchi"),
        }
        session = pf.plan_routes(cfg, results=results)
        pipe = FakePipe()
        logs = []
        with patch.object(worker_mod, "plan_routes", return_value=session):
            with self.assertRaises(RuntimeError) as cm:
                worker_mod.preflight_ai_route_for_job(pipe, "agy", logs.append, force=True)
        err = str(cm.exception)
        self.assertIn("AI Preflight thất bại trước khi xử lý video", err)
        self.assertIn("Strict", err)
        self.assertEqual(pipe.llm.sessions, [])
        joined = "\n".join(logs)
        self.assertIn("🧪 [AI Preflight]", joined)
        self.assertIn("Chế độ=STRICT", joined)

    def test_auto_failover_session_attaches_requested_backend_key(self):
        cfg = make_cfg(ai_backend="agy", ai_fallback_mode="auto")
        results = {
            "agy": fail_result("agy"),
            "agentrouter": ok_result("agentrouter"),
            "xingchi": ok_result("xingchi"),
        }
        session = pf.plan_routes(cfg, results=results)
        pipe = FakePipe()
        logs = []
        with patch.object(worker_mod, "plan_routes", return_value=session):
            out = worker_mod.preflight_ai_route_for_job(pipe, "agy", logs.append, force=True)
        self.assertIs(out, session)
        self.assertEqual(pipe.llm.sessions, [(session, "agy")])
        joined = "\n".join(logs)
        self.assertIn("tự chuyển TEXT sang AgentRouter (DeepSeek)", joined)

    def test_preflight_exception_falls_back_to_legacy_and_clears_session(self):
        pipe = FakePipe()
        logs = []
        with patch.object(worker_mod, "plan_routes", side_effect=RuntimeError("probe crash")):
            out = worker_mod.preflight_ai_route_for_job(pipe, "codex", logs.append, force=True)
        self.assertIsNone(out)
        self.assertEqual(pipe.llm.sessions, [(None, "")])
        self.assertIn("Không chạy được kiểm tra AI", "\n".join(logs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
