"""Preserve V1 custom APIs and cloud cookies while using the shared model registry."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core import api_pool, cancel_manager, cloud_sync
from review_engine import ai_preflight as pf
from review_engine import llm_client as lc


CUSTOM = dict(id="my-api", name="My API", base_url="https://custom.test/v1",
              api_key="synthetic-custom-key", model="selected-model")
POOL = dict(id="relay", name="Relay", provider="custom", url="https://relay.test/v1",
            api="synthetic-relay-key", model="relay-model")


class V1CustomApiCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(ai_backend="custom:my-api", ai_fallback_mode="strict",
                        custom_providers=[copy.deepcopy(CUSTOM)],
                        api_pool_records=[copy.deepcopy(POOL)], api_pool_selected_id="relay")
        self.enterContext(patch("requests.sessions.Session.request",
                                side_effect=AssertionError("No live HTTP in offline tests")))
        self.enterContext(patch.object(lc, "load_config", side_effect=lambda: copy.deepcopy(self.cfg)))
        self.enterContext(patch.object(pf, "_load_cfg", side_effect=lambda: copy.deepcopy(self.cfg)))
        self.enterContext(patch.object(api_pool, "save_config"))
        cancel_manager.reset_cancel()
        self.addCleanup(cancel_manager.reset_cancel)
        pf.clear_cache()
        self.addCleanup(pf.clear_cache)

    def test_sheet_refresh_preserves_custom_settings_and_selection(self):
        updated = api_pool.apply_api_pool_entries([POOL], self.cfg)
        self.assertEqual(updated["ai_backend"], "custom:my-api")
        self.assertEqual(updated["custom_providers"], [CUSTOM])
        self.assertEqual(pf.resolve_primary_provider(updated), "custom:my-api")
        self.assertEqual(pf.custom_provider_list(updated)[0]["id"], "custom:my-api")

    def test_custom_strict_preflight_and_request_use_the_existing_endpoint(self):
        probe = self.enterContext(patch.object(pf, "_probe_custom", return_value=pf.ProbeResult(
            "custom:my-api", True, "ok", capabilities=("text", "vision"))))
        session = pf.plan_routes(self.cfg, force=True)
        self.assertEqual(session.routes, {"text": "custom:my-api", "vision": "custom:my-api"})
        probe.assert_called_once()
        client = lc.LLMClient(route_session=session)
        with patch.object(client, "_call_custom_openai_compatible", return_value="OK") as request:
            self.assertEqual(client.ask_text("system", "question", ""), "OK")
        self.assertEqual(request.call_args.kwargs["base_url"], CUSTOM["base_url"])
        self.assertEqual(request.call_args.kwargs["api_key"], CUSTOM["api_key"])
        self.assertEqual(request.call_args.kwargs["model_name"], CUSTOM["model"])
        self.assertEqual(client.backend, "custom:my-api")

    def test_custom_local_endpoint_without_a_key_still_works(self):
        self.cfg["custom_providers"][0].update(base_url="http://127.0.0.1:9000/v1", api_key="")
        client = lc.LLMClient()
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": "LOCAL"}}]}
        with patch("requests.post", return_value=response) as post:
            self.assertEqual(client.ask_text("system", "question", ""), "LOCAL")
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:9000/v1/chat/completions")
        self.assertNotIn("Authorization", post.call_args.kwargs["headers"])

    def test_custom_missing_in_strict_mode_does_not_fall_back(self):
        self.cfg["custom_providers"] = []
        with patch.object(pf, "_preflight_pool", side_effect=AssertionError("Do not probe another API")):
            session = pf.plan_routes(self.cfg, force=True)
        self.assertFalse(session.ok)
        self.assertEqual(session.primary, "custom:my-api")
        self.assertIn("Strict", session.error)

    def test_custom_text_and_pool_vision_can_share_an_auto_job(self):
        self.cfg["ai_fallback_mode"] = "auto"
        session = pf.plan_routes(self.cfg, results={
            "custom:my-api": pf.ProbeResult("custom:my-api", True, "warn", capabilities=("text",)),
            "pool:relay": pf.ProbeResult("pool:relay", True, "ok", capabilities=("text", "vision")),
        })
        self.assertEqual(session.routes, {"text": "custom:my-api", "vision": "pool:relay"})

    def test_changing_custom_credentials_invalidates_the_route(self):
        before = pf.route_config_signature(self.cfg)
        self.cfg["custom_providers"][0]["api_key"] = "new-synthetic-key"
        self.assertNotEqual(before, pf.route_config_signature(self.cfg))


class V1CloudSyncCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"REVIEW_API_POOL_SECRET": ""}))
        self.cfg = dict(ai_backend="codex", agentrouter_model="kept-model",
                        codex_api_keys=["old-synthetic-key"], agentrouter_api_keys=["old-relay-key"])
        self.enterContext(patch("requests.sessions.Session.request",
                                side_effect=AssertionError("No live HTTP in offline tests")))
        self.enterContext(patch.object(cloud_sync, "load_config", side_effect=lambda: copy.deepcopy(self.cfg)))
        self.enterContext(patch.object(cloud_sync, "get_sync_settings",
                                return_value=("https://cloud.test/exec", "test-secret", "Test")))
        self.save = self.enterContext(patch.object(cloud_sync, "save_config"))
        self.codex = self.enterContext(patch.object(cloud_sync, "ensure_codex_config_toml"))
        response = Mock()
        response.json.return_value = dict(ok=True, api_keys=["new-synthetic-key"],
                                          agentrouter_keys=["new-relay-key"], cookies=[])
        self.get = self.enterContext(patch("requests.get", return_value=response))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.enterContext(patch.object(cloud_sync, "DATA_DIR", self.folder))

    def test_existing_pool_including_empty_pool_prevents_legacy_key_overwrite(self):
        for rows in ([POOL], []):
            with self.subTest(rows=bool(rows)):
                self.cfg["api_pool_records"] = rows
                result = cloud_sync.pull_cloud_state()
                self.assertTrue(result["ok"])
                self.assertEqual(result["api_keys"], [])
                self.assertEqual(result["agentrouter_keys"], [])
        self.save.assert_not_called()
        self.codex.assert_not_called()

    def test_pool_created_during_http_request_is_respected(self):
        def sync(*args, **kwargs):
            self.cfg["api_pool_records"] = [POOL]
            return self.get.return_value
        self.get.side_effect = sync
        self.assertTrue(cloud_sync.pull_cloud_state()["ok"])
        self.save.assert_not_called()
        self.codex.assert_not_called()

    def test_legacy_cloud_keys_remain_available_without_a_pool(self):
        result = cloud_sync.pull_cloud_state()
        self.assertTrue(result["ok"])
        saved = self.save.call_args.args[0]
        self.assertEqual(saved["codex_api_keys"], ["new-synthetic-key"])
        self.assertEqual(saved["agentrouter_api_keys"], ["new-relay-key"])
        self.assertEqual(saved["agentrouter_model"], "kept-model")
        self.codex.assert_called_once_with("new-synthetic-key")

    def test_cloud_refreshes_a_local_pool_without_reviving_the_old_single_key(self):
        self.cfg.update(api_pool_records=[dict(POOL, status="local")],
                        codex_api_key="expired-synthetic-key")
        self.assertTrue(cloud_sync.pull_cloud_state()["ok"])
        saved = self.save.call_args.args[0]
        self.assertEqual(saved["codex_api_key"], "new-synthetic-key")
        rows = api_pool.legacy_api_pool_entries(saved)
        self.assertNotIn("expired-synthetic-key", [row["api"] for row in rows])

    def test_cookie_sync_still_works_when_api_sync_is_disabled(self):
        cookie = "# Netscape HTTP Cookie File\n" + "# synthetic cookie\n" * 10
        self.get.return_value.json.return_value["cookies"] = [dict(
            owner="Teammate", cookie_gz_b64=cloud_sync.compress_cookie_text(cookie))]
        result = cloud_sync.pull_cloud_state(include_api_keys=False)
        self.assertEqual(result["cookie_owner_applied"], "Teammate")
        self.assertEqual((self.folder / "youtube_cookies.txt").read_text("utf-8"), cookie)
        saved = self.save.call_args.args[0]
        self.assertEqual(saved["codex_api_keys"], self.cfg["codex_api_keys"])
        self.assertEqual(saved["agentrouter_api_keys"], self.cfg["agentrouter_api_keys"])
        self.codex.assert_not_called()
