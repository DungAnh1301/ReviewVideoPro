"""Old installations recover candidates from their own saved endpoint/key pairs."""

import copy
import os
import unittest
from unittest.mock import patch

from core import api_pool as pool


class LegacyApiDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(
            ai_backend="agy", agy_preferred_model="auto:hydrogen",
            codex_base_url="https://api.xingchiapi.com/v1",
            codex_api_key="saved-key-one", codex_api_keys=["saved-key-one", "saved-key-two"],
            codex_preferred_model="gpt-6.2-sol",
            agentrouter_base_url="https://agentrouter.org/v1",
            agentrouter_api_keys=["saved-relay-key"], agentrouter_model="saved-ar-model",
        )
        self.enterContext(patch.dict(os.environ, {"REVIEW_API_POOL_SECRET": ""}))
        self.enterContext(patch("requests.sessions.Session.request",
                                side_effect=AssertionError("No live HTTP in offline tests")))
        self.enterContext(patch.object(pool, "save_config", side_effect=AssertionError("No writes during discovery")))
        self.fetch = self.enterContext(patch("review_engine.api_transport.fetch_api_models",
                                             return_value=["gpt-6.3-astra", "gpt-6.1-sol"]))

    def test_local_generator_preserves_pairing_without_a_network_call(self):
        rows = pool.legacy_api_pool_entries(self.cfg)
        self.assertEqual([row["api"] for row in rows], ["saved-key-one", "saved-key-two", "saved-relay-key"])
        self.assertEqual([row["provider"] for row in rows], ["xingchi", "xingchi", "agentrouter"])
        self.assertTrue(all(row["status"] == "local" for row in rows))
        self.fetch.assert_not_called()

    def test_discovery_is_bounded_and_candidates_keep_saved_models(self):
        before = copy.deepcopy(self.cfg)
        self.fetch.return_value = ["unrelated-model", "gpt-6.4-sol", "gpt-6.3-astra", "sol", "gpt-6.3-sol"]
        rows = pool.discover_legacy_api_pool(self.cfg, timeout=10)
        self.assertEqual(self.cfg, before)
        self.fetch.assert_called_once_with("https://api.xingchiapi.com/v1", "saved-key-one", timeout=5)
        self.assertEqual(pool.model_names(rows[0]["model"]),
                         ["gpt-6.4-sol", "gpt-6.3-astra", "gpt-6.3-sol", "gpt-6.2-sol", "gpt-6.1-sol", "sol"])
        self.assertEqual(rows[1]["model"], rows[0]["model"])
        self.assertEqual(rows[2]["model"], "saved-ar-model")
        self.assertNotIn("unrelated-model", rows[0]["model"])

    def test_failed_catalogue_retains_saved_model_and_known_v2_candidates(self):
        self.fetch.side_effect = RuntimeError("Catalogue unavailable")
        rows = pool.discover_legacy_api_pool(self.cfg, timeout=2)
        self.assertEqual(pool.model_names(rows[0]["model"]),
                         ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-sol"])
        self.assertEqual(rows[2]["model"], "saved-ar-model")
        self.fetch.assert_called_once_with("https://api.xingchiapi.com/v1", "saved-key-one", timeout=2)

    def test_key_and_endpoint_caches_are_scoped_to_one_discovery_call(self):
        first = pool.discover_legacy_api_pool(self.cfg)
        self.cfg["codex_base_url"] = "https://alt.xingchiapi.com/v1"
        self.cfg["codex_api_key"] = "rotated-key"
        self.cfg["codex_api_keys"] = ["rotated-key"]
        second = pool.discover_legacy_api_pool(self.cfg)
        self.assertEqual(self.fetch.call_count, 2)
        self.fetch.assert_called_with("https://alt.xingchiapi.com/v1", "rotated-key", timeout=5)
        self.assertEqual(second[0]["url"], "https://alt.xingchiapi.com/v1")
        self.assertEqual(second[0]["api"], "rotated-key")
        self.assertNotEqual(first[0]["id"], second[0]["id"])

    def test_custom_legacy_urls_keep_their_saved_model_without_other_sites(self):
        self.cfg["codex_base_url"] = "https://my-relay.test/v1"
        rows = pool.discover_legacy_api_pool(self.cfg)
        self.assertEqual(rows[0]["url"], "https://my-relay.test/v1")
        self.assertEqual(rows[0]["model"], self.cfg["codex_preferred_model"])
        self.assertEqual(rows[0]["provider"], "custom")
        self.fetch.assert_not_called()

    def test_expanded_model_ids_survive_catalogue_order_and_added_models(self):
        first = pool.discover_legacy_api_pool(self.cfg)
        self.fetch.return_value = ["gpt-6.1-sol", "gpt-6.4-sol", "gpt-6.3-astra"]
        second = pool.discover_legacy_api_pool(self.cfg)
        def ids(entries):
            return {(row["api"], row["model"]): row["id"] for row in pool._expand(entries, {})}
        first_ids, second_ids = ids(first), ids(second)
        self.assertTrue(all(second_ids[key] == value for key, value in first_ids.items()))

    def test_empty_or_private_sheet_snapshot_never_recovers_legacy_keys(self):
        for extra in (dict(api_pool_records=[]),
                      dict(api_pool_records=[dict(id="sheet", status="active")]),
                      dict(api_pool_secret="private-access")):
            with self.subTest(extra=tuple(extra)):
                cfg = {**self.cfg, **extra}
                self.assertFalse(pool.can_use_legacy_api_pool(cfg))
                self.assertEqual(pool.discover_legacy_api_pool(cfg), [])
        with patch.dict(os.environ, {"REVIEW_API_POOL_SECRET": "private-env-access"}):
            self.assertFalse(pool.can_use_legacy_api_pool(self.cfg))
            self.assertEqual(pool.discover_legacy_api_pool(self.cfg), [])
        self.fetch.assert_not_called()

    def test_an_entirely_local_snapshot_can_refresh(self):
        self.cfg["api_pool_records"] = [dict(id="local", status="local")]
        self.assertTrue(pool.can_use_legacy_api_pool(self.cfg))
        self.assertEqual(len(pool.discover_legacy_api_pool(self.cfg)), 3)

    def test_discovered_and_manual_models_survive_a_later_catalogue_failure(self):
        row = pool.legacy_api_pool_entries(self.cfg)[0]
        self.cfg["api_pool_records"] = [dict(row, model="gpt-6.4-sol", source_models="gpt-6.5-astra")]
        local_models = pool.model_names(pool.legacy_api_pool_entries(self.cfg)[0]["model"])
        self.assertIn("gpt-6.4-sol", local_models)
        self.assertIn("gpt-6.5-astra", local_models)
        self.fetch.side_effect = RuntimeError("Catalogue unavailable")
        models = pool.model_names(pool.discover_legacy_api_pool(self.cfg)[0]["model"])
        self.assertIn("gpt-6.4-sol", models)
        self.assertIn("gpt-6.5-astra", models)
        self.cfg["codex_api_key"] = "new-key"
        self.cfg["codex_api_keys"] = ["new-key"]
        models = pool.model_names(pool.discover_legacy_api_pool(self.cfg)[0]["model"])
        self.assertNotIn("gpt-6.4-sol", models)
        self.assertNotIn("gpt-6.5-astra", models)

    def test_no_saved_keys_does_not_send_discovery_requests(self):
        self.assertEqual(pool.discover_legacy_api_pool({}), [])
        self.fetch.assert_not_called()
