"""Offline tests for V1 API/model settings and asynchronous selection changes."""

import copy
import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.api_pool import normalize_api_pool_entry
from review_engine import ai_preflight


def entry(rid, model="demo-model", *, key=None, url="https://example.org/v1"):
    return normalize_api_pool_entry(dict(id=rid, name="Demo " + rid, api=key or "secret-" + rid,
                                         url=url, model=model))


def xingchi(rid, model, key="secret-xingchi"):
    return entry(rid, model, key=key, url="https://api.xingchiapi.com/v1")


class V1ApiGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app_gui
        cls.gui = app_gui
        cls.app = app_gui.QApplication.instance() or app_gui.QApplication([])

    def setUp(self):
        self.cfg = dict(ai_backend="codex", codex_provider="custom", api_pool_selected_id="b",
                        api_pool_records=[entry("a"), entry("b")], agy_preferred_model="auto:carbon",
                        custom_providers=[dict(id="legacy", name="My API", base_url="https://custom.test/v1",
                                               api_key="custom-secret", model="old-model")])
        self.win = self.gui.ReviewVideoApp.__new__(self.gui.ReviewVideoApp)
        self.gui.QMainWindow.__init__(self.win)
        self.addCleanup(self.win.deleteLater)
        self.win.cfg = copy.deepcopy(self.cfg)
        self.win._ai_probe_seq = 0
        self.win._bg_workers = []
        self.win._refresh_active_cfg_summary = lambda: None
        self.win._refresh_disk_usage = lambda: None
        self.win.lbl_sb_agy = self.gui.QLabel()
        self.win.lbl_sb_quota = self.gui.QLabel()
        self.jobs = []
        self.win._run_async = lambda job, done: self.jobs.append((job, done))

        def save(cfg):
            self.cfg = copy.deepcopy(cfg)

        for mock in (patch("app_gui.load_config", lambda: copy.deepcopy(self.cfg)),
                     patch("app_gui.save_config", save), patch("core.api_pool.save_config", save),
                     patch("app_gui.AntigravityProcessor.executable", return_value=""),
                     patch("app_gui.AntigravityProcessor.list_selectable_models", return_value=[("auto:carbon", "AGY")]),
                     patch("app_gui.QTimer.singleShot"),
                     patch.dict(os.environ, {"REVIEW_API_POOL_SECRET": ""}),
                     patch("requests.sessions.Session.request", side_effect=AssertionError("network disabled"))):
            mock.start()
            self.addCleanup(mock.stop)
        self.page = self.win._build_settings_page()
        self.addCleanup(self.page.deleteLater)

    def show_xingchi(self, *others):
        rows = [xingchi("sol", "gpt-6.1-sol"), xingchi("astra", "gpt-6.3-astra"), *others]
        self.cfg.update(codex_provider="xingchi", api_pool_selected_id="sol", api_pool_records=rows)
        self.win._show_api_records(copy.deepcopy(self.cfg))

    def test_settings_page_loads_saved_selection_without_probing(self):
        self.assertEqual(self.win.cmb_codex_provider.currentData(), "b")
        self.assertEqual(self.jobs, [])
        self.assertEqual(self.win.cmb_custom_provider.currentData(), "legacy")
        self.assertIn("2 API", self.win.lbl_codex_status.text())
        self.assertNotIn("secret-", self.win.lbl_ai_preflight.text())

    def test_xingchi_groups_by_endpoint_key_and_keeps_old_member_selection(self):
        self.show_xingchi(entry("other"), xingchi("astra2", "gpt-6.3-astra", "secret-second"))
        combo = self.win.cmb_codex_provider
        self.assertEqual(combo.count(), 3)
        self.assertEqual(combo.currentData(), "astra")
        self.assertIn("XingchiAPI · Tự động", combo.currentText())
        self.assertIn("gpt-6.3-astra → gpt-6.1-sol", combo.toolTip())
        self.assertNotIn("secret-", combo.toolTip())
        self.assertEqual(self.cfg["api_pool_selected_id"], "sol")
        combo.setCurrentIndex(1)
        self.assertEqual(self.cfg["api_pool_selected_id"], "other")
        self.assertEqual(self.cfg["ai_backend"], "codex")
        self.assertEqual(self.jobs, [])

    def test_sync_preserves_latest_user_selection_and_custom_backend(self):
        self.win._sync_api_pool_from_sheet(silent=True)
        self.win.cmb_codex_provider.setCurrentIndex(0)
        self.cfg["ai_backend"] = "custom:legacy"
        self.jobs.pop()[1]([entry("a"), entry("b"), entry("c")], "")
        self.assertEqual(self.cfg["api_pool_selected_id"], "a")
        self.assertEqual(self.cfg["ai_backend"], "custom:legacy")
        self.assertEqual(self.cfg["custom_providers"][0]["api_key"], "custom-secret")
        self.assertEqual(self.win.cmb_codex_provider.currentData(), "a")
        self.assertTrue(self.cfg["api_pool_last_sync"])
        self.assertEqual(self.jobs, [])

    def test_out_of_order_sync_cannot_restore_old_sheet_snapshot(self):
        self.win._sync_api_pool_from_sheet(silent=True)
        older = self.jobs.pop()[1]
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs.pop()[1]([entry("b"), entry("new")], "")
        older([entry("a"), entry("b")], "")
        self.assertEqual([r["id"] for r in self.cfg["api_pool_records"]], ["b", "new"])

    def test_failed_sync_keeps_saved_api_and_selection(self):
        before = copy.deepcopy(self.cfg)
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs.pop()[1](None, "offline")
        self.assertEqual(self.cfg, before)
        self.assertEqual(self.win.cmb_codex_provider.currentData(), "b")

    def test_empty_sheet_disables_missing_preference_without_reviving_keys(self):
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs.pop()[1]([], "")
        self.assertEqual(self.cfg["api_pool_records"], [])
        self.assertEqual(self.cfg["api_pool_selected_id"], "b")
        self.assertEqual(self.win.cmb_codex_provider.currentIndex(), -1)
        self.assertIn("không còn", self.win.lbl_ai_preflight.text())
        self.assertEqual(self.win._local_api_pool_records(self.cfg), [])

    def test_explicit_test_shows_model_that_actually_works(self):
        self.show_xingchi()
        astra = ai_preflight.ProbeResult("pool:astra", False, "fail", model="gpt-6.3-astra")
        sol = ai_preflight.ProbeResult("pool:sol", True, "ok", model="gpt-6.1-sol")
        with patch.object(ai_preflight, "probe_provider", side_effect=[astra, sol]) as probe, \
                patch("app_gui.QMessageBox.information") as popup:
            self.win._test_selected_ai()
            job, done = self.jobs.pop()
            done(job(), "")
            self.assertEqual([c.args[0] for c in probe.call_args_list], ["pool:astra", "pool:sol"])
            self.assertIn("gpt-6.1-sol", self.win.lbl_ai_preflight.text())
            self.assertIn("Model: gpt-6.1-sol", popup.call_args.args[2])

    def test_test_response_is_discarded_after_group_model_changes(self):
        self.show_xingchi()
        self.win._test_selected_ai()
        _, done = self.jobs.pop()
        self.win._sync_api_pool_from_sheet(silent=True)
        self.jobs.pop()[1]([xingchi("astra", "gpt-6.3-astra"), xingchi("sol", "gpt-6.2-sol")], "")
        with patch("app_gui.QMessageBox.information") as popup:
            done(ai_preflight.ProbeResult("pool:sol", True, "ok", model="gpt-6.1-sol"), "")
            popup.assert_not_called()
        self.assertNotIn("gpt-6.1-sol", self.win.lbl_ai_preflight.text())

    def test_legacy_keys_become_local_choices_without_changing_credentials(self):
        cfg = dict(codex_api_keys=["old-key-one", "old-key-two"], codex_api_key="old-key-one",
                   codex_base_url="https://api.xingchiapi.com/v1", codex_preferred_model="gpt-6.2-sol")
        rows = self.win._local_api_pool_records(cfg)
        self.assertEqual([r["api"] for r in rows], ["old-key-one", "old-key-two"])
        self.assertEqual([r["model"] for r in rows], ["gpt-6.2-sol", "gpt-6.2-sol"])
        self.assertEqual(len({r["id"] for r in rows}), 2)
        self.assertNotIn("api_pool_records", cfg)

    def test_selecting_custom_api_uses_single_prefix_and_keeps_pool(self):
        self.win._on_ai_backend_toggled(2)
        self.assertEqual(self.win._current_ai_backend(), "custom:legacy")
        self.assertEqual(self.cfg["ai_backend"], "custom:legacy")
        self.assertEqual(self.cfg["api_pool_selected_id"], "b")
        self.assertEqual(self.jobs, [])
        with patch.object(self.win, "_run_ai_preflight_async") as probe:
            self.win._test_custom_provider()
            self.assertEqual(probe.call_args.kwargs["only_provider"], "custom:legacy")

    def test_strict_toggle_clears_legacy_flag_and_refreshes_group_hint(self):
        self.show_xingchi()
        self.cfg["ai_strict_mode"] = True
        self.win._on_ai_strict_toggled(False)
        self.assertFalse(ai_preflight.is_strict_mode(self.cfg))
        self.assertNotIn("ai_strict_mode", self.cfg)
        self.assertIn("Thử hết nhóm", self.win.lbl_ai_preflight.text())
        self.win.chk_ai_strict.setChecked(True)
        self.assertTrue(ai_preflight.is_strict_mode(self.cfg))
        self.assertIn("Chỉ dùng các model trong nhóm", self.win.lbl_ai_preflight.text())

    def test_editing_existing_custom_api_retains_credential_and_backend_identity(self):
        self.win._on_ai_backend_toggled(2)
        update = dict(base_url="https://custom.test/v1", api_key="new-secret", model="new-model")
        with patch.object(self.win, "_open_custom_provider_dialog", return_value=update):
            self.win._edit_custom_provider()
        self.assertEqual(self.cfg["ai_backend"], "custom:legacy")
        self.assertEqual(self.cfg["custom_providers"][0]["id"], "legacy")
        self.assertEqual(self.cfg["custom_providers"][0]["api_key"], "new-secret")
        self.assertEqual(self.win.cmb_custom_provider.currentData(), "legacy")
        self.assertEqual(self.jobs, [])

    def test_deleting_custom_api_updates_active_selection_and_retains_pool(self):
        self.win._on_ai_backend_toggled(2)
        with patch("app_gui.QMessageBox.question", return_value=self.gui.QMessageBox.Yes):
            self.win._delete_custom_provider()
        self.assertEqual(self.cfg["custom_providers"], [])
        self.assertEqual(self.cfg["ai_backend"], "agy")
        self.assertEqual(self.cfg["api_pool_selected_id"], "b")
        self.assertEqual(self.jobs, [])

    def test_model_editor_fetches_checklist_and_saves_only_on_explicit_action(self):
        dialog = self.gui.AddApiDialog(self.win, "sheet-test", "0", current=self.cfg["api_pool_records"][1])
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.fields["model"].text(), "demo-model")
        self.assertEqual(self.jobs, [])
        with patch("review_engine.api_transport.fetch_api_models", return_value=["demo-model", "new-model"]) as fetch:
            dialog._fetch_models()
            job, done = self.jobs.pop()
            done(job(), "")
            fetch.assert_called_once_with("https://example.org/v1", "secret-b")
        self.assertEqual(dialog.models.count(), 2)
        dialog.models.item(1).setCheckState(self.gui.Qt.CheckState.Checked)
        self.assertEqual(dialog.fields["model"].text(), "demo-model, new-model")
        self.assertEqual(self.cfg["api_pool_records"][1]["model"], "demo-model")
        dialog.local_btn.click()
        self.assertEqual(dialog.local_models, "demo-model, new-model")

    def use_legacy_config(self):
        self.cfg = dict(ai_backend="agy", agy_preferred_model="auto:carbon", codex_provider="xingchi",
                        codex_api_keys=["old-legacy-key"], codex_api_key="old-legacy-key",
                        codex_base_url="https://api.xingchiapi.com/v1", codex_preferred_model="gpt-6.2-sol",
                        default_final_speed=1.2, custom_providers=[])
        self.win.cfg = copy.deepcopy(self.cfg)
        self.win.ai_grp.button(0).setChecked(True)
        self.win._refresh_cookie_status_label = lambda: None
        self.win._api_bootstrap_after_cloud = True
        self.win._populate_api_pool_combo(self.win._local_api_pool_records(self.cfg), selected_provider="xingchi")

    def test_legacy_cloud_keys_are_loaded_before_private_sheet_fallback(self):
        self.use_legacy_config()
        self.cfg.update(codex_api_keys=["fresh-legacy-key"], codex_api_key="fresh-legacy-key")
        self.win._on_cloud_sync_done({"ok": True, "cookies_count": 0}, True, "pull")
        self.assertFalse(self.win._api_bootstrap_after_cloud)
        self.assertEqual(self.cfg["ai_backend"], "agy")
        self.assertTrue(all(row["api"] == "fresh-legacy-key" for row in self.win._api_pool_records))
        job, done = self.jobs.pop()
        with patch("app_gui.fetch_api_pool", side_effect=RuntimeError("private Sheet")), \
                patch("review_engine.api_transport.fetch_api_models", return_value=["gpt-6.3-astra", "gpt-6.2-sol"]) as catalog:
            done(job(), "")
        self.assertEqual(catalog.call_args.args[1], "fresh-legacy-key")
        self.assertEqual(self.cfg["ai_backend"], "agy")
        self.assertEqual(self.cfg["default_final_speed"], 1.2)
        self.assertEqual({row["model"] for row in self.win._selected_api_group()},
                         {"gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-sol"})
        self.assertIn("API trên máy", self.win.lbl_codex_status.text())
        self.assertNotIn("api_pool_last_sync", self.cfg)
        self.win._on_ai_backend_toggled(1)
        self.assertEqual(self.cfg["ai_backend"], "codex")
        self.assertTrue(ai_preflight.resolve_primary_provider(self.cfg).startswith("pool:"))

    def test_local_pool_rotated_key_replaces_expired_selection(self):
        self.use_legacy_config()
        old = xingchi("old-id", "gpt-6.2-sol", "old-legacy-key")
        old["status"] = "local"
        self.cfg.update(api_pool_records=[old], api_pool_selected_id="old-id",
                        codex_api_keys=["new-legacy-key"], codex_api_key="new-legacy-key")
        self.win._on_cloud_sync_done({"ok": True}, True, "pull")
        self.assertTrue(all(row["api"] == "new-legacy-key" for row in self.cfg["api_pool_records"]))
        self.assertNotEqual(self.cfg["api_pool_selected_id"], "old-id")
        self.assertEqual(self.cfg["ai_backend"], "agy")
        self.assertEqual(len(self.jobs), 1)

    def test_cloud_failure_still_recovers_existing_saved_keys(self):
        self.use_legacy_config()
        self.win._on_cloud_sync_done({"ok": False, "error": "offline"}, True, "pull")
        job, done = self.jobs.pop()
        with patch("app_gui.fetch_api_pool", side_effect=RuntimeError("private Sheet")), \
                patch("review_engine.api_transport.fetch_api_models", side_effect=RuntimeError("offline")):
            done(job(), "")
        self.assertEqual(len(self.win._selected_api_group()), 3)
        self.assertEqual(self.cfg["ai_backend"], "agy")

    def test_private_or_authoritative_pool_failure_never_uses_legacy_keys(self):
        for update in ({"api_pool_records": []},
                       {"api_pool_records": [entry("sheet")], "api_pool_selected_id": "sheet"},
                       {"api_pool_secret": "private-test-secret"}):
            with self.subTest(update=list(update)):
                self.use_legacy_config()
                self.cfg.update(update)
                before = copy.deepcopy(self.cfg)
                self.win._sync_api_pool_from_sheet(silent=True)
                job, _ = self.jobs.pop()
                with patch("app_gui.fetch_api_pool", side_effect=RuntimeError("private Sheet")), \
                        patch("core.api_pool.discover_legacy_api_pool") as recover:
                    with self.assertRaises(RuntimeError):
                        job()
                    recover.assert_not_called()
                self.assertEqual(self.cfg, before)

    def test_local_recovery_cannot_overwrite_newer_private_sheet_selection(self):
        self.use_legacy_config()
        self.win._sync_api_pool_from_sheet(silent=True)
        _, done = self.jobs.pop()
        self.cfg.update(api_pool_records=[entry("private")], api_pool_selected_id="private")
        before = copy.deepcopy(self.cfg)
        done({"local_entries": [xingchi("fallback", "gpt-6.3-astra")]}, "")
        self.assertEqual(self.cfg, before)

    def test_missing_legacy_cloud_url_returns_to_initial_api_sync(self):
        self.use_legacy_config()
        self.win.sync_worker = None
        with patch("core.cloud_sync.get_sync_settings", return_value=("", "", "")):
            self.assertFalse(self.win._run_cloud_sync(mode="pull", silent=True))
        self.assertEqual(self.jobs, [])

    def test_first_start_waits_for_legacy_cloud_then_recovers_even_on_failure(self):
        def build_settings_ui(window):
            window.lbl_sb_agy = self.gui.QLabel()
            window.lbl_sb_quota = self.gui.QLabel()
            window.setCentralWidget(window._build_settings_page())

        for cloud_starts in (True, False):
            with self.subTest(cloud_starts=cloud_starts):
                self.use_legacy_config()
                calls = []
                with tempfile.TemporaryDirectory() as state_dir, \
                        patch("app_gui.DATA_DIR", self.gui.Path(state_dir)), \
                        patch("app_gui.list_capcut_voices", return_value=[]), \
                        patch.object(self.gui.ReviewVideoApp, "_build_ui", build_settings_ui), \
                        patch.object(self.gui.ReviewVideoApp, "_on_country_changed", lambda self: None), \
                        patch.object(self.gui.ReviewVideoApp, "_refresh_active_cfg_summary", lambda self: None), \
                        patch.object(self.gui.ReviewVideoApp, "_refresh_disk_usage", lambda self: None), \
                        patch.object(self.gui.ReviewVideoApp, "_setup_logging", lambda self: None), \
                        patch.object(self.gui.ReviewVideoApp, "_refresh_queue_table", lambda self: None), \
                        patch.object(self.gui.ReviewVideoApp, "_refresh_cookie_status_label", lambda self: None), \
                        patch.object(self.gui.ReviewVideoApp, "_run_cloud_sync",
                                     new=lambda self, **kw: (calls.append("cloud"), cloud_starts)[1]), \
                        patch.object(self.gui.ReviewVideoApp, "_sync_api_pool_from_sheet",
                                     new=lambda self, **kw: calls.append("api")):
                    window = self.gui.ReviewVideoApp()
                    self.addCleanup(window.deleteLater)
                    self.assertEqual(calls, ["cloud"] if cloud_starts else ["cloud", "api"])
                    if cloud_starts:
                        window._on_cloud_sync_done({"ok": False, "error": "offline"}, True, "pull")
                        self.assertEqual(calls, ["cloud", "api"])
                        self.assertFalse(window._api_bootstrap_after_cloud)
                    self.assertEqual(self.cfg["ai_backend"], "agy")


if __name__ == "__main__":
    unittest.main()
