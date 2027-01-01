"""Registry tests using only synthetic keys, mock HTTP and in-memory config."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import Mock, patch

from core import api_pool as pool


WEB_APP = "https://script.google.com/macros/s/mock-deploy/exec"
ROW = {"name": "Custom", "api": "sk-example", "url": "https://model.test/v1", "model": "demo"}
XC = {**ROW, "id": "xc", "url": "https://api.xingchiapi.com/v1", "api": "xc-mock"}


class ApiPoolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"ai_backend": "agy", "codex_provider": "xingchi", "other_setting": "kept"}
        self.enterContext(patch.dict(os.environ, {"REVIEW_API_POOL_SECRET": ""}))
        self.enterContext(patch.object(pool, "load_config", return_value=self.cfg))
        self.save = self.enterContext(patch.object(pool, "save_config"))
        self.get = self.enterContext(patch.object(pool.requests, "get"))
        self.post = self.enterContext(patch.object(pool.requests, "post"))

    def private(self, **data):
        self.cfg.update(api_pool_secret="mock-pool-secret", api_pool_web_app_url=WEB_APP)
        self.post.return_value = Mock(status_code=200)
        self.post.return_value.json.return_value = data

    def test_csv_metadata_switches_and_stable_distinct_ids(self):
        header = "\ufeff Name ,API,url,model,enabled,status\n"
        rows = ["New,sk-1,https://model.test/v1/,m,TRUE,active\n",
                "New,sk-2,https://model.test/v1,m,,\n",
                "Inactive,sk-3,https://model.test/v1,m,FALSE,active\n",
                "Dead,sk-4,https://model.test/v1,m,TRUE,dead\n",
                "Invalid,sk-5,http://model.test/v1,m,,\n"]
        self.get.return_value = Mock(headers={}, content=(header + "".join(rows)).encode())
        result = pool.fetch_api_pool("sheet-id", "42")
        self.assertIn("gid=42", self.get.call_args.args[0])
        self.assertEqual([r["api"] for r in result], ["sk-1", "sk-2"])
        self.assertNotEqual(result[0]["id"], result[1]["id"])
        self.assertEqual(result[0]["provider"], "custom")
        self.get.return_value.content = (header + "".join(reversed(rows))).encode()
        self.assertEqual(pool.fetch_api_pool("sheet-id", "42"), result[::-1])
        self.post.assert_not_called()

    def test_sync_is_one_save_and_user_pick_survives_row_order(self):
        snapshot = pool.apply_api_pool_entries([ROW, XC])
        self.save.assert_called_once_with(snapshot)
        self.assertEqual(snapshot["api_pool_selected_id"], "xc")
        selected = pool.apply_api_pool_entry(ROW, snapshot)
        refreshed = pool.apply_api_pool_entries([XC, ROW], selected)
        self.assertEqual(refreshed["api_pool_selected_id"], selected["api_pool_selected_id"])
        self.assertEqual(refreshed["codex_provider"], "custom")
        self.assertEqual(refreshed["ai_backend"], "agy")
        self.assertEqual(refreshed["other_setting"], "kept")
        self.assertNotIn("api_pool_selected_id", self.cfg)

    def test_removed_id_stays_unavailable_and_empty_pool_is_distinct(self):
        self.cfg["api_pool_selected_id"] = "xc"
        updated = pool.apply_api_pool_entries([{**XC, "status": "disabled"}, ROW])
        self.assertEqual(updated["api_pool_selected_id"], "xc")
        self.assertEqual(len(updated["api_pool_records"]), 1)
        empty = pool.apply_api_pool_entries([], updated)
        self.assertEqual(empty["api_pool_selected_id"], "xc")
        self.assertEqual(empty["api_pool_records"], [])

    def test_equivalent_legacy_keys_prefer_selected_never_mix_hosts_or_models(self):
        second = {**XC, "id": "xc2", "api": "mock2"}
        cfg = pool.apply_api_pool_entries([XC, second, {**XC, "id": "xc3", "model": "other", "api": "mock3"},
                                          {**XC, "id": "xc4", "url": "https://other.xingchiapi.com/v1", "api": "mock4"}])
        self.assertEqual(pool.apply_api_pool_entry(second, cfg)["codex_api_keys"], ["mock2", "xc-mock"])

    def test_local_and_previously_generated_ids_migrate(self):
        legacy = hashlib.sha1(b"Custom|https://model.test/v1/|demo").hexdigest()[:12]
        self.cfg["api_pool_selected_id"] = legacy
        current = pool.apply_api_pool_entries([XC, ROW])
        self.assertEqual(current["api_pool_selected_id"], pool.normalize_api_pool_entry(ROW)["id"])
        local = pool.apply_api_pool_entry({**XC, "id": "local-xingchi", "status": "local"})
        migrated = pool.apply_api_pool_entries([{**XC, "id": "wrong", "model": "m2"}, XC], local)
        self.assertEqual(migrated["api_pool_selected_id"], "xc")
        missing = pool.apply_api_pool_entries([{**XC, "id": "wrong", "model": "m2"}], local)
        self.assertEqual(missing["api_pool_selected_id"], "local-xingchi")

    def test_duplicate_explicit_ids_rejected(self):
        with self.assertRaises(ValueError):
            pool.apply_api_pool_entries([XC, {**ROW, "id": "xc"}])
        self.save.assert_not_called()

    def test_csv_one_key_many_models_reorder_and_selection(self):
        self.get.return_value = Mock(headers={}, content=(
            'name,api,url,model\nXingchi,mock-key,https://api.xingchiapi.com/v1,"sol, astra, sol"\n'
        ).encode())
        rows = pool.fetch_api_pool()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["model"], "sol, astra")
        saved = pool.apply_api_pool_entries(rows)
        self.assertEqual([r["model"] for r in saved["api_pool_records"]], ["sol", "astra"])
        astra = saved["api_pool_records"][1]
        picked = pool.apply_api_pool_entry(astra, saved)
        self.assertEqual(picked["codex_preferred_model"], "astra")
        self.assertEqual(pool.api_sources(picked["api_pool_records"]), rows)
        refreshed = pool.apply_api_pool_entries([{**rows[0], "id": "", "model": "astra, sol, new"}], picked)
        self.assertEqual(refreshed["api_pool_selected_id"], astra["id"])
        self.assertEqual(refreshed["ai_backend"], "agy")

    def test_explicit_id_single_to_multi_and_back(self):
        before = pool.apply_api_pool_entries([XC])
        after = pool.apply_api_pool_entries([{**XC, "model": "new, demo"}], before)
        self.assertEqual(after["api_pool_selected_id"], after["api_pool_records"][1]["id"])
        self.assertEqual(after["codex_preferred_model"], "demo")
        self.assertEqual(pool.apply_api_pool_entries([XC], after)["api_pool_selected_id"], "xc")
        changed = pool.apply_api_pool_entries([{**XC, "model": "other"}], before)
        self.assertNotEqual(changed["api_pool_selected_id"], "xc")
        self.assertEqual(pool.apply_api_pool_entries([XC], changed)["api_pool_selected_id"], "xc")

    def test_xingchi_priority_uses_versions_and_preserves_sources_and_key_boundaries(self):
        shared = {**XC, "model": "extra, gpt-6.1-sol, gpt-6.3-astra, gpt-6.2-sol, other"}
        sources = [shared, {**XC, "id": "other-key", "api": "different"},
                   {**XC, "id": "other-path", "url": XC["url"] + "/other"}, {**ROW, "model": "sol, astra"}]
        snapshot = pool.apply_api_pool_entries(sources)
        records = snapshot["api_pool_records"]
        groups = pool.api_choice_groups(records)
        self.assertEqual([len(g) for g in groups], [5, 1, 1, 1, 1])
        self.assertEqual([r["model"] for r in groups[0]],
                         ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-sol", "extra", "other"])
        self.assertEqual(snapshot["api_pool_selected_id"], records[2]["id"])
        self.assertEqual(pool.source_row(records[2])["model"], shared["model"])
        picked = pool.apply_api_pool_entry(records[1], snapshot)
        self.assertEqual(picked["codex_preferred_model"], "gpt-6.3-astra")
        self.assertEqual(picked["codex_api_keys"], [XC["api"]])

    def test_xingchi_selection_survives_removing_one_model_only_on_its_own_key(self):
        sol = {**XC, "id": "sol", "model": "gpt-6.1-sol"}
        astra = {**XC, "id": "astra", "model": "gpt-6.3-astra"}
        other = {**sol, "id": "other", "api": "different"}
        before = pool.apply_api_pool_entries([sol, astra, other])
        self.assertEqual(before["api_pool_selected_id"], "astra")
        after = pool.apply_api_pool_entries([other, sol], before)
        self.assertEqual(after["api_pool_selected_id"], "sol")
        missing = pool.apply_api_pool_entries([other], before)
        self.assertEqual(missing["api_pool_selected_id"], "astra")

    def test_reenabled_row_cannot_silently_change_model(self):
        before = pool.apply_api_pool_entries([XC])
        disabled = pool.apply_api_pool_entries([], before)
        changed = pool.apply_api_pool_entries([{**XC, "model": "other"}], disabled)
        self.assertNotIn(changed["api_pool_selected_id"], [r["id"] for r in changed["api_pool_records"]])
        restored = pool.apply_api_pool_entries([{**XC, "model": "other, demo"}], changed)
        self.assertEqual(restored["api_pool_selected_id"], restored["api_pool_records"][1]["id"])

    def test_local_model_stays_on_reordered_legacy_row(self):
        original = pool.apply_api_pool_entries([{**ROW, "model": "two, one"}])
        saved = pool.save_local_models(original["api_pool_records"][0], "two, one, extra", original)
        picked = pool.apply_api_pool_entry(saved["api_pool_records"][2], saved)
        synced = pool.apply_api_pool_entries([{**ROW, "model": "one, two"}], picked)
        self.assertEqual(synced["api_pool_records"][2]["model"], "extra")
        self.assertEqual(synced["api_pool_selected_id"], picked["api_pool_selected_id"])

    def test_local_extra_models_survive_sync_only_for_active_key(self):
        original = pool.apply_api_pool_entries([XC, ROW])
        saved = pool.save_local_models(XC, "demo, extra", original)
        extra = saved["api_pool_records"][1]
        self.assertEqual(extra["model"], "extra")
        selected = pool.apply_api_pool_entry(extra, saved)
        synced = pool.apply_api_pool_entries([ROW, XC], selected)
        self.assertEqual(synced["api_pool_selected_id"], extra["id"])
        self.assertEqual(synced["codex_preferred_model"], "extra")
        replaced = pool.apply_api_pool_entries([{**XC, "api": "changed"}], synced)
        self.assertEqual([r["model"] for r in replaced["api_pool_records"]], ["demo"])
        disabled = pool.apply_api_pool_entries([{**XC, "enabled": False}], synced)
        self.assertFalse(disabled["api_pool_records"])
        self.assertFalse(disabled["api_pool_local_models"])
        self.post.assert_not_called()

    def test_update_uses_original_cell_even_when_an_extra_model_was_selected(self):
        self.private(ok=True, updated=True)
        choices = pool.apply_api_pool_entries([{**XC, "model": "demo, two"}])["api_pool_records"]
        saved = pool.update_api_models(choices[1], "two, demo, three, two")
        self.assertEqual(saved["model"], "two, demo, three")
        body = self.post.call_args.kwargs["json"]
        self.assertEqual(body["action"], "update_api_models")
        self.assertEqual(body["previous_model"], "demo, two")
        self.assertEqual(body["id"], "xc")
        self.assertEqual(body["entry"]["model"], saved["model"])

    def test_custom_host_boundary_and_safe_input(self):
        spoof = {**ROW, "url": "https://xingchiapi.com.example.test/v1"}
        self.assertEqual(pool.normalize_api_pool_entry(spoof)["provider"], "custom")
        for bad in [{"url": "https://test.invalid?key=sk-example"}, {"url": "https://user@host/v1"},
                    {"model": ""}, {"name": "=SUM(1)"}, {"api": "a\nb"}, {"url": "https://[example"},
                    {"name": "Key sk-example"}, {"url": "https://example.test/v1/sk-example"}]:
            with self.assertRaises(ValueError) as err:
                pool.add_api_pool_entry({**ROW, **bad})
            self.assertNotIn("sk-example", str(err.exception))
        self.post.assert_not_called()

    def test_write_needs_separate_authentication(self):
        self.cfg.update(cloud_sync_url=WEB_APP, cloud_sync_secret="legacy")
        with self.assertRaisesRegex(RuntimeError, "api_pool_secret"):
            pool.add_api_pool_entry(ROW)
        self.post.assert_not_called()

    def test_private_add_and_read_same_sheet_no_credential_in_url(self):
        self.private(ok=True, id="new")
        saved = pool.add_api_pool_entry(pool.normalize_api_pool_entry(ROW), "sheet-id", "42")
        self.assertEqual(saved["id"], "new")
        self.assertEqual(self.post.call_args.args, (WEB_APP,))
        self.assertEqual(self.post.call_args.kwargs["json"], {
            "secret": "mock-pool-secret", "action": "add_api_pool_entry", "sheet_id": "sheet-id", "gid": "42", "entry": ROW,
        })
        self.private(ok=True, entries=[saved, {**XC, "enabled": False}])
        self.assertEqual(pool.fetch_api_pool("sheet-id", "42"), [saved])
        self.assertEqual(self.post.call_args.kwargs["json"]["action"], "read_api_pool")
        self.get.assert_not_called()
        self.save.assert_not_called()

    def test_private_failures_no_public_fallback_or_leaks(self):
        self.private(ok=False, code="auth", error="sk-example")
        with self.assertRaises(RuntimeError) as err:
            pool.fetch_api_pool()
        self.assertNotIn("sk-example", str(err.exception))
        self.private(ok=False, code="duplicate")
        with self.assertRaisesRegex(RuntimeError, "đã có"):
            pool.add_api_pool_entry(ROW)
        self.post.side_effect = pool.requests.ConnectionError("sk-example")
        with self.assertRaises(RuntimeError) as err:
            pool.add_api_pool_entry(ROW)
        self.assertNotIn("sk-example", str(err.exception))
        self.get.assert_not_called()

    def test_apps_script_redirect_get_never_replays_authenticated_body(self):
        self.private()
        location = "https://script.googleusercontent.com/macros/echo?token=mock"
        self.post.return_value = Mock(status_code=302, headers={"Location": location})
        self.get.return_value.json.return_value = {"ok": True, "id": ""}
        self.assertEqual(pool.add_api_pool_entry(ROW)["id"], pool.normalize_api_pool_entry(ROW)["id"])
        self.get.assert_called_once_with(location, timeout=25.0, allow_redirects=False)
        self.post.return_value.headers = {"Location": "https://other.test/"}
        with self.assertRaises(RuntimeError):
            pool.add_api_pool_entry(ROW)
        self.get.assert_called_once()

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for the Apps Script mock")
    def test_apps_script_offline(self):
        script = (Path(__file__).resolve().parents[1] / "google_apps_script_sync.gs").read_text(encoding="utf-8-sig")
        harness = r"""
const assert = require('node:assert/strict');
const props = {API_POOL_SECRET: 'mock-auth', API_POOL_SHEET_ID: 'mock-sheet', API_POOL_GID: '42'};
const PropertiesService = {getScriptProperties: () => ({getProperty: k => props[k]})};
const ContentService = {MimeType: {}, createTextOutput: text => ({setMimeType: () => JSON.parse(text)})};
let locked = false, access = 'private';
const LockService = {getScriptLock: () => ({tryLock: () => locked = true, hasLock: () => locked, releaseLock: () => locked = false})};
const DriveApp = {Access: {PRIVATE: 'private'}, getFileById: () => ({getSharingAccess: () => access})};
const Utilities = {getUuid: () => 'new-row'};
const rows = [['model', 'URL', 'name', 'api', 'id', 'status', 'enabled', 'ignored']];
const sheet = {getSheetId: () => 42, getDataRange: () => ({getDisplayValues: () => rows.slice()}),
    getLastRow: () => rows.length, getMaxRows: () => 100,
    getRange: (r,c,h,w) => ({setNumberFormat: () => ({setValues: vals => {
        assert.ok(locked); if (w === 1) rows[r-1][c-1] = vals[0][0]; else rows.push(vals[0]);
    }})})};
const SpreadsheetApp = {openById: id => {assert.equal(id, 'mock-sheet'); return {getSheets: () => [sheet]}}, flush: () => {}};
const entry = {name:'MyAPI', url:'https://example.test/v1', api:'mock', model:'v1'};
const request = (over={}) => doPost({postData:{contents:JSON.stringify({action:'add_api_pool_entry',secret:'mock-auth',sheet_id:'mock-sheet',gid:'42',entry,...over})}});
assert.equal(request({secret:'wrong'}).code, 'auth');
assert.equal(request({gid:'0'}).code, 'target');
access = 'link'; assert.equal(request().code, 'public'); access = 'private';
assert.equal(request({entry:{...entry,name:'=SUM(1)'}}).code, 'invalid');
assert.deepEqual(request(), {ok:true, id:'new-row'});
assert.equal(request().code, 'duplicate');
assert.equal(locked, false);
assert.deepEqual(rows[1], ['v1',entry.url,'MyAPI','mock','new-row','active','TRUE','']);
assert.equal(rows.length, 2);
assert.deepEqual(request({action:'read_api_pool'}).entries, [{...entry, id:'new-row', status:'active', enabled:'TRUE'}]);
const update = {action:'update_api_models',id:'new-row',previous_model:'v1',entry:{...entry,model:'v1, v2, v2'}};
assert.equal(request({...update,id:'wrong'}).code,'conflict');
assert.equal(request({...update,entry:{...entry,api:'wrong'}}).code,'conflict');
assert.deepEqual(request(update),{ok:true,updated:true});
assert.equal(request(update).code,'conflict');
assert.equal(request({entry:{...entry,model:'v2, v3'}}).code,'duplicate');
assert.equal(rows.length,2);
assert.deepEqual(rows[1],['v1, v2',entry.url,'MyAPI','mock','new-row','active','TRUE','']);
assert.equal(locked,false);
"""
        run = subprocess.run([shutil.which("node"), "-"], input=script + "\n" + harness, encoding="utf-8",
                             capture_output=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stderr)
