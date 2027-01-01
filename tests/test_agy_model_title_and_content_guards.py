"""Unit & regression tests for:
1) Antigravity (`agy`) Model Selection (auto:<family> + pinned model IDs)
2) TikTok Title + Hashtags Generator & Persistent 1-Click Copy History Pack
3) Content Guards:
   - Text/Subtitle Mirror Veto (`segment_has_visible_text`)
   - Chronological Body Sanitizer (`_sanitize_chronological_body_beats`, 0 backward re-loops)
   - Mid-Tail YouTube Sign-Off Outro Snipper (`_strip_youtube_signoff_cues`)
   - Compilation Off-Topic Lecture & Graphic-Needle 0:00 Hook Filter (`filter_compilation_groups_and_hooks`)
"""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from core.antigravity_processor import AntigravityProcessor
from review_engine.beat_locked_editor import BeatLockedEditor
from review_engine.narrative_policy import filter_compilation_groups_and_hooks
from review_engine.smart_condenser import trim_tail_episode_preview
from review_engine.title_hook_ai import (
    build_tiktok_caption,
    clean_generated_title_text,
    format_windows_video_title,
    load_publish_history,
    normalize_hashtags,
    save_publish_copy_pack,
)
from review_engine.youtube_storyteller_ai import AdaptiveStorytellerAI


class TestAgyModelTitleAndContentGuards(unittest.TestCase):
    @patch.object(AntigravityProcessor, "_cached_models", AntigravityProcessor.DEFAULT_KNOWN_MODELS)
    @patch.object(AntigravityProcessor, "discover_available_models", lambda **kwargs: list(AntigravityProcessor.DEFAULT_KNOWN_MODELS))
    def test_agy_model_family_auto_and_pinned_selection(self) -> None:
        opts = AntigravityProcessor.list_selectable_models(force_refresh=False)
        keys = [k for k, _ in opts]
        self.assertIn("auto:hydrogen", keys)
        self.assertIn("auto:carbon", keys)
        self.assertIn("auto:neon", keys)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGY_MODEL", None)
            profs_carbon_hi = AntigravityProcessor.get_candidate_profiles(prefer_tier="high", preferred_model="auto:carbon")
            self.assertEqual(profs_carbon_hi[0]["model"], "gemini-4-carbon-high")

            profs_neon_lo = AntigravityProcessor.get_candidate_profiles(prefer_tier="low", preferred_model="auto:neon")
            self.assertEqual(profs_neon_lo[0]["model"], "gemini-4-neon-low")

            profs_pinned = AntigravityProcessor.get_candidate_profiles(prefer_tier="low", preferred_model="gemini-4-carbon-high")
            self.assertEqual(profs_pinned[0]["model"], "gemini-4-carbon-high")

        self.assertIn("Carbon", AntigravityProcessor.describe_selected_model("auto:carbon"))
        self.assertIn("Neon", AntigravityProcessor.describe_selected_model("gemini-4-neon-high"))

    def test_title_dangling_truncation_and_copy_pack_persistence(self) -> None:
        # Must NEVER end with dangling 'While' or 'Of' when truncated!
        long_raw = "How Did Clubs Keep Celebrating Through the Storm While Thousands of Trucks Bailed Out?"
        win_safe = format_windows_video_title(long_raw, max_chars=74)
        self.assertFalse(win_safe.endswith("Of？"))
        self.assertFalse(win_safe.endswith("While？"))
        self.assertTrue(win_safe.endswith("？"))

        clean_t = clean_generated_title_text("How Did These Purple Lines Become a Face？")
        self.assertEqual(clean_t, "How Did These Purple Lines Become a Face?")

        tags = normalize_hashtags(["piercing", "#BestFriend", "funny_reactions"], fallback_title=clean_t, target_language="English")
        self.assertGreaterEqual(len(tags), 4)
        self.assertTrue(all(t.startswith("#") for t in tags))

        cap = build_tiktok_caption(clean_t, tags)
        self.assertIn(clean_t, cap)
        self.assertIn("#piercing", cap)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "output"
            data_dir = root / "data"
            vid_dir = out_dir / "Sample Video"
            entry = save_publish_copy_pack(
                title="Wait Till Dad Sees His Restored Dream Car!",
                video_out_dir=vid_dir,
                capcut_draft_path=str(root / "Wait Till Dad Sees His Restored Dream Car!"),
                work_mode="condense",
                target_language="English",
                hashtags=["#carrestoration", "#classiccars", "#barnfind", "#dad", "#fyp"],
                data_dir=data_dir,
                output_root=out_dir,
            )
            self.assertTrue((vid_dir / "tiktok_caption.txt").is_file())
            self.assertTrue((out_dir / "DANH_SACH_COPY_TITLE_TIKTOK.txt").is_file())
            self.assertIn("#carrestoration", entry["tiktok_caption"])
            hist = load_publish_history(output_root=out_dir, data_dir=data_dir)
            self.assertEqual(hist[0]["title"], "Wait Till Dad Sees His Restored Dream Car!")

    def test_segment_has_visible_text_vetoes_burned_in_captions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_txt = Path(td) / "with_text.mp4"
            p_clean = Path(td) / "clean_bg.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            w1 = cv2.VideoWriter(str(p_txt), fourcc, 10.0, (640, 360))
            w2 = cv2.VideoWriter(str(p_clean), fourcc, 10.0, (640, 360))
            for i in range(20):
                # Smooth gradient background (clean sky/wall/hood without text)
                bg = np.zeros((360, 640, 3), dtype=np.uint8)
                bg[:, :, 0] = 60
                bg[:, :, 1] = np.linspace(40, 120, 640, dtype=np.uint8)
                bg[:, :, 2] = 85
                w2.write(bg)

                frm_txt = bg.copy()
                cv2.putText(frm_txt, "CHEVROLET MIKE", (150, 300), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(frm_txt, "CHEVROLET MIKE", (150, 300), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
                w1.write(frm_txt)
            w1.release()
            w2.release()

            BeatLockedEditor._text_detect_cache.clear()
            self.assertTrue(BeatLockedEditor.segment_has_visible_text(str(p_txt), 0.0, 2.0))
            self.assertFalse(BeatLockedEditor.segment_has_visible_text(str(p_clean), 0.0, 2.0))

    def test_chronological_body_sanitizer_eliminates_backward_reloops(self) -> None:
        shot_start_map = {
            "S019": 20.0,
            "S029": 40.0,
            "S043": 60.0,
            "S089": 110.0,
            "S134": 165.0,
            "S148": 190.0,
            "S150": 198.0,
        }
        beats = [
            {"beat_id": 1, "role": "hook", "shot_ids": ["S134"], "narration": "Hook flash-forward"},
            {"beat_id": 2, "role": "setup", "shot_ids": ["S019"], "narration": "Peel stencil"},
            {"beat_id": 3, "role": "escalation", "shot_ids": ["S029"], "narration": "First black lines"},
            {"beat_id": 4, "role": "escalation", "shot_ids": ["S089"], "narration": "Dark hair shading"},
            {"beat_id": 5, "role": "climax", "shot_ids": ["S148"], "narration": "Wiped clean near end"},
            # Simulated Video #2 bug: jumping backwards from 190s (96%) back to S043 (60s) & S029 (40s)!
            {"beat_id": 6, "role": "escalation", "shot_ids": ["S043"], "narration": "Redundant backward loop 1"},
            {"beat_id": 7, "role": "escalation", "shot_ids": ["S029"], "narration": "Redundant backward loop 2"},
            {"beat_id": 8, "role": "payoff", "shot_ids": ["S043"], "narration": "Final payoff"},
        ]
        cleaned = AdaptiveStorytellerAI._sanitize_chronological_body_beats(beats, shot_start_map, src_dur=200.0)
        # Hook preserved at index 0; redundant backward escalation loops 6 & 7 dropped; body strictly non-decreasing!
        self.assertEqual(cleaned[0]["shot_ids"], ["S134"])
        body_starts = [min(shot_start_map[s] for s in b["shot_ids"]) for b in cleaned[1:]]
        self.assertEqual(body_starts, sorted(body_starts))
        self.assertEqual(len(cleaned), 6)

    def test_youtube_signoff_outro_snipper_removes_mid_tail_thanks_for_watching(self) -> None:
        atoms = [
            {"index": 1, "kind": "speech", "source_id": "V1", "start": 250.0, "end": 262.0, "safe_in": 250.0, "safe_out": 262.0, "text": "This is another pace truck, look at that."},
            {"index": 2, "kind": "speech", "source_id": "V1", "start": 262.5, "end": 266.8, "safe_in": 262.4, "safe_out": 266.9, "text": "Thanks for watching, and I'll see you in the next video."},
            {"index": 3, "kind": "speech", "source_id": "V1", "start": 267.2, "end": 282.0, "safe_in": 267.1, "safe_out": 282.0, "text": "The Godfather himself. That's the man, the myth, the legend."},
        ]
        segs = [{"source_id": "V1", "src_start": 250.0, "src_end": 282.0, "start_idx": 1, "end_idx": 3}]
        out = trim_tail_episode_preview(segs, atoms, duration_sec=300.0)
        self.assertEqual(len(out), 2)
        self.assertLessEqual(out[0]["src_end"], 262.4)
        self.assertGreaterEqual(out[1]["src_start"], 267.0)

    def test_compilation_filter_strips_lectures_and_graphic_needle_hooks(self) -> None:
        groups = [
            {"group_id": 1, "shot_ids": ["V1_S01"], "description": "Extreme close-up of hollow cannula needle piercing skin"},
            {"group_id": 2, "shot_ids": ["V2_S02"], "description": "Client squeezing best friend's hand and laughing on bed"},
            {"group_id": 3, "shot_ids": ["V3_S03"], "description": "Smiling reaction in tall mirror"},
            {"group_id": 4, "shot_ids": ["V4_S04"], "description": "Group holding colorful popsicles celebrating"},
            {"group_id": 5, "shot_ids": ["V5_S05"], "description": "Surprised wide-eyed reaction after nose stud"},
            {"group_id": 6, "shot_ids": ["V6_S06"], "description": "Presenter talking-head discussing aftercare healing instructions"},
            {"group_id": 7, "shot_ids": ["V7_S07"], "description": "Silver YouTube award beside decorated cakes for 107K followers"},
        ]
        kept_g, safe_hooks = filter_compilation_groups_and_hooks(groups, best_hook_shot_ids=["V1_S01", "V6_S06", "V2_S02"])
        kept_ids = {g["group_id"] for g in kept_g}
        self.assertNotIn(6, kept_ids)
        self.assertNotIn(7, kept_ids)
        self.assertEqual(safe_hooks, ["V2_S02"])

    def test_studio_gui_redesign_copy_cards_stepper_and_preset_sync(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        import app_gui
        from core.config_manager import DEFAULT_CONFIG

        app = QApplication.instance() or QApplication([])
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg.update(ai_backend="agy", agy_preferred_model="auto:hydrogen", last_input_links="")

        def save_config(value):
            cfg.clear()
            cfg.update(copy.deepcopy(value))

        with tempfile.TemporaryDirectory() as state_dir, \
             patch.object(app_gui, "DATA_DIR", Path(state_dir)), \
             patch.object(app_gui, "load_config", lambda: copy.deepcopy(cfg)), \
             patch.object(app_gui, "save_config", save_config), \
             patch.object(app_gui, "list_capcut_voices", return_value=[]), \
             patch.object(AntigravityProcessor, "executable", return_value="fake-agy.exe"), \
             patch.object(AntigravityProcessor, "discover_available_models", return_value=AntigravityProcessor.DEFAULT_KNOWN_MODELS), \
             patch.object(AntigravityProcessor, "_cached_models", AntigravityProcessor.DEFAULT_KNOWN_MODELS), \
             patch.object(app_gui.ReviewVideoApp, "_sync_api_pool_from_sheet", lambda *a, **kw: None), \
             patch.object(app_gui.ReviewVideoApp, "_run_cloud_sync", lambda *a, **kw: None), \
             patch.object(app_gui.ReviewVideoApp, "_check_github_update", lambda *a, **kw: None), \
             patch.object(app_gui.ReviewVideoApp, "_start_avatar_batch", lambda *a, **kw: None), \
             patch.object(app_gui.ReviewVideoApp, "_refresh_disk_usage", lambda *a, **kw: None), \
             patch.object(app_gui.ReviewVideoApp, "_save_workspace_splitters", lambda *a, **kw: None), \
             patch("requests.sessions.Session.request", side_effect=AssertionError("network disabled")), \
             patch.object(app_gui.ReviewVideoApp, "_refresh_agy_quota", lambda *a, **kw: None):
            win = app_gui.ReviewVideoApp()
            try:
                # 1) Link counter badge updates dynamically for 0 / 1 / 2+ links
                win.src_input.setPlainText("")
                win.resize(1380, 860)
                app.processEvents()
                self.assertIn(win.lbl_link_counter.text(), ("Chưa dán link", "0 link"))

                win.src_input.setPlainText("https://www.tiktok.com/@a/video/1")
                app.processEvents()
                self.assertIn("1 link", win.lbl_link_counter.text())

                win.src_input.setPlainText("https://www.tiktok.com/@a/video/1\nhttps://www.tiktok.com/@a/video/2")
                app.processEvents()
                self.assertIn("2 link", win.lbl_link_counter.text())

                # 2) Preset chip highlight syncs with spinbox value
                win.spn_pct.setValue(40)
                app.processEvents()
                active_pcts = [getattr(b, "_pct_val", -1) for b in win._pct_preset_btns if b.property("active") == "true"]
                self.assertEqual(active_pcts, [40])

                # 3) AGY model selector dynamically updates both TopStatusStrip and Sidebar StudioStatusCard
                idx_carbon = win.cmb_agy_model.findData("auto:carbon")
                self.assertGreaterEqual(idx_carbon, 0)
                win.cmb_agy_model.setCurrentIndex(idx_carbon)
                app.processEvents()
                self.assertIn("Carbon", win.lbl_active_cfg.text())
                self.assertIn("Carbon", win.lbl_sb_agy.text())

                # 4) 5-stage pipeline stepper advances cleanly on log milestones
                win._advance_stepper_from_text("22:07:58 [ShotIndexer] Đang tách 100% cảnh thô nguyên tử")
                self.assertEqual(win._step_pills[0].property("stepState"), "done")
                self.assertEqual(win._step_pills[1].property("stepState"), "active")
                win._advance_stepper_from_text("✅ HOÀN TẤT: demo.mp4")
                self.assertTrue(all(p.property("stepState") == "done" for p in win._step_pills))

                # 5) Unified Render Queue ONLY shows items in win.queue (0 old history clutter!),
                #    renders compact 'Copy Title' & 'Title+#Tag' buttons on done jobs, and supports 1-click Select-All Delete!
                with tempfile.TemporaryDirectory() as q_td:
                    from core.batch_queue import JobQueue

                    win.queue = JobQueue(str(Path(q_td) / "test_q.json"))
                    win._refresh_queue_table()
                    app.processEvents()
                    self.assertEqual(len(win._q_copy_ttl_btns), 0)
                    self.assertEqual(win.lbl_queue_count.text(), "0 mục")

                    j_done = win.queue.add({
                        "source": "https://www.tiktok.com/@demo/video/111",
                        "status": "done",
                        "result_title": "Why Did Everyone Freeze When the Garage Door Opened?",
                        "result_hashtags": ["#carrestoration", "#barnfind", "#fyp"],
                        "result_caption": "Why Did Everyone Freeze When the Garage Door Opened? #carrestoration #barnfind #fyp",
                        "config_snapshot": {"work_mode": "condense", "duration_percent": 30},
                    })
                    j_pend = win.queue.add({
                        "source": "https://www.tiktok.com/@demo/video/222",
                        "status": "pending",
                        "config_snapshot": {"work_mode": "review", "duration_percent": 25},
                    })
                    win._refresh_queue_table()
                    app.processEvents()
                    self.assertEqual(win.lbl_queue_count.text(), "2 mục")
                    self.assertIn(j_done["id"], win._q_copy_ttl_btns)
                    self.assertIn(j_done["id"], win._q_copy_tag_btns)
                    self.assertNotIn(j_pend["id"], win._q_copy_ttl_btns)

                    # Copy Title ONLY (no hashtags)
                    win._copy_queue_job_text(j_done["id"], with_hashtags=False)
                    app.processEvents()
                    self.assertEqual(app.clipboard().text(), "Why Did Everyone Freeze When the Garage Door Opened?")
                    self.assertEqual(win._q_copy_ttl_btns[j_done["id"]].text(), "✓ Title")

                    # Copy Title + #Hashtags
                    win._copy_queue_job_text(j_done["id"], with_hashtags=True)
                    app.processEvents()
                    self.assertIn("#carrestoration", app.clipboard().text())
                    self.assertEqual(win._q_copy_tag_btns[j_done["id"]].text(), "✓ Title+#Tag")

                    # Double-click handler opens clean original URL (both single link and '[Gộp N video]' link!)
                    j_multi = win.queue.add({
                        "source": "[Gộp 3 video] https://www.youtube.com/watch?v=abc123XYZ",
                        "sources": ["https://www.youtube.com/watch?v=abc123XYZ", "https://www.youtube.com/watch?v=def456"],
                        "status": "pending",
                    })
                    opened_urls: list[str] = []
                    with patch.object(app_gui.QDesktopServices, "openUrl", side_effect=lambda qurl: (opened_urls.append(qurl.toString()), True)[1]):
                        win._open_job_original_source(j_done["id"])
                        win._open_job_original_source(j_multi["id"])
                    self.assertEqual(
                        opened_urls,
                        ["https://www.tiktok.com/@demo/video/111", "https://www.youtube.com/watch?v=abc123XYZ"],
                    )

                    # Select All -> 1-click Delete wipes all items and clears copy buttons completely!
                    win.chk_q_all.setChecked(True)
                    app.processEvents()
                    self.assertIn("3", win.btn_del_q.text())
                    win._remove_selected_queue()
                    app.processEvents()
                    self.assertEqual(len(win.queue.snapshot()), 0)
                    self.assertEqual(win.lbl_queue_count.text(), "0 mục")
                    self.assertEqual(len(win._q_copy_ttl_btns), 0)

                # 6) AgentRouter API keys are masked by default and toggleable safely
                win._ar_keys_raw = ["sk-test1234567890abcdefXYZ9"]
                win._ar_keys_revealed = False
                win._render_ar_keys_box()
                self.assertIn("••••", win.edt_ar_keys.toPlainText())
                self.assertNotIn("1234567890abcdef", win.edt_ar_keys.toPlainText())
                self.assertTrue(win.edt_ar_keys.isReadOnly())

                # 7) Compact responsive breakpoint shortens headers & stepper cleanly at 1120x700
                win.resize(1120, 700)
                win._sync_responsive_compact_labels()
                app.processEvents()
                self.assertEqual(win.lbl_src_hdr.text(), "Nguồn Video")
                self.assertEqual(win._step_pills[0].text(), "1. Tải")
            finally:
                win.src_input.setPlainText("")
                win.close()

    def test_live_auto_drain_worker_picks_up_jobs_added_mid_run(self) -> None:
        """Adding new jobs to JobQueue while PipelineWorker is already running MUST auto-render them without restarting!"""
        import threading
        import app_gui
        from core.batch_queue import JobQueue

        with tempfile.TemporaryDirectory() as td:
            q = JobQueue(str(Path(td) / "live_q.json"))
            j1 = q.add({"source": "vid_1.mp4", "config_snapshot": {"work_mode": "review"}})
            rendered_order: list[str] = []
            first_started = threading.Event()
            allow_first_finish = threading.Event()

            class _FakePipeline:
                def __init__(self, ai_backend: str = "agy"):
                    pass

                def run_full(self, source: str, **kwargs):
                    rendered_order.append(source)
                    if source == "vid_1.mp4":
                        first_started.set()
                        allow_first_finish.wait(timeout=3.0)
                    return {
                        "output_mp4": f"/tmp/{source}",
                        "title": f"Title for {source}",
                        "hashtags": ["#test", "#fyp"],
                        "tiktok_caption": f"Title for {source} #test #fyp",
                        "country_locale": "en-US",
                        "voice_id": "Jessie",
                    }

            with patch.object(app_gui, "ReviewPipeline", _FakePipeline), \
                 patch("review_engine.ai_preflight.preflight_ai_route_for_job", lambda *a, **k: None):
                worker = app_gui.PipelineWorker(jobs=[], queue_obj=q)
                worker.start()
                self.assertTrue(first_started.wait(timeout=3.0))
                # While vid_1.mp4 is actively rendering, user adds vid_2.mp4 & vid_3.mp4 to queue!
                j2 = q.add({"source": "vid_2.mp4", "config_snapshot": {"work_mode": "review"}})
                j3 = q.add({"source": "vid_3.mp4", "config_snapshot": {"work_mode": "review"}})
                allow_first_finish.set()
                self.assertTrue(worker.wait(5000))

            self.assertEqual(rendered_order, ["vid_1.mp4", "vid_2.mp4", "vid_3.mp4"])
            snap_by_id = {j["id"]: j for j in q.snapshot()}
            self.assertEqual(snap_by_id[j1["id"]]["status"], "done")
            self.assertEqual(snap_by_id[j2["id"]]["status"], "done")
            self.assertEqual(snap_by_id[j3["id"]]["status"], "done")
            self.assertEqual(snap_by_id[j3["id"]]["result_title"], "Title for vid_3.mp4")


class PartSplitterAndCapCutMarkerTests(unittest.TestCase):
    def test_plan_capcut_part_markers_ai_and_fallback(self):
        from review_engine.part_splitter import plan_capcut_part_markers

        # 6 segments * 48s raw = 288s raw -> at playback_speed=1.2x => 240s timeline (40s/seg)
        manifest = [
            {"index": i, "duration_sec": 48.0, "text": f"Segment {i} dramatic reveal"}
            for i in range(6)
        ]

        class _FakeLLM:
            def ask_json(self, sys_p: str, usr_p: str, **kwargs):
                return {
                    "parts": [
                        {
                            "part_index": 1,
                            "start_block_idx": 0,
                            "hook_question": "Chuyện gì sắp xảy ra?",
                            "hook_opening": "Cận cảnh khoảnh khắc bất ngờ ngay giây đầu",
                            "main_content": "Diễn biến mở màn và manh mối đầu tiên.",
                        },
                        {
                            "part_index": 2,
                            "start_block_idx": 2,
                            "hook_question": "Ai là kẻ đứng sau?",
                            "hook_opening": "Lời thú nhận gây sốc giữa phòng",
                            "main_content": "Cú lật bất ngờ đẩy mâu thuẫn lên đỉnh điểm.",
                        },
                        {
                            "part_index": 3,
                            "start_block_idx": 4,
                            "hook_question": "Liệu họ có thoát được không?",
                            "hook_opening": "Cánh cửa bất ngờ khóa chặt ngay trước mắt",
                            "main_content": "Màn giải quyết cuối cùng và cái kết.",
                        },
                    ]
                }

        with tempfile.TemporaryDirectory() as td:
            # Test AI path with playback_speed = 1.2 (each 12s segment -> 10.0s on timeline)
            markers = plan_capcut_part_markers(
                llm=_FakeLLM(),
                job_dir=Path(td),
                segment_manifest=manifest,
                num_parts=3,
                playback_speed=1.2,
                target_language="Vietnamese",
                video_title="Demo",
            )
            self.assertEqual(len(markers), 3)
            self.assertAlmostEqual(markers[0]["start"], 0.0, places=2)
            self.assertAlmostEqual(markers[0]["end"], 80.0, places=2)
            self.assertAlmostEqual(markers[1]["start"], 80.0, places=2)
            self.assertAlmostEqual(markers[1]["end"], 160.0, places=2)
            self.assertAlmostEqual(markers[2]["start"], 160.0, places=2)
            self.assertAlmostEqual(markers[2]["end"], 240.0, places=2)
            for m in markers:
                self.assertGreaterEqual(m["end"] - m["start"], 70.0)
            self.assertEqual(markers[0]["label"], "Chuyện gì sắp xảy ra? - Part 1")
            self.assertEqual(markers[1]["label"], "Ai là kẻ đứng sau? - Part 2")
            self.assertIn("?", markers[1]["label"])
            self.assertIn("?", markers[2]["label"])
            plan_txt = (Path(td) / "part_plan.txt").read_text(encoding="utf-8")
            self.assertIn("Đoạn 1: Chuyện gì sắp xảy ra?", plan_txt)
            self.assertIn("Thời gian: 00:00 - 01:20", plan_txt)
            self.assertIn("Tóm tắt nội dung:", plan_txt)
            self.assertIn("Mở đầu ấn tượng: Cận cảnh khoảnh khắc bất ngờ ngay giây đầu - (tại 00:00)", plan_txt)
            self.assertIn("Nội dung chính: Diễn biến mở màn và manh mối đầu tiên.", plan_txt)

            # Test deterministic fallback + auto-cap parts by 70s (1m10s) speed-adjusted floor
            # 180s timeline after 1.2x speed (6 * 36s raw) requesting 4 parts -> auto-caps to 2 parts (>=70s each)
            med_manifest = [{"index": i, "duration_sec": 36.0, "text": f"Seg {i}"} for i in range(6)]
            fb_markers = plan_capcut_part_markers(
                llm=None,
                job_dir=Path(td),
                segment_manifest=med_manifest,
                num_parts=4,
                playback_speed=1.2,
                target_language="English",
            )
            self.assertEqual(len(fb_markers), 2)
            self.assertAlmostEqual(fb_markers[0]["start"], 0.0, places=2)
            self.assertAlmostEqual(fb_markers[0]["end"], fb_markers[1]["start"], places=2)
            self.assertAlmostEqual(fb_markers[1]["end"], 180.0, places=2)
            for m in fb_markers:
                self.assertGreaterEqual(m["end"] - m["start"], 70.0)
            self.assertEqual(fb_markers[0]["label"], "Part 1")
            self.assertEqual(fb_markers[1]["label"], "Part 2")

            # Short timeline (< 140s = 2 * 70s after speed) MUST NOT split into stub parts
            short_manifest = [{"index": i, "duration_sec": 24.0, "text": f"Short {i}"} for i in range(6)]
            self.assertEqual(
                plan_capcut_part_markers(
                    llm=None,
                    job_dir=Path(td),
                    segment_manifest=short_manifest,
                    num_parts=2,
                    playback_speed=1.2,  # 144s raw / 1.2 = 120s < 140s
                ),
                [],
            )

    def test_capcut_exporter_creates_separate_part_markers_track(self):
        import json
        from review_engine.capcut_draft_exporter import export_to_capcut_draft

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            drafts_dir = td_p / "CapCutDrafts"
            drafts_dir.mkdir()
            job_dir = td_p / "job"
            job_dir.mkdir()
            fake_vid = job_dir / "seg_000.mp4"
            fake_aud = job_dir / "seg_000.wav"
            fake_vid.write_bytes(b"0" * 64)
            fake_aud.write_bytes(b"0" * 64)

            part_markers = [
                {"part_index": 1, "start": 0.0, "end": 15.0, "label": "PART 1 — Mở màn"},
                {"part_index": 2, "start": 15.0, "end": 30.0, "label": "PART 2 — Ai đứng sau?"},
            ]
            manifest = [
                {"index": 0, "video_path": str(fake_vid), "audio_path": str(fake_aud), "duration_sec": 30.0},
            ]
            draft_dir = export_to_capcut_draft(
                project_name="Test Part Markers",
                drafts_root=drafts_dir,
                segment_manifest=manifest,
                word_cues=[{"text": "Hello", "start": 0.5, "end": 1.5}],
                part_markers=part_markers,
            )
            content = json.loads((Path(draft_dir) / "draft_content.json").read_text(encoding="utf-8"))
            text_tracks = [t for t in content["tracks"] if t.get("type") == "text"]
            # Must have 2 separate text tracks: flag=1 subtitles + flag=0 Part Markers
            self.assertEqual(len(text_tracks), 2)
            part_tracks = [t for t in text_tracks if t.get("flag") == 0]
            sub_tracks = [t for t in text_tracks if t.get("flag") == 1]
            self.assertEqual(len(part_tracks), 1)
            self.assertEqual(len(sub_tracks), 1)
            self.assertEqual(len(part_tracks[0]["segments"]), 2)
            s0, s1 = part_tracks[0]["segments"]
            self.assertEqual(s0["target_timerange"]["start"], 0)
            self.assertEqual(s0["target_timerange"]["duration"], 15_000_000)
            self.assertEqual(s1["target_timerange"]["start"], 15_000_000)
            self.assertEqual(s1["target_timerange"]["duration"], 15_000_000)
            # Verify text materials contain our PART labels with type="text"
            mat_by_id = {m["id"]: m for m in content["materials"]["texts"]}
            m1 = mat_by_id[s1["material_id"]]
            self.assertEqual(m1["type"], "text")
            self.assertIn("PART 2 — Ai đứng sau?", m1["content"])

            # When split_parts == 0 (part_markers=[]), MUST still export 1 full-timeline Title text bar!
            draft_dir_0 = export_to_capcut_draft(
                project_name="What is hiding under 30 years of barn dust? (v2)",
                drafts_root=drafts_dir,
                segment_manifest=manifest,
                word_cues=[{"text": "Hello", "start": 0.5, "end": 1.5}],
                part_markers=[],
            )
            content_0 = json.loads((Path(draft_dir_0) / "draft_content.json").read_text(encoding="utf-8"))
            title_tracks = [t for t in content_0["tracks"] if t.get("type") == "text" and t.get("flag") == 0]
            self.assertEqual(len(title_tracks), 1)
            self.assertEqual(title_tracks[0]["name"], "Title")
            self.assertEqual(len(title_tracks[0]["segments"]), 1)
            ts0 = title_tracks[0]["segments"][0]
            self.assertEqual(ts0["target_timerange"]["start"], 0)
            self.assertEqual(ts0["target_timerange"]["duration"], 30_000_000)
            mat0 = {m["id"]: m for m in content_0["materials"]["texts"]}[ts0["material_id"]]
            self.assertIn("What is hiding under 30 years of barn dust?", mat0["content"])
            self.assertNotIn("(v2)", mat0["content"])

            # Microsecond seam-snap check: 14.926s / 1.2 = 12_438_333 us while marker rounds to 12.438s (12_438_000 us)
            # Exporter MUST snap PART 2 start to EXACTLY 12_438_333 us (0us diff -> 0 black frame sliver!)
            snap_manifest = [
                {"index": 0, "role": "hook_flash", "video_path": str(fake_vid), "audio_path": str(fake_aud), "duration_sec": 14.926},
                {"index": 1, "role": "core_scene", "video_path": str(fake_vid), "audio_path": str(fake_aud), "duration_sec": 11.656},
            ]
            draft_snap = export_to_capcut_draft(
                project_name="Snap Seam Test",
                drafts_root=drafts_dir,
                segment_manifest=snap_manifest,
                playback_speed=1.2,
                part_markers=[
                    {"part_index": 1, "start": 0.0, "end": 12.438, "label": "PART 1"},
                    {"part_index": 2, "start": 12.438, "end": 22.151, "label": "PART 2"},
                ],
            )
            c_snap = json.loads((Path(draft_snap) / "draft_content.json").read_text(encoding="utf-8"))
            v_segs = next(t for t in c_snap["tracks"] if t["type"] == "video")["segments"]
            p_segs = next(t for t in c_snap["tracks"] if t["type"] == "text" and t.get("flag") == 0)["segments"]
            exact_v1_start = v_segs[1]["target_timerange"]["start"]
            # Must sit on EXACT 30fps integer frame grid so CapCut playhead & Compound Clip cuts NEVER hit a black sub-frame gap!
            nearest_frame_us = int(round(round(exact_v1_start * 30.0 / 1_000_000.0) * 1_000_000.0 / 30.0))
            self.assertLessEqual(abs(exact_v1_start - nearest_frame_us), 1)
            self.assertEqual(p_segs[0]["target_timerange"]["duration"], exact_v1_start)
            self.assertEqual(p_segs[1]["target_timerange"]["start"], exact_v1_start)
            # Verify automatic Hook Flash (0.16s) + Hook Whoosh SFX (0.36s) tracks centered on the hook seam!
            flash_t = next((t for t in c_snap["tracks"] if t.get("name") == "Hook Flash"), None)
            whoosh_t = next((t for t in c_snap["tracks"] if t.get("name") == "Hook Whoosh"), None)
            self.assertIsNotNone(flash_t)
            self.assertIsNotNone(whoosh_t)
            self.assertEqual(flash_t["segments"][0]["target_timerange"]["start"], exact_v1_start - 80_000)
            self.assertEqual(whoosh_t["segments"][0]["target_timerange"]["start"], exact_v1_start - 180_000)
            self.assertTrue((Path(draft_snap) / "Resources" / "hook_flash.png").is_file())
            self.assertTrue((Path(draft_snap) / "Resources" / "sfx_hook_whoosh.wav").is_file())


if __name__ == "__main__":
    unittest.main()
