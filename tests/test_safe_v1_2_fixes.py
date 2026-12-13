"""Unit tests for zero-risk deterministic v1.2 fixes (CapCut display dimensions, open-CapCut check, cache re-sanitizer)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from review_engine.capcut_draft_exporter import _probe_video_display_size, is_capcut_running
from review_engine.contracts import find_trailer_cliches, find_verbal_tics
from review_engine.story_comprehension_engine import SANITIZER_VERSION, StoryComprehensionEngine
from review_engine.timeline_solver import SolvePolicy, solve_beat_clips


class TestSafeV12Fixes(unittest.TestCase):
    def test_probe_video_display_size_vertical_rotation_and_sar(self):
        with tempfile.TemporaryDirectory() as td:
            fake_vid = Path(td) / "clip.mp4"
            fake_vid.write_bytes(b"00")

            # Case 1: Native vertical 1080x1920
            out_vert = json.dumps({"streams": [{"width": 1080, "height": 1920, "sample_aspect_ratio": "1:1"}]})
            with patch("review_engine.capcut_draft_exporter.subprocess.run", return_value=SimpleNamespace(stdout=out_vert)):
                self.assertEqual(_probe_video_display_size(fake_vid, 1920, 1080), (1080, 1920))

            # Case 2: 1920x1080 with -90 rotation side_data -> swaps to (1080, 1920)
            out_rot = json.dumps({
                "streams": [{
                    "width": 1920,
                    "height": 1080,
                    "side_data_list": [{"rotation": -90}],
                }]
            })
            with patch("review_engine.capcut_draft_exporter.subprocess.run", return_value=SimpleNamespace(stdout=out_rot)):
                self.assertEqual(_probe_video_display_size(fake_vid, 1920, 1080), (1080, 1920))

            # Case 3: Non-square SAR 4:3 on 1440x1080 -> (1920, 1080)
            out_sar = json.dumps({"streams": [{"width": 1440, "height": 1080, "sample_aspect_ratio": "4:3"}]})
            with patch("review_engine.capcut_draft_exporter.subprocess.run", return_value=SimpleNamespace(stdout=out_sar)):
                self.assertEqual(_probe_video_display_size(fake_vid, 1280, 720), (1920, 1080))

    def test_is_capcut_running_readonly_detection(self):
        with patch("review_engine.capcut_draft_exporter.os.name", "nt"):
            with patch(
                "review_engine.capcut_draft_exporter.subprocess.run",
                return_value=SimpleNamespace(stdout="CapCut.exe                   14280 Console                    1    412,300 K\n"),
            ):
                self.assertTrue(is_capcut_running())

            with patch(
                "review_engine.capcut_draft_exporter.subprocess.run",
                return_value=SimpleNamespace(stdout="INFO: No tasks are running which match the specified criteria.\n"),
            ):
                self.assertFalse(is_capcut_running())

    def test_stale_cache_resanitized_without_llm_and_idempotent(self):
        """Old cache without sanitizer_version strips newly banned promo slates in 0 LLM calls and is idempotent."""
        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            cat = {
                "duration_sec": 30.0,
                "detected_mode": "chronological",
                "shots": [
                    {"shot_id": "S001", "start": 0.0, "end": 10.0, "duration": 10.0, "usable": True},
                    {"shot_id": "S002", "start": 10.0, "end": 13.0, "duration": 3.0, "usable": True},
                    {"shot_id": "S003", "start": 13.0, "end": 25.0, "duration": 12.0, "usable": True},
                ],
            }
            from review_engine.story_comprehension_engine import _transcript_fingerprint

            fp = _transcript_fingerprint([], "Demo")
            stale_cache = {
                "schema_version": 3,
                # No sanitizer_version! Simulates v1.1.0 stale cache
                "language": "en",
                "mode_override": "auto",
                "transcript_fingerprint": fp,
                "duration_sec": 30.0,
                "narrative_mode": "chronological",
                "content_profile": {
                    "narrative_mode": "chronological",
                    "best_hook_shot_ids": ["S002", "S003"],
                    "unusable_shot_ids": [],
                },
                "story_bible": {},
                "shot_groups": [
                    {
                        "group_id": 1,
                        "shot_ids": ["S001"],
                        "visual_summary": "Crew approaches front porch",
                        "story_meaning": "Arrival",
                        "visual_role": "action_peak",
                        "visual_appeal": 8,
                        "intensity": 7,
                    },
                    {
                        "group_id": 2,
                        "shot_ids": ["S002"],
                        "visual_summary": "Text slate: DUE TO GRAPHIC CONTENT WATCH THIS PART AT bountyhunterd.com",
                        "story_meaning": "Website promo card",
                        "visual_role": "broll",
                        "visual_appeal": 5,
                        "intensity": 5,
                    },
                    {
                        "group_id": 3,
                        "shot_ids": ["S003"],
                        "visual_summary": "Argument beside car",
                        "story_meaning": "Confrontation",
                        "visual_role": "action_peak",
                        "visual_appeal": 9,
                        "intensity": 9,
                    },
                ],
            }
            (job_dir / "comprehension_v3_en.json").write_text(json.dumps(stale_cache), encoding="utf-8")

            mock_llm = MagicMock()
            eng = StoryComprehensionEngine(llm=mock_llm)
            res1 = eng.analyze(
                shot_catalog=cat,
                srt_path=None,
                video_duration_sec=30.0,
                job_dir=job_dir,
                source_title="Demo",
                language="en",
            )
            # Zero LLM calls on cache hit!
            mock_llm.ask_json.assert_not_called()
            self.assertEqual(res1["sanitizer_version"], SANITIZER_VERSION)
            # S002 promo card must be stripped & moved into unusable_shot_ids and removed from best_hook_shot_ids!
            self.assertIn("S002", res1["content_profile"]["unusable_shot_ids"])
            self.assertNotIn("S002", res1["content_profile"]["best_hook_shot_ids"])
            self.assertEqual([g["shot_ids"] for g in res1["shot_groups"]], [["S001"], ["S003"]])

            # Idempotency check: sanitizing again yields identical groups & unusable_shot_ids
            res2 = StoryComprehensionEngine._sanitize(res1, cat, "chronological")
            self.assertEqual(res2["shot_groups"], res1["shot_groups"])
            self.assertEqual(res2["content_profile"]["unusable_shot_ids"], res1["content_profile"]["unusable_shot_ids"])

    def test_b1_solver_priority_1_5_continuous_forward_across_adjacent_src_shots(self):
        """Solver directly extends 600..603 into adjacent usable S002 (603..612) as ONE unbroken clip!"""
        s1 = {"shot_id": "S001", "start": 600.0, "end": 603.0, "usable": True, "source_video": "v1.mp4"}
        s2 = {"shot_id": "S002", "start": 603.0, "end": 612.0, "usable": True, "source_video": "v1.mp4"}
        res = solve_beat_clips(
            assigned_shot_ids=["S001"],
            same_group_shots=[s1],        # Only S001 was in shot_group
            same_src_shots=[s1, s2],      # S002 is immediately contiguous in same source
            need_dur=8.0,
            used_intervals_by_src={},
            policy=SolvePolicy(min_video_speed=0.80, max_video_speed=1.20),
        )
        self.assertTrue(res.feasible)
        self.assertEqual(len(res.segments), 1)
        seg = res.segments[0]
        self.assertEqual(seg.match_level, "exact")
        self.assertAlmostEqual((seg.src_end - seg.src_start) / seg.speed, 8.0, delta=0.05)

    def test_b2_anti_trailer_and_verbal_tic_detectors(self):
        """Catches 'Coming up:', 'is only the trailer', 'apparently' >1x, and repetitive office/mode metaphors."""
        self.assertTrue(find_trailer_cliches("Coming up: they wanted answers."))
        self.assertTrue(find_trailer_cliches("That standing squeeze is only the trailer."))
        self.assertTrue(find_trailer_cliches("To explain that reaction, we need to rewind a little."))

        beats = [
            {"beat_id": 1, "narration": "Her face is running on economy mode."},
            {"beat_id": 2, "narration": "She stays on airplane mode, apparently saving battery."},
            {"beat_id": 3, "narration": "She apparently saved the whole expression budget."},
            {"beat_id": 4, "narration": "Who is running the drama department?"},
        ]
        issues = find_verbal_tics(beats)
        types = {x["type"] for x in issues}
        self.assertIn("overused_tic", types)
        self.assertIn("repetitive_office_metaphor", types)

    def test_b3_peak_zone_window_slicing(self):
        """Long 20s shot [0..20] for a 6s beat slices front for 'early', center for 'middle', tail for 'late'."""
        for pz, exp_lo, exp_hi in [("early", 0.0, 6.5), ("middle", 6.5, 13.5), ("late", 13.5, 20.0)]:
            sh = {"shot_id": "S010", "start": 0.0, "end": 20.0, "usable": True, "source_video": "v.mp4", "peak_zone": pz}
            res = solve_beat_clips(
                assigned_shot_ids=["S010"],
                same_group_shots=[sh],
                same_src_shots=[sh],
                need_dur=6.0,
                used_intervals_by_src={},
            )
            self.assertTrue(res.feasible)
            seg = res.segments[0]
            mid = (seg.src_start + seg.src_end) * 0.5
            self.assertGreaterEqual(mid, exp_lo)
            self.assertLessEqual(mid, exp_hi)


if __name__ == "__main__":
    unittest.main()
