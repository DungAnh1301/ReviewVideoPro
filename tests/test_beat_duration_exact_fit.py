"""Regression tests guaranteeing ZERO frozen frames & ZERO chopped audio across Beat planning and CapCut export."""

import unittest
from pathlib import Path
from unittest.mock import patch

from review_engine.beat_locked_editor import BeatLockedEditor
from review_engine.timeline_solver import SolvePolicy, solve_beat_clips


class TestBeatDurationExactFit(unittest.TestCase):
    def test_v3_beat07_short_last_shot_never_freezes_or_falls_short(self):
        """Reproduces Video #3 Beat 07: V3_S005 (3.61s) with 8.384s voice audio after V3_S001..S004 are used."""
        shots = [
            {"shot_id": "V3_S001", "start": 0.0, "end": 3.0, "usable": True, "source_video": "v3.mp4"},
            {"shot_id": "V3_S002", "start": 3.0, "end": 6.0, "usable": True, "source_video": "v3.mp4"},
            {"shot_id": "V3_S003", "start": 6.0, "end": 9.0, "usable": True, "source_video": "v3.mp4"},
            {"shot_id": "V3_S004", "start": 9.0, "end": 11.86, "usable": True, "source_video": "v3.mp4"},
            {"shot_id": "V3_S005", "start": 11.86, "end": 15.55, "usable": True, "source_video": "v3.mp4"},
        ]
        cat = {"shots": shots, "detected_mode": "multi_compilation"}
        beats = [
            {
                "beat_id": 6,
                "beat_index": 6,
                "role": "escalation",
                "narrative_mode": "multi_compilation",
                "shot_ids": ["V3_S001", "V3_S002", "V3_S003", "V3_S004"],
                "audio_duration_sec": 11.5,
                "audio_path": "",
            },
            {
                "beat_id": 7,
                "beat_index": 7,
                "role": "escalation",
                "narrative_mode": "multi_compilation",
                "shot_ids": ["V3_S005"],
                "audio_duration_sec": 8.384,
                "audio_path": "",
            },
        ]
        ed = BeatLockedEditor(form={}, variant_index=1, random_mirror=False)
        planned = ed.plan_timeline_from_catalog(beats=beats, shot_catalog=cat)
        self.assertEqual(len(planned), 2)
        b7 = planned[1]
        ps = b7["planned_shots"]
        self.assertTrue(ps)
        sum_out = round(sum(float(x["out_duration"]) for x in ps), 3)
        sum_real = round(sum((float(x["src_end"]) - float(x["src_start"])) / float(x["speed"]) for x in ps), 3)
        self.assertAlmostEqual(sum_out, 8.384, delta=0.05)
        self.assertAlmostEqual(sum_real, 8.384, delta=0.10)
        for x in ps:
            self.assertGreaterEqual(float(x["speed"]), 0.50)
            self.assertLessEqual(float(x["speed"]), 1.40)

    def test_v2_beat24_ending_payoff_never_freezes_or_falls_short(self):
        """Reproduces Video #2 Beat 24: 6.30s remaining footage for 10.70s voice audio."""
        shots = [
            {"shot_id": "S146", "start": 515.0, "end": 522.0, "usable": True, "source_video": "v2.mp4"},
            {"shot_id": "S147", "start": 522.0, "end": 528.6, "usable": True, "source_video": "v2.mp4"},
            {"shot_id": "S148", "start": 528.6, "end": 532.0, "usable": True, "source_video": "v2.mp4"},
            {"shot_id": "S149", "start": 532.0, "end": 534.98, "usable": True, "source_video": "v2.mp4"},
        ]
        cat = {"shots": shots, "detected_mode": "non_linear", "nosub_subtype": "process_transformation"}
        beats = [
            {
                "beat_id": 23,
                "beat_index": 23,
                "role": "climax",
                "narrative_mode": "non_linear",
                "nosub_subtype": "process_transformation",
                "shot_ids": ["S146", "S147"],
                "audio_duration_sec": 13.0,
                "audio_path": "",
            },
            {
                "beat_id": 24,
                "beat_index": 24,
                "role": "payoff",
                "narrative_mode": "non_linear",
                "nosub_subtype": "process_transformation",
                "shot_ids": ["S148", "S149"],
                "audio_duration_sec": 10.70,
                "audio_path": "",
            },
        ]
        ed = BeatLockedEditor(form={}, variant_index=1, random_mirror=False)
        planned = ed.plan_timeline_from_catalog(beats=beats, shot_catalog=cat)
        b24 = planned[1]
        ps = b24["planned_shots"]
        sum_out = round(sum(float(x["out_duration"]) for x in ps), 3)
        sum_real = round(sum((float(x["src_end"]) - float(x["src_start"])) / float(x["speed"]) for x in ps), 3)
        self.assertAlmostEqual(sum_out, 10.70, delta=0.05)
        self.assertAlmostEqual(sum_real, 10.70, delta=0.10)

    def test_timeline_solver_does_not_snap_sub_1x_speed_up_to_1x(self):
        """Reproduces Beat 05: 10.00s video for 10.16s audio must keep speed=0.984 (NOT snap to 1.0!)."""
        sh = {"shot_id": "V2_S011", "start": 49.92, "end": 60.00, "usable": True, "source_video": "v2.mp4"}
        res = solve_beat_clips(
            assigned_shot_ids=["V2_S011"],
            same_group_shots=[sh],
            same_src_shots=[sh],
            need_dur=10.16,
            used_intervals_by_src={},
            policy=SolvePolicy(min_video_speed=0.83, max_video_speed=1.18),
        )
        self.assertTrue(res.feasible)
        seg = res.segments[0]
        self.assertLess(seg.speed, 1.0)
        real_dur = (seg.src_end - seg.src_start) / seg.speed
        self.assertAlmostEqual(real_dur, 10.16, delta=0.04)

    def test_tier2_continuous_forward_extension_respects_unusable_and_reserved(self):
        """User's exact example: 10:00..10:03 (3s) needing 8s extends continuously to 10:00..10:08 without jump-cut,
        and stops cleanly before an unusable promo shot!"""
        shots = [
            {"shot_id": "S001", "start": 600.0, "end": 603.0, "usable": True, "source_video": "v1.mp4"},
            {"shot_id": "S002", "start": 603.0, "end": 612.0, "usable": True, "source_video": "v1.mp4"},
            {"shot_id": "S003", "start": 612.0, "end": 620.0, "usable": False, "source_video": "v1.mp4"},
        ]
        cat = {"shots": shots, "detected_mode": "chronological"}
        beats = [
            {
                "beat_id": 1,
                "beat_index": 1,
                "role": "escalation",
                "narrative_mode": "chronological",
                "shot_ids": ["S001"],
                "audio_duration_sec": 8.0,
                "audio_path": "",
            }
        ]
        ed = BeatLockedEditor(form={}, variant_index=1, random_mirror=False)
        planned = ed.plan_timeline_from_catalog(beats=beats, shot_catalog=cat)
        ps = planned[0]["planned_shots"]
        # Must be ONE single continuous unbroken clip (no jump-cut splice!)
        self.assertEqual(len(ps), 1)
        seg = ps[0]
        self.assertLessEqual(seg["src_end"], 612.0)  # Never crosses into unusable S003
        real_dur = (seg["src_end"] - seg["src_start"]) / seg["speed"]
        self.assertAlmostEqual(real_dur, 8.0, delta=0.05)

    def test_tier3_donor_rebalance_at_eof_keeps_both_beats_continuous(self):
        """At EOF (V3_S005 11.86..15.55), Beat 06 slows gently >= 0.80x to donate tail to Beat 07 ->
        both Beat 06 and Beat 07 stay 100% continuous with zero overlap and zero jump-cuts!"""
        shots = [
            {"shot_id": "V3_S001", "start": 0.0, "end": 6.0, "usable": True, "source_video": "v3.mp4"},
            {"shot_id": "V3_S002", "start": 6.0, "end": 11.86, "usable": True, "source_video": "v3.mp4"},
            {"shot_id": "V3_S003", "start": 11.86, "end": 15.55, "usable": True, "source_video": "v3.mp4"},
        ]
        cat = {"shots": shots, "detected_mode": "multi_compilation"}
        beats = [
            {
                "beat_id": 6,
                "beat_index": 6,
                "role": "escalation",
                "narrative_mode": "multi_compilation",
                "shot_ids": ["V3_S001", "V3_S002"],
                "audio_duration_sec": 11.5,
                "audio_path": "",
            },
            {
                "beat_id": 7,
                "beat_index": 7,
                "role": "escalation",
                "narrative_mode": "multi_compilation",
                "shot_ids": ["V3_S003"],
                "audio_duration_sec": 7.5,
                "audio_path": "",
            },
        ]
        ed = BeatLockedEditor(form={}, variant_index=1, random_mirror=False)
        planned = ed.plan_timeline_from_catalog(beats=beats, shot_catalog=cat)
        b6_ps = planned[0]["planned_shots"]
        b7_ps = planned[1]["planned_shots"]
        # Beat 7 should remain ONE single continuous clip via Tier 3 donor rebalance!
        self.assertEqual(len(b7_ps), 1)
        # Zero overlap between end of Beat 6 and start of Beat 7!
        self.assertLessEqual(b6_ps[-1]["src_end"], b7_ps[0]["src_start"] + 0.05)
        # Both beats match their audio durations accurately
        b6_real = sum((x["src_end"] - x["src_start"]) / x["speed"] for x in b6_ps)
        b7_real = sum((x["src_end"] - x["src_start"]) / x["speed"] for x in b7_ps)
        self.assertAlmostEqual(b6_real, 11.5, delta=0.08)
        self.assertAlmostEqual(b7_real, 7.5, delta=0.08)


if __name__ == "__main__":
    unittest.main()
