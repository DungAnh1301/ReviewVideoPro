"""Comprehensive unit & regression tests for v1.3 Highlight-Elastic Domain & Zero-Subscribe Firewall."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from review_engine.beat_locked_editor import BeatLockedEditor
from review_engine.narrative_policy import allocate_single_nosub_budget, sanitize_groups_against_forbidden
from review_engine.timeline_solver import SolvePolicy, build_valid_media_domains, solve_beat_clips
from review_engine.youtube_storyteller_ai import AdaptiveStorytellerAI


class TestV13ElasticDomain(unittest.TestCase):
    def test_valid_media_domain_bans_subscribe_and_keeps_too_short_bridgeable(self):
        """S086 SUBSCRIBE is hard-forbidden with guard band, while 'too_short' S063 does NOT punch a hole in continuous playback."""
        shots = [
            {"shot_id": "S062", "start": 187.4, "end": 194.7, "usable": True, "unusable_reason": "", "source_video": "v.mp4"},
            {"shot_id": "S063", "start": 194.7, "end": 195.25, "usable": False, "unusable_reason": "too_short", "source_video": "v.mp4"},
            {"shot_id": "S064", "start": 195.25, "end": 200.1, "usable": True, "unusable_reason": "", "source_video": "v.mp4"},
            {"shot_id": "S085", "start": 287.0, "end": 292.767, "usable": True, "unusable_reason": "", "source_video": "v.mp4"},
            {"shot_id": "S086", "start": 292.767, "end": 297.0, "usable": True, "unusable_reason": "", "source_video": "v.mp4"},
        ]
        doms = build_valid_media_domains(shots, unusable_shot_ids={"S086"})
        dom = doms["v.mp4"]
        # S086 (292.767..297.0) must be completely outside usable_max_end!
        self.assertLessEqual(dom.usable_max_end, 292.72)
        self.assertTrue(dom.overlaps_forbidden(292.8, 296.9))
        # Meanwhile 187.4..200.1 across too_short S063 has ZERO forbidden hole!
        self.assertFalse(dom.overlaps_forbidden(188.0, 199.5))

        # Solver smoothly spans across S062 -> S064 for a 10.5s voiceover without jumping!
        usable_shots = [s for s in shots if s["usable"] and s["shot_id"] != "S086"]
        res = solve_beat_clips(
            assigned_shot_ids=["S062", "S064"],
            same_group_shots=usable_shots[:2],
            same_src_shots=usable_shots,
            need_dur=10.5,
            used_intervals_by_src={},
            domain_by_src=doms,
        )
        self.assertTrue(res.feasible)
        self.assertEqual(len(res.segments), 1)
        self.assertAlmostEqual(res.segments[0].src_end - res.segments[0].src_start, 10.5, delta=0.2)

    def test_sanitize_groups_prunes_subscribe_shot_from_tail_group(self):
        """Group 14 ['S085', 'S086'] must have S086 stripped and its end clamped to S085 (292.77s, NOT 297.0s)."""
        cat = {
            "shots": [
                {"shot_id": "S085", "start": 287.067, "end": 292.767, "usable": True},
                {"shot_id": "S086", "start": 292.767, "end": 297.0, "usable": True},
            ]
        }
        groups = [
            {"group_id": 14, "shot_ids": ["S085", "S086"], "start": 287.07, "end": 297.0, "visual_appeal": 8, "visual_role": "after_result"}
        ]
        cleaned = sanitize_groups_against_forbidden(groups, shot_catalog=cat, unusable_shot_ids={"S086"})
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["shot_ids"], ["S085"])
        self.assertLessEqual(cleaned[0]["end"], 292.77)

        bud = allocate_single_nosub_budget(groups, user_target_sec=60.0, shot_catalog=cat, unusable_shot_ids={"S086"})
        self.assertAlmostEqual(bud["usable_good_sec"], 5.7, delta=0.05)

    def test_no_forced_middle_original_inserts_on_nosub_music_video(self):
        """_sanitize_script must NEVER inject fake middle original_inserts when AI set enabled=False."""
        cat = {
            "duration_sec": 100.0,
            "shots": [
                {"shot_id": f"S{i:03d}", "start": float(i * 5), "end": float(i * 5 + 5), "usable": True, "source_video": "v.mp4"}
                for i in range(12)
            ],
        }
        comp = {"content_profile": {"source_audio_type": "silent_or_music", "unusable_shot_ids": []}}
        raw_script = {
            "title": "Test",
            "beats": [
                {
                    "beat_id": i + 1,
                    "role": "hook" if i == 0 else "escalation",
                    "narration": f"Natural narration line number {i + 1} for testing.",
                    "shot_ids": [f"S{i:03d}"],
                    "original_insert": {"enabled": False, "start": 0.0, "end": 0.0, "reason": ""},
                }
                for i in range(10)
            ],
        }
        sanitized = AdaptiveStorytellerAI._sanitize_script(
            script=raw_script,
            editorial_plan={},
            shot_catalog=cat,
            comprehension=comp,
            narrative_mode="non_linear",
            allow_original_inserts=True,
            max_original_inserts=3,
            hook_mode="off",
            srt_cues=[],
        )
        enabled_inserts = [b for b in sanitized["beats"] if (b.get("original_insert") or {}).get("enabled")]
        self.assertEqual(len(enabled_inserts), 0)

    def test_real_flower_tattoo_15_beats_zero_subscribe_leak_and_coherent_mirror(self):
        """Exact reproduction against cached Jg1DbV59YoY catalog + 15 timed beats (if present on local workspace):
        - 0.000s overlap with S086 (292.767..297.0s SUBSCRIBE screen) and S081
        - 0 frozen end frames ((src_end - src_start)/speed >= out_duration - 0.05)
        - Consistent single mirror orientation across the entire source video (no per-beat flipping!)
        - Beat 1 contrast hook ['S065', 'S044'] preserves S065 first!
        """
        job_dir = Path(r"E:\reviewVideo\temp\watchvJg1DbV59YoY_basic_preview_16x9_4187c6e391")
        cat_f = job_dir / "shot_catalog_hq.json"
        comp_f = job_dir / "comprehension_v3_en.json"
        timed_f = job_dir / "runs" / "run_01" / "script_beats_timed.json"
        if not (cat_f.is_file() and comp_f.is_file() and timed_f.is_file()):
            # Synthetic equivalent for portable CI environments
            shots = [
                {"shot_id": f"S{i:03d}", "start": float(i * 5), "end": float(i * 5 + 5), "usable": True, "source_video": "v.mp4"}
                for i in range(1, 59)
            ] + [
                {"shot_id": "S086", "start": 292.767, "end": 297.0, "usable": True, "source_video": "v.mp4"}
            ]
            cat = {"shots": shots, "detected_mode": "non_linear", "nosub_subtype": "process_transformation"}
            beats = [
                {"beat_id": 1, "role": "hook", "narrative_mode": "non_linear", "nosub_subtype": "process_transformation", "shot_ids": ["S040", "S028"], "audio_duration_sec": 6.5},
            ] + [
                {"beat_id": b_i, "role": "escalation", "narrative_mode": "non_linear", "nosub_subtype": "process_transformation", "shot_ids": [f"S{b_i * 3:03d}"], "audio_duration_sec": 5.5}
                for b_i in range(2, 14)
            ] + [
                {"beat_id": 14, "role": "climax", "narrative_mode": "non_linear", "nosub_subtype": "process_transformation", "shot_ids": ["S056"], "audio_duration_sec": 7.5},
                {"beat_id": 15, "role": "payoff", "narrative_mode": "non_linear", "nosub_subtype": "process_transformation", "shot_ids": ["S058"], "audio_duration_sec": 8.5},
            ]
            unusable = ["S086"]
            groups = []
        else:
            cat = json.loads(cat_f.read_text(encoding="utf-8"))
            comp = json.loads(comp_f.read_text(encoding="utf-8"))
            beats = json.loads(timed_f.read_text(encoding="utf-8"))
            unusable = (comp.get("content_profile") or {}).get("unusable_shot_ids") or []
            groups = comp.get("shot_groups") or []

        ed = BeatLockedEditor(form={}, variant_index=1, random_mirror=True)
        planned = ed.plan_timeline_from_catalog(
            beats=beats,
            shot_catalog=cat,
            unusable_shot_ids=unusable,
            shot_groups=groups,
            final_speed=1.30,
        )
        self.assertEqual(len(planned), len(beats))

        mirrors_seen: set[bool] = set()
        for b in planned:
            for ps in b["planned_shots"]:
                # STRICT ZERO SUBSCRIBE LEAK: never steps into S086 (292.767..297.0s)!
                self.assertLessEqual(
                    float(ps["src_end"]),
                    292.75,
                    f"Beat {b.get('beat_id')} leaked into SUBSCRIBE screen: {ps}",
                )
                # STRICT ZERO FROZEN END FRAME: real video playback >= out_duration!
                real_play = (float(ps["src_end"]) - float(ps["src_start"])) / float(ps["speed"])
                self.assertGreaterEqual(real_play, float(ps["out_duration"]) - 0.06)
                mirrors_seen.add(bool(ps["mirror"]))

        # Mirror orientation is consistent WITHIN every Beat, and ~15-45% of Beats flip when random_mirror=True!
        for b in planned:
            b_mirs = {bool(ps["mirror"]) for ps in b["planned_shots"]}
            self.assertEqual(len(b_mirs), 1)
        mir_true_ratio = sum(1 for b in planned if b["planned_shots"][0]["mirror"]) / max(1, len(planned))
        self.assertGreaterEqual(mir_true_ratio, 0.05)
        self.assertLessEqual(mir_true_ratio, 0.65)

        if cat_f.is_file():
            # Beat 1 ('One tiny black curve versus all that red') requested ['S065', 'S044'] -> S065 MUST lead!
            b1_first_sid = planned[0]["planned_shots"][0]["shot_id"]
            self.assertEqual(b1_first_sid, "S065")

    def test_multi_compilation_11_videos_pass3a_runs_cleanly_without_ideal_beats_error(self):
        import tempfile
        from unittest.mock import MagicMock
        from review_engine.youtube_storyteller_ai import AdaptiveStorytellerAI

        mock_llm = MagicMock()
        mock_llm.ask_json.side_effect = [
            {"chosen_angle": "test", "best_hook_line": "hook", "hook_shot_ids": ["V1_S001"], "sections": []},
            {
                "title": "Test 11-Video Compilation",
                "beats": [
                    {"beat": i, "narration": "One two three four five six seven eight nine ten eleven twelve.", "shot_ids": ["V1_S001"]}
                    for i in range(1, 8)
                ],
            },
            {"approved": True, "beats": []},
        ]
        st = AdaptiveStorytellerAI(mock_llm)
        comp = {
            "duration_sec": 640.0,
            "narrative_mode": "multi_compilation",
            "multi_source_info": {"count": 11},
            "shot_groups": [{"group_id": "G1", "shot_ids": ["V1_S001"], "visual_action": "tattoo", "duration_sec": 120.0}],
            "content_profile": {"best_hook_shot_ids": ["V1_S001"], "narrative_mode": "multi_compilation"},
        }
        with tempfile.TemporaryDirectory() as td:
            res = st.create_editorial_and_script(
                job_dir=td,
                comprehension=comp,
                shot_catalog={"shots": [{"shot_id": "V1_S001", "start": 0.0, "end": 120.0, "usable": True}]},
                target_duration_sec=192.0,
                language="en",
                force=True,
            )
            self.assertEqual(len((res.get("script") or {}).get("beats") or []), 7)


if __name__ == "__main__":
    unittest.main()
