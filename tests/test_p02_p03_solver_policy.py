"""Unit & regression tests for P0-2 (`timeline_solver.py`) & P0-3 (`narrative_policy.py`)."""

from __future__ import annotations

import unittest

from review_engine.contracts import make_source_hash, parse_strict_positive_int
from review_engine.narrative_policy import (
    assign_compilation_micro_angles,
    check_chronological_causality,
    check_repeated_beats,
    get_narrative_policy,
)
from review_engine.timeline_solver import SolvePolicy, build_contiguous_spans, solve_beat_clips


class TestTimelineSolverP02(unittest.TestCase):
    def test_contiguous_spans_never_bridge_gaps_or_sources(self):
        shots = [
            {"shot_id": "V1_S001", "start": 10.0, "end": 14.5, "source_video": r"E:\v1\source_video.mp4"},
            {"shot_id": "V1_S002", "start": 14.5, "end": 19.2, "source_video": r"E:\v1\source_video.mp4"},
            {"shot_id": "V1_S003", "start": 25.0, "end": 29.0, "source_video": r"E:\v1\source_video.mp4"},
            {"shot_id": "V2_S001", "start": 19.2, "end": 24.0, "source_video": r"E:\v2\source_video.mp4"},
        ]
        spans = build_contiguous_spans(shots, max_gap_sec=0.15)
        self.assertEqual(len(spans), 3)
        v1_spans = [sp for sp in spans if sp.source_id == "V1"]
        self.assertEqual(len(v1_spans), 2)
        self.assertEqual(v1_spans[0].shot_ids, ("V1_S001", "V1_S002"))
        self.assertEqual(v1_spans[1].shot_ids, ("V1_S003",))

    def test_priority1_single_unbroken_clip_covering_core(self):
        shots = [
            {"shot_id": "S010", "start": 10.0, "end": 14.5, "source_video": r"E:\tattoo\source.mp4"},
            {"shot_id": "S011", "start": 14.5, "end": 19.5, "source_video": r"E:\tattoo\source.mp4"},
        ]
        res = solve_beat_clips(
            assigned_shot_ids=["S010"],
            same_group_shots=shots,
            same_src_shots=shots,
            need_dur=6.5,
            used_intervals_by_src={},
            policy=SolvePolicy(min_video_speed=0.83),
        )
        self.assertTrue(res.feasible)
        self.assertEqual(len(res.segments), 1)
        self.assertEqual(res.segments[0].match_level, "exact")
        self.assertEqual(res.segments[0].speed, 1.0)
        self.assertAlmostEqual(res.segments[0].src_end - res.segments[0].src_start, 6.5, places=1)

    def test_priority2_chains_two_separate_segments_never_bridges_gap(self):
        shots = [
            {"shot_id": "S010", "start": 10.0, "end": 14.0, "source_video": r"E:\tattoo\source.mp4"},
            {"shot_id": "S012", "start": 25.0, "end": 29.0, "source_video": r"E:\tattoo\source.mp4"},
        ]
        res = solve_beat_clips(
            assigned_shot_ids=["S010", "S012"],
            same_group_shots=shots,
            same_src_shots=shots,
            need_dur=6.5,
            used_intervals_by_src={},
            policy=SolvePolicy(min_video_speed=0.83, max_segments_per_beat=2),
        )
        self.assertTrue(res.feasible)
        self.assertEqual(len(res.segments), 2)
        # MUST be two separate ranges (NOT 10.0..29.0 spanning the 11s gap!)
        self.assertLessEqual(res.segments[0].src_end, 14.0)
        self.assertGreaterEqual(res.segments[1].src_start, 25.0)
        self.assertLess(res.segments[0].src_start, res.segments[1].src_start)

    def test_infeasible_returns_structured_shortfall_never_crosses_source(self):
        v1 = [{"shot_id": "V1_S001", "start": 0.0, "end": 3.0, "source_video": r"E:\v1\source_video.mp4"}]
        v2 = [{"shot_id": "V2_S001", "start": 0.0, "end": 20.0, "source_video": r"E:\v2\source_video.mp4"}]
        res = solve_beat_clips(
            assigned_shot_ids=["V1_S001"],
            same_group_shots=v1,
            same_src_shots=v1 + v2,
            need_dur=8.0,
            used_intervals_by_src={},
            policy=SolvePolicy(min_video_speed=0.83, allow_same_src_extension=False),
        )
        self.assertFalse(res.feasible)
        self.assertEqual(res.error_code, "INSUFFICIENT_VALID_FOOTAGE")
        self.assertGreater(res.shortfall_sec, 0.0)
        # Also verify V1 and V2 have distinct hashes despite same filename!
        self.assertNotEqual(make_source_hash(r"E:\v1\source_video.mp4"), make_source_hash(r"E:\v2\source_video.mp4"))


class TestNarrativePolicyP03(unittest.TestCase):
    def test_policies_and_unicode_int_guard(self):
        self.assertIsNone(parse_strict_positive_int("²"))
        self.assertTrue(get_narrative_policy("chronological").require_chronological_body)
        self.assertFalse(get_narrative_policy("non_linear").require_chronological_body)
        self.assertEqual(get_narrative_policy("multi_compilation").hero_source_weight, 1.5)
        angles = assign_compilation_micro_angles(11)
        self.assertEqual(len(angles), 10)
        for i in range(len(angles) - 1):
            self.assertNotEqual(angles[i], angles[i + 1])

    def test_causality_and_repetition_checks(self):
        pol = get_narrative_policy("chronological")
        planned = [
            {"beat_id": 1, "planned_shots": [{"source_id": "V1", "src_start": 880.0, "src_end": 886.0}]},
            {"beat_id": 2, "planned_shots": [{"source_id": "V1", "src_start": 120.0, "src_end": 126.0}]},
            {"beat_id": 3, "planned_shots": [{"source_id": "V1", "src_start": 90.0, "src_end": 96.0}]},  # backward!
            {
                "beat_id": 4,
                "planned_shots": [
                    {"source_id": "V1", "src_start": 140.0, "src_end": 144.0},
                    {"source_id": "V1", "src_start": 200.0, "src_end": 204.0},  # +56s future reaction!
                ],
            },
        ]
        errs = check_chronological_causality(planned, pol, hook_beat_count=1)
        self.assertTrue(any("CHRONO_BACKWARD_JUMP" in e for e in errs))
        self.assertTrue(any("REACTION_FROM_FUTURE" in e for e in errs))

        rep_beats = [
            {"beat_id": 1, "narration": "Ryan points at the table and refuses to accept the test result.", "new_info": "ryan_refuses"},
            {"beat_id": 2, "narration": "Ryan points at the table and refuses to accept the test result again.", "new_info": "ryan_refuses"},
        ]
        rep_errs = check_repeated_beats(rep_beats)
        self.assertTrue(any("REPEATED_STATE_WITHOUT_INFORMATION" in e for e in rep_errs))

    def test_straddling_span_clamped_by_min_src_start_and_covered_shots(self):
        """Sol R5 regression: span [576..610s] with min_src_start_sec=601.0 must start >= 601.0 and record covered_shot_ids."""
        shots = [
            {"shot_id": "S170", "start": 576.0, "end": 595.0, "source_video": "v1.mp4"},
            {"shot_id": "S171", "start": 595.0, "end": 603.0, "source_video": "v1.mp4"},
            {"shot_id": "S172", "start": 603.0, "end": 610.0, "source_video": "v1.mp4"},
        ]
        res = solve_beat_clips(
            assigned_shot_ids=["S170", "S171", "S172"],
            same_group_shots=shots,
            same_src_shots=shots,
            need_dur=6.0,
            used_intervals_by_src={},
            policy=SolvePolicy(),
            min_src_start_sec=601.0,
        )
        self.assertTrue(res.feasible)
        self.assertEqual(len(res.segments), 1)
        seg = res.segments[0]
        self.assertGreaterEqual(seg.src_start, 601.0)
        self.assertNotIn("S170", seg.covered_shot_ids)
        self.assertIn("S172", seg.covered_shot_ids)

    def test_fallback_branch_never_jumps_backward_past_min_src_start(self):
        """Sol R5 regression: Priority 3 fallback_same_src must NEVER select earlier footage (e.g. 344s) when min_src_start_sec=601.0."""
        early_shot = {"shot_id": "S097", "start": 344.0, "end": 355.0, "source_video": "v1.mp4"}
        tiny_late = {"shot_id": "S175", "start": 601.0, "end": 602.0, "source_video": "v1.mp4"}
        res = solve_beat_clips(
            assigned_shot_ids=["S175"],
            same_group_shots=[tiny_late],
            same_src_shots=[early_shot, tiny_late],
            need_dur=6.0,
            used_intervals_by_src={},
            policy=SolvePolicy(),
            min_src_start_sec=601.0,
        )
        self.assertFalse(res.feasible)
        self.assertEqual(res.error_code, "INSUFFICIENT_VALID_FOOTAGE")

    def test_anti_meta_guard_blocks_leakage_in_contracts_and_sanitizer(self):
        from review_engine.contracts import (
            apply_narration_patches,
            find_meta_leakage,
            freeze_visual_plan,
            strip_meta_leakage_sentences,
        )

        leaked = "He falls beside the car. After a gap in the supplied visuals, the officer steps in."
        self.assertTrue(find_meta_leakage(leaked))
        cleaned = strip_meta_leakage_sentences(leaked)
        self.assertEqual(cleaned, "He falls beside the car.")
        self.assertFalse(find_meta_leakage(cleaned))

        draft = {
            "beats": [
                {"beat_id": 1, "narration": "Initial clean narration.", "shot_ids": ["S010"], "visual_focus": "car"}
            ]
        }
        shots = [{"shot_id": "S010", "start": 10.0, "end": 16.0, "source_video": "v1.mp4", "usable": True}]
        frozen = freeze_visual_plan(draft, {}, {"shots": shots}, "chronological")
        _, applied, errs = apply_narration_patches(
            draft,
            frozen,
            [{"beat_id": 1, "narration": "The paper is on the table, but the subtitles we have do not say why."}],
        )
        self.assertEqual(applied, 0)
        self.assertTrue(any("META_LEAKAGE_DETECTED" in e for e in errs))

    def test_dialogue_snippets_dedup_and_chunking(self):
        from review_engine.story_comprehension_engine import _chunk_transcript_cues, extract_dialogue_snippets

        cues = [
            {"start": 510.0, "end": 512.0, "text": "You cannot leave this clamp on my car."},
            {"start": 512.0, "end": 514.0, "text": "You cannot leave this clamp on my car."},
            {"start": 514.1, "end": 517.0, "text": "Pay the seventy five dollar release fee first."},
            {"start": 540.0, "end": 542.0, "text": "Unrelated later line."},
        ]
        snip = extract_dialogue_snippets(cues, 510.0, 518.0, max_chars=220)
        self.assertIn("You cannot leave this clamp on my car.", snip)
        self.assertIn("Pay the seventy five dollar release fee first.", snip)
        self.assertEqual(snip.count("cannot leave"), 1)
        self.assertNotIn("Unrelated later line", snip)

        # Chunking a long synthetic 30-min transcript
        long_cues = [
            {"start": float(i * 5), "end": float(i * 5 + 4), "text": f"Sentence number {i} explaining an important detail."}
            for i in range(360)
        ]
        chunks = _chunk_transcript_cues(long_cues, max_chunk_chars=4000, overlap_sec=15.0)
        self.assertGreaterEqual(len(chunks), 4)
        self.assertEqual(chunks[0][0], 0.0)
        self.assertGreaterEqual(chunks[-1][1], 1790.0)

    def test_story_bible_validator_and_strict_snippet_max_chars(self):
        """Sol SOL-03/04/09/10 regression: reject NaN/bad chapters/wrong fingerprint & enforce strict max_chars."""
        from review_engine.story_comprehension_engine import (
            _transcript_fingerprint,
            _validate_story_bible,
            extract_dialogue_snippets,
        )

        cues = [{"start": 0.0, "end": 5.0, "text": "A very long spoken sentence " * 15}]
        snip = extract_dialogue_snippets(cues, 0.0, 5.0, max_chars=50)
        self.assertLessEqual(len(snip), 50)
        # Malformed timestamps should never crash
        self.assertEqual(extract_dialogue_snippets([{"start": "bad", "end": None, "text": "x"}], 0.0, 5.0), "")

        fp = _transcript_fingerprint(cues, "Test Video")
        bad_bible = {
            "complete": True,
            "transcript_fingerprint": fp,
            "story_archetype": "invalid_type",
            "story_chapters": [
                {"start_sec": float("nan"), "end_sec": 10.0, "title": "bad"},
                {"start_sec": 20.0, "end_sec": 10.0, "title": "inverted"},
            ],
        }
        self.assertEqual(_validate_story_bible(bad_bible, dur=60.0, expected_fp=fp), {})

        good_bible = {
            "complete": True,
            "transcript_fingerprint": fp,
            "story_archetype": "explainer_guide",
            "story_chapters": [{"start_sec": 0.0, "end_sec": 30.0, "title": "Intro"}],
        }
        self.assertEqual(_validate_story_bible(good_bible, dur=60.0, expected_fp="wrong_fp"), {})
        ok = _validate_story_bible(good_bible, dur=60.0, expected_fp=fp)
        self.assertEqual(ok["story_archetype"], "explainer_guide")
        self.assertEqual(len(ok["story_chapters"]), 1)

    def test_compilation_allocator_short_16s_and_long_sparse_139s(self):
        """Sol R5 Video #2 contract: cap by U_k (usable union), never raw file dur; handle U_k=0 and scaling."""
        from review_engine.narrative_policy import allocate_compilation_budgets

        catalog = {
            "shots": [
                {"shot_id": "V1_S001", "start": 0.0, "end": 45.0, "usable": True},
                {"shot_id": "V4_S001", "start": 50.0, "end": 65.0, "usable": True},  # 139s raw file, only 15s usable!
                {"shot_id": "V7_S001", "start": 0.0, "end": 16.0, "usable": True},   # 16s short clip
                {"shot_id": "V8_S001", "start": 0.0, "end": 1.0, "usable": True},    # too short (<2s)
            ]
        }
        groups = [
            {"group_id": 1, "shot_ids": ["V1_S001"]},
            {"group_id": 2, "shot_ids": ["V4_S001"]},
            {"group_id": 3, "shot_ids": ["V7_S001"]},
            {"group_id": 4, "shot_ids": ["V8_S001"]},
        ]
        res = allocate_compilation_budgets(groups, catalog, user_target_sec=300.0, language="en")
        self.assertLessEqual(res["per_source"]["V7"]["max_out_sec"], 13.0)
        self.assertEqual(res["per_source"]["V7"]["beat_range"], [1, 2])
        self.assertLessEqual(res["per_source"]["V4"]["max_out_sec"], 13.0)
        self.assertEqual(res["per_source"]["V8"]["max_out_sec"], 0.0)
        self.assertLessEqual(
            sum(v["max_out_sec"] for v in res["per_source"].values()),
            res["effective_target_sec"] + 0.1,
        )

    def test_single_nosub_allocator_filters_occluded_dedups_overlaps_and_zero(self):
        """Sol R5 Video #3 contract: drop va<=4 & occluded, merge overlapping intervals for U_good, handle U_good=0."""
        from review_engine.narrative_policy import allocate_single_nosub_budget

        groups = [
            {"group_id": 1, "start": 10.0, "end": 20.0, "visual_appeal": 5, "visual_role": "before_setup"},
            {"group_id": 2, "start": 100.0, "end": 120.0, "visual_appeal": 8, "visual_role": "action_peak"},
            {"group_id": 3, "start": 110.0, "end": 130.0, "visual_appeal": 9, "visual_role": "action_peak"},  # overlaps G2!
            {"group_id": 4, "start": 140.0, "end": 160.0, "visual_appeal": 3, "visual_role": "broll"},        # va<=4 dropped
            {"group_id": 5, "start": 170.0, "end": 190.0, "visual_appeal": 8, "visual_role": "occluded"},     # occluded dropped
        ]
        res = allocate_single_nosub_budget(groups, user_target_sec=168.0, language="en")
        # Union of [10..20] (10s) + [100..130] (30s) = 40.0s (NOT 50s!)
        self.assertEqual(res["usable_good_sec"], 40.0)
        self.assertEqual(res["effective_target_sec"], round(40.0 * 0.78, 2))
        self.assertEqual(len(res["filtered_groups"]), 3)

        zero_res = allocate_single_nosub_budget([groups[3], groups[4]], user_target_sec=120.0, language="en")
        self.assertTrue(zero_res["insufficient_footage"])
        self.assertEqual(zero_res["effective_target_sec"], 0.0)

    def test_over_pruning_65pct_guard_preserves_before_setup(self):
        """Sol R5 Video #3 contract: >65% unusable triggers warning & keeps legitimate before_setup while dropping junk."""
        from review_engine.story_comprehension_engine import StoryComprehensionEngine

        shots = [{"shot_id": f"S{i:03d}", "start": float(i * 5), "end": float(i * 5 + 5), "duration": 5.0, "usable": True} for i in range(1, 25)]
        raw = {
            "content_profile": {
                "narrative_mode": "non_linear",
                "nosub_subtype": "process_transformation",
                "unusable_shot_ids": [f"S{i:03d}" for i in range(1, 19)],  # 18/24 = 75% > 65%
            },
            "shot_groups": [
                {"group_id": 1, "shot_ids": ["S002", "S003"], "visual_summary": "Initial stencil applied on back", "visual_role": "before_setup", "visual_appeal": 6},
                {"group_id": 2, "shot_ids": ["S001"], "visual_summary": "Channel logo intro card", "visual_role": "broll", "is_junk_or_promo": True, "visual_appeal": 2},
                {"group_id": 3, "shot_ids": ["S020", "S021"], "visual_summary": "Final finished tattoo reveal", "visual_role": "action_peak", "visual_appeal": 9},
            ],
        }
        san = StoryComprehensionEngine._sanitize(raw, {"shots": shots, "duration_sec": 120.0}, "non_linear")
        self.assertIn("over_pruned_warning", san["content_profile"])
        self.assertEqual(san["content_profile"]["nosub_subtype"], "process_transformation")
        roles = [g["visual_role"] for g in san["shot_groups"]]
        self.assertIn("before_setup", roles)
        self.assertIn("S001", san["content_profile"]["unusable_shot_ids"])

    def test_anti_stutter_min_piece_09_and_filler_phrase_detector(self):
        """Sol R5 Video #2 contract: skip 0.4s stutter fragment when >=0.9s piece exists + catch filler phrases >=3x."""
        shots = [
            {"shot_id": "V7_S001", "start": 0.0, "end": 10.0, "source_video": "v7.mp4"},
        ]
        # 0.04..0.50 is only 0.46s (<0.90s stutter); 5.0..9.96 is 4.96s clean!
        used = {("V7", make_source_hash("v7.mp4")): [(0.50, 5.0)]}
        res = solve_beat_clips(
            assigned_shot_ids=["V7_S001"],
            same_group_shots=shots,
            same_src_shots=shots,
            need_dur=4.0,
            used_intervals_by_src=used,
            policy=SolvePolicy(),
        )
        self.assertTrue(res.feasible)
        self.assertGreaterEqual(res.segments[0].src_start, 5.0)

        beats = [
            {"beat_id": 1, "narration": "That tiny movement really holds our attention in the middle."},
            {"beat_id": 2, "narration": "Another setup that Holds Our Attention! Right in the middle."},
            {"beat_id": 3, "narration": "Once again, it holds our attention, right in the middle."},
        ]
        errs = check_repeated_beats(beats)
        self.assertTrue(any("holds our attention" in e for e in errs))
        # Common stopword phrase "in the middle" must NOT trigger false positive
        self.assertFalse(any("in the middle" in e for e in errs))

    def test_sol_counterexamples_scaling_zero_target_and_cross_source_causality(self):
        """Sol CRITICAL #1 & #4 counterexamples: never exceed effective_target on tight scaling, respect target=0, catch V1->V2->V1 backward jump."""
        from review_engine.narrative_policy import allocate_compilation_budgets

        catalog = {
            "shots": [
                {"shot_id": f"V{i}_S001", "start": 0.0, "end": 40.0, "usable": True}
                for i in range(1, 11)
            ]
        }
        groups = [{"group_id": i, "shot_ids": [f"V{i}_S001"]} for i in range(1, 11)]
        tight = allocate_compilation_budgets(groups, catalog, user_target_sec=10.0, language="en")
        self.assertEqual(tight["effective_target_sec"], 10.0)
        self.assertLessEqual(sum(v["max_out_sec"] for v in tight["per_source"].values()), 10.0)

        zero_t = allocate_compilation_budgets(groups, catalog, user_target_sec=0.0, language="en")
        self.assertEqual(zero_t["effective_target_sec"], 0.0)

        pol = get_narrative_policy("multi_compilation")
        cross_planned = [
            {"beat_id": 1, "planned_shots": [{"source_id": "V1", "src_start": 90.0, "src_end": 95.0}]},
            {"beat_id": 2, "planned_shots": [{"source_id": "V1", "src_start": 100.0, "src_end": 106.0}]},
            {"beat_id": 3, "planned_shots": [{"source_id": "V2", "src_start": 10.0, "src_end": 15.0}]},
            {"beat_id": 4, "planned_shots": [{"source_id": "V1", "src_start": 20.0, "src_end": 25.0}]},  # V1 jumped back!
        ]
        c_errs = check_chronological_causality(cross_planned, pol, hook_beat_count=1)
        self.assertTrue(any("CHRONO_BACKWARD_JUMP" in e and "V1" in e for e in c_errs))

    def test_reserved_ending_shot_and_lawyer_hedge_detector(self):
        """Video #1 regression: B18 fallback must NEVER steal ending shot S175 reserved for B25; lawyer hedges flagged."""
        from review_engine.contracts import find_lawyer_hedges

        b18_tiny = {"shot_id": "S158", "start": 638.0, "end": 639.0, "source_video": "v1.mp4"}
        ending_s175 = {"shot_id": "S175", "start": 714.0, "end": 728.0, "source_video": "v1.mp4"}
        res = solve_beat_clips(
            assigned_shot_ids=["S158"],
            same_group_shots=[b18_tiny],
            same_src_shots=[b18_tiny, ending_s175],
            need_dur=6.0,
            used_intervals_by_src={},
            policy=SolvePolicy(),
            min_src_start_sec=637.5,
            reserved_shot_ids={"S175"},
        )
        # Must NOT steal S175 reserved for ending beat!
        self.assertFalse(res.feasible)

        # Shared long shot protection via reserved_intervals_by_src
        long_sh = {"shot_id": "S200", "start": 100.0, "end": 120.0, "source_video": "v1.mp4"}
        res_shared = solve_beat_clips(
            assigned_shot_ids=["S200"],
            same_group_shots=[long_sh],
            same_src_shots=[long_sh],
            need_dur=5.0,
            used_intervals_by_src={},
            policy=SolvePolicy(),
            reserved_intervals_by_src={("V1", make_source_hash("v1.mp4")): [(110.0, 120.0)]},
        )
        self.assertTrue(res_shared.feasible)
        self.assertLessEqual(res_shared.segments[0].src_end, 110.0)

        # Lawyer-hedge & expert-jargon detector catches stiff AI phrasing without flagging natural speech
        self.assertTrue(find_lawyer_hedges("His phone is out, but there's no confirmation here that a call connects."))
        self.assertTrue(find_lawyer_hedges("Comments don't establish his condition."))
        self.assertTrue(find_lawyer_hedges("The practitioner works on her lower thoracic region."))
        self.assertEqual(find_lawyer_hedges("He pulls out his phone and says he's calling the cops."), [])

    def test_max_fallback_jump_blocks_200s_teleport_video3_regression(self):
        """Video #3 regression: Priority 3 fallback must NEVER teleport +204s forward from 313s to 517s."""
        b09_tiny = {"shot_id": "S065", "start": 313.0, "end": 314.0, "source_video": "v3.mp4"}
        far_s108 = {"shot_id": "S108", "start": 517.8, "end": 526.6, "source_video": "v3.mp4"}
        res = solve_beat_clips(
            assigned_shot_ids=["S065"],
            same_group_shots=[b09_tiny],
            same_src_shots=[b09_tiny, far_s108],
            need_dur=6.0,
            used_intervals_by_src={},
            policy=SolvePolicy(max_fallback_jump_sec=45.0),
            min_src_start_sec=313.0,
        )
        self.assertFalse(res.feasible)


if __name__ == "__main__":
    unittest.main()
