"""Unit & regression tests for P0-1 contracts (`review_engine/contracts.py`) — covers all 6 ChatGPT Sol review points."""

from __future__ import annotations

import copy
import unittest

from review_engine.contracts import (
    FrozenVisualPlan,
    apply_narration_patches,
    build_hook_lock,
    freeze_visual_plan,
    infer_source_id,
    make_source_hash,
    parse_strict_positive_int,
    validate_hook_lock,
)


class TestReviewContractsP01(unittest.TestCase):
    def _sample_v2_data(self):
        shot_catalog = {
            "shots": [
                {"shot_id": "S033", "start": 120.0, "end": 128.0, "source_video": r"E:\temp\ryan\source_video.mp4"},
                {"shot_id": "S035", "start": 130.0, "end": 138.0, "source_video": r"E:\temp\ryan\source_video.mp4"},
                {"shot_id": "S170", "start": 880.0, "end": 888.0, "source_video": r"E:\temp\ryan\source_video.mp4"},
                {"shot_id": "S181", "start": 940.0, "end": 948.0, "source_video": r"E:\temp\ryan\source_video.mp4"},
            ]
        }
        editorial_plan = {
            "hook_shot_ids": ["S170", "S181"],
            "sections": [{"name": "A door changes the room", "group_ids": [25, 28]}],
        }
        draft_script = {
            "title": "Ryan Wanted Answers, Then Another Boyfriend Walked In",
            "beats": [
                {
                    "beat_id": 1,
                    "section": "A door changes the room",
                    "narration": "Ryan lunges toward the doorway the moment another man walks in.",
                    "shot_ids": ["S170", "S181"],
                    "visual_focus": "Ryan moves toward the doorway and the second man.",
                },
                {
                    "beat_id": 2,
                    "section": "Setup",
                    "narration": "Minutes earlier, Ryan and Briana sat across the table.",
                    "shot_ids": ["S033", "S035"],
                    "visual_focus": "Ryan and Briana seated at the table.",
                },
            ],
        }
        return shot_catalog, editorial_plan, draft_script

    def test_video2_regression_pass3b_cannot_overwrite_hook_shot_ids(self):
        shot_cat, ep, draft = self._sample_v2_data()
        frozen = freeze_visual_plan(draft, ep, shot_cat, narrative_mode="chronological", revision=1)
        malicious = [{"beat_id": 1, "narration": "Sitting at table.", "shot_ids": ["S033", "S035"]}]
        updated, applied, errors = apply_narration_patches(draft, frozen, malicious)
        self.assertEqual(applied, 0)
        self.assertTrue(any("FORBIDDEN_VISUAL_MUTATION" in e for e in errors))
        self.assertEqual(updated["beats"][0]["shot_ids"], ["S170", "S181"])
        self.assertEqual(updated["beats"][0]["narration"], draft["beats"][0]["narration"])

    def test_atomic_batch_rejects_all_when_any_patch_invalid(self):
        shot_cat, ep, draft = self._sample_v2_data()
        frozen = freeze_visual_plan(draft, ep, shot_cat, narrative_mode="chronological", revision=2)
        mixed_batch = [
            {"beat_id": 2, "narration": "Valid patch", "base_revision": 2},
            {"beat_id": 1, "narration": "Stale patch", "base_revision": 1},
        ]
        updated, applied, errors = apply_narration_patches(draft, frozen, mixed_batch, atomic=True)
        self.assertEqual(applied, 0)
        self.assertTrue(any("STALE_REVISION" in e for e in errors))
        self.assertEqual(updated["beats"][1]["narration"], draft["beats"][1]["narration"])

    def test_anti_replay_blocks_reapplying_rev1_patch_to_rev2_draft(self):
        shot_cat, ep, draft = self._sample_v2_data()
        frozen_v1 = freeze_visual_plan(draft, ep, shot_cat, narrative_mode="chronological", revision=1)
        p1 = [{"beat_id": 2, "narration": "Updated v2 narration", "plan_id": frozen_v1.plan_id, "base_revision": 1}]
        draft_v2, applied, errors = apply_narration_patches(draft, frozen_v1, p1)
        self.assertEqual(applied, 1)
        self.assertEqual(errors, [])
        self.assertEqual(draft_v2["plan_revision"], 2)

        # Replay same rev1 patch against draft_v2 using stale frozen_v1 -> MUST FAIL!
        replayed, applied2, errors2 = apply_narration_patches(draft_v2, frozen_v1, p1)
        self.assertEqual(applied2, 0)
        self.assertTrue(any("DRAFT_REVISION_MISMATCH" in e for e in errors2))
        self.assertEqual(replayed["plan_revision"], 2)

    def test_strict_positive_int_rejects_bool_float_zero_and_duplicates(self):
        self.assertIsNone(parse_strict_positive_int(True))
        self.assertIsNone(parse_strict_positive_int(False))
        self.assertIsNone(parse_strict_positive_int(1.9))
        self.assertIsNone(parse_strict_positive_int(0))
        self.assertIsNone(parse_strict_positive_int(-3))
        self.assertEqual(parse_strict_positive_int(2), 2)
        self.assertEqual(parse_strict_positive_int("3"), 3)

        shot_cat, ep, draft = self._sample_v2_data()
        bad_draft = copy.deepcopy(draft)
        bad_draft["beats"][1]["beat_id"] = 1  # duplicate beat_id
        with self.assertRaises(ValueError):
            freeze_visual_plan(bad_draft, ep, shot_cat, narrative_mode="chronological")

    def test_invalid_pass2_hook_shots_flagged_not_silently_dropped(self):
        ep = {"hook_shot_ids": ["S999_FAKE"]}
        comp = {"content_profile": {"best_hook_shot_ids": ["S170"]}}
        lock = build_hook_lock(ep, comp, valid_shot_ids={"S033", "S170"})
        self.assertIsNotNone(lock)
        assert lock is not None
        self.assertEqual(lock.invalid_requested_ids, ("S999_FAKE",))
        errs = validate_hook_lock([{"beat_id": 1, "shot_ids": ["S170"]}], lock)
        self.assertTrue(any("INVALID_PASS2_HOOK_SHOTS" in e for e in errs))

    def test_per_shot_frozen_source_refs_and_deep_immutability(self):
        shot_cat = {
            "shots": [
                {"shot_id": "V1_S001", "start": 0.0, "end": 5.0, "source_video": r"E:\a\v1.mp4"},
                {"shot_id": "V2_S001", "start": 0.0, "end": 5.0, "source_video": r"E:\b\v2.mp4"},
            ]
        }
        draft = {
            "beats": [
                {"beat_id": 1, "section": "S1", "narration": "Test", "shot_ids": ["V1_S001", "V2_S001"]},
            ]
        }
        frozen = freeze_visual_plan(draft, {}, shot_cat, narrative_mode="multi_compilation")
        self.assertIsInstance(frozen, FrozenVisualPlan)
        self.assertEqual(len(frozen.beats[0].shot_refs), 2)
        self.assertEqual(frozen.beats[0].source_ids, ("V1", "V2"))
        self.assertNotEqual(frozen.beats[0].shot_refs[0].source_hash, frozen.beats[0].shot_refs[1].source_hash)
        self.assertEqual(infer_source_id("V3_S012"), "V3")
        self.assertNotEqual(make_source_hash(r"E:\a\v1.mp4"), make_source_hash(r"E:\b\v2.mp4"))


if __name__ == "__main__":
    unittest.main()
