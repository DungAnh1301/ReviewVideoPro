import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from review_engine.creative_styles import (
    build_pass2_creative_directive,
    build_pass3a_creative_directive,
    build_pass3b_trim_directive,
    is_truly_serious_content,
    resolve_creative_mode,
)
from review_engine.documentary_planner import DocumentaryPlanner


class TestContentRouterAndSceneLockedComedy(unittest.TestCase):
    def test_asmr_and_barbershop_always_use_scene_locked_comedy_even_when_calm(self):
        # Sample 1: Barbershop massage (silent_or_music, humor_allowed=True)
        comp_barber = {
            "narrative_mode": "non_linear",
            "content_profile": {
                "detected_genre": "Lifestyle and wellness",
                "sub_genre": "Full-service barbershop massage and personal care experience",
                "source_audio_type": "silent_or_music",
                "humor_allowed": True,
            },
            "shot_groups": [{"shot_ids": ["S001"], "dialogue_snippets": ""}],
        }
        self.assertFalse(is_truly_serious_content(comp_barber))
        self.assertEqual(resolve_creative_mode(comp_barber), "scene_locked_comedy")

        # Sample 2: Calm ASMR massage where Vision mistakenly set humor_allowed=False due to quiet mood
        comp_calm_asmr = {
            "narrative_mode": "non_linear",
            "content_profile": {
                "detected_genre": "Đời sống – chăm sóc cơ thể và thư giãn ASMR",
                "sub_genre": "Massage lưng, vai gáy, cổ và da đầu bằng tay",
                "source_audio_type": "silent_or_music",
                "recommended_tone": "Nhẹ nhàng, thư giãn",
                "humor_allowed": False,
            },
            "shot_groups": [{"shot_ids": ["S001"], "dialogue_snippets": ""}],
        }
        self.assertFalse(is_truly_serious_content(comp_calm_asmr))
        self.assertEqual(resolve_creative_mode(comp_calm_asmr), "scene_locked_comedy")

    def test_truly_serious_tragedy_or_explainer_disables_comedy(self):
        comp_tragedy = {
            "narrative_mode": "chronological",
            "content_profile": {
                "detected_genre": "True crime & tragedy documentary",
                "source_audio_type": "narrated_video",
                "humor_allowed": False,
                "core_premise": "Investigation into a fatal disaster and memorial.",
            },
            "story_bible": {"story_archetype": "storytelling_doc"},
            "shot_groups": [{"shot_ids": ["S001"], "dialogue_snippets": "A" * 300}],
        }
        self.assertTrue(is_truly_serious_content(comp_tragedy))
        mode = resolve_creative_mode(comp_tragedy)
        self.assertEqual(mode, "serious_narrative")
        p2 = build_pass2_creative_directive(mode, "vi", comprehension=comp_tragedy)
        self.assertIn("Humor is DISABLED", p2)

    def test_subtitled_drama_routes_to_story_witty_comedy(self):
        comp_drama = {
            "narrative_mode": "chronological",
            "content_profile": {
                "detected_genre": "Action comedy movie",
                "source_audio_type": "movie_dialogue",
                "humor_allowed": True,
            },
            "shot_groups": [{"shot_ids": ["S001"], "dialogue_snippets": "Hello there! " * 25}],
        }
        self.assertEqual(resolve_creative_mode(comp_drama), "story_witty_comedy")

    def test_scene_locked_directives_forbid_offscreen_rambling(self):
        p2 = build_pass2_creative_directive("scene_locked_comedy", "vi")
        p3a = build_pass3a_creative_directive(
            "scene_locked_comedy",
            "vi",
            editorial_plan={"chosen_premise": "Lỡ gật gói Hoàng Đế đau ví", "running_gag": "nhẩm số dư"},
        )
        p3b = build_pass3b_trim_directive("scene_locked_comedy", "vi")
        self.assertIn("ON-SCREEN STAGE LOCK", p2)
        self.assertIn("NO OFF-SCREEN RAMBLING", p3a)
        self.assertIn("OFF-SCREEN RAMBLING FIX", p3b)

    def test_documentary_planner_uses_content_profile_and_archetype(self):
        mock_llm = MagicMock()
        mock_llm.ask_json.return_value = {
            "title_hint": "Why did this design change aviation?",
            "blocks": [
                {"type": "soundbite", "src_start": 10.0, "src_end": 16.0, "reason": "hook"},
                {"type": "narrator", "narration": "Test narrator line.", "broll_shot_ids": ["S001", "S002"]},
                {"type": "soundbite", "src_start": 30.0, "src_end": 44.0, "reason": "proof"},
                {"type": "narrator", "narration": "Second narrator line.", "broll_shot_ids": ["S003", "S004"]},
            ],
        }
        planner = DocumentaryPlanner(mock_llm)
        comp = {
            "content_profile": {
                "detected_genre": "Science & Engineering",
                "recommended_tone": "Analytical, curious, serious",
                "humor_allowed": False,
                "core_premise": "How jet turbine cooling blades survive extreme temperatures.",
            },
            "story_bible": {
                "story_archetype": "explainer_guide",
                "central_curiosity_question": "How can metal sit inside fire above its melting point?",
            },
            "shot_groups": [
                {"shot_ids": ["S001", "S002"], "start": 0.0, "end": 20.0, "visual_summary": "Turbine blade closeup"},
                {"shot_ids": ["S003", "S004"], "start": 20.0, "end": 50.0, "visual_summary": "Airflow diagram"},
            ],
        }
        shots = [
            {"shot_id": f"S00{i}", "start": (i - 1) * 12.0, "end": i * 12.0, "duration": 12.0, "usable": True}
            for i in range(1, 6)
        ]
        cues = [{"start": i * 5.0, "end": i * 5.0 + 4.5, "text": f"Sentence {i}."} for i in range(12)]
        with tempfile.TemporaryDirectory() as td:
            planner.plan(
                comprehension=comp,
                shot_catalog=shots,
                transcript_cues=cues,
                total_src_dur=90.0,
                target_duration_sec=50.0,
                target_language="Vietnamese",
                job_dir=Path(td),
            )
        called_sys, called_usr = mock_llm.ask_json.call_args.kwargs["system_prompt"], mock_llm.ask_json.call_args.kwargs["user_prompt"]
        self.assertIn("INVESTIGATIVE EXPLAINER", called_sys)
        self.assertIn("STRICT SERIOUS TONE", called_sys)
        self.assertIn("Science & Engineering", called_usr)
        self.assertIn("How can metal sit inside fire above its melting point?", called_usr)


if __name__ == "__main__":
    unittest.main()
