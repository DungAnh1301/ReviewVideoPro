"""Unit tests for Viral Question-Hook Title Generator & Windows/CapCut Filename Formatter."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from review_engine.capcut_draft_exporter import export_to_capcut_draft
from review_engine.title_hook_ai import (
    allocate_output_mp4_path,
    clean_generated_title_text,
    format_windows_video_title,
    generate_clickbait_title,
    resolve_title_language,
)


class TestTitleHookAI(unittest.TestCase):
    def test_clean_generated_title_strips_part_prefixes_timestamps_and_enforces_question_mark(self):
        raw = '  "Đoạn 1: [00:00 - 03:00] Tại Sao Hắn Lại Mua Cái Bẫy Tự Hại Chính Mình" '
        cleaned = clean_generated_title_text(raw, ensure_question_mark=True)
        self.assertEqual(cleaned, "Tại Sao Hắn Lại Mua Cái Bẫy Tự Hại Chính Mình?")

        raw_part = "Part 2 - Why Did The Mastermind Fall Into His Own Trap."
        cleaned_en = clean_generated_title_text(raw_part, ensure_question_mark=True)
        self.assertEqual(cleaned_en, "Why Did The Mastermind Fall Into His Own Trap?")

    def test_windows_video_title_preserves_spaces_fullwidth_qmark_and_never_chops_mid_word(self):
        title = 'Conan: Tại Sao Kẻ Bán "Tội Ác Hoàn Hảo" Lại Tự Đào Hố Chôn Chính Mình?'
        win_safe = format_windows_video_title(title, max_chars=86)
        # Must NOT contain Windows NTFS illegal ASCII characters: < > : " / \ | ? *
        for illegal in '<>:"/\\|?*':
            self.assertNotIn(illegal, win_safe)
        self.assertTrue(win_safe.endswith("？"))
        self.assertIn("Tại Sao Kẻ Bán 'Tội Ác Hoàn Hảo'", win_safe)

        # Long title truncation MUST stop on a whole word boundary and keep trailing fullwidth question mark
        long_title = "Tại Sao Một Cố Vấn Tội Phạm Xuất Sắc Suốt Mười Năm Qua Lại Tự Tay Bỏ Tiền Mua Đúng Cái Bẫy Nổ Khí Gas Giết Mình?"
        trunc = format_windows_video_title(long_title, max_chars=62)
        self.assertLessEqual(len(trunc), 62)
        self.assertTrue(trunc.endswith("？"))
        # Verify word before '？' is a complete word from original title, never a half-sliced syllable!
        body_words = trunc[:-1].split()
        orig_words = long_title[:-1].split()
        self.assertEqual(body_words, orig_words[: len(body_words)])

    def test_resolve_title_language_matches_mode_and_subtitle_setting(self):
        # Review mode follows country_locale even if source text was Vietnamese
        self.assertIn("English", resolve_title_language("review", country_locale="en-US", sample_text="Xin chào các bạn đã quay lại"))
        self.assertIn("Tiếng Việt", resolve_title_language("review", country_locale="vi-VN", sample_text="Hello everyone welcome back"))

        # Condense mode with 'original' subtitles auto-detects Vietnamese vs English source!
        self.assertIn(
            "Tiếng Việt",
            resolve_title_language(
                "condense",
                country_locale="en-US",
                subtitle_mode="original",
                sample_text="Gần đây trong khu phố xảy ra nhiều vụ án kỳ lạ",
            ),
        )
        self.assertIn(
            "English",
            resolve_title_language(
                "condense",
                country_locale="vi-VN",
                subtitle_mode="original",
                sample_text="Recently in this neighborhood several strange crimes happened back to back without clues",
            ),
        )
        # Condense mode with 'translate' subtitles follows target country_locale
        self.assertIn(
            "日本語",
            resolve_title_language(
                "condense",
                country_locale="ja-JP",
                subtitle_mode="translate",
                sample_text="Gần đây trong khu phố xảy ra nhiều vụ án kỳ lạ",
            ),
        )

    def test_allocate_output_mp4_and_capcut_draft_use_clean_question_title_without_random_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_root = root / "output"
            cc_root = root / "capcut_drafts"

            title = "Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Tự Sập Bẫy？"
            vdir1, mp4_1 = allocate_output_mp4_path(out_root, title, run_index=1)
            self.assertEqual(mp4_1.name, "Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Tự Sập Bẫy？.mp4")
            mp4_1.write_bytes(b"mp4_v1")

            # Second variant on same title gets clean ' (v2).mp4' without overwriting v1!
            _vdir2, mp4_2 = allocate_output_mp4_path(out_root, title, run_index=1)
            self.assertEqual(mp4_2.name, "Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Tự Sập Bẫy？ (v2).mp4")

            # CapCut draft folder & draft_name match the clean question title (and ' (2)' only on collision)
            d1 = export_to_capcut_draft(
                project_name="Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Tự Sập Bẫy?",
                drafts_root=cc_root,
                mode="single_video",
                single_video_path=mp4_1,
            )
            self.assertEqual(d1.name, "Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Tự Sập Bẫy？")

            d2 = export_to_capcut_draft(
                project_name="Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Tự Sập Bẫy?",
                drafts_root=cc_root,
                mode="single_video",
                single_video_path=mp4_1,
            )
            self.assertEqual(d2.name, "Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Tự Sập Bẫy？ (2)")

    def test_generate_clickbait_title_honors_keep_original_and_question_hook_llm(self):
        mock_llm = MagicMock()
        mock_llm.ask_json.return_value = {
            "hook_highlight": "Hamanaka vỗ ngực thách cảnh sát bắt mình thì bị còng tay ngay lập tức",
            "core_curiosity_gap": "Tại sao khách hàng cũ lại chi bộn tiền mua kế hoạch nổ gas của chính ông ta",
            "candidates": [
                "Phần 1: Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Bị Chính Khách Hàng Cũ Gài Bẫy Nổ Tung Văn Phòng?",
            ],
            "best_title": "Đoạn 1: Tại Sao Kẻ Bán Tội Ác Hoàn Hảo Lại Tự Viết Kịch Bản Giết Chính Mình",
        }
        with tempfile.TemporaryDirectory() as tmp:
            kept = generate_clickbait_title(
                llm=mock_llm,
                job_dir=tmp,
                source_title="Thám Tử Lừng Danh Conan Tập 980",
                hook_context="Hook",
                body_context="Body",
                target_language="Tiếng Việt",
                title_style="keep_original",
            )
            self.assertEqual(kept, "Thám Tử Lừng Danh Conan Tập 980")
            mock_llm.ask_json.assert_not_called()

            gen = generate_clickbait_title(
                llm=mock_llm,
                job_dir=tmp,
                source_title="Thám Tử Lừng Danh Conan Tập 980",
                hook_context="Hamanaka tự xưng Moriarty rồi bị còng tay ngay tại chỗ",
                body_context="Wada mua kế hoạch nổ gas từ xa nhưng mục tiêu thật chính là Hamanaka",
                target_language="Tiếng Việt",
                title_style="question_hook",
            )
            # Prefers the genuine '?' candidate when raw best_title missed '?'
            self.assertTrue(gen.endswith("?"))

    def test_viewer_question_title_replaces_exclamation_and_prefers_native_question_candidate(self):
        # Exclamation mark MUST be converted to '?' when ensure_question_mark=True
        self.assertEqual(
            clean_generated_title_text("Everyone acts brave until this needle goes in!", ensure_question_mark=True),
            "Everyone acts brave until this needle goes in?",
        )

        mock_llm = MagicMock()
        mock_llm.ask_json.return_value = {
            "hook_highlight": "Client flinches before the piercing starts",
            "candidates": [
                "Everyone acts brave until this piercing goes in!",
                "Would you still get this piercing after seeing her reaction?",
            ],
            "best_title": "Everyone acts brave until this piercing goes in!",
            "hashtags": ["#piercing", "#reactions", "#fyp", "#viral", "#shorts"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            gen = generate_clickbait_title(
                llm=mock_llm,
                job_dir=tmp,
                source_title="Piercing Reaction",
                hook_context="She acts brave then freezes",
                body_context="Multiple piercing reactions",
                target_language="English",
                title_style="question_hook",
            )
            self.assertEqual(gen, "Would you still get this piercing after seeing her reaction?")
            sys_prompt_sent = mock_llm.ask_json.call_args[0][0]
            self.assertIn("CÂU HỎI", sys_prompt_sent)
            self.assertIn("người xem", sys_prompt_sent.lower())


if __name__ == "__main__":
    unittest.main()
