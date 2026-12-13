"""Unit tests for Smart Condense Mode ('Thu Gọn Gốc — Không thêm giọng AI')."""

import unittest

from review_engine.smart_condenser import (
    CandidateWindow,
    MacroChapter,
    ProtectedSpan,
    SelectedBlock,
    build_utterance_atoms,
    compute_long_block_limits,
    map_subtitles_to_condensed_timeline,
    solve_long_block_plan,
)


class TestSmartCondenser(unittest.TestCase):
    def test_long_block_limits_prevent_micro_chopping_and_cap_bridge_gap(self):
        # 3-min video at 25% (45s) -> max 1 continuous block!
        lim_short = compute_long_block_limits(180.0, 45.0)
        self.assertEqual(lim_short["max_segments"], 1)

        # 10-min video at 50% (300s) -> max 4 long blocks, min_block >= 30s
        lim_10m = compute_long_block_limits(600.0, 300.0)
        self.assertLessEqual(lim_10m["max_segments"], 4)
        self.assertGreaterEqual(lim_10m["min_block_sec"], 30.0)

        # 60-min video at 50% (1800s) -> bridge gap strictly capped at 18s (never 144s!)
        lim_60m = compute_long_block_limits(3600.0, 1800.0)
        self.assertEqual(lim_60m["max_segments"], 5)
        self.assertLessEqual(lim_60m["max_bridge_gap_sec"], 18.0)

    def test_utterance_atoms_merge_tight_gaps_and_never_slice_words(self):
        cues = [
            {"start": 10.00, "end": 12.50, "text": "Wait hold on"},
            {"start": 12.52, "end": 15.00, "text": "why did he run out the back?"},  # 20ms gap -> MUST merge!
            {"start": 16.20, "end": 19.00, "text": "Call the tow truck right now."},  # 1.2s gap -> safe cut point!
        ]
        atoms = build_utterance_atoms(cues, duration_sec=25.0)
        self.assertEqual(len(atoms), 2)
        self.assertEqual(atoms[0]["start"], 10.0)
        self.assertEqual(atoms[0]["end"], 15.0)
        for a in atoms:
            self.assertLessEqual(a["safe_in"], a["start"])
            self.assertGreaterEqual(a["safe_out"], a["end"])
        self.assertLessEqual(atoms[0]["safe_out"], atoms[1]["start"])
        self.assertGreaterEqual(atoms[1]["safe_in"], atoms[0]["end"])

    def test_solver_enforces_long_blocks_dependency_closure_and_honest_bridging(self):
        # 10-minute (600s) video -> keep 50% (300s) at 1.0x speed
        chapters = [
            MacroChapter(1, 1, "V1", "v.mp4", 0.0, 45.0, "intro_junk", 2.0, "Intro subscribe", [], [CandidateWindow(0.0, 45.0)]),
            MacroChapter(2, 1, "V1", "v.mp4", 45.0, 120.0, "setup", 7.5, "Who & why", [ProtectedSpan(50.0, 115.0)], [CandidateWindow(45.0, 120.0, "full"), CandidateWindow(50.0, 115.0, "tight")]),
            MacroChapter(3, 1, "V1", "v.mp4", 120.0, 250.0, "core_scene", 3.5, "Slow driving filler", [], [CandidateWindow(120.0, 250.0)]),
            MacroChapter(4, 1, "V1", "v.mp4", 250.0, 340.0, "core_scene", 8.5, "Front porch argument", [ProtectedSpan(255.0, 335.0)], [CandidateWindow(250.0, 340.0)], depends_on=[2]),
            # 6s non-junk gap [340..346] between ch4 and ch5 -> should bridge cleanly into ONE block [250..445]!
            MacroChapter(5, 1, "V1", "v.mp4", 346.0, 445.0, "climax_scene", 9.8, "Backyard chase climax", [ProtectedSpan(350.0, 440.0)], [CandidateWindow(346.0, 445.0)], depends_on=[4]),
            MacroChapter(6, 1, "V1", "v.mp4", 445.0, 515.0, "outro_ad", 1.0, "Sponsor read", [], [CandidateWindow(445.0, 515.0)]),
            MacroChapter(7, 1, "V1", "v.mp4", 515.0, 585.0, "resolution", 8.8, "Keys recovered & ending", [ProtectedSpan(520.0, 580.0)], [CandidateWindow(515.0, 585.0)], depends_on=[2]),
        ]
        plan = solve_long_block_plan(chapters, total_src_dur=600.0, keep_percent=55.0, final_speed=1.0)
        # Never includes junk chapters 1 or 6
        kept_ch_ids = {cid for b in plan.blocks for cid in b.chapter_ids}
        self.assertNotIn(1, kept_ch_ids)
        self.assertNotIn(6, kept_ch_ids)
        # Dependency closure guarantees ch2 (setup) is included alongside ch4 & ch5
        self.assertTrue({2, 4, 5, 7}.issubset(kept_ch_ids))
        # ch4 [250..340] and ch5 [346..445] bridged into ONE continuous 195s block, so only 3 long blocks total!
        self.assertEqual(len(plan.blocks), 3)
        bridged_blk = next(b for b in plan.blocks if 4 in b.chapter_ids and 5 in b.chapter_ids)
        self.assertEqual(bridged_blk.src_start, 250.0)
        self.assertEqual(bridged_blk.src_end, 445.0)
        # Honest post-bridge duration accounting includes the 6s bridged gap!
        self.assertAlmostEqual(plan.actual_src_dur_sec, sum(b.src_duration_sec for b in plan.blocks), places=2)

    def test_multi_source_allows_at_most_one_block_per_clip_and_drops_weak_clip_when_tight(self):
        chapters = [
            MacroChapter(1, 1, "V1", "v1.mp4", 2.0, 22.0, "climax_scene", 9.5, "V1 part A", [], [CandidateWindow(2.0, 22.0)]),
            MacroChapter(2, 1, "V1", "v1.mp4", 24.0, 40.0, "core_scene", 8.0, "V1 part B", [], [CandidateWindow(24.0, 40.0)]),
            MacroChapter(3, 2, "V2", "v2.mp4", 0.0, 20.0, "core_scene", 3.0, "V2 weak clip", [], [CandidateWindow(0.0, 20.0)]),
            MacroChapter(4, 3, "V3", "v3.mp4", 3.0, 23.0, "climax_scene", 9.2, "V3 great clip", [], [CandidateWindow(3.0, 23.0)]),
        ]
        plan = solve_long_block_plan(
            chapters,
            total_src_dur=80.0,
            keep_percent=50.0,  # target = 40s -> picks V1 (20s) + V3 (20s), drops weak V2, NEVER picks 2 blocks from V1!
            final_speed=1.0,
            is_multi_source=True,
            source_count=3,
        )
        src_indices = [b.source_index for b in plan.blocks]
        self.assertEqual(len(src_indices), len(set(src_indices)))  # Strictly <= 1 block per source!
        self.assertEqual(src_indices, [1, 3])

    def test_subtitle_time_mapping_exact_formula_with_speed(self):
        blocks = [
            SelectedBlock(1, 1, "V1", "v.mp4", 60.0, 120.0, 0.0, 50.0, speed=1.2, role="setup"),
            SelectedBlock(2, 1, "V1", "v.mp4", 240.0, 300.0, 50.0, 100.0, speed=1.2, role="climax_scene"),
        ]
        cues = {
            1: [
                {"start": 10.0, "end": 15.0, "text": "Cut intro"},
                {"start": 66.0, "end": 72.0, "text": "Kept in block 1"},
                {"start": 150.0, "end": 155.0, "text": "Cut middle"},
                {"start": 246.0, "end": 252.0, "text": "Kept in block 2"},
            ]
        }
        mapped = map_subtitles_to_condensed_timeline(cues, blocks, real_block_out_durs={1: 50.0, 2: 50.0})
        self.assertEqual(len(mapped), 2)
        # Block 1: (66 - 60) / 1.2 = 5.0 -> [5.0, 10.0]
        self.assertAlmostEqual(mapped[0]["start"], 5.0, places=3)
        self.assertAlmostEqual(mapped[0]["end"], 10.0, places=3)
        # Block 2: P_2=50.0 + (246 - 240) / 1.2 = 55.0 -> [55.0, 60.0]
        self.assertAlmostEqual(mapped[1]["start"], 55.0, places=3)
        self.assertAlmostEqual(mapped[1]["end"], 60.0, places=3)

    def test_25min_detective_episode_enforces_3act_spine_even_with_linear_deps_and_20_chapters(self):
        """Reproduces 25-min Conan episode (1505s, 40% @ 1.2x -> 722.4s src):
        Even when Window 1 [173..900s] has 10 back-to-back high-heatmap chapters AND LLM emits
        linear depends_on chains across 20 chapters, solver MUST NOT dump 100% budget into [173..900s];
        it MUST cover Opening + Middle Climax + Case-Solving Ending (>= 1200s) in <= 4 long blocks!
        """
        chapters: list[MacroChapter] = [
            MacroChapter(1, 1, "V1", "conan.mp4", 0.0, 95.0, "intro_junk", 2.0, "Opening song", [], [CandidateWindow(0.0, 95.0)]),
            MacroChapter(2, 1, "V1", "conan.mp4", 95.0, 173.0, "core_scene", 5.0, "Filler walk", [], [CandidateWindow(95.0, 173.0)]),
        ]
        # 10 contiguous high-heatmap chapters across [173..900s] (~72.7s each -> 727s total if all bridged!)
        cur = 173.0
        for cid in range(3, 13):
            nxt = round(cur + 72.7, 1)
            role = "setup" if cid == 3 else ("climax_scene" if cid == 8 else "core_scene")
            chapters.append(
                MacroChapter(
                    cid, 1, "V1", "conan.mp4", cur, nxt, role, 9.6,
                    f"First-half investigation {cid}",
                    [ProtectedSpan(cur + 5.0, nxt - 5.0)],
                    [CandidateWindow(cur, nxt, "full")],
                    depends_on=([cid - 1] if cid > 3 else []),
                )
            )
            cur = nxt

        # Second half [900..1505s]: investigation twists + case-solving reveal [1260..1465s] + outro [1465..1505s]
        second_half_specs = [
            (13, 900.0, 985.0, "core_scene", 6.5),
            (14, 985.0, 1075.0, "core_scene", 6.8),
            (15, 1075.0, 1165.0, "core_scene", 7.2),
            (16, 1165.0, 1260.0, "climax_scene", 8.9),
            (17, 1260.0, 1365.0, "climax_scene", 9.1),
            (18, 1365.0, 1465.0, "resolution", 9.3),
            (19, 1465.0, 1505.0, "outro_ad", 1.5),
        ]
        for cid, s, e, role, sc in second_half_specs:
            chapters.append(
                MacroChapter(
                    cid, 1, "V1", "conan.mp4", s, e, role, sc,
                    f"Second-half {role} {cid}",
                    [ProtectedSpan(s + 5.0, e - 5.0)],
                    [CandidateWindow(s, e, "full")],
                    depends_on=([cid - 1] if role != "outro_ad" else []),
                )
            )

        plan = solve_long_block_plan(
            chapters=chapters,
            total_src_dur=1505.0,
            keep_percent=40.0,
            final_speed=1.2,
        )
        self.assertGreaterEqual(len(plan.blocks), 2)
        self.assertLessEqual(len(plan.blocks), 4)
        # Must include Opening (< 350s) AND Case-Solving Ending (>= 1250s)!
        self.assertLess(plan.blocks[0].src_start, 350.0)
        self.assertGreaterEqual(plan.blocks[-1].src_end, 1250.0)
        self.assertLessEqual(plan.blocks[-1].src_end, 1465.0)
        # No single block is allowed to monopolize 100% of the 722.4s budget!
        for b in plan.blocks:
            self.assertLessEqual(b.src_duration_sec, plan.target_src_dur_sec * 0.76)

    def test_unconstrained_ai_atom_director_respects_any_cut_count_and_never_bridges_skipped_eyecatch(self):
        from review_engine.smart_condenser import (
            build_editorial_timeline_atoms,
            merge_readable_subtitle_cues,
            resolve_ai_atom_segments,
        )

        cues = [
            {"start": 2.0, "end": 4.0, "text": "Phải! Đúng vậy."},
            {"start": 5.0, "end": 18.0, "text": "Gần đây xảy ra nhiều vụ án từ sách hướng dẫn phạm tội."},
            {"start": 60.0, "end": 72.0, "text": "Wada Tatsumi định cho nổ khí gas tòa nhà lúc 4h chiều."},
            {"start": 72.5, "end": 82.0, "text": "Thậm chí trong đó còn có bản thiết kế kích nổ từ xa."},
            # [82.0 .. 87.5] is a 5.5s non-speech TV eyecatch bumper -> emitted as its own visual atom!
            {"start": 87.5, "end": 115.0, "text": "Mori ngủ gật vạch trần Wada muốn trả thù chính Hamanaka."},
            {"start": 120.0, "end": 155.0, "text": "Wada bấm kíp nổ không nổ, Conan chỉ ra máy lọc không khí và bắt Wada."},
        ]
        shots = [
            {"shot_id": "S001", "start": 0.0, "end": 20.0},
            {"shot_id": "S002", "start": 20.0, "end": 59.5},  # OP song
            {"shot_id": "S003", "start": 59.5, "end": 82.2},
            {"shot_id": "S004", "start": 82.2, "end": 87.4},  # Eyecatch door slam
            {"shot_id": "S005", "start": 87.4, "end": 160.0},
        ]
        u_atoms = build_utterance_atoms(cues, duration_sec=180.0)
        tl_atoms = build_editorial_timeline_atoms(u_atoms, shots, duration_sec=180.0)

        # Find speech atoms for: setup (5..18), bridge+plan (60..82), deduction (87.5..115), arrest (120..155)
        speech_atoms = [a for a in tl_atoms if a["kind"] == "speech"]
        self.assertEqual(len(speech_atoms), 6)
        # AI skips orphan opening 'Phải! Đúng vậy' [0], skips OP song, keeps [1], keeps [2..3] (60..82),
        # skips 5.5s eyecatch [82..87.5], keeps [4] (87.5..115), skips 5s pause [115..120], keeps [5] (120..155)!
        ai_segs = [
            {"start_atom": speech_atoms[1]["atom_id"], "end_atom": speech_atoms[1]["atom_id"], "role": "setup", "summary": "Nhận vụ án"},
            {"start_atom": speech_atoms[2]["atom_id"], "end_atom": speech_atoms[3]["atom_id"], "role": "core_scene", "summary": "Hồ sơ Wada & nổ khí gas"},
            {"start_atom": speech_atoms[4]["atom_id"], "end_atom": speech_atoms[4]["atom_id"], "role": "climax_scene", "summary": "Mori suy luận"},
            {"start_atom": speech_atoms[5]["atom_id"], "end_atom": speech_atoms[5]["atom_id"], "role": "resolution", "summary": "Tháo kíp nổ & bắt Wada"},
        ]
        resolved = resolve_ai_atom_segments(ai_segs, tl_atoms, duration_sec=180.0)
        # Preserves all 4 AI cuts (including short 13s clue segment) and NEVER bridges across the skipped 5.5s eyecatch!
        self.assertEqual(len(resolved), 4)
        self.assertGreaterEqual(resolved[0]["src_start"], 4.5)  # Skipped 'Phải! Đúng vậy'
        self.assertLessEqual(resolved[1]["src_end"], 82.5)
        self.assertGreaterEqual(resolved[2]["src_start"], 87.0)  # Eyecatch [82.5..87.0] cleanly excluded!
        self.assertGreaterEqual(resolved[3]["src_end"], 154.5)   # Full arrest ending preserved!

        # Verify subtitle fragment merger turns tiny 0.2s fragments into readable phrases without crossing blocks
        tiny_cues = [
            {"start": 0.0, "end": 0.20, "text": "Gần đây", "block_index": 1},
            {"start": 0.22, "end": 0.85, "text": "xảy ra nhiều vụ án.", "block_index": 1},
            {"start": 10.0, "end": 10.25, "text": "Đúng!", "block_index": 2},
        ]
        merged_cues = merge_readable_subtitle_cues(tiny_cues)
        self.assertEqual(len(merged_cues), 2)
        self.assertEqual(merged_cues[0]["text"], "Gần đây xảy ra nhiều vụ án.")
        self.assertGreaterEqual(merged_cues[1]["end"] - merged_cues[1]["start"], 0.55)

    def test_m1_sentence_and_dangling_opener_boundaries_across_movie_and_podcast(self):
        from review_engine.smart_condenser import (
            build_editorial_timeline_atoms,
            resolve_ai_atom_segments,
        )

        # Movie dialogue: completed sentence followed 80ms later by 'Ờ,' + new speaker turn
        movie_cues = [
            {"start": 10.00, "end": 14.20, "text": "Cốt truyện đầu tiên tôi bán ít nhất 10 năm trước là thiệt."},
            {"start": 14.28, "end": 14.55, "text": "Ờ,"},
            {"start": 14.65, "end": 16.80, "text": "dạ cô chú ơi cháu muốn hỏi nhà vệ sinh ở đâu?"},
        ]
        u_atoms = build_utterance_atoms(movie_cues, duration_sec=25.0)
        tl_atoms = build_editorial_timeline_atoms(u_atoms, shots=[], duration_sec=25.0)
        speech_tl = [a for a in tl_atoms if a["kind"] == "speech"]
        self.assertNotIn("Ờ", speech_tl[0]["text"])
        self.assertTrue(speech_tl[0]["text"].endswith("thiệt."))

        # Even if AI mistakenly includes the dangling 'Ờ,' atom at the end of a cut, resolver trims it!
        dangling_atoms = [
            {"atom_id": "a_0001", "index": 1, "kind": "speech", "source_id": "V1", "start": 10.0, "end": 14.2, "safe_in": 9.9, "safe_out": 14.24, "text": "Câu trước trọn vẹn."},
            {"atom_id": "a_0002", "index": 2, "kind": "speech", "source_id": "V1", "start": 14.28, "end": 14.55, "safe_in": 14.25, "safe_out": 14.60, "text": "Ờ,"},
            {"atom_id": "a_0003", "index": 3, "kind": "speech", "source_id": "V1", "start": 30.0, "end": 35.0, "safe_in": 29.8, "safe_out": 35.2, "text": "Câu tiếp theo ở cảnh sau."},
        ]
        res = resolve_ai_atom_segments(
            [{"start_atom": "a_0001", "end_atom": "a_0002", "role": "core_scene"}],
            dangling_atoms,
            duration_sec=40.0,
        )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["end_idx"], 1)
        self.assertAlmostEqual(res[0]["src_end"], 14.24, places=2)

        # Podcast Q&A: standalone short reply 'Không.' MUST remain its own selectable atom (never glued left or right!)
        podcast_cues = [
            {"start": 1.0, "end": 3.5, "text": "Anh có đồng ý với phương án đầu tư đó không?"},
            {"start": 3.7, "end": 4.2, "text": "Không."},
            {"start": 4.5, "end": 8.0, "text": "Vậy lý do lớn nhất khiến anh từ chối là gì?"},
        ]
        p_tl = [a for a in build_editorial_timeline_atoms(build_utterance_atoms(podcast_cues, 12.0), [], 12.0) if a["kind"] == "speech"]
        self.assertEqual([a["text"] for a in p_tl], [
            "Anh có đồng ý với phương án đầu tư đó không?",
            "Không.",
            "Vậy lý do lớn nhất khiến anh từ chối là gì?",
        ])

    def test_m2_merges_adjacent_breath_pause_but_never_restores_skipped_podcast_stumble_or_cross_source(self):
        from review_engine.smart_condenser import resolve_ai_atom_segments

        # 1) Climax adjacent breath pause (1.86s, zero omitted atoms) -> merged cleanly when within budget!
        climax_atoms = [
            {"atom_id": "a_0001", "index": 1, "kind": "speech", "source_id": "V1", "start": 100.0, "end": 115.35, "safe_in": 99.8, "safe_out": 115.63, "text": "Đúng, mục tiêu của hắn chính là ông đó."},
            {"atom_id": "a_0002", "index": 2, "kind": "speech", "source_id": "V1", "start": 117.71, "end": 130.0, "safe_in": 117.49, "safe_out": 130.2, "text": "Vậy thì kíp nổ mà chúng ta đang tìm đang ở đây."},
        ]
        merged_climax = resolve_ai_atom_segments(
            [
                {"start_atom": "a_0001", "end_atom": "a_0001", "role": "climax_scene"},
                {"start_atom": "a_0002", "end_atom": "a_0002", "role": "climax_scene"},
            ],
            climax_atoms,
            duration_sec=150.0,
            target_src_budget=35.0,
        )
        self.assertEqual(len(merged_climax), 1)
        self.assertAlmostEqual(merged_climax[0]["src_start"], 99.8, places=2)
        self.assertAlmostEqual(merged_climax[0]["src_end"], 130.2, places=2)

        # 2) Podcast verbal stumble / negation ('ờm nói lại nha' = 0.30s or 1.4s skipped atom a_0002) -> NEVER restored!
        podcast_atoms = [
            {"atom_id": "a_0001", "index": 1, "kind": "speech", "source_id": "V1", "start": 0.0, "end": 5.0, "safe_in": 0.0, "safe_out": 5.05, "text": "Điểm mấu chốt đầu tiên là tốc độ."},
            {"atom_id": "a_0002", "index": 2, "kind": "speech", "source_id": "V1", "start": 5.10, "end": 5.32, "safe_in": 5.08, "safe_out": 5.34, "text": "ờm khoan"},
            {"atom_id": "a_0003", "index": 3, "kind": "speech", "source_id": "V1", "start": 5.36, "end": 10.0, "safe_in": 5.35, "safe_out": 10.2, "text": "Chúng ta phải tối ưu từng khâu nhỏ nhất."},
        ]
        kept_podcast = resolve_ai_atom_segments(
            [
                {"start_atom": "a_0001", "end_atom": "a_0001"},
                {"start_atom": "a_0003", "end_atom": "a_0003"},
            ],
            podcast_atoms,
            duration_sec=15.0,
        )
        # Even though gap is only 0.30s, a_0002 was intentionally skipped -> MUST stay 2 separate segments!
        self.assertEqual(len(kept_podcast), 2)
        self.assertLessEqual(kept_podcast[0]["src_end"], 5.05)
        self.assertGreaterEqual(kept_podcast[1]["src_start"], 5.35)

        # 3) Multi-source isolation: V1 and V2 NEVER merge even with adjacent indices and 0.1s gap
        multi_atoms = [
            {"atom_id": "a_0001", "index": 1, "kind": "speech", "source_id": "V1", "start": 0.0, "end": 5.0, "safe_in": 0.0, "safe_out": 5.0, "text": "Clip 1"},
            {"atom_id": "a_0002", "index": 2, "kind": "speech", "source_id": "V2", "start": 5.05, "end": 10.0, "safe_in": 5.05, "safe_out": 10.0, "text": "Clip 2"},
        ]
        kept_multi = resolve_ai_atom_segments(
            [{"start_atom": "a_0001", "end_atom": "a_0001"}, {"start_atom": "a_0002", "end_atom": "a_0002"}],
            multi_atoms,
            duration_sec=20.0,
        )
        self.assertEqual(len(kept_multi), 2)

    def test_m3_sports_2s_visual_atom_emitted_and_6s_omitted_gap_audited_in_dossier(self):
        from review_engine.smart_condenser import (
            SmartCondensePlanner,
            build_editorial_timeline_atoms,
            resolve_ai_atom_segments,
        )

        # 2.0s silent sports goal strike [5.05..7.10] (< old 2.5s threshold, >= new 1.8s threshold)
        cues = [
            {"start": 1.0, "end": 5.0, "text": "Cầu thủ số 10 dẫn bóng sát vòng cấm!"},
            {"start": 7.15, "end": 11.0, "text": "Vào rồi! Cú sút xa không thể cản phá!"},
            {"start": 18.0, "end": 24.0, "text": "Pha lập công ấn định chiến thắng nghẹt thở."},
        ]
        tl = build_editorial_timeline_atoms(build_utterance_atoms(cues, 30.0), [{"start": 0.0, "end": 30.0}], 30.0)
        visual_atoms = [a for a in tl if a["kind"] == "visual" and 4.5 <= a["start"] <= 7.2]
        self.assertEqual(len(visual_atoms), 1)

        # 6.8s omitted gap between 11.1s and 17.9s (< old 12s threshold, >= new 5s threshold) MUST appear in QC dossier
        speech_only = [a for a in tl if a["kind"] == "speech"]
        segs = resolve_ai_atom_segments(
            [
                {"start_atom": speech_only[0]["atom_id"], "end_atom": speech_only[1]["atom_id"]},
                {"start_atom": speech_only[2]["atom_id"], "end_atom": speech_only[2]["atom_id"]},
            ],
            tl,
            duration_sec=30.0,
        )
        dossier_txt, _, _ = SmartCondensePlanner._build_editorial_qc_dossier(segs, tl, dur=30.0, target_src_sec=15.0)
        self.assertIn("✂️ Bỏ", dossier_txt)

    def test_m4_speed_scaled_tail_pad_and_strict_subtitle_invariants(self):
        from review_engine.smart_condenser import (
            apply_safe_final_tail_pad,
            enforce_subtitle_invariants,
        )

        tl = [
            {"atom_id": "a_0001", "index": 1, "kind": "speech", "source_id": "V1", "start": 10.0, "end": 20.0, "safe_in": 9.8, "safe_out": 20.22, "text": "Anh bị bắt, mau theo chúng tôi về đồn."},
            {"atom_id": "a_0002", "index": 2, "kind": "visual", "source_id": "V1", "start": 21.0, "end": 80.0, "safe_in": 21.0, "safe_out": 80.0, "text": "[HÌNH ẢNH / NHẠC ED]"},
        ]
        segs = [{"source_id": "V1", "start_idx": 1, "end_idx": 1, "src_start": 9.8, "src_end": 20.22, "role": "resolution", "summary": "Kết"}]
        padded = apply_safe_final_tail_pad(segs, tl, duration_sec=80.0, final_speed=1.2, target_out_tail_sec=0.45)
        # 20.0 + 0.45 * 1.2 = 20.54s (capped well before ED start at 21.0 - 0.05 = 20.95s)
        self.assertAlmostEqual(padded[-1]["src_end"], 20.54, places=2)

        # If next junk atom starts immediately at 20.30s, tail pad stops safely at 20.25s!
        tl_tight = [
            tl[0],
            {"atom_id": "a_0002", "index": 2, "kind": "speech", "source_id": "V1", "start": 20.30, "end": 25.0, "safe_in": 20.26, "safe_out": 25.0, "text": "Hãy subscribe kênh nhé!"},
        ]
        padded_tight = apply_safe_final_tail_pad(segs, tl_tight, duration_sec=30.0, final_speed=1.5, target_out_tail_sec=0.45)
        self.assertLessEqual(padded_tight[-1]["src_end"], 20.25)

        # Subtitle invariants: 13ms overlap + simultaneous 0ms start cues -> 0 overlaps and 0 <=0ms cues!
        messy_cues = [
            {"start": 9.523, "end": 10.636, "text": "cũng được tháo ra cách đây vài phút."},
            {"start": 10.623, "end": 11.273, "text": "Hả?"},  # 13ms overlap!
            {"start": 15.000, "end": 15.400, "text": "Chết tiệt!"},
            {"start": 15.010, "end": 16.100, "text": "Tại sao không nổ?"},  # Near-simultaneous start!
        ]
        clean = enforce_subtitle_invariants(messy_cues, total_out_dur_sec=16.0, epsilon_sec=0.02)
        self.assertEqual(len(clean), 3)  # Simultaneous pair safely merged instead of creating negative cue!
        for i, c in enumerate(clean):
            self.assertGreaterEqual(c["start"], 0.0)
            self.assertGreater(c["end"] - c["start"], 0.10)
            self.assertLessEqual(c["end"], 16.0)
            if i > 0:
                self.assertLessEqual(clean[i - 1]["end"], c["start"] - 0.019)

    def test_m5_pipeline_cache_fingerprint_invalidates_stale_unversioned_cache(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from review_engine.pipeline import ReviewPipeline

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_mp4 = tdir / "vid.mp4"
            fake_mp4.write_bytes(b"fake_mp4_bytes_12345")
            # Write legacy unversioned list cache -> MUST be ignored and refreshed!
            cache_file = tdir / "whisper_source_cues.json"
            cache_file.write_text(json.dumps([{"start": 0.0, "end": 1.0, "text": "OLD_STALE_CACHE"}]), encoding="utf-8")

            fresh_cues = [{"start": 1.0, "end": 3.0, "text": "FRESH_EXTRACTED_CUE"}]
            pipe = ReviewPipeline.__new__(ReviewPipeline)
            pipe.cfg = {"whisper_model": "small", "whisper_device": "cpu"}
            with patch("review_engine.pipeline.VoiceEngine.extract_word_aligned_cues", return_value=fresh_cues) as mock_ext:
                res1 = pipe._load_or_extract_source_cues({"source_video": str(fake_mp4)}, tdir, language="vi")
                self.assertEqual(res1, fresh_cues)
                self.assertEqual(mock_ext.call_count, 1)

                # Second call with identical file & config hits fingerprinted cache without re-running Whisper!
                res2 = pipe._load_or_extract_source_cues({"source_video": str(fake_mp4)}, tdir, language="vi")
                self.assertEqual(res2, fresh_cues)
                self.assertEqual(mock_ext.call_count, 1)

    def test_m6_two_rule_speech_protected_vs_nonspeech_skip_and_strip_tail_preview(self):
        from review_engine.smart_condenser import (
            build_editorial_timeline_atoms,
            enforce_anti_strike_breathing_gaps,
            trim_tail_episode_preview,
        )

        # Rule 1 + Rule 2 test:
        # - [100.0 .. 132.0] = 32s continuous conversation (all pauses < 1.0s) -> ZERO words deleted!
        # - [132.0 .. 136.0] = 4.0s pure non-speech pause -> MUST skip ~3s inside this pause!
        # - [136.0 .. 154.0] = 18s follow-up dialogue -> 100% preserved!
        # - [200.0 .. 245.0] = 45s pure visual/action scene (0 speech) -> MUST split ~18s play + ~3.2s skip!
        cues = [
            {"start": 100.0, "end": 110.5, "text": "Nha sĩ đó nhận cuộc hẹn của"},
            {"start": 110.6, "end": 121.2, "text": "bệnh nhân đến tận 12 giờ trưa đúng không?"},
            {"start": 121.7, "end": 132.0, "text": "Tại vì anh ta là nhân chứng quan trọng trong vụ đánh người."},
            # 4.0s pure silence [132.0 .. 136.0] -> clean non-speech skip!
            {"start": 136.0, "end": 154.0, "text": "Trong túi tư trang của Akira có sẵn găng tay và dây thừng gây án."},
            # Episode closing sunset + leaked pre-marker RX7 preview + explicit preview marker at 1458s:
            {"start": 1425.0, "end": 1434.8, "text": "Hôm nay chúng ta đã giải quyết xong cả 3 vụ án rồi."},
            {"start": 1436.3, "end": 1445.0, "text": "Đó chính là xe RX7FD3S của Zero đúng không Hagiwara?"},
            {"start": 1445.5, "end": 1457.4, "text": "Cẩn thận nhé Zero, đạp ga đi!"},
            {"start": 1458.2, "end": 1475.0, "text": "Tập tiếp theo của Conan: Học viện cảnh sát."},
        ]
        shots = [
            {"shot_id": "S01", "start": 100.0, "end": 155.0},
            {"shot_id": "S02", "start": 200.0, "end": 218.0},
            {"shot_id": "S03", "start": 218.0, "end": 245.0},
            {"shot_id": "S04", "start": 1424.0, "end": 1435.1},
            {"shot_id": "S05", "start": 1435.1, "end": 1458.1},
            {"shot_id": "S06", "start": 1458.1, "end": 1500.0},
        ]
        tl = build_editorial_timeline_atoms(build_utterance_atoms(cues, 1500.0), shots, 1500.0)
        raw_segs = [
            {
                "source_id": "V1",
                "start_idx": 1,
                "end_idx": next(a["index"] for a in tl if "dây thừng" in a["text"]),
                "src_start": 100.0,
                "src_end": 154.2,
                "role": "core_scene",
                "summary": "Hội thoại dài + khoảng lặng",
            },
            {
                "source_id": "V1",
                "start_idx": next(a["index"] for a in tl if a["kind"] == "visual" and a["start"] >= 190.0),
                "end_idx": next(a["index"] for a in tl if a["kind"] == "visual" and a["end"] >= 240.0),
                "src_start": 200.0,
                "src_end": 245.0,
                "role": "core_scene",
                "summary": "Cảnh hành động không lời",
            },
            {
                "source_id": "V1",
                "start_idx": next(a["index"] for a in tl if "3 vụ án" in a["text"]),
                "end_idx": next(a["index"] for a in tl if "đạp ga" in a["text"]),
                "src_start": 1424.8,
                "src_end": 1457.6,
                "role": "resolution",
                "summary": "Kết tập",
            },
        ]

        trimmed = trim_tail_episode_preview(raw_segs, tl, duration_sec=1500.0, shot_catalog={"shots": shots})
        self.assertLessEqual(trimmed[-1]["src_end"], 1435.2)

        split_segs = enforce_anti_strike_breathing_gaps(trimmed, tl, duration_sec=1500.0, shot_catalog={"shots": shots})

        # 1) Continuous 32s speech [100..132] MUST split cleanly on a complete sentence boundary <= 22.5s (no >1-min blobs!)
        dlg_segs = [s for s in split_segs if s["src_end"] < 190.0]
        self.assertGreaterEqual(len(dlg_segs), 3)
        for ds in dlg_segs:
            self.assertLessEqual(ds["src_end"] - ds["src_start"], 22.5)
        # Verify every split segment stays <= 22.5s without deleting spoken sentences via mechanical 2-3s skips
        for i in range(len(dlg_segs) - 1):
            self.assertGreaterEqual(dlg_segs[i + 1]["src_start"], dlg_segs[i]["src_end"] - 0.05)
        for c in cues[:4]:
            covered = any(ds["src_start"] <= c["start"] + 0.02 and ds["src_end"] >= c["end"] - 0.02 for ds in dlg_segs)
            self.assertTrue(covered, f"Spoken cue '{c['text']}' MUST NEVER be cut!")

        # 2) Pure visual 45s scene [200..245] strictly split into <= 20s runs with >= 2.8s skips!
        vis_segs = [s for s in split_segs if 199.0 <= s["src_start"] and s["src_end"] <= 246.0]
        self.assertGreaterEqual(len(vis_segs), 2)
        for vs in vis_segs:
            self.assertLessEqual(vs["src_end"] - vs["src_start"], 20.5)


if __name__ == "__main__":
    unittest.main()
