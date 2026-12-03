"""Pass 2 & Pass 3 — Shot-First Adaptive Editorial Brain (Chronological & Non-Linear).

- Pass 2 (`prefer_tier="high"`): Designs bespoke angle, structure, persona, and pacing
  for this specific video (zero cookie-cutter templates).
- Pass 3A (`prefer_tier="low"`): Writes natural spoken-word Micro-Beats (15–28 words ≈ 4–7s)
  and DIRECTLY selects exact `shot_ids` from `shot_catalog.json` (never guesses random timestamps!).
  - In `chronological` mode: follows narrative order cleanly.
  - In `non_linear` mode (silent / visual-only / highlight): writes the strongest content
    freely first, then picks the best-matching `shot_ids` from anywhere in the catalog.
- Pass 3B (`prefer_tier="low"`, optional via `fast_brain=False`): Self-Critic audits
  spoken-word naturalness, fact-checks against source, and verifies `shot_ids` match.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from core.config_manager import atomic_write_json
from review_engine.contracts import (
    FrozenVisualPlan,
    apply_narration_patches,
    find_lawyer_hedges,
    find_meta_leakage,
    freeze_visual_plan,
    strip_meta_leakage_sentences,
    validate_hook_lock,
)
from review_engine.llm_client import LLMClient

logger = logging.getLogger("AdaptiveStoryteller")

WORDS_PER_SEC = {
    "vi": 4.0,
    "en": 2.75,
    "ja": 4.5,
    "ko": 3.2,
}


def snap_insert_to_complete_sentence(
    target_start: float,
    target_end: float,
    srt_cues: list[dict[str, Any]],
    src_duration: float,
    min_dur: float = 1.6,
    max_dur: float = 7.0,
) -> tuple[float, float] | None:
    """Snap an original_insert [start, end] to exact complete sentence boundaries in source.srt."""
    if not srt_cues:
        return None
    mid = (target_start + target_end) / 2.0
    overlapping = [i for i, c in enumerate(srt_cues) if c["end"] >= target_start - 0.5 and c["start"] <= target_end + 0.5]
    if not overlapping:
        best_i = min(range(len(srt_cues)), key=lambda i: abs(((srt_cues[i]["start"] + srt_cues[i]["end"]) / 2.0) - mid))
        if abs(srt_cues[best_i]["start"] - mid) > 5.0:
            return None
        overlapping = [best_i]

    i0, i1 = overlapping[0], overlapping[-1]

    def _ends_sentence(txt: str) -> bool:
        t = (txt or "").strip()
        return bool(t) and t[-1] in ".!?…\""

    while i0 > 0:
        prev, cur = srt_cues[i0 - 1], srt_cues[i0]
        if _ends_sentence(prev["text"]) or (cur["start"] - prev["end"]) >= 0.45:
            break
        if srt_cues[i1]["end"] - prev["start"] > max_dur:
            break
        i0 -= 1

    while i1 < len(srt_cues) - 1:
        cur, nxt = srt_cues[i1], srt_cues[i1 + 1]
        if _ends_sentence(cur["text"]) or (nxt["start"] - cur["end"]) >= 0.45:
            break
        if nxt["end"] - srt_cues[i0]["start"] > max_dur:
            break
        i1 += 1

    s = max(0.0, srt_cues[i0]["start"] - 0.12)
    e = min(src_duration, srt_cues[i1]["end"] + 0.22)
    dur = e - s
    if dur < min_dur or dur > max_dur:
        return None
    return (round(s, 2), round(e, 2))


class AdaptiveStorytellerAI:
    """Shot-First Adaptive Editorial Brain (Pass 2 + Pass 3)."""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def create_editorial_and_script(
        self,
        job_dir: str | Path,
        comprehension: dict[str, Any],
        shot_catalog: dict[str, Any],
        target_duration_sec: float = 240.0,
        language: str = "vi",
        user_angle_hint: str = "",
        allow_original_inserts: bool = True,
        max_original_inserts: int = 3,
        original_audio_mode: str = "smart_inserts",  # off | smart_inserts | hybrid_50_50 | ambient_bed
        hook_mode: str = "original_cold_open",       # off | original_cold_open | ai_hook
        hook_duration_sec: float = 5.0,
        pacing_preset: str = "review",               # cinematic | review | sports
        available_voices: list[dict[str, Any]] | None = None,
        srt_cues: list[dict[str, Any]] | None = None,
        fast_brain: bool = False,
        max_quality_ai: bool = False,
        variant_history: list[dict[str, Any]] | None = None,
        run_index: int = 1,
        force: bool = False,
    ) -> dict[str, Any]:
        job_path = Path(job_dir)
        job_path.mkdir(parents=True, exist_ok=True)
        plan_file = job_path / "editorial_plan_v3.json"
        script_file = job_path / "script_beats_v3.json"

        src_dur = float(comprehension.get("duration_sec") or 60.0)
        eff_target = max(35.0, min(float(target_duration_sec), max(45.0, src_dur * 1.15)))
        prof = comprehension.get("content_profile") or {}
        narrative_mode = str(comprehension.get("narrative_mode") or prof.get("narrative_mode") or "chronological")

        # Deterministic Visual Budget Allocator (Sol R5 Video #2 & Video #3 contracts):
        # Honors GUI % target (`target_duration_sec`) as desired length while clamping strictly to real usable good footage!
        work_comp = dict(comprehension)
        if narrative_mode == "multi_compilation":
            from review_engine.narrative_policy import allocate_compilation_budgets

            comp_budget = allocate_compilation_budgets(
                shot_groups=comprehension.get("shot_groups") or [],
                shot_catalog=shot_catalog,
                user_target_sec=eff_target,
                language=language,
                unusable_shot_ids=set(prof.get("unusable_shot_ids") or []),
            )
            if comp_budget.get("effective_target_sec", 0.0) >= 12.0:
                logger.info(
                    "📏 [Visual Budget Allocator - Multi] Mục tiêu GUI=%.0fs → Khóa thực tế=%.0fs (hình hợp lệ=%.0fs, tối đa ~%d từ).",
                    eff_target,
                    comp_budget["effective_target_sec"],
                    comp_budget["total_usable_sec"],
                    comp_budget["total_max_words"],
                )
                eff_target = float(comp_budget["effective_target_sec"])
            work_comp["compilation_budget"] = comp_budget
        elif narrative_mode == "non_linear":
            from review_engine.narrative_policy import allocate_single_nosub_budget

            nosub_budget = allocate_single_nosub_budget(
                shot_groups=comprehension.get("shot_groups") or [],
                user_target_sec=eff_target,
                language=language,
            )
            if not nosub_budget.get("insufficient_footage") and nosub_budget.get("effective_target_sec", 0.0) >= 15.0:
                logger.info(
                    "📏 [Visual Budget Allocator - NoSub] Mục tiêu GUI=%.0fs → Khóa thực tế=%.0fs (hình đẹp va>=6=%.0fs, giữ %d/%d nhóm).",
                    eff_target,
                    nosub_budget["effective_target_sec"],
                    nosub_budget["usable_good_sec"],
                    len(nosub_budget["filtered_groups"]),
                    len(comprehension.get("shot_groups") or []),
                )
                eff_target = float(nosub_budget["effective_target_sec"])
                if len(nosub_budget["filtered_groups"]) >= 4:
                    work_comp["shot_groups"] = nosub_budget["filtered_groups"]
            work_comp["nosub_budget"] = nosub_budget

        comprehension = work_comp
        wps = WORDS_PER_SEC.get(language.lower(), 3.2)
        target_words = int(round(eff_target * wps))
        o_mode = (original_audio_mode or "smart_inserts").strip().lower()
        if o_mode == "hybrid_50_50":
            eff_allow_inserts = True
            max_original_inserts = max(8, max_original_inserts)
        elif o_mode == "smart_inserts":
            # Always honor user's Hook Middle choice (works for BOTH dialogue videos AND silent/music visual highlights!)
            eff_allow_inserts = bool(allow_original_inserts)
        else:
            eff_allow_inserts = False
        history = variant_history or []

        # --- PASS 2: EDITORIAL STRATEGIST (HIGH/MAX TIER — short & creative, guaranteed distinct per run) ---
        p2_tier = "max" if max_quality_ai else "high"
        logger.info("🧠 [Pass 2 - %s | Bản #%d] Bộ óc Biên tập viên đang sáng tạo góc nhìn MỚI (mode=%s, pacing=%s)...", p2_tier.upper(), run_index, narrative_mode, pacing_preset)
        editorial_plan = self._pass2_editorial_strategist(
            job_dir=str(job_path),
            comprehension=comprehension,
            narrative_mode=narrative_mode,
            target_duration_sec=eff_target,
            target_words=target_words,
            language=language,
            user_angle_hint=user_angle_hint,
            available_voices=available_voices,
            variant_history=history,
            run_index=run_index,
            max_quality_ai=max_quality_ai,
        )
        atomic_write_json(plan_file, editorial_plan)

        # --- PASS 3A: MICRO-BEAT WRITER + DIRECT SHOT PICKER (medium/high tier for natural human voice!) ---
        p3a_tier = "high" if max_quality_ai else "medium"
        logger.info("✍️ [Pass 3A - %s | Bản #%d] Đang viết Micro-Beats & chọn shot_ids mới (~%d từ)...", p3a_tier.upper(), run_index, target_words)
        shot_start_map = {
            str(s.get("shot_id")): float(s.get("start") or 0.0)
            for s in (shot_catalog.get("shots") or [])
            if isinstance(s, dict) and s.get("shot_id")
        }
        cand_hooks: list[str] = []
        for sid in list(editorial_plan.get("hook_shot_ids") or []) + list(prof.get("best_hook_shot_ids") or []):
            if sid in shot_start_map and sid not in cand_hooks:
                cand_hooks.append(sid)
        non_intro_hooks = [sid for sid in cand_hooks if src_dur >= 90.0 and shot_start_map[sid] >= src_dur * 0.15]

        draft_script: dict[str, Any] = {}
        hook_retry_warning = ""
        for p3_try in range(1, 3):
            draft_script = self._pass3a_write_beats(
                job_dir=str(job_path),
                comprehension=comprehension,
                editorial_plan=editorial_plan,
                narrative_mode=narrative_mode,
                target_duration_sec=eff_target,
                target_words=target_words,
                language=language,
                allow_original_inserts=eff_allow_inserts,
                max_original_inserts=max_original_inserts,
                original_audio_mode=o_mode,
                pacing_preset=pacing_preset,
                variant_history=history,
                run_index=run_index,
                max_quality_ai=(max_quality_ai if p3_try == 1 else False),
                hook_retry_warning=hook_retry_warning,
            )
            beats_out = draft_script.get("beats") if isinstance(draft_script, dict) and isinstance(draft_script.get("beats"), list) else []
            if len(beats_out) < 3:
                logger.warning("⚠️ [Pass 3A] Lần %d trả về %d Beat (quá ít/rỗng) → Tự động gọi lại Pass 3A...", p3_try, len(beats_out))
                continue
            # Verify Beat 1 satisfies HookLock AND does not fall back to boring 0:00–15% intro on single-link videos!
            if p3_try == 1 and narrative_mode in ("chronological", "non_linear") and isinstance(beats_out[0], dict):
                from review_engine.contracts import build_hook_lock
                valid_sid_set = set(shot_start_map.keys()) if shot_start_map else None
                tmp_lock = build_hook_lock(editorial_plan, comprehension, valid_shot_ids=valid_sid_set)
                h_errs = validate_hook_lock(beats_out, tmp_lock)
                b1_sids = [sid for sid in (beats_out[0].get("shot_ids") or []) if sid in shot_start_map]
                in_boring_intro = bool(non_intro_hooks and b1_sids and all(shot_start_map[sid] < src_dur * 0.15 for sid in b1_sids))
                if h_errs or in_boring_intro:
                    req_list = list(tmp_lock.required_shot_ids) if (tmp_lock and tmp_lock.required_shot_ids) else non_intro_hooks[:4]
                    logger.warning(
                        "⚠️ [Pass 3A Contract Gate] Beat 1 vi phạm HookLock (%s | shots=%s) → Tự động gọi lại Pass 3A ép đúng Hook %s!",
                        h_errs or ["BORING_INTRO"],
                        b1_sids,
                        req_list[:4],
                    )
                    hook_retry_warning = (
                        f"LẦN TRƯỚC BẠN ĐÃ VI PHẠM HOOKLOCK: Beat 1 dùng {b1_sids} thay vì Hook đã chốt {req_list[:4]}! "
                        f"LẦN NÀY BẮT BUỘC BEAT 1 PHẢI chọn shot từ danh sách cao trào {req_list[:4]} "
                        f"và viết lời giật tít (flash-forward) đúng về cảnh cao trào đó, RỒI MỚI quay về diễn biến chính từ Beat 2/3!"
                    )
                    continue
            break

        # --- FREEZE VISUAL PLAN BEFORE PASS 3B (P0-1: Pass 3B is strictly narration-only, FORBIDDEN from overwriting shot_ids!) ---
        is_codex_backend = str(getattr(self.llm, "backend", "") or "").lower() in ("codex", "openai")
        has_valid_draft = isinstance(draft_script, dict) and isinstance(draft_script.get("beats"), list) and len(draft_script["beats"]) >= 3
        frozen_visual_plan = freeze_visual_plan(
            draft_script=draft_script,
            editorial_plan=editorial_plan,
            shot_catalog=shot_catalog,
            narrative_mode=narrative_mode,
            comprehension=comprehension,
            revision=1,
        ) if has_valid_draft else None
        if frozen_visual_plan is not None:
            hook_errs = validate_hook_lock(draft_script.get("beats") or [], frozen_visual_plan.hook_lock)
            if hook_errs:
                logger.warning("⚠️ [Contract Gate] Cảnh báo HookLock sau Pass 3A: %s", hook_errs)

        if ((fast_brain or is_codex_backend) and not max_quality_ai) or (not has_valid_draft):
            if is_codex_backend and not fast_brain:
                logger.info("⚡ [Tối ưu tốc độ] Bỏ qua Pass 3B thừa trên Codex CLI (tiết kiệm 3–6 phút & ~35% token) → Chuyển thẳng sang tạo giọng & dựng hình!")
            final_script = draft_script
        else:
            logger.info("🔍 [Pass 3B - %s] Bộ óc Đạo diễn Kiểm duyệt đang chuốt văn nói (đã khóa cứng hình ảnh FrozenVisualPlan)...", "MAX QUALITY" if max_quality_ai else "Standard")
            final_script = self._pass3b_self_critic(
                job_dir=str(job_path),
                comprehension=comprehension,
                editorial_plan=editorial_plan,
                draft_script=draft_script,
                narrative_mode=narrative_mode,
                target_words=target_words,
                language=language,
                compact_patch=is_codex_backend,
                frozen_plan=frozen_visual_plan,
            )

        final_script = self._sanitize_script(
            script=final_script,
            editorial_plan=editorial_plan,
            shot_catalog=shot_catalog,
            comprehension=comprehension,
            narrative_mode=narrative_mode,
            allow_original_inserts=eff_allow_inserts,
            max_original_inserts=max_original_inserts,
            hook_mode=hook_mode,
            hook_duration_sec=hook_duration_sec,
            srt_cues=srt_cues or [],
        )
        if frozen_visual_plan is not None:
            post_hook_errs = validate_hook_lock(final_script.get("beats") or [], frozen_visual_plan.hook_lock)
            if post_hook_errs:
                logger.warning("⚠️ [Post-Sanitize Contract Check] %s", post_hook_errs)
                final_script["contract_warnings"] = post_hook_errs
        atomic_write_json(script_file, final_script)
        return {"editorial_plan": editorial_plan, "script": final_script}

    def _pass2_editorial_strategist(
        self,
        job_dir: str,
        comprehension: dict[str, Any],
        narrative_mode: str,
        target_duration_sec: float,
        target_words: int,
        language: str,
        user_angle_hint: str,
        available_voices: list[dict[str, Any]] | None = None,
        variant_history: list[dict[str, Any]] | None = None,
        run_index: int = 1,
        max_quality_ai: bool = False,
        hook_retry_warning: str = "",
    ) -> dict[str, Any]:
        profile = comprehension.get("content_profile") or {}
        raw_groups = comprehension.get("shot_groups") or []

        def _grp_score(g: dict[str, Any]) -> float:
            if g.get("peak_score") is not None:
                return float(g["peak_score"])
            va = float(g.get("visual_appeal") or g.get("intensity") or 6)
            it = float(g.get("intensity") or 5)
            return round(va * 0.65 + it * 0.35, 1)

        # Structurally prune boring low-appeal filler groups (<= 4.5) when enough peak S/A scenes exist!
        high_groups = [g for g in raw_groups if _grp_score(g) >= 6.5]
        groups = [g for g in raw_groups if _grp_score(g) >= 5.0] if len(high_groups) >= 8 else raw_groups
        tier_s_ids = [g["group_id"] for g in groups if _grp_score(g) >= 8.0]
        tier_a_ids = [g["group_id"] for g in groups if 6.5 <= _grp_score(g) < 8.0]

        compact_groups = [
            {
                "g": g["group_id"],
                "tier": g.get("tier") or ("S" if _grp_score(g) >= 8.0 else ("A" if _grp_score(g) >= 6.5 else "B")),
                "climax": bool(g.get("is_climax")),
                "score": _grp_score(g),
                "v_role": g.get("visual_role") or "broll",
                "shots": g["shot_ids"],
                "vis": str(g.get("visual_summary") or "")[:120],
                "story": str(g.get("story_meaning") or "")[:120],
                "hook_detail": str(g.get("human_hook_detail") or "")[:120],
                "dlg": str(g.get("dialogue_snippets") or "")[:160],
            }
            for g in groups
        ]

        extra_mode_block = ""
        if narrative_mode == "multi_compilation":
            briefs = comprehension.get("per_source_brief") or []
            c_budget = (comprehension.get("compilation_budget") or {}).get("per_source") or {}
            extra_mode_block = (
                "\n📋 BẢN SẮC TỪNG CLIP (`per_source_brief` — dùng chi tiết riêng này để KHÔNG lặp khuôn):\n"
                f"{json.dumps(briefs, ensure_ascii=False)}\n"
                "📏 TRẦN NGÂN SÁCH HÌNH THẬT TỪNG CLIP (ĐÂY LÀ TRẦN TỐI ĐA, KHÔNG ÉP TIÊU HẾT!):\n"
                f"{json.dumps(c_budget, ensure_ascii=False)}\n"
                "- Thiết kế 1 `compilation_spine` (sợi dây liên kết chung cho cả bộ clip) và gán cho mỗi `Vk` 1 `unique_contribution` KHÁC NHAU (bỏ thẳng các giai đoạn chuẩn bị/soi gương lặp lại!).\n"
            )
        elif narrative_mode == "non_linear":
            nsub_type = str(profile.get("nosub_subtype") or "highlight_showcase").strip().lower()
            if nsub_type == "process_transformation":
                extra_mode_block = (
                    "\n🎨 NHÁNH BIẾN HÌNH / QUY TRÌNH (`process_transformation`):\n"
                    "- Beat 1: Hook bằng cảnh thành phẩm/cao trào mãn nhãn nhất.\n"
                    "- Beat 2 (TỐI ĐA 1 BEAT): Cảnh Before / phác thảo ban đầu siêu gọn tạo tương phản.\n"
                    "- Các Beat tiếp theo: ĐI XUÔI THỜI GIAN qua đúng các mốc khó/đẹp/phản ứng KHÁC BIỆT NHAU → kết bằng màn lột xác thành phẩm (bỏ sạch nhật ký thao tác lặp đi lặp lại!).\n"
                )
            else:
                extra_mode_block = (
                    "\n⚡ NHÁNH HIGHLIGHT THUẦN (`highlight_showcase`): Đi THẲNG vào các pha đắt giá nhất, cắt sạch đoạn rườm rà!\n"
                )
        else:
            extra_mode_block = (
                "\n⏱️ LUẬT SETUP TỐI ĐA 1 BEAT (CHẾ ĐỘ CÓ SUB):\n"
                "- Beat 1 (hoặc 1–2): Hook cao trào đắt giá nhất.\n"
                "- TỐI ĐA 1 BEAT kế tiếp (~4–6 giây): Giới thiệu siêu gọn bối cảnh đủ hiểu chuyện gì sắp xảy ra (cắt sạch đoạn chào hỏi/giới thiệu rông dài đầu video gốc!).\n"
                "- Ngay từ Beat sau đó: Vào THẲNG biến cố / nội dung chính theo đúng trình tự thời gian đến kết thúc!\n"
            )

        story_bible = comprehension.get("story_bible") if isinstance(comprehension.get("story_bible"), dict) else {}
        story_arch = str(story_bible.get("story_archetype") or profile.get("story_archetype") or "").strip().lower()
        archetype_guidance = {
            "action_drama": "THỂ LOẠI HÀNH ĐỘNG / DRAMA ĐỜI THỰC: Dựng mạch theo diễn biến xung đột thật từ thoại & hành động, giữ nhịp tò mò sắc bén — CẤM tả cử chỉ tay chân kiểu camera an ninh.",
            "storytelling_doc": "THỂ LOẠI KỂ CHUYỆN / TÀI LIỆU: Dựng mạch theo hành trình nhân vật, chi tiết đắt giá và chuyển biến cảm xúc từ lời kể gốc — hình ảnh làm điểm nhấn.",
            "explainer_guide": "THỂ LOẠI GIỚI THIỆU / GIẢI THÍCH KIẾN THỨC: Dựng mạch theo câu hỏi tò mò → sự thật/ý chính bất ngờ → ví dụ/bằng chứng → đúc kết giá trị — KHÔNG ép thành drama cãi vã, KHÔNG tả người ngồi nói trước camera!",
            "commentary_review": "THỂ LOẠI BÌNH LUẬN / PHÂN TÍCH / REVIEW: Dựng mạch theo quan điểm trung tâm, lập luận sắc sảo và dẫn chứng nổi bật của người nói — giữ góc nhìn cá nhân có chiều sâu.",
        }.get(story_arch, "")
        bible_block = ""
        if story_bible:
            bible_compact = {
                "story_archetype": story_arch,
                "central_curiosity_question": story_bible.get("central_curiosity_question", ""),
                "core_premise": story_bible.get("core_premise", ""),
                "story_chapters": (story_bible.get("story_chapters") or [])[:12],
                "key_quotes": (story_bible.get("key_quotes") or [])[:8],
            }
            bible_block = f"\n📖 STORY BIBLE (PASS 0.5 — BẢN ĐỒ CÂU CHUYỆN & THOẠI GỐC):\n{json.dumps(bible_compact, ensure_ascii=False)}\n"

        if narrative_mode == "multi_compilation":
            mode_rule = (
                "CHẾ ĐỘ TỔNG HỢP NHIỀU LINK (MULTI-COMPILATION — LỌC ĐOẠN CHÁN, GIỮ LIỀN KHỐI CẢNH HAY): "
                "Đi tuần tự đúng thứ tự V1 → V2 → ... → Vn (CHỈ Link #1 làm Hook chính và cho Link #1 thời lượng nhỉnh hơn một chút ~1.5x so với mỗi link phụ). "
                "Trong MỖI video Vk: CHỈ cắt bỏ đoạn đầu NẾU là chào hỏi/chuẩn bị nhàm chán — **NẾU mở đầu clip ngắn đã có cảnh Hook hay/táo bạo sẵn thì GIỮ LẠI DÙNG LUÔN!** "
                "DỒN 60–75% THỜI LƯỢNG cho ĐÚNG KHỐI HAY NHẤT (`climax: true` / `tier: S`) bằng cách giữ liền mạch 2–4 shot kế tiếp nhau, "
                "rồi chốt gọn 1 nhịp ngắn cho phản ứng/kết quả. TUYỆT ĐỐI KHÔNG đảo ngược thời gian trong từng video!"
            )
        elif narrative_mode == "non_linear":
            mode_rule = (
                "VIDEO KHÔNG SUB / SUB RỜI RẠC — TUYỂN CHỌN CẢNH HAY NHẤT (NON-LINEAR): "
                "TUYỆT ĐỐI KHÔNG kể lê thê theo phần mở đầu nhàm chán của video gốc! Hãy NHẶT CÁC KHỐI CẢNH MÃN NHÃN NHẤT (`tier: S/A`), "
                "giữ liền khối ở những pha hành động/thao tác hay (đẩy cảnh đỉnh nhất lên mở đầu), và BỎ SẠCH quảng cáo, logo, intro/outro, cảnh chờ!"
            )
        else:
            mode_rule = (
                "VIDEO CÓ SUB & CỐT TRUYỆN (CHRONOLOGICAL — REVIEW PHIM): "
                "Mở đầu bằng 1–2 cảnh cao trào nhất để giật tít (Hook), bỏ phần chào hỏi rườm rà, rồi dẫn dắt XUÔI THỜI GIAN theo đúng mạch cốt truyện & sub gốc!"
            )

        voice_block = ""
        if available_voices:
            v_list = [{"id": v["id"], "name": v.get("name", "")} for v in available_voices[:40]]
            voice_block = (
                "\nDANH SÁCH GIỌNG ĐỌC CAPCUT KHẢ DỤNG (Hãy chọn 1 `recommended_voice_id` hợp TREND & CHỦ ĐỀ video này nhất):\n"
                f"{json.dumps(v_list, ensure_ascii=False)}\n"
            )

        history_block = ""
        if variant_history:
            prev_summary = [
                {
                    "run": h.get("run_index"),
                    "title": h.get("title"),
                    "angle": h.get("angle"),
                    "structure": h.get("structure"),
                    "opening": h.get("opening"),
                }
                for h in variant_history[-5:]
            ]
            history_block = (
                f"\n⚠️ QUAN TRỌNG — ĐÂY LÀ PHIÊN BẢN THỨ #{run_index} TỪ CÙNG 1 VIDEO GỐC!\n"
                f"CÁC PHIÊN BẢN TRƯỚC ĐÃ LÀM (CẤM LẶP LẠI):\n{json.dumps(prev_summary, ensure_ascii=False, indent=2)}\n"
                "BẮT BUỘC PHẢI TẠO RA 1 CLIP KHÁC HẲN: đổi hoàn toàn góc nhìn (angle), đổi cấu trúc dẫn dắt, "
                "đổi giọng điệu/persona, đổi cảnh Hook mở đầu và đổi cách đặt tiêu đề!\n"
            )

        rec_tone = str(profile.get("recommended_tone") or "đời thường, gần gũi, dễ hiểu").strip()
        humor_ok = profile.get("humor_allowed", True)
        tone_rule = (
            "🌶️ NHÂN VẬT NGƯỜI KỂ (BẮT BUỘC CHO MỌI CHỦ ĐỀ — KỂ CẢ Y TẾ, CHÍNH TRỊ, ĐỜI THỰC, XỎ KHUYÊN, MASSAGE): "
            "TUYỆT ĐỐI KHÔNG đóng vai chuyên gia, bác sĩ, luật sư, nhà báo hay giáo sư! "
            "Hãy đóng vai **MỘT NGƯỜI BẠN MỎ HỖN CÓ DUYÊN — CHUYÊN KỂ CHUYỆN PHIẾM, TROLL MẶN & CÀ KHỊA CỰC GẮT NHƯNG THÔNG MINH** "
            "(giống kênh review hài triệu view kiểu Ozzy Man / bình luận viên cà khịa): "
            "đánh thẳng vào sự trớ trêu, tự tin thái quá, pha 'trước khi làm còn gáy – vừa chạm đã đứng hình', logic ngược đời trên hình & trong thoại! "
            "Vẫn sạch an toàn kiếm tiền YouTube (troll tình huống/hành động/biểu cảm, không văng tục nặng hay xúc phạm ngoại hình/bi kịch). "
            "CẤM sạch từ chuyên môn & giọng phát thanh viên (*the practitioner*, *the instrument*, *lower thoracic region*, *subjective relief*, *mixed than appearances suggest*, *brief interlude*, *doesn't establish*, *no confirmation here*)!"
        )

        # Rotate peak hook candidates across re-runs so even silent/non-linear videos get a FRESH opening on run #2/#3!
        prev_used_hooks: set[str] = set()
        for h in variant_history or []:
            for sid in (h.get("shot_ids") or [])[:3]:
                prev_used_hooks.add(sid)
        all_best_hooks = list(profile.get("best_hook_shot_ids") or [])
        fresh_hooks = [sid for sid in all_best_hooks if sid not in prev_used_hooks] or all_best_hooks

        sys_p = (
            "Bạn là Tổng biên tập YouTube/TikTok triệu view — áp dụng TƯ DUY KỂ CHUYỆN TỰ NHIÊN (KHÔNG ép cứng khuôn giây hay 1 motip duy nhất).\n"
            "TƯ DUY CỐT LÕI:\n"
            "1. KHÓA CHẶT ĐOẠN ĐẦU (CHỐNG BỊ NEXT NGAY): Thay vì chỉ đưa 1 cảnh Hook rồi tụt xuống kể lê thê đoạn mở đầu/chuẩn bị dài dòng của video gốc, "
            "hãy ĐẨY LIÊN TIẾP 2–3 KHOẢNH KHẮC ĐẮT GIÁ / KỊCH TÍNH NHẤT lên ngay phần mở đầu (nhá hàng pha sốc → mâu thuẫn/câu hỏi cuốn hút), "
            "báo hiệu nhẹ nếu mượn cảnh đoạn sau, rồi chỉ lướt qua bối cảnh trong ĐÚNG 1 đoạn siêu gọn (bỏ sạch cảnh đi bộ ra sân, chào hỏi, khám sơ bộ, chuẩn bị rườm rà) để vào thẳng diễn biến chính!\n"
            "2. BIẾN HIGHLIGHT THÀNH CÂU CHUYỆN NHÂN–QUẢ: Lập sẵn 5 mốc truyện (Mở đầu cao trào → Nguyên nhân siêu gọn → Trở ngại → Bước ngoặt → Kết quả/Cú lật giải đáp câu hỏi đầu video).\n"
            f"3. {tone_rule} "
            "CẤM giọng đọc báo máy móc, thuật ngữ hàn lâm (hypertonicity, postural compensation, cervicothoracic, myofascial, axial traction) và từ sáo rỗng AI (unstoppable titan, obliterating, relentless, agonizing, deafening, demolition force, testament, delve, masterpiece).\n"
            "KHÔNG lặp lại ý tưởng hay cảnh mở đầu của phiên bản cũ. Chỉ trả về JSON hợp lệ."
        )
        min_sec = max(25.0, target_duration_sec * 0.80)
        max_sec = target_duration_sec * 1.20
        min_w = max(60, int(target_words * 0.80))
        max_w = int(target_words * 1.20)
        multi_src = comprehension.get("multi_source_info") or {}
        multi_block = ""
        if multi_src and int(multi_src.get("count") or 0) >= 2:
            src_list = multi_src.get("sources") or []
            order_chain = " → ".join(f"V{i+1}" for i in range(len(src_list)))
            multi_block = (
                f"\n🎬 CHẾ ĐỘ TỔNG HỢP NHIỀU VIDEO ({len(src_list)} NGUỒN CÙNG CHỦ ĐỀ — {order_chain}):\n"
                f"DANH SÁCH NGUỒN (THEO ĐÚNG THỨ TỰ NGƯỜI DÙNG GỬI): {json.dumps(src_list, ensure_ascii=False)}\n"
                "- ⭐ LINK ĐẦU TIÊN (`V1`) LÀ LINK HOOK CHÍNH: BẮT BUỘC chọn cảnh Hook mở đầu đắt giá/hút mắt nhất từ **`V1` (`V1_Sxxx`)** cho `hook_shot_ids` và phần mở đầu!\n"
                f"- 📋 THỨ TỰ REVIEW BẮT BUỘC: Sắp xếp các phần (`sections`) đi ĐÚNG TUẦN TỰ theo thứ tự người dùng gửi link: **{order_chain}** (xong `V1` rồi mới sang `V2`, rồi `V3`... cho đến hết `V{len(src_list)}`, TUYỆT ĐỐI KHÔNG đảo lộn thứ tự link!).\n"
                "- BẮT BUỘC khai thác công bằng TẤT CẢ các link (KHÔNG bỏ sót link nào!), chắt lọc khoảnh khắc hay nhất của từng link và có câu nối chuyển mượt giữa các video.\n"
                "- Mã cảnh có tiền tố nguồn (`V1_Sxxx`, `V2_Sxxx`...): Beat đang kể về nguồn nào BẮT BUỘC chọn đúng mã cảnh của nguồn đó!\n"
            )

        max_q_angle_note = (
            "\n🌟 CHẾ ĐỘ CHẤT LƯỢNG TỐI ĐA (MAX QUALITY): Trước khi chốt `angle`, hãy tự phác 3 góc tiếp cận khác hẳn nhau trong `candidate_angles` "
            "(ví dụ: tâm lý/nỗi sợ vs thực tế, kỹ thuật/tay nghề, cú lật phản ứng), tự chấm điểm độ giữ chân và chọn ĐÚNG góc cuốn hút nhất để triển khai!\n"
            if max_quality_ai
            else ""
        )
        usr_p = f"""
CHẾ ĐỘ: {mode_rule}{multi_block}{extra_mode_block}{max_q_angle_note}{history_block}{voice_block}
{archetype_guidance}{bible_block}
HỒ SƠ VIDEO: {json.dumps(profile, ensure_ascii=False)}
⭐ CẢNH ĐỈNH ƯU TIÊN CHO MỞ ĐẦU BẢN #{run_index} (chưa dùng ở bản trước): {fresh_hooks}
⭐ NHÓM CẢNH ĐẮT GIÁ / CAO TRÀO (TIER S): group_ids={tier_s_ids}
🔥 NHÓM CẢNH HAY (TIER A): group_ids={tier_a_ids}
TƯ DUY CHỌN CẢNH: Ưu tiên xoay quanh các cảnh TIER S & TIER A làm xương sống câu chuyện, nhưng được phép giữ các chi tiết bối cảnh gọn gàng (TIER B) khi thật sự cần thiết để cao trào dễ hiểu và có mạch nguyên nhân → hệ quả (bỏ sạch đoạn intro/chuẩn bị dài dòng).
KHO NHÓM CẢNH ({len(compact_groups)} nhóm): {json.dumps(compact_groups, ensure_ascii=False)}

YÊU CẦU: Ngôn ngữ={language} | Thời lượng ƯỚC LƯỢNG khoảng {min_sec:.0f}s–{max_sec:.0f}s (~{min_w}–{max_w} từ, linh hoạt ±20%, KHÔNG ép cứng từng giây — ưu tiên mạch hay và cô đọng, không nhồi chữ thừa!)
Gợi ý góc nhìn người dùng: {user_angle_hint or "(Tự sáng tạo góc nhìn mới hoàn toàn khác các bản trước)"}

TRẢ VỀ JSON:
{{
  "video_title_ideas": ["Tiêu đề cuốn hút 1", "Tiêu đề cuốn hút 2"],
  "chosen_angle": "Góc nhìn độc đáo riêng cho phiên bản #{run_index} này",
  "compilation_spine": "Nếu là nhiều link: 1 sợi dây liên kết / trục so sánh xuyên suốt cả bộ clip (nếu 1 link thì để rỗng)",
  "hook_candidates": [
    "Phương án Hook 1 (ngắn 3-6 giây, giọng người thật tự nhiên, gây tò mò mạnh ngay trên hook_shot_ids)",
    "Phương án Hook 2 (góc tò mò/trêu nhẹ khác)",
    "Phương án Hook 3 (góc trực diện bất ngờ)"
  ],
  "best_hook_line": "Chọn ĐÚNG 1 câu Hook hay nhất, tự nhiên nhất trong 3 phương án trên để đóng đinh Beat 1! (CHỈ hứa điều video gốc thực sự trả lời được ở cuối!)",
  "story_contract": {{
    "central_question": "Câu hỏi dẫn dắt chính mà người xem muốn biết — BẮT BUỘC trả lời được bằng diễn biến có thật trong video",
    "payoff_promise": "Giá trị / cái kết thực sự video trả lại ở cuối"
  }},
  "story_milestones": {{
    "hook_question": "Khoảnh khắc mở đầu gây tò mò nhất & câu hỏi gieo ở đầu",
    "cause_setup": "Nguyên nhân / bối cảnh gọn nhất (bỏ đoạn mở đầu dài dòng của video gốc)",
    "obstacle": "Trở ngại hoặc mâu thuẫn chính",
    "turning_point": "Bước ngoặt / lựa chọn quan trọng đẩy căng thẳng lên cao",
    "payoff": "Kết quả hoặc cú lật trả lời trọn vẹn câu hỏi đầu video"
  }},
  "narrative_structure": "Cấu trúc dẫn dắt mới khác biệt",
  "voice_persona": "Phong cách người kể (đời thường, sắc bén, gần gũi, không sến)",
  "recommended_voice_id": "chọn đúng 1 id từ danh sách giọng đọc CapCut khả dụng (nếu có) hợp chủ đề & trend nhất",
  "recommended_voice_reason": "lý do ngắn gọn tại sao giọng này hợp video này",
  "banned_cliches": ["5 cụm từ sáo rỗng cấm dùng"],
  "hook_shot_ids": ["CHỌN TỪ best_hook_shot_ids — BẮT BUỘC là cảnh ĐỈNH NHẤT / THÀNH PHẨM / CAO TRÀO, CẤM cảnh chào kênh/người đứng nói đầu video!"],
  "sections": [
    {{"name": "Tên phần", "goal": "Mục tiêu", "word_budget": 120, "group_ids": [1, 2, 3]}}
  ]
}}
"""
        return self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier=("max" if max_quality_ai else "high"))

    def _pass3a_write_beats(
        self,
        job_dir: str,
        comprehension: dict[str, Any],
        editorial_plan: dict[str, Any],
        narrative_mode: str,
        target_duration_sec: float,
        target_words: int,
        language: str,
        allow_original_inserts: bool,
        max_original_inserts: int,
        original_audio_mode: str = "smart_inserts",
        pacing_preset: str = "review",
        variant_history: list[dict[str, Any]] | None = None,
        run_index: int = 1,
        max_quality_ai: bool = False,
        hook_retry_warning: str = "",
    ) -> dict[str, Any]:
        raw_groups = comprehension.get("shot_groups") or []
        high_groups = [
            g for g in raw_groups
            if float(g.get("peak_score") or (float(g.get("visual_appeal") or g.get("intensity") or 6) * 0.65 + float(g.get("intensity") or 5) * 0.35)) >= 6.5
        ]
        groups = [
            g for g in raw_groups
            if float(g.get("peak_score") or (float(g.get("visual_appeal") or g.get("intensity") or 6) * 0.65 + float(g.get("intensity") or 5) * 0.35)) >= 5.0
        ] if len(high_groups) >= 8 else raw_groups
        profile = comprehension.get("content_profile") or {}

        beat_len_rule = {
            "sports": "10–16 từ (≈ 2.5–4 giây, nhịp dồn dập bùng nổ kiểu TikTok/highlight)",
            "cinematic": "18–26 từ (≈ 4.5–6.5 giây, nhịp điện ảnh giàu cảm xúc)",
        }.get((pacing_preset or "review").lower(), "12–20 từ (≈ 3.5–5.5 giây, nhịp TikTok/YouTube ngắn gọn, dứt khoát, KHÔNG lan man dài dòng!)")

        if narrative_mode == "multi_compilation":
            order_rule = (
                "CHẾ ĐỘ TỔNG HỢP NHIỀU LINK (MULTI-COMPILATION): "
                "BEAT 1 (00:00) mở bằng cảnh đắt giá nhất của Link #1 (`V1_Sxxx`). "
                "Toàn bộ phần thân đi XUÔI TUẦN TỰ `V1 → V2 → ... → Vn`. "
                "Trong MỖI video `Vk`: lọc bỏ đoạn chuẩn bị chán ở đầu, **DỒN 60–75% thời lượng của `Vk` cho khối `is_climax: true` / `tier: S`** "
                "(gom 2–3 shot LIỀN KỀ xuôi thời gian để kéo dài mượt mà), rồi chốt gọn phản ứng/kết quả. CẤM đảo ngược thời gian hoặc bỏ sót pha hay nhất!"
            )
        elif narrative_mode == "non_linear":
            order_rule = (
                "CHẾ ĐỘ KHÔNG SUB / SUB RỜI RẠC (NON-LINEAR): "
                "BẮT BUỘC BEAT 1 (00:00) mở bằng cảnh MÃN NHÃN NHẤT từ `best_hook_shot_ids` — "
                "CẤM mở đầu bằng cảnh chào kênh/chuẩn bị nhàm chán! "
                "Các Beat sau tuyển chọn các khối cảnh HAY, ĐẸP, ĐẮT GIÁ NHẤT (giữ liền khối ở đoạn hay, không cắt vụn chẵn-lẻ), "
                "tránh lặp shot đã dùng và bỏ sạch logo/quảng cáo/outro."
            )
        else:
            order_rule = (
                "CHẾ ĐỘ CÓ SUB / CÓ CỐT TRUYỆN (CHRONOLOGICAL): "
                "BẮT BUỘC 1–2 BEAT ĐẦU (00:00) giật tít bằng cảnh cao trào/đắt giá nhất từ `best_hook_shot_ids` để giữ chân người xem, "
                "các Beat sau đi XUÔI THỜI GIAN theo đúng diễn biến phim & sub gốc. Bỏ sạch cảnh logo/quảng cáo/outro."
            )
        if original_audio_mode == "hybrid_50_50" and allow_original_inserts:
            insert_rule = (
                f"CHẾ ĐỘ HYBRID 50/50 XEN KẼ TIẾNG GỐC: Bật `original_insert.enabled = true` cho khoảng 40–50% các Beat "
                f"(tối đa {max_original_inserts} đoạn, mỗi đoạn 2.5–6s) để xen kẽ nhịp nhàng giữa lời review và thoại/âm thanh gốc!"
            )
        elif allow_original_inserts:
            insert_rule = (
                f"Được phép bật tối đa {max_original_inserts} đoạn `original_insert` ở các câu thoại cực đắt giá có trong `best_quote`."
            )
        else:
            insert_rule = "Đặt `original_insert.enabled = false` cho mọi beat."

        avoid_block = ""
        if variant_history:
            prev_shots = []
            for h in variant_history[-2:]:
                prev_shots.extend(h.get("shot_ids") or [])
            prev_openings = [h.get("opening") for h in variant_history[-3:] if h.get("opening")]
            avoid_block = (
                f"\n- PHIÊN BẢN #{run_index} — TẠO KHÁC BIỆT HÌNH ẢNH & LỜI KỂ: "
                f"KHÔNG mở đầu giống: {json.dumps(prev_openings, ensure_ascii=False)}. "
                f"Khi một nhóm cảnh có nhiều shot, ƯU TIÊN chọn các `shot_ids` KHÁC với danh sách đã dùng ở bản trước: "
                f"{json.dumps(prev_shots[:60], ensure_ascii=False)}."
            )

        rec_tone = str(profile.get("recommended_tone") or "đời thường, gần gũi, dễ hiểu").strip()
        humor_ok = profile.get("humor_allowed", True)
        tone_block = (
            "   - 🌶️ **NHÂN VẬT NGƯỜI KỂ (TROLL MẶN & CÀ KHỊA CÓ DUYÊN — KHÔNG LÀM CHUYÊN GIA!):** "
            "Dù video nói về y tế, kéo giãn, chính trị, cãi nhau đường phố hay xỏ khuyên — **TUYỆT ĐỐI KHÔNG đóng vai chuyên gia, bác sĩ, luật sư hay phát thanh viên hiền khô!** "
            "Hãy đóng vai **NGƯỜI BẠN MỎ HỖN CÓ DUYÊN, CÀ KHỊA MẶN MÀ & CHỌC CƯỜI CỰC GẮT** ngồi buôn chuyện phiếm cùng khán giả: "
            "châm biếm sắc bén sự trớ trêu, pha tự tin thái quá, biểu cảm '1 giây trước còn ngầu – 1 giây sau hóa đá', so sánh đời thường cực hài dựa trên đúng chi tiết nhìn thấy thật!\n"
            "   - ✅ **VÍ DỤ GIỌNG TROLL MẶN CHUẨN KÊNH TRIỆU VIEW:**\n"
            "     * Cãi nhau $627: `'Seven unpaid tickets, $627 on the line, and suddenly he's just an innocent sleepy guy borrowing his mom's car. Sure, bro.'`\n"
            "     * Bẻ lưng kéo giãn: `'Bro folded her spine like a folding chair—and she's smiling?! My back popped three times just watching this.'`\n"
            "     * Xỏ khuyên: `'She walked in acting like a superhero and tapped out the second the green gloves showed up.'`\n"
            "     * Sinh nhật trong tiệm xỏ: `'Hold on—someone really dragged a whole birthday cake AND champagne into a piercing studio. Priorities, I guess.'`\n"
            "     * Tiếng Việt: `'Nợ 7 cái vé phạt mà diễn nét \"em chỉ đang ngủ thôi mà\" mượt như đoạt giải Oscar luôn.'`, `'Nhìn ông thầy gấp lưng bả như gấp ghế xếp mà mình nghe tiếng cột sống kêu rắc hộ luôn á.'`\n"
            "   - ⚠️ **RANH GIỚI AN TOÀN:** Chỉ cà khịa hành động, tình huống, sự tự tin và biểu cảm hài — KHÔNG văng tục nặng mất kiếm tiền YouTube, KHÔNG xúc phạm ngoại hình/khuyết tật/bi kịch.\n"
            "   - ❌ **CẤM LẶP CÂU SÁT NHAU** (kiểu `'Now it's her turn to look. Now she gets her own look.'`) & luôn đổi miếng hài mới qua từng đoạn!"
        )

        if narrative_mode == "multi_compilation":
            opening_rule = (
                "   - CHẾ ĐỘ NHIỀU LINK (MULTI-COMPILATION — HOOK CỰC BẮT MẮT & LIỀN MẠCH): Mở đầu Beat 1 bằng **CẢNH TÁO BẠO, HÚT MẮT & GÂY TÒ MÒ MẠNH NHẤT** của Link #1 (`V1`) từ `best_hook_shot_ids` (ưu tiên cảnh vị trí khó/nhạy cảm, khoảnh khắc chuẩn bị táo bạo, kim/máy chạm da hoặc phản ứng sốc/vỡ òa cực rõ — CẤM mở bằng cảnh nói chuyện/dụng cụ nhạt nhẽo!). "
                "**LỜI HOOK PHẢI CỰC SẮC, THẲNG THẮN, KÍCH THÍCH TÒ MÒ NGAY CÂU ĐẦU** kiểu creator triệu view (CẤM giọng văn phòng/học thuật rào trước đón sau nhạt nhẽo!). "
                "Sau đó đi tuần tự `V1 → V2 → ... → Vn`: mỗi Beat là **1 câu thoại trọn ý (~14–22 từ)** gắn liền với **1 đoạn cảnh liên tục duy nhất** của cùng video `Vk` (CHỈ bỏ đoạn đầu nếu là chờ đợi/chào hỏi nhàm chán — nếu đoạn đầu clip ngắn đã có Hook hay/táo bạo sẵn thì GIỮ LẠI DÙNG LUÔN, và dồn vào khối `is_climax` hay nhất!). "
                "**CHỐNG LẶP & KẾT CÓ ĐIỂM RƠI:** Mỗi clip `Vk` BẮT BUỘC phải nêu **1 chi tiết MỚI & CỤ THỂ** nhìn thấy trên hình (CẤM lặp đi lặp lại cùng 1 câu nhận xét chung chung như 'chờ phản ứng / nhìn nét mặt / nhắm mắt' qua nhiều clip, CẤM chèn nhánh lạc chủ đề!). Beat cuối cùng BẮT BUỘC là **câu chốt hạ / đáp án** khép lại câu hỏi ở Beat 1 — CẤM kết lửng lơ kiểu 'hãy chờ xem tiếp theo'!"
            )
        elif narrative_mode == "non_linear":
            opening_rule = (
                "   - VIDEO KHÔNG SUB / SUB RỜI RẠC (NON-LINEAR): Đẩy **2–3 cảnh đắt giá, mãn nhãn nhất liên tiếp ngay đầu video** để khóa chân người xem, rồi tự do tuyển chọn các khối cảnh hay nhất còn lại theo góc nhìn cuốn hút nhất (giữ liền khối ở đoạn hay, không cắt vụn)."
            )
        else:
            opening_rule = (
                "   - REVIEW PHIM / CÓ SUB & CỐT TRUYỆN (CHRONOLOGICAL — LUẬT SETUP TỐI ĐA 1 BEAT): Mở đầu bằng **1–2 Beat khoảnh khắc cao trào nhất** (Hook từ `best_hook_line`), "
                "sau đó **CHỈ DÀNH TỐI ĐA 1 BEAT DUY NHẤT (~4–6 giây) để giới thiệu siêu gọn bối cảnh** (CẮT BỎ TRIỆT ĐỂ phần chào hỏi, giới thiệu nhân vật/kênh rườm rà của video gốc!), "
                "rồi ngay Beat kế tiếp **VÀO THẲNG BIẾN CỐ / NỘI DUNG CHÍNH** theo đúng TIMELINE cốt truyện — giọng đọc nói tới đâu hình chiếu đúng tới đó!"
            )

        story_bible = comprehension.get("story_bible") if isinstance(comprehension.get("story_bible"), dict) else {}
        story_arch = str(story_bible.get("story_archetype") or profile.get("story_archetype") or "").strip().lower()
        archetype_voice_rule = {
            "action_drama": "   - THỂ LOẠI HÀNH ĐỘNG / DRAMA: Kể bám sát diễn biến mâu thuẫn thật từ `dialogue_snippets` & hành động trên hình; giữ lực căng tự nhiên, CẤM tả cử chỉ tay chân lặp lại.",
            "storytelling_doc": "   - THỂ LOẠI KỂ CHUYỆN / TÀI LIỆU: Kể giàu mạch cảm xúc theo hành trình nhân vật & chi tiết đắt giá trong `dialogue_snippets`; dùng hình ảnh để minh họa đúng lúc.",
            "explainer_guide": "   - THỂ LOẠI GIỚI THIỆU / GIẢI THÍCH: Chắt lọc ý chính, sự thật bất ngờ và ví dụ thú vị từ `dialogue_snippets` — KHÔNG ép thành drama cãi vã, CẤM tả 'người đàn ông ngồi nói trước camera'!",
            "commentary_review": "   - THỂ LOẠI BÌNH LUẬN / REVIEW: Truyền đạt sắc bén luận điểm, góc nhìn và dẫn chứng nổi bật từ `dialogue_snippets` như một creator thật đang trò chuyện với khán giả.",
        }.get(story_arch, "")

        sys_p = (
            "Bạn là Biên kịch YouTube/TikTok triệu view & Đạo diễn dựng hình Shot-First (viết tự nhiên 100% như NGƯỜI THẬT nói chuyện, KHÔNG mùi AI).\n"
            "1. PHẦN MỞ ĐẦU & MẠCH KỂ LIỀN MỘT HƠI THỞ (THINK CONTINUOUS, OUTPUT LOCKED BEATS):\n"
            f"{opening_rule}\n"
            f"{archetype_voice_rule}\n"
            "   - Nghĩ và viết toàn bộ chuỗi Beat như **MỘT BÀI NÓI LIỀN MẠCH DUY NHẤT** (Beat sau bắt tiếp tự nhiên từ đuôi ý của Beat trước — TUYỆT ĐỐI KHÔNG mở đầu lại từ đầu như chú thích ảnh rời rạc!), nhưng vẫn giữ chặt chi tiết hình ảnh khớp đúng `shot_ids` của từng Beat.\n"
            "   - Dẫn dắt trọn vẹn theo đường cong `story_milestones` & câu hỏi tò mò xuyên suốt: mỗi Beat phải có 1 lý do tồn tại (hé lộ mảnh ghép mới, đẩy câu chuyện đi tiếp — KHÔNG đối xử mọi chi tiết ngang hàng nhau).\n"
            "2. HỢP NHẤT THOẠI THẬT (`dialogue_snippets`) + HÌNH ẢNH (`visual_summary`):\n"
            "   - Khi nhóm cảnh có `dialogue_snippets` (lời thoại thật trong phụ đề gốc): LẤY NỘI DUNG LỜI NÓI / LUẬN ĐIỂM / MÂU THUẪN THẬT từ `dialogue_snippets` & `story_bible` làm xương sống câu kể, chỉ chọn 1 chi tiết hình ảnh đắt giá nhất làm điểm nhấn!\n"
            "   - TUYỆT ĐỐI không bịa sự kiện, nguyên nhân hay tên người nói ngoài `dialogue_snippets`/`visual_summary`. **NHƯNG CẤM TUYỆT ĐỐI GIỌNG LUẬT SƯ / BIÊN BẢN TÒA ÁN** (*'doesn't establish'*, *'no confirmation here'*, *'isn't clear enough to establish'*, *'crucial physical sequence unexplained'*, *'remains unsettled'*, *'still no agreement'*). **KHẨU QUYẾT:** Chi tiết phụ không chắc → **BỎ LUÔN**, KHÔNG đọc to lời thanh minh! Nếu clip cắt ngang sang trạng thái mới, kể 1 câu ngắn đời thường (VD: *'Next thing you see, he's already on the pavement.'* / *'Thoắt cái sau đó, anh ta đã nằm dưới đất.'*) rồi kể tiếp!\n"
            "   - **CẮT SẠCH VÒNG LẶP ĐOẠN GIỮA & GIỮ LỬA TỚI GIÂY CUỐI:** Mỗi Beat PHẢI có 1 `new_value` thật sự (tình tiết mới, câu nói đắt mới, cú bẻ lái hoặc biểu cảm mới) — TUYỆT ĐỐI KHÔNG lặp đi lặp lại cùng 1 trạng thái (*'still arguing'*, *'still no agreement'*) qua nhiều Beat làm nửa sau video bị chán! Nửa sau video phải **tươi mới, sáng tạo, sắc bén và giống người thật kể chuyện cho bạn nghe** y như 30 giây đầu!\n"
            "   - Mọi Beat chỉ chọn 1–4 `shot_ids` có thật từ `shot_groups` và đảm bảo độ dài lời đọc khớp với tổng thời lượng thật của các `shot_ids` đã chọn.\n"
            "   - **KẾT THÚC CÓ ĐIỂM RƠI:** Beat cuối cùng BẮT BUỘC phải chốt lại bằng đáp án/kết quả/nhận xét đọng lại (CẤM kết lửng kiểu 'chờ xem chuyện gì xảy ra tiếp theo').\n"
            "3. GIỌNG NÓI NGƯỜI THẬT — CẤM MÔ TẢ KIỂU CAMERA AN NINH (CCTV) & SÁO NGỮ AI:\n"
            f"{tone_block}\n"
            "   - ❌ CẤM TUYỆT ĐỐI giọng tả camera an ninh khô khan ('gestures with his arms', 'holds a piece of paper', 'remains visible', 'enters at the edge of the frame', 'người đàn ông ngồi nói trước micro').\n"
            "   - ❌ CẤM sáo ngữ bài luận AI: unstoppable, titan, obliterating, relentless, agonizing, deafening, demolition force, delve, testament, breathtaking, jaw-dropping, takes a sharp turn, starts to take shape, crucial question, một bước ngoặt bất ngờ, qua đó cho thấy, điều đáng chú ý là, căng thẳng hơn bao giờ hết.\n"
            "   - ✅ DÙNG VĂN NÓI TỰ NHIÊN & BIẾN THIÊN NHỊP CÂU (BURSTINESS): Tiếng Anh dùng contractions tự nhiên (`he's`, `doesn't`, `that's`, `what's`); tiếng Việt nói gần gũi như kể cho bạn bè nghe. Đan xen câu cực ngắn 3–6 chữ chặt nhịp (`Big mistake.`, `Not even close.`, `Nhưng khoan đã.`) với câu kể trôi chảy.\n"
            "Chỉ trả về JSON hợp lệ."
        )
        min_sec = max(25.0, target_duration_sec * 0.80)
        max_sec = target_duration_sec * 1.20
        min_w = max(60, int(target_words * 0.80))
        max_w = int(target_words * 1.20)
        multi_src = comprehension.get("multi_source_info") or {}
        multi_p3_note = ""
        if multi_src and int(multi_src.get("count") or 0) >= 2:
            n_src = int(multi_src["count"])
            order_chain = " → ".join(f"V{i+1}" for i in range(n_src))
            multi_p3_note = (
                f"\n- ⭐ LINK #1 (`V1`) LÀ LINK HOOK CHÍNH: BẮT BUỘC BEAT 1 (Mở đầu / Hook) phải chọn cảnh đắt giá, hút mắt nhất từ **`V1_Sxxx`**!\n"
                f"- 📋 TỔNG HỢP {n_src} VIDEO ĐÚNG THỨ TỰ & ĐÚNG MÔ-TÍP ({order_chain}): Các Beat BẮT BUỘC đi lần lượt đúng thứ tự **{order_chain}** (xong V1 mới sang V2 → V3 → ... → V{n_src}, KHÔNG đảo thứ tự link!).\n"
                "- ⏩ BẮT BUỘC KỂ XUÔI THỜI GIAN & DỒN THỜI LƯỢNG CHO CẢNH HAY NHẤT TRONG TỪNG VIDEO (`V1..Vn`): Chỉ DUY NHẤT Beat 1 (Hook của V1) được phép mượn cảnh cao trào; còn lại TẤT CẢ các video `V1..Vn` BẮT BUỘC bỏ qua đoạn chuẩn bị rườm rà ở đầu, **DỒN 60–75% THỜI LƯỢNG CỦA TỪNG VIDEO CHO KHỐI `is_climax: true` / `tier: S` HAY NHẤT** (chọn 2–3 shot LIỀN KỀ xuôi thời gian để kéo dài đã mắt!), rồi chốt gọn 1 nhịp ngắn cho kết quả/phản ứng. TUYỆT ĐỐI CẤM kể lan man đầu/cuối làm mất hoặc cắt cụt đoạn hay nhất, và CẤM chiếu cảnh cuối trước rồi quay ngược lại cảnh đầu ở `V2..Vn`!\n"
                "- ✂️ CHỐNG LẶP CẢNH & LỜI DÀI: Mỗi Beat chỉ dài **10–18 từ (~3.5–5.5 giây)**, chọn **2–3 shot liên tiếp xuôi thời gian** và KHÔNG BAO GIỜ dùng lại `shot_id` đã chọn ở Beat khác!"
            )

        # Keep beat count realistic (<= 45 beats max and <= available shots // 2) so long 50% compilations NEVER choke Pass 3A JSON!
        total_avail_shots = sum(len(g.get("shot_ids") or []) for g in groups)
        max_sane_beats = min(45, max(12, total_avail_shots // 2 if total_avail_shots >= 24 else 24))
        ideal_beats = max(8, min(max_sane_beats, int(round(target_words / 22.0))))
        min_beats = max(6, int(round(ideal_beats * 0.85)))
        max_beats = max(min_beats + 4, min(48, int(round(ideal_beats * 1.15))))
        wpb_lo = max(12, int(round(min_w / max(1, max_beats))))
        wpb_hi = max(wpb_lo + 6, min(34, int(round(max_w / max(1, min_beats)))))

        beat_budget_line = f"BẮT BUỘC trả về mảng `beats` đầy đủ gồm **{min_beats}–{max_beats} Beat** (mỗi Beat **{wpb_lo}–{wpb_hi} từ**, tổng ~**{min_w}–{max_w} từ**, CẤM trả về `beats` rỗng!)."
        if multi_src and int(multi_src.get("count") or 0) >= 2:
            from review_engine.narrative_policy import assign_compilation_micro_angles
            n_vids = int(multi_src["count"])
            # Give Link #1 (V1 — hero/hook link) slightly more screen time (~1.5x-1.7x each other link, i.e. +1-2 Beats)
            other_v = max(2, int(round(ideal_beats / (n_vids + 0.6))))
            v1_beats = max(other_v + 1, int(round(other_v * 1.6)))
            rot_angles = assign_compilation_micro_angles(n_vids)
            angle_map_str = ", ".join(f"V{i+2}={ang}" for i, ang in enumerate(rot_angles))
            beat_budget_line += (
                f" — trong đó **Link #1 (`V1` — link chủ chốt)** chiếm thời lượng nhỉnh hơn một chút (**{v1_beats} Beat**), "
                f"còn mỗi link phụ (`V2..V{n_vids}`) gọn gàng khoảng **{other_v} Beat** và **LUÂN PHIÊN GÓC KỂ (chống lặp công thức)**: {angle_map_str}!"
            )

        # Compact Pass 2 strategy so Pass 3A prompt stays fast & clean (skip bloated candidate_angles/rationale!)
        hook_candidates: list[str] = []
        for sid in list(editorial_plan.get("hook_shot_ids") or []) + list(profile.get("best_hook_shot_ids") or []):
            if sid and sid not in hook_candidates:
                hook_candidates.append(str(sid))
        hook_candidates = hook_candidates[:5]

        compact_plan = {
            "chosen_angle": editorial_plan.get("chosen_angle") or editorial_plan.get("angle") or "",
            "compilation_spine": editorial_plan.get("compilation_spine") or "",
            "best_hook_line": editorial_plan.get("best_hook_line") or "",
            "voice_persona": editorial_plan.get("voice_persona") or "",
            "banned_cliches": (editorial_plan.get("banned_cliches") or [])[:8],
            "hook_shot_ids": hook_candidates,
            "sections": editorial_plan.get("sections") or [],
        }

        if narrative_mode == "multi_compilation":
            c_bud = (comprehension.get("compilation_budget") or {}).get("per_source") or {}
            briefs = comprehension.get("per_source_brief") or []
            if c_bud:
                compact_plan["per_source_max_budget_ceiling"] = c_bud
            if briefs:
                compact_plan["per_source_brief"] = briefs

        hook_enforce_block = ""
        if hook_candidates and narrative_mode in ("chronological", "non_linear"):
            hook_enforce_block = (
                f"\n🔥 HOOK_SHOT_IDS_BẮT_BUỘC (1–2 cảnh cao trào hay nhất): {json.dumps(hook_candidates, ensure_ascii=False)}\n"
                "- ⭐ QUY TẮC MỞ ĐẦU BẮT BUỘC (FLASH-FORWARD HOOK): **BEAT 1 (và BEAT 2 nếu phần mở đầu có 2 cảnh)** BẮT BUỘC phải chọn `shot_ids` nằm trong `HOOK_SHOT_IDS_BẮT_BUỘC` ở trên và viết lời dẫn giật tít trực tiếp về khoảnh khắc cao trào đó! "
                "❌ CẤM TUYỆT ĐỐI mở đầu Beat 1 bằng cảnh chào hỏi/nói chuyện đầu video (`S001..S010`). Từ Beat 2 hoặc Beat 3 trở đi mới quay lại diễn biến chính và kể xuôi thời gian!\n"
            )
        if hook_retry_warning:
            hook_enforce_block += f"\n🚨 CẢNH BÁO SỬA LỖI NGAY: {hook_retry_warning}\n"

        story_bible_p3_block = ""
        if story_bible:
            story_bible_p3_block = (
                "\n📖 STORY BIBLE (BẢN ĐỒ CÂU CHUYỆN & CÂU THOẠI ĐẮT GIÁ TỪ PHỤ ĐỀ GỐC):\n"
                + json.dumps(
                    {
                        "story_archetype": story_arch,
                        "central_curiosity_question": story_bible.get("central_curiosity_question", ""),
                        "core_premise": story_bible.get("core_premise", ""),
                        "story_chapters": (story_bible.get("story_chapters") or [])[:12],
                        "key_quotes": (story_bible.get("key_quotes") or [])[:10],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        usr_p = f"""
CHIẾN LƯỢC PASS 2 (PHIÊN BẢN #{run_index}): {json.dumps(compact_plan, ensure_ascii=False)}{hook_enforce_block}{story_bible_p3_block}
CHARACTER BIBLE: {json.dumps(profile.get("character_bible", []), ensure_ascii=False)}
KHO NHÓM CẢNH HỢP LỆ (mỗi nhóm gồm `shot_ids`, `visual_summary`, `visual_role`, và `dialogue_snippets` — CHỈ chọn shot_ids nằm trong danh sách này):
{json.dumps(groups, ensure_ascii=False)}

QUY TẮC:
- Ngôn ngữ: {language} | ĐỘ DÀI MỤC TIÊU (~{min_sec:.0f}s–{max_sec:.0f}s ở tốc độ đọc 1.0x): {beat_budget_line}
- TƯ DUY CHỌN CẢNH: Xây câu chuyện xoay quanh các cảnh đắt giá `tier: "S"` và `tier: "A"`, giữ những chi tiết bối cảnh gọn gàng cần thiết để mạch nguyên nhân → hệ quả tự nhiên và rõ ràng.{multi_p3_note}
- {order_rule}
- {insert_rule}{avoid_block}

TRẢ VỀ ĐÚNG JSON SAU (BẮT BUỘC có mảng `beats` ít nhất {min_beats} phần tử):
{{
  "title": "Tiêu đề video cuối cùng (KHÁC các phiên bản trước)",
  "angle_summary": "Tóm tắt 1 câu góc nhìn",
  "beats": [
    {{
      "beat_id": 1,
      "role": "hook | setup | escalation | climax | payoff (CHỈ đặt 'hook' cho 1–2 Beat mở đầu mượn cảnh cao trào!)",
      "section": "Tên phần",
      "narration": "1-2 câu văn nói tự nhiên như người thật ({wpb_lo}-{wpb_hi} từ), nối mượt với beat trước/sau, KHÔNG chứa [SFX], markdown hay câu meta.",
      "shot_ids": ["<chọn từ HOOK_SHOT_IDS_BẮT_BUỘC cho Beat 1>"],
      "visual_focus": "Hình ảnh chính đang được kể trong Beat này",
      "mood": "suspense | funny | emotional | action | informative | dramatic | calm",
      "original_insert": {{"enabled": false, "start": 0.0, "end": 0.0, "reason": ""}}
    }}
  ]
}}
"""
        return self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier=("high" if max_quality_ai else "medium"))

    def _pass3b_self_critic(
        self,
        job_dir: str,
        comprehension: dict[str, Any],
        editorial_plan: dict[str, Any],
        draft_script: dict[str, Any],
        narrative_mode: str,
        target_words: int,
        language: str,
        compact_patch: bool = False,
        frozen_plan: FrozenVisualPlan | None = None,
    ) -> dict[str, Any]:
        if frozen_plan is None:
            logger.warning("🛡️ [Contract Guard] Bỏ qua Pass 3B vì thiếu FrozenVisualPlan (không cho phép đường bypass hợp đồng).")
            return draft_script

        beats = draft_script.get("beats") or []
        cur_words = sum(len(str(b.get("narration") or "").split()) for b in beats)
        groups = comprehension.get("shot_groups") or []
        story_bible = comprehension.get("story_bible") if isinstance(comprehension.get("story_bible"), dict) else {}
        bible_mini = (
            {
                "story_archetype": story_bible.get("story_archetype", ""),
                "central_curiosity_question": story_bible.get("central_curiosity_question", ""),
                "core_premise": story_bible.get("core_premise", ""),
            }
            if story_bible
            else {}
        )
        full_read_aloud = "\n".join(
            f"[B{b.get('beat_id', idx):02d}] {str(b.get('narration') or '').strip()}"
            for idx, b in enumerate(beats, start=1)
        )
        lawyer_flags = [
            {"beat_id": b.get("beat_id", idx), "matches": find_lawyer_hedges(str(b.get("narration") or ""))}
            for idx, b in enumerate(beats, start=1)
            if find_lawyer_hedges(str(b.get("narration") or ""))
        ]
        lawyer_alert_block = (
            f"\n🚨 CẢNH BÁO GIỌNG LUẬT SƯ / LẶP TRẠNG THÁI (BẮT BUỘC VIẾT LẠI TƯƠI MỚI, ĐỜI THƯỜNG NHƯ NGƯỜI THẬT — KHÔNG XÓA MÙ QUÁNG, GIỮ ĐÚNG SỰ THẬT): "
            f"{json.dumps(lawyer_flags, ensure_ascii=False)}\n"
            if lawyer_flags
            else ""
        )

        if compact_patch:
            # Fast compact patch mode (~40-60s): STRICTLY narration-only patches (NEVER mutates shot_ids!)
            compact_beats = [
                {"beat_id": b.get("beat_id"), "narration": b.get("narration"), "shot_ids": b.get("shot_ids")}
                for b in beats
            ]
            compact_groups = [
                {
                    "shots": g["shot_ids"],
                    "vis": str(g.get("visual_summary") or "")[:110],
                    "dlg": str(g.get("dialogue_snippets") or "")[:160],
                }
                for g in groups
            ]
            sys_p = (
                "Bạn là Biên tập viên Cà Khịa Mặn Mà & Kể Chuyện Phiếm YouTube (CHỈ ĐƯỢC SỬA `narration`, TUYỆT ĐỐI CẤM ĐỔI `shot_ids`!).\n"
                "1. ĐỌC THÀNH TIẾNG toàn bộ bài nói liên tục (`BÀI NÓI LIỀN MẠCH`): **XÓA SẠCH GIỌNG CHUYÊN GIA / HIỀN KHÔ / LUẬT SƯ / PHÁT THANH VIÊN** "
                "(*the practitioner*, *the instrument*, *lower thoracic region*, *mixed than appearances suggest*, *doesn't establish*, *no confirmation here*, *holds our attention*) và **XÓA SẠCH LẶP CÂU SÁT NHAU**!\n"
                "   → Nâng cấp những câu còn nhạt/hiền thành giọng **bình luận viên mỏ hỗn có duyên, troll mặn, cà khịa thông minh & chọc cười sắc bén** (vẫn sạch an toàn YouTube, giữ lửa tới giây cuối)!\n"
                "2. KIỂM CHỨNG KÉP trên CẢ `dlg` (thoại gốc) LẪN `vis` (hình ảnh): thông tin có thật trong `dlg` là HỢP LỆ — KHÔNG xóa oan! Không bịa sự kiện trái `dlg`/`vis`.\n"
                "3. CẤM TUYỆT ĐỐI viết câu lộ quy trình AI vào lời đọc (`supplied visuals`, `supplied description`, `subtitles we have`, `hình ảnh được cung cấp`, `phụ đề hiện có`).\n"
                "Trả về JSON: {\"patches\": [{\"beat_id\": 3, \"narration\": \"câu mới mặn mà, cà khịa duyên dáng hơn\", \"reason\": \"lý do ngắn\"}]}. KHÔNG trả trường `shot_ids`! Nếu tất cả đã ổn, trả {\"patches\": []}."
            )
            usr_p = (
                f"NGÔN NGỮ: {language} | CHẾ ĐỘ: {narrative_mode} | TỪ HIỆN TẠI: {cur_words} / MỤC TIÊU: ~{target_words}\n"
                f"STORY BIBLE: {json.dumps(bible_mini, ensure_ascii=False)}{lawyer_alert_block}\n"
                f"BÀI NÓI LIỀN MẠCH (ĐỌC THỬ ĐỘ MƯỢT TAI — ĐẶC BIỆT SOI NỬA SAU XEM CÓ BỊ CHÁN, LẶP Ý HAY GIỌNG LUẬT SƯ KHÔNG):\n{full_read_aloud}\n\n"
                f"KHO CẢNH + THOẠI ĐỐI CHỨNG: {json.dumps(compact_groups, ensure_ascii=False)}\n"
                f"BẢN NHÁP: {json.dumps(compact_beats, ensure_ascii=False)}"
            )
            try:
                patched = self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier="medium")
                patches = (patched.get("patches") if isinstance(patched, dict) else None) or []
                if isinstance(patches, list) and patches:
                    if frozen_plan is not None:
                        updated, applied, rej = apply_narration_patches(draft_script, frozen_plan, patches)
                        if rej:
                            logger.warning("🛡️ [Contract Guard] Đã chặn %d patch vi phạm quyền sửa ở Pass 3B: %s", len(rej), rej[:5])
                        logger.info("✨ [Pass 3B Max Quality] Đã chuốt & nâng cấp an toàn %d/%d Beat (0 thay đổi shot_ids)!", applied, len(beats))
                        return updated
            except Exception as exc:
                logger.warning("Pass 3B Max Quality patch lỗi (%s), giữ bản nháp 3A.", exc)
            return draft_script

        multi_src = comprehension.get("multi_source_info") or {}
        multi_critic_note = ""
        if multi_src and int(multi_src.get("count") or 0) >= 2:
            order_chain = " → ".join(f"V{i+1}" for i in range(int(multi_src["count"])))
            multi_critic_note = (
                f"\n5. TỔNG HỢP NHIỀU LINK ({order_chain}): BẮT BUỘC giữ nguyên Hook mở đầu từ Link #1 (`V1_Sxxx`) "
                f"và giữ đúng thứ tự review tuần tự **{order_chain}** (TUYỆT ĐỐI KHÔNG đảo thứ tự link!)."
            )

        sys_p = (
            "Bạn là Biên tập viên Giọng Nói YouTube & Kiểm chứng Kép (CHỈ ĐƯỢC SỬA `narration`, TUYỆT ĐỐI GIỮ NGUYÊN SỐ LƯỢNG BEAT, `beat_id` VÀ `shot_ids`!).\n"
            "Kiểm tra bản nháp theo 2 trục và SỬA TRIỆT ĐỂ:\n"
            "1. TRỤC 1 — ĐỌC THÀNH TIẾNG & XÓA MÙI AI: Đọc `BÀI NÓI LIỀN MẠCH` từ đầu đến cuối như người thật đang thu âm. Xóa mọi chỗ chuyển đoạn bị khựng, lặp khuôn mở đầu, giọng đọc camera an ninh (CCTV: 'gestures with his arms', 'holds paper', 'remains visible'), và sáo ngữ bài luận AI ('takes a sharp turn', 'starts to take shape', 'một bước ngoặt bất ngờ', 'qua đó cho thấy'). Dùng văn nói tự nhiên (tiếng Anh dùng contractions, tiếng Việt gần gũi), xen kẽ câu ngắn chặt nhịp với câu kể trôi chảy.\n"
            "2. TRỤC 2 — KIỂM CHỨNG KÉP (CẢ THOẠI `dlg` LẪN HÌNH `vis`): Đối chiếu từng Beat với `dlg` (lời thoại thật trong phụ đề gốc), `vis` (hình ảnh), và `story` trong kho cảnh. Mọi chi tiết có căn cứ trong `dlg` hoặc `story_bible` đều HỢP LỆ — KHÔNG xóa oan! Chỉ sửa nếu câu dẫn bịa sự kiện/động cơ không có trong cả `dlg` lẫn `vis`.\n"
            "3. CẤM TUYỆT ĐỐI LỘ META QUY TRÌNH: KHÔNG BAO GIỜ viết các cụm như 'supplied visuals', 'supplied description', 'subtitles we have', 'provided transcript', 'hình ảnh được cung cấp', 'phụ đề hiện có' vào lời đọc cho khán giả.\n"
            "4. GIỮ NGUYÊN CẤU TRÚC KHÓA HÌNH (`FrozenVisualPlan`): KHÔNG thêm/bớt/tách/gộp Beat, KHÔNG đổi `beat_id`, KHÔNG đổi `shot_ids`."
            f"{multi_critic_note}\n"
            "Trả về JSON giữ nguyên schema (`title`, `angle_summary`, `critic_notes`, `beats` với đủ `beat_id` và `narration`)."
        )
        usr_p = f"""
NGÔN NGỮ: {language} | CHẾ ĐỘ: {narrative_mode}
TỪ HIỆN TẠI: {cur_words} | MỤC TIÊU: ~{target_words}
STORY BIBLE: {json.dumps(bible_mini, ensure_ascii=False)}{lawyer_alert_block}
CẤM DÙNG: {json.dumps(editorial_plan.get("banned_cliches", []), ensure_ascii=False)}
BÀI NÓI LIỀN MẠCH (ĐỌC THỬ TỪ ĐẦU ĐẾN CUỐI):
{full_read_aloud}

KHO CẢNH + THOẠI ĐỐI CHỨNG: {json.dumps([{"shots": g["shot_ids"], "vis": g.get("visual_summary", ""), "dlg": g.get("dialogue_snippets", ""), "story": g.get("story_meaning", "")} for g in groups], ensure_ascii=False)}

BẢN NHÁP:
{json.dumps(draft_script, ensure_ascii=False)}
"""
        try:
            refined = self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier="medium")
            if isinstance(refined, dict) and isinstance(refined.get("beats"), list) and len(refined["beats"]) >= 2:
                # Pass raw beat_id & narration straight into atomic validator (no coercion, no dropping empty items!)
                raw_p = [
                    {
                        "beat_id": b.get("beat_id") if isinstance(b, dict) else None,
                        "narration": b.get("narration") if isinstance(b, dict) else None,
                    }
                    for b in refined["beats"]
                ]
                updated, applied, errs = apply_narration_patches(draft_script, frozen_plan, raw_p, atomic=True)
                if errs:
                    logger.warning("🛡️ [Contract Guard] Pass 3B full-JSON batch bị từ chối (%s) — giữ nguyên bản nháp 3A.", errs[:4])
                    return draft_script
                if refined.get("critic_notes"):
                    updated["critic_notes"] = refined["critic_notes"]
                return updated
        except Exception as exc:
            logger.warning("Pass 3B Self-Critic lỗi (%s), giữ bản nháp 3A.", exc)
        return draft_script

    @staticmethod
    def _sanitize_script(
        script: dict[str, Any],
        editorial_plan: dict[str, Any],
        shot_catalog: dict[str, Any],
        comprehension: dict[str, Any],
        narrative_mode: str,
        allow_original_inserts: bool,
        max_original_inserts: int,
        hook_mode: str = "original_cold_open",
        hook_duration_sec: float = 5.0,
        srt_cues: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        srt_cues = srt_cues or []
        all_shots = [s for s in (shot_catalog.get("shots") or []) if s.get("usable")]
        unusable_set = set((comprehension.get("content_profile") or {}).get("unusable_shot_ids") or [])
        valid_shots = [s for s in all_shots if s["shot_id"] not in unusable_set]
        if not valid_shots:
            valid_shots = all_shots
        shot_map = {s["shot_id"]: s for s in valid_shots}
        src_dur = float(shot_catalog.get("duration_sec") or 60.0)

        # Helper: pick a single clean Atomic Shot interval (NEVER crosses shot boundary on silent/highlight videos!)
        audio_type = str((comprehension.get("content_profile") or {}).get("source_audio_type") or "narrated_video")
        is_silent_or_music = (audio_type == "silent_or_music") or (narrative_mode == "non_linear") or (not srt_cues)

        def _fit_clean_hook_interval(sh: dict[str, Any], target_max: float = 8.0) -> tuple[float, float] | None:
            safe_s = round(sh["start"] + 0.04, 2)
            safe_e = round(sh["end"] - 0.04, 2)
            if safe_e - safe_s < 1.5:
                return None
            # For silent/music videos: play the FULL natural Atomic Shot (flexible up to target_max, never hard-cut at 5s!)
            if is_silent_or_music:
                end_clamped = round(min(safe_e, safe_s + target_max), 2)
                return (safe_s, end_clamped) if (end_clamped - safe_s >= 1.5) else None
            # For speech videos: snap strictly to COMPLETE sentence boundaries (1.5s–9.5s) — NEVER cut mid-sentence!
            snapped = snap_insert_to_complete_sentence(
                safe_s,
                min(safe_e, safe_s + max(7.0, target_max)),
                srt_cues,
                src_dur,
                min_dur=1.5,
                max_dur=max(8.5, target_max + 1.5),
            )
            if snapped:
                return snapped
            # Only fallback to full single shot if no speech cue overlaps it
            end_clamped = round(min(safe_e, safe_s + target_max), 2)
            return (safe_s, end_clamped) if (end_clamped - safe_s >= 1.5) else None

        # Build ranked Peak Visual Hook candidates (Pass 1 best_hook_shot_ids > top visual_appeal groups > Pass 2 hook_shot_ids)
        # Strictly prefers peak climax/reveal shots AFTER the first 15% of the video to avoid boring talking-head intros!
        peak_candidates: list[str] = []
        for sid in (comprehension.get("content_profile") or {}).get("best_hook_shot_ids") or []:
            if sid in shot_map and sid not in peak_candidates:
                peak_candidates.append(sid)
        comp_groups = comprehension.get("shot_groups") or []
        ranked_groups = sorted(
            comp_groups,
            key=lambda g: (
                int(g.get("visual_appeal") or g.get("intensity") or 5),
                1 if (src_dur > 60.0 and float(g.get("start") or 0.0) >= src_dur * 0.15) else 0,
                int(g.get("intensity") or 5),
            ),
            reverse=True,
        )
        for g in ranked_groups[:6]:
            for sid in (g.get("shot_ids") or []):
                if sid in shot_map and sid not in peak_candidates:
                    peak_candidates.append(sid)
                    break
        for sid in (editorial_plan.get("hook_shot_ids") or []):
            if sid in shot_map and sid not in peak_candidates:
                peak_candidates.append(sid)

        # Prioritize peak shots that are NOT in the boring first 15% intro zone (if such peak shots exist)
        non_intro_peaks = [sid for sid in peak_candidates if src_dur <= 60.0 or shot_map[sid]["start"] >= src_dur * 0.15]
        ordered_peaks = non_intro_peaks + [sid for sid in peak_candidates if sid not in non_intro_peaks]

        # Build Cold Open Original Hook at start (locked to 1 clean Atomic Shot or complete sentence)
        # In multi-source mode, STRICTLY prioritize Link #1 (V1_*) as the primary Hook source!
        multi_src = comprehension.get("multi_source_info") or {}
        primary_hook_prefix = str(multi_src.get("primary_hook_prefix") or "") if int(multi_src.get("count") or 0) >= 2 else ""
        if primary_hook_prefix:
            v1_peaks = [sid for sid in ordered_peaks if sid.startswith(primary_hook_prefix)]
            if not v1_peaks:
                v1_shots = [s for s in valid_shots if s["shot_id"].startswith(primary_hook_prefix) and (s["end"] - s["start"]) >= 1.8]
                v1_shots.sort(key=lambda s: float(s.get("motion_score") or 0.0), reverse=True)
                v1_peaks = [s["shot_id"] for s in v1_shots[:4]]
            ordered_peaks = v1_peaks + [sid for sid in ordered_peaks if sid not in v1_peaks]

        cold_open_hook: dict[str, Any] = {"enabled": False, "start": 0.0, "end": 0.0, "shot_id": ""}
        if (hook_mode or "").lower() == "original_cold_open":
            hook_sids = list(ordered_peaks)
            good_shots = [s for s in valid_shots if (s["end"] - s["start"]) >= 2.2]
            if not hook_sids and good_shots:
                pool = [s for s in good_shots if src_dur <= 60.0 or s["start"] >= src_dur * 0.15] or good_shots
                best_sh = max(pool, key=lambda s: float(s.get("motion_score") or 0.0))
                hook_sids = [best_sh["shot_id"]]
            for hsid in hook_sids:
                fit = _fit_clean_hook_interval(shot_map[hsid], target_max=max(7.5, float(hook_duration_sec or 7.5)))
                if fit:
                    cold_open_hook = {
                        "enabled": True,
                        "start": fit[0],
                        "end": fit[1],
                        "shot_id": hsid,
                        "source_video": str(shot_map[hsid].get("source_video") or ""),
                    }
                    break

        beats_in = script.get("beats") if isinstance(script.get("beats"), list) else []
        clean_beats: list[dict[str, Any]] = []
        inserts_used = 0

        for idx, b in enumerate(beats_in, start=1):
            if not isinstance(b, dict):
                continue
            narration = str(b.get("narration") or "").strip()
            if not narration:
                continue

            raw_sids = b.get("shot_ids") if isinstance(b.get("shot_ids"), list) else []
            sids = [sid for sid in raw_sids if sid in shot_map]

            # Fallback if AI picked an invalid/filtered shot_id: map proportionally
            if not sids and valid_shots:
                pos = int(((idx - 1) / max(1, len(beats_in))) * len(valid_shots))
                pos = max(0, min(len(valid_shots) - 1, pos))
                sids = [valid_shots[pos]["shot_id"]]

            # NOTE: Never blindly swap Beat 1's shot_ids after narration is already written
            # (that would break voice-to-image sync!). Peak-opening selection is enforced jointly
            # with narration in Pass 1 (best_hook_shot_ids) + Pass 2 + Pass 3A + Pass 3B!

            starts = [shot_map[sid]["start"] for sid in sids]
            ends = [shot_map[sid]["end"] for sid in sids]
            sr = [round(min(starts), 2), round(max(ends), 2)]

            ins = b.get("original_insert") if isinstance(b.get("original_insert"), dict) else {}
            clean_ins = {"enabled": False, "start": 0.0, "end": 0.0, "reason": ""}
            if allow_original_inserts and inserts_used < max_original_inserts and ins.get("enabled"):
                i_s = max(0.0, min(src_dur, float(ins.get("start") or 0.0)))
                i_e = max(i_s, min(src_dur, float(ins.get("end") or 0.0)))
                snapped = snap_insert_to_complete_sentence(i_s, i_e, srt_cues, src_dur)
                if snapped:
                    clean_ins = {
                        "enabled": True,
                        "start": snapped[0],
                        "end": snapped[1],
                        "source_video": str(shot_map[sids[0]].get("source_video") or "") if (sids and sids[0] in shot_map) else "",
                        "reason": str(ins.get("reason") or ""),
                    }
                    inserts_used += 1

            leaks = find_meta_leakage(narration)
            if leaks:
                logger.warning("🛡️ [Anti-Meta Guard] Đã lọc cụm lộ quy trình ở Beat #%d: %s", idx, leaks[:3])
                cleaned_nar = strip_meta_leakage_sentences(narration)
                if cleaned_nar and not find_meta_leakage(cleaned_nar):
                    narration = cleaned_nar
                else:
                    # Never restore leaked meta text; synthesize a clean neutral bridge from visual_focus
                    vf_clean = strip_meta_leakage_sentences(str(b.get("visual_focus") or "").strip())
                    narration = vf_clean if (vf_clean and not find_meta_leakage(vf_clean)) else "Then the scene shifts."

            raw_role = str(b.get("role") or "").strip().lower()
            if raw_role not in ("hook", "setup", "escalation", "climax", "payoff"):
                raw_role = "hook" if (idx == 1 and narrative_mode in ("chronological", "non_linear", "multi_compilation")) else "escalation"

            clean_beats.append({
                "beat_id": idx,
                "role": raw_role,
                "narrative_mode": narrative_mode,
                "nosub_subtype": str((comprehension.get("content_profile") or {}).get("nosub_subtype") or ""),
                "section": str(b.get("section") or f"Phần {idx}"),
                "narration": narration,
                "shot_ids": sids,
                "source_range": sr,
                "visual_focus": str(b.get("visual_focus") or ""),
                "mood": str(b.get("mood") or "dramatic").strip().lower(),
                "original_insert": clean_ins,
            })

        if not clean_beats:
            raise RuntimeError("Bộ óc AI không sinh được Beat kịch bản nào hợp lệ.")

        # Guarantee at least 2 clean middle hooks when user enabled Middle Hook (never leave 0 inserts!)
        if allow_original_inserts and max_original_inserts >= 1 and len(clean_beats) >= 6:
            desired_min = min(2, max_original_inserts)
            if inserts_used < desired_min:
                used_hook_sids = {cold_open_hook.get("shot_id", "")}
                # Pick evenly spaced anchor beats around 35% and 70% of the review
                anchor_indices = [
                    max(2, int(len(clean_beats) * 0.35)),
                    max(4, int(len(clean_beats) * 0.70)),
                ]
                for bi in anchor_indices:
                    if inserts_used >= desired_min or bi >= len(clean_beats) - 1:
                        break
                    target_beat = clean_beats[bi]
                    if (target_beat.get("original_insert") or {}).get("enabled"):
                        continue
                    # Pick the cleanest single Atomic Shot (>= 2.2s) from or right after this beat's shots
                    cand_sids = list(target_beat.get("shot_ids") or [])
                    ordered_valid = [s["shot_id"] for s in valid_shots]
                    if cand_sids and cand_sids[-1] in ordered_valid:
                        pos = ordered_valid.index(cand_sids[-1])
                        for off in (1, 2, -1, 3):
                            if 0 <= pos + off < len(ordered_valid):
                                cand_sids.append(ordered_valid[pos + off])
                    chosen_fit = None
                    chosen_sid = ""
                    for sid in cand_sids:
                        if sid in used_hook_sids or sid not in shot_map:
                            continue
                        fit = _fit_clean_hook_interval(shot_map[sid], target_max=5.5)
                        if fit:
                            chosen_fit = fit
                            chosen_sid = sid
                            break
                    if chosen_fit:
                        target_beat["original_insert"] = {
                            "enabled": True,
                            "start": chosen_fit[0],
                            "end": chosen_fit[1],
                            "shot_id": chosen_sid,
                            "source_video": str(shot_map[chosen_sid].get("source_video") or ""),
                            "reason": f"Cảnh gốc cao trào ({chosen_sid})",
                        }
                        used_hook_sids.add(chosen_sid)
                        inserts_used += 1

        return {
            "title": str(script.get("title") or "Video Review"),
            "angle_summary": str(script.get("angle_summary") or ""),
            "narrative_mode": narrative_mode,
            "nosub_subtype": str((comprehension.get("content_profile") or {}).get("nosub_subtype") or ""),
            "critic_notes": str(script.get("critic_notes") or ""),
            "cold_open_hook": cold_open_hook,
            "beats": clean_beats,
        }
