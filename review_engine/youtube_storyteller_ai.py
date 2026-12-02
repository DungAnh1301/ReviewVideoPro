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
        wps = WORDS_PER_SEC.get(language.lower(), 3.2)
        target_words = int(round(eff_target * wps))

        prof = comprehension.get("content_profile") or {}
        narrative_mode = str(comprehension.get("narrative_mode") or prof.get("narrative_mode") or "chronological")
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

        # --- PASS 3A: MICRO-BEAT WRITER + DIRECT SHOT PICKER (with automatic retry if beats is empty OR Beat 1 missed climax hook!) ---
        p3a_tier = "high" if max_quality_ai else "low"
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
            # Verify Beat 1 actually opens with a climax hook (NOT boring 0:00–15% intro) on single-link videos >= 90s!
            if (
                p3_try == 1
                and narrative_mode in ("chronological", "non_linear")
                and non_intro_hooks
                and isinstance(beats_out[0], dict)
            ):
                b1_sids = [sid for sid in (beats_out[0].get("shot_ids") or []) if sid in shot_start_map]
                if b1_sids and all(shot_start_map[sid] < src_dur * 0.15 for sid in b1_sids):
                    logger.warning(
                        "⚠️ [Pass 3A] Beat 1 lại mở đầu bằng cảnh đầu video %s (%.1fs) thay vì cảnh cao trào Hook %s → Tự động gọi lại Pass 3A ép Hook mở đầu!",
                        b1_sids,
                        shot_start_map[b1_sids[0]],
                        non_intro_hooks[:3],
                    )
                    hook_retry_warning = (
                        f"LẦN TRƯỚC BẠN ĐÃ MẮC LỖI: Beat 1 lại lấy {b1_sids} (đoạn đầu nhàm chán của video)! "
                        f"LẦN NÀY BẮT BUỘC BEAT 1 (và BEAT 2 nếu cần) PHẢI chọn shot từ danh sách cao trào {non_intro_hooks[:4]} "
                        f"và viết lời giật tít (flash-forward) đúng về cảnh cao trào đó, RỒI MỚI quay về diễn biến chính từ Beat 2/3!"
                    )
                    continue
            break

        # --- PASS 3B: SELF-CRITIC (always ON in Max Quality AI mode when Pass 3A produced valid beats) ---
        is_codex_backend = str(getattr(self.llm, "backend", "") or "").lower() in ("codex", "openai")
        has_valid_draft = isinstance(draft_script, dict) and isinstance(draft_script.get("beats"), list) and len(draft_script["beats"]) >= 3
        if ((fast_brain or is_codex_backend) and not max_quality_ai) or (not has_valid_draft):
            if is_codex_backend and not fast_brain:
                logger.info("⚡ [Tối ưu tốc độ] Bỏ qua Pass 3B thừa trên Codex CLI (tiết kiệm 3–6 phút & ~35% token) → Chuyển thẳng sang tạo giọng & dựng hình!")
            final_script = draft_script
        else:
            logger.info("🔍 [Pass 3B - %s] Bộ óc Đạo diễn Kiểm duyệt đang chuốt văn nói & kiểm tra chéo hình–lời...", "MAX QUALITY" if max_quality_ai else "Standard")
            final_script = self._pass3b_self_critic(
                job_dir=str(job_path),
                comprehension=comprehension,
                editorial_plan=editorial_plan,
                draft_script=draft_script,
                narrative_mode=narrative_mode,
                target_words=target_words,
                language=language,
                compact_patch=is_codex_backend,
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
                "shots": g["shot_ids"],
                "vis": g["visual_summary"][:120],
                "story": g["story_meaning"][:120],
            }
            for g in groups
        ]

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
            f"VĂN PHONG CHỦ ĐẠO CHO VIDEO NÀY: {rec_tone}. "
            + (
                "ĐƯỢC PHÉP pha hài hước duyên dáng, cà khịa nhẹ hoặc so sánh đời thường đúng tình huống (không gượng ép)."
                if humor_ok
                else "CHỦ ĐỀ NGHIÊM TÚC / NHẠY CẢM: giữ sự chân thật, đồng cảm hoặc hồi hộp sâu sắc — TUYỆT ĐỐI KHÔNG đùa cợt hay cà khịa lạc tông!"
            )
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
CHẾ ĐỘ: {mode_rule}{multi_block}{max_q_angle_note}{history_block}{voice_block}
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
            f"   - Văn phong phù hợp chủ đề video này: {rec_tone}. "
            + (
                "Cài xen kẽ câu bình luận dí dỏm, hài hước nhẹ nhàng, cà khịa duyên đúng tình huống (không gượng ép)."
                if humor_ok
                else "Chủ đề nghiêm túc/cảm xúc: giữ giọng chân thật, đồng cảm hoặc hồi hộp sâu sắc — KHÔNG đùa cợt lạc tông."
            )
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
                "   - REVIEW PHIM / CÓ SUB & CỐT TRUYỆN (CHRONOLOGICAL): Mở đầu bằng **1–2 Beat khoảnh khắc cao trào nhất** (báo hiệu nhẹ), sau đó **CẮT BỎ TRIỆT ĐỂ phần mở đầu rườm rà, chào hỏi, giới thiệu nhân vật/bối cảnh dài dòng của phim gốc — đi THẲNG vào biến cố/vấn đề chính luôn** (người xem video ngắn/TikTok không kiên nhẫn nghe giải thích lê thê!), rồi kể tiếp chuẩn theo TIMELINE cốt truyện — giọng đọc nói tới đâu hình chiếu đúng tới đó!"
            )

        sys_p = (
            "Bạn là Biên kịch YouTube/TikTok triệu view & Đạo diễn dựng hình Shot-First (viết tự nhiên như người thật, KHÔNG máy móc).\n"
            "1. PHẦN MỞ ĐẦU & MẠCH KỂ (KHÔNG ÉP CỨNG SỐ GIÂY):\n"
            f"{opening_rule}\n"
            "   - Dẫn dắt trọn vẹn theo đường cong `story_milestones` (Nguyên nhân gọn → Trở ngại → Bước ngoặt → Kết quả/Cú lật khép lại câu hỏi đầu video).\n"
            "2. VAI TRÒ HÌNH – LỜI & BẰNG CHỨNG HÌNH ẢNH (ƯU TIÊN CAO NHẤT):\n"
            "   - Khi hình chiếu hành động cụ thể → lời dẫn kể đúng điều đang xảy ra trên màn hình.\n"
            "   - Khi cần kể bối cảnh hoặc suy nghĩ → chọn hình gợi đúng nhân vật/tình huống, TUYỆT ĐỐI không nói như thể hình đang chiếu chi tiết không có trong shot.\n"
            "   - Mọi Beat chỉ chọn 1–4 `shot_ids` có thật từ `shot_groups` (không bịa mã shot, không bịa chi tiết trái `shot_groups`) và **ĐẢM BẢO độ dài lời đọc khớp với tổng thời lượng thật của các `shot_ids` đã chọn** (cảnh ~4–5s thì lời tối đa 12–16 từ; muốn kể dài hơn thì chọn thêm 2–3 shot liền kề từ CÙNG 1 video để không bị thiếu hình phải chèn cảnh dự phòng!).\n"
            "   - **KẾT THÚC CÓ ĐIỂM RƠI & CHỐNG LẶP:** Không lặp lại cùng một nhận xét chung chung qua nhiều Beat liên tiếp; Beat cuối cùng BẮT BUỘC phải chốt lại bằng đáp án/kết quả/nhận xét đọng lại (CẤM kết lửng kiểu 'chờ xem chuyện gì xảy ra tiếp theo').\n"
            "3. VĂN NÓI CUỐN HÚT, CẤM MÔ TẢ KIỂU CAMERA AN NINH (CCTV) NHÀM CHÁN:\n"
            f"{tone_block}\n"
            "   - ❌ CẤM TUYỆT ĐỐI kiểu đọc mô tả đồ vật khô khan ('Green gloves fill the frame', 'She holds position', 'Another ear, another placement', 'A moment later she lifts her head').\n"
            "   - ✅ VIẾT NHƯ NGƯỜI THẬT KỂ CHUYỆN TRIỆU VIEW: đánh thẳng vào CẢM XÚC, ĐỘ KHÓ, NỖI SỢ/ĐAU, SỰ BẤT NGỜ và CÚ LẬT LÚC XEM KẾT QUẢ! Mỗi Beat ngắn gọn, có lực, có câu chuyển tò mò sang Beat tiếp theo.\n"
            "   - Thay mọi thuật ngữ y học/kỹ thuật khó hiểu bằng lời bình dân; CẤM từ AI sáo rỗng: unstoppable, titan, obliterating, relentless, agonizing, deafening, demolition force, delve, testament, breathtaking, jaw-dropping, in a split second.\n"
            "4. ĐA DẠNG NHỊP CÂU (BURSTINESS): Tránh lặp khuôn 'Doing X, Y happens'. Đan xen linh hoạt câu ngắn tạo điểm nhấn với câu kể tròn ý theo nhịp tự nhiên của cảnh.\n"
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
            n_vids = int(multi_src["count"])
            # Give Link #1 (V1 — hero/hook link) slightly more screen time (~1.5x-1.7x each other link, i.e. +1-2 Beats)
            other_v = max(2, int(round(ideal_beats / (n_vids + 0.6))))
            v1_beats = max(other_v + 1, int(round(other_v * 1.6)))
            beat_budget_line += (
                f" — trong đó **Link #1 (`V1` — link chủ chốt)** chiếm thời lượng nhỉnh hơn một chút (**{v1_beats} Beat**), "
                f"còn mỗi link phụ (`V2..V{n_vids}`) gọn gàng khoảng **{other_v} Beat** (dồn nhiều thời lượng nhất cho khối `is_climax` hay nhất của từng video!)."
            )

        # Compact Pass 2 strategy so Pass 3A prompt stays fast & clean (skip bloated candidate_angles/rationale!)
        hook_candidates: list[str] = []
        for sid in list(editorial_plan.get("hook_shot_ids") or []) + list(profile.get("best_hook_shot_ids") or []):
            if sid and sid not in hook_candidates:
                hook_candidates.append(str(sid))
        hook_candidates = hook_candidates[:5]

        compact_plan = {
            "chosen_angle": editorial_plan.get("chosen_angle") or editorial_plan.get("angle") or "",
            "voice_persona": editorial_plan.get("voice_persona") or "",
            "banned_cliches": (editorial_plan.get("banned_cliches") or [])[:8],
            "hook_shot_ids": hook_candidates,
            "sections": editorial_plan.get("sections") or [],
        }

        hook_enforce_block = ""
        if hook_candidates and narrative_mode in ("chronological", "non_linear"):
            hook_enforce_block = (
                f"\n🔥 HOOK_SHOT_IDS_BẮT_BUỘC (1–2 cảnh cao trào hay nhất): {json.dumps(hook_candidates, ensure_ascii=False)}\n"
                "- ⭐ QUY TẮC MỞ ĐẦU BẮT BUỘC (FLASH-FORWARD HOOK): **BEAT 1 (và BEAT 2 nếu phần mở đầu có 2 cảnh)** BẮT BUỘC phải chọn `shot_ids` nằm trong `HOOK_SHOT_IDS_BẮT_BUỘC` ở trên và viết lời dẫn giật tít trực tiếp về khoảnh khắc cao trào đó! "
                "❌ CẤM TUYỆT ĐỐI mở đầu Beat 1 bằng cảnh chào hỏi/nói chuyện đầu video (`S001..S010`). Từ Beat 2 hoặc Beat 3 trở đi mới quay lại diễn biến chính và kể xuôi thời gian!\n"
            )
        if hook_retry_warning:
            hook_enforce_block += f"\n🚨 CẢNH BÁO SỬA LỖI NGAY: {hook_retry_warning}\n"

        usr_p = f"""
CHIẾN LƯỢC PASS 2 (PHIÊN BẢN #{run_index}): {json.dumps(compact_plan, ensure_ascii=False)}{hook_enforce_block}
CHARACTER BIBLE: {json.dumps(profile.get("character_bible", []), ensure_ascii=False)}
KHO NHÓM CẢNH HỢP LỆ (CHỈ chọn shot_ids nằm trong danh sách này):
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
      "section": "Tên phần",
      "narration": "1-2 câu văn nói sắc, cuốn ({wpb_lo}-{wpb_hi} từ), không chứa [SFX] hay markdown.",
      "shot_ids": ["<chọn từ HOOK_SHOT_IDS_BẮT_BUỘC cho Beat 1>"],
      "visual_focus": "Hình ảnh chính đang được kể trong Beat này",
      "mood": "suspense | funny | emotional | action | informative | dramatic | calm",
      "original_insert": {{"enabled": false, "start": 0.0, "end": 0.0, "reason": ""}}
    }}
  ]
}}
"""
        return self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier=("high" if max_quality_ai else "low"))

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
    ) -> dict[str, Any]:
        beats = draft_script.get("beats") or []
        cur_words = sum(len(str(b.get("narration") or "").split()) for b in beats)
        groups = comprehension.get("shot_groups") or []

        if compact_patch:
            # Fast compact patch mode (~40-60s on Codex CLI): only return improved beats instead of echoing 17KB JSON!
            compact_beats = [
                {"beat_id": b.get("beat_id"), "narration": b.get("narration"), "shot_ids": b.get("shot_ids")}
                for b in beats
            ]
            compact_groups = [
                {"shots": g["shot_ids"], "vis": str(g.get("visual_summary") or "")[:110]}
                for g in groups
            ]
            sys_p = (
                "Bạn là Đạo diễn Kiểm duyệt Kịch bản YouTube/TikTok triệu view (chế độ Vá Nhanh — chỉ sửa những Beat chưa đủ hay/chưa khớp hình).\n"
                "Kiểm tra từng Beat với `vis` tương ứng và CHỈ trả về các Beat cần nâng cấp (viết lại thành văn nói đời thường cuốn hút, bỏ giọng tả camera an ninh, sửa mọi chi tiết lệch hình, giữ nguyên tổng số từ >= mục tiêu và thứ tự video V1→Vn).\n"
                "Trả về JSON: {\"patches\": [{\"beat_id\": 3, \"narration\": \"câu mới sắc hơn\", \"shot_ids\": [\"V1_S004\"]}]}. Nếu tất cả đã ổn, trả {\"patches\": []}."
            )
            usr_p = (
                f"NGÔN NGỮ: {language} | CHẾ ĐỘ: {narrative_mode} | TỪ HIỆN TẠI: {cur_words} / MỤC TIÊU: ~{target_words}\n"
                f"KHO CẢNH: {json.dumps(compact_groups, ensure_ascii=False)}\n"
                f"BẢN NHÁP: {json.dumps(compact_beats, ensure_ascii=False)}"
            )
            try:
                patched = self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier="low")
                patches = (patched.get("patches") if isinstance(patched, dict) else None) or []
                if isinstance(patches, list) and patches:
                    by_id = {int(b.get("beat_id") or 0): b for b in beats}
                    applied = 0
                    for p in patches:
                        if not isinstance(p, dict):
                            continue
                        bid = int(p.get("beat_id") or 0)
                        if bid in by_id:
                            if str(p.get("narration") or "").strip():
                                by_id[bid]["narration"] = str(p["narration"]).strip()
                            if isinstance(p.get("shot_ids"), list) and p["shot_ids"]:
                                by_id[bid]["shot_ids"] = p["shot_ids"]
                            applied += 1
                    logger.info("✨ [Pass 3B Max Quality] Đã chuốt & nâng cấp %d/%d Beat!", applied, len(beats))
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
            "Bạn là Đạo diễn Kiểm duyệt Kịch bản & Bằng Chứng Hình Ảnh Shot-First (kiểm tra tách biệt 2 trục: Mạch Truyện & Bằng Chứng Hình Ảnh).\n"
            "Kiểm tra bản nháp và SỬA TRIỆT ĐỂ:\n"
            "1. TRỤC 1 — MẠCH TRUYỆN & TỰ NHIÊN: Câu chuyện có liền mạch nguyên nhân → trở ngại → bước ngoặt → kết quả trả lời câu hỏi đầu video không? Nếu Hook mượn cảnh đoạn sau, lời dẫn đã báo hiệu rõ để người xem không bị rối thứ tự chưa? Có đoạn nào còn máy móc/mùi AI hay lặp khuôn câu không → viết lại đời thường, duyên dáng, có điểm nhấn hài hước tự nhiên.\n"
            "2. TRỤC 2 — BẰNG CHỨNG HÌNH ẢNH TỪNG CÂU (RẤT CHẶT): Đối chiếu từng Beat với `visual_summary` & `story_meaning` trong `shot_groups`. Nếu shot chỉ 'cùng chủ đề chung chung' mà KHÔNG chứng minh được chi tiết lời dẫn đang nói (hoặc lời nói như thể trên hình có thứ thực ra không xuất hiện) → BẮT BUỘC viết lại câu đó cho đúng hình hoặc đổi sang `shot_ids` có bằng chứng thật!\n"
            "3. CẤM từ sáo rỗng AI (unstoppable, titan, obliterating, relentless, agonizing, deafening, demolition force, testament, delve, masterpiece) và thuật ngữ hàn lâm.\n"
            "4. Tách Beat nào quá dài (>36 từ) thành 2 Beat tròn ý tự nhiên."
            f"{multi_critic_note}\n"
            "Trả về JSON hoàn thiện giữ nguyên schema (`title`, `angle_summary`, `critic_notes`, `beats`)."
        )
        usr_p = f"""
NGÔN NGỮ: {language} | CHẾ ĐỘ: {narrative_mode}
TỪ HIỆN TẠI: {cur_words} | MỤC TIÊU: ~{target_words}
CẤM DÙNG: {json.dumps(editorial_plan.get("banned_cliches", []), ensure_ascii=False)}
KHO CẢNH ĐỐI CHỨNG: {json.dumps([{"shots": g["shot_ids"], "vis": g["visual_summary"], "story": g["story_meaning"]} for g in groups], ensure_ascii=False)}

BẢN NHÁP:
{json.dumps(draft_script, ensure_ascii=False)}
"""
        try:
            refined = self.llm.ask_json(sys_p, usr_p, job_dir=job_dir, prefer_tier="low")
            if isinstance(refined, dict) and isinstance(refined.get("beats"), list) and len(refined["beats"]) >= 2:
                return refined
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

            clean_beats.append({
                "beat_id": idx,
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
            "critic_notes": str(script.get("critic_notes") or ""),
            "cold_open_hook": cold_open_hook,
            "beats": clean_beats,
        }
