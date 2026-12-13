"""AI-guided Multi-Part Split Planner for CapCut PC timelines.

When the user requests `split_parts >= 2`, this module analyzes the ordered output
segments on the final CapCut timeline (already accounting for `playback_speed`) and
selects optimal cut points between segments so:
1. Parts have balanced durations (no tiny stubs).
2. Every cut lands strictly on a clean beat/segment boundary (never mid-word).
3. Part `k-1` ends on a suspenseful cliffhanger while Part `k` opens with a strong,
   curiosity-sparking hook (ideally framed as a crisp question in `target_language`).

The resulting markers are exported onto a dedicated plain Text track (`flag=0`) in
CapCut PC (`PART 1 — ...`, `PART 2 — ...?`, `PART 3 — ...?`), spanning each part's
exact duration so the editor can snap to the edge between `PART 1` and `PART 2`
and split cleanly in 1 click.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from review_engine.llm_client import LLMClient

logger = logging.getLogger("PartSplitter")


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def _build_timeline_blocks(
    segment_manifest: list[dict[str, Any]],
    playback_speed: float = 1.0,
    word_cues: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Compute exact CapCut target timeline `[start, end]` (sec) for each segment."""
    eff_speed = max(0.75, min(2.0, float(playback_speed or 1.0)))
    cues = list(word_cues or [])
    blocks: list[dict[str, Any]] = []
    cursor = 0.0

    for idx, seg in enumerate(segment_manifest or []):
        raw_d = 0.0
        for key in ("duration_sec", "voice_duration", "out_duration", "duration"):
            v = float(seg.get(key) or 0.0)
            if v > 0.05:
                raw_d = v
                break
        if raw_d <= 0.05:
            s0 = float(seg.get("src_start") or 0.0)
            s1 = float(seg.get("src_end") or 0.0)
            if s1 > s0:
                seg_spd = max(0.5, float(seg.get("speed") or 1.0))
                raw_d = (s1 - s0) / seg_spd
        if raw_d <= 0.05:
            continue

        seg_eff_speed = max(0.5, min(2.0, float(seg.get("playback_speed") or eff_speed)))
        out_d = raw_d / seg_eff_speed
        t_start = cursor
        t_end = cursor + out_d
        cursor = t_end

        txt = str(seg.get("narration") or seg.get("text") or "").strip()
        if not txt and cues:
            matched = []
            for c in cues:
                c_mid = (float(c.get("start") or 0.0) + float(c.get("end") or 0.0)) * 0.5
                if t_start - 0.15 <= c_mid <= t_end + 0.15:
                    ct = str(c.get("text") or "").strip()
                    if ct:
                        matched.append(ct)
            txt = " ".join(matched).strip()

        blocks.append({
            "idx": len(blocks),
            "orig_idx": idx,
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "text": txt[:260],
        })

    return blocks, round(cursor, 3)


DEFAULT_MIN_PART_SEC: float = 70.0  # Tối thiểu 1 phút 10 giây (70s) cho mỗi Part SAU KHI đã áp speed


def _deterministic_balanced_cuts(
    blocks: list[dict[str, Any]],
    eff_parts: int,
    total_dur: float,
    min_part_sec: float = DEFAULT_MIN_PART_SEC,
) -> list[int]:
    """Fallback balanced cut indices (start block index for Part 2 .. Part eff_parts) honoring `min_part_sec`."""
    n = len(blocks)
    if eff_parts <= 1 or n <= 1:
        return []
    cuts: list[int] = []
    for k in range(1, eff_parts):
        target_t = total_dur * (k / eff_parts)
        prev_idx = cuts[-1] if cuts else 0
        prev_t = blocks[prev_idx]["start"]
        lo = prev_idx + 1
        hi = n - (eff_parts - k)
        rem_parts = eff_parts - k
        # Only allow candidates keeping both current part >= min_part_sec and remaining tail >= rem_parts * min_part_sec
        feasible = [
            i for i in range(lo, hi + 1)
            if (blocks[i]["start"] - prev_t) >= min_part_sec
            and (total_dur - blocks[i]["start"]) >= rem_parts * min_part_sec
        ]
        pool = feasible if feasible else list(range(lo, hi + 1))
        best_i = min(pool, key=lambda i: abs(blocks[i]["start"] - target_t))
        cuts.append(best_i)
    return cuts


def format_part_plan_text(markers: list[dict[str, Any]]) -> str:
    """Render human-readable multi-part cut guide following the standard Đoạn / Mở đầu ấn tượng / Nội dung chính template."""
    lines: list[str] = []
    for m in markers or []:
        idx = int(m.get("part_index") or 1)
        t0 = _fmt_mmss(float(m.get("start") or 0.0))
        t1 = _fmt_mmss(float(m.get("end") or 0.0))
        title = str(m.get("hook_question") or m.get("label") or f"Part {idx}").strip()
        hook_open = str(m.get("hook_opening") or m.get("reason") or title).strip()
        main_body = str(m.get("main_content") or "").strip()
        lines.append(f"Đoạn {idx}: {title}")
        lines.append(f"Thời gian: {t0} - {t1}")
        lines.append("Tóm tắt nội dung:")
        lines.append(f"Mở đầu ấn tượng: {hook_open} - (tại {t0})")
        if main_body:
            lines.append(f"Nội dung chính: {main_body}")
        lines.append("")
    return "\n".join(lines).strip() + ("\n" if lines else "")


def plan_capcut_part_markers(
    llm: LLMClient | None,
    job_dir: str | Path,
    segment_manifest: list[dict[str, Any]],
    num_parts: int,
    playback_speed: float = 1.0,
    target_language: str = "English",
    word_cues: list[dict[str, Any]] | None = None,
    video_title: str = "",
    min_part_sec: float = DEFAULT_MIN_PART_SEC,
) -> list[dict[str, Any]]:
    """Plan `num_parts` CapCut Text Marker spans (full-timeline continuous bars, >= `min_part_sec` each after speed)."""
    req_parts = int(num_parts or 0)
    if req_parts < 2:
        return []

    blocks, total_dur = _build_timeline_blocks(
        segment_manifest=segment_manifest,
        playback_speed=playback_speed,
        word_cues=word_cues,
    )
    floor_sec = max(5.0, float(min_part_sec or DEFAULT_MIN_PART_SEC))
    max_by_dur = int(total_dur // floor_sec)
    if max_by_dur < 2:
        logger.warning(
            "⚠️ [Chia Part] Timeline sau speed dài %s (%.1fs) < %s (2 × %.0fs) — không đủ độ dài tối thiểu 1p10s/Part, giữ nguyên 1 Part.",
            _fmt_mmss(total_dur),
            total_dur,
            _fmt_mmss(floor_sec * 2),
            floor_sec,
        )
        return []

    eff_req = min(req_parts, max_by_dur)
    if eff_req < req_parts:
        logger.info(
            "✂️ [Chia Part] Giảm số Part từ %d xuống %d để đảm bảo mỗi Part >= %s (đã tính speed %.2fx, tổng %s).",
            req_parts,
            eff_req,
            _fmt_mmss(floor_sec),
            float(playback_speed or 1.0),
            _fmt_mmss(total_dur),
        )

    # Edge case: single long clip -> split evenly by time (full timeline continuous bars)
    if len(blocks) < 2:
        step = total_dur / eff_req
        return [
            {
                "part_index": k,
                "start": round((k - 1) * step, 3),
                "end": round(total_dur if k == eff_req else k * step, 3),
                "hook_question": "",
                "hook_opening": "",
                "main_content": "",
                "label": f"PART {k}",
                "reason": "Chia đều thời lượng",
            }
            for k in range(1, eff_req + 1)
        ]

    eff_parts = min(eff_req, len(blocks))
    fallback_cuts = _deterministic_balanced_cuts(blocks, eff_parts, total_dur, min_part_sec=floor_sec)

    ai_cuts: list[int] | None = None
    ai_hooks: dict[int, str] = {}
    ai_openings: dict[int, str] = {}
    ai_mains: dict[int, str] = {}
    ai_reasons: dict[int, str] = {}

    if llm is not None:
        timeline_lines = [
            f"[{b['idx']:02d}] {_fmt_mmss(b['start'])}–{_fmt_mmss(b['end'])} | {b['text'] or '(hình ảnh chuyển cảnh)'}"
            for b in blocks[:80]
        ]
        sys_p = (
            "Bạn là Đạo Diễn Dựng Phim Ngắn TikTok / YouTube Shorts chuyên chia video dài thành nhiều Đoạn (Part 1, Part 2, Part 3...).\n"
            "NHIỆM VỤ:\n"
            f"1) Chia timeline dưới đây thành ĐÚNG {eff_parts} Đoạn (Part) nối tiếp nhau phủ kín toàn bộ timeline. "
            f"BẮT BUỘC MỖI PART PHẢI DÀI ÍT NHẤT {_fmt_mmss(floor_sec)} ({floor_sec:.0f} giây, đã tính tốc độ phát) — tuyệt đối không tạo Part ngắn hơn {floor_sec:.0f}s!\n"
            "2) Chọn điểm cắt (`start_block_idx` của Part 2, Part 3...) tại ranh giới giữa 2 đoạn sao cho:\n"
            "   - MỞ ĐẦU MỖI ĐOẠN (giây đầu tiên của Part đó) PHẢI rơi đúng vào khoảnh khắc có hình ảnh hoặc lời nói ấn tượng nhất (Hook giữ chân người xem ngay lập tức, KHÔNG bắt đầu bằng câu đệm nhàm chán hay cụt ý).\n"
            "   - Cuối Part trước khép lại ở nhịp cao trào / bỏ lửng gây tò mò khiến người xem muốn xem tiếp Part sau.\n"
            f"3) Với MỖI Đoạn (từ 1 đến {eff_parts}), cung cấp:\n"
            f"   - `hook_question`: Tên tiêu đề ngắn gọn cho đoạn (6–12 từ, <= 64 ký tự, ngôn ngữ **{target_language}**), ưu tiên đặt CÂU HỎI KHÉO LÉO, tự nhiên hướng tới người xem (kết thúc bằng '?', không lặp khuôn mẫu sáo rỗng) để hiển thị lên thanh Text `PART k` trên CapCut PC.\n"
            "   - `hook_opening`: Mô tả ngắn gọn hình ảnh/âm thanh/câu nói 'Hook' giữ chân người xem ngay giây đầu tiên của đoạn này.\n"
            "   - `main_content`: Tóm tắt ngắn gọn các sự kiện diễn ra tiếp theo theo thứ tự thời gian, tập trung vào điểm thu hút.\n"
            "CHỈ TRẢ VỀ JSON HỢP LỆ."
        )
        usr_p = (
            f"TIÊU ĐỀ VIDEO: {video_title}\n"
            f"TỔNG THỜI LƯỢNG TIMELINE CAPCUT: {_fmt_mmss(total_dur)} ({total_dur:.1f}s) | SỐ ĐOẠN (PART) CẦN CHIA: {eff_parts}\n"
            f"THỜI LƯỢNG TRUNG BÌNH MỖI ĐOẠN: ~{total_dur / eff_parts:.1f}s\n\n"
            "DANH SÁCH CÁC ĐOẠN TRÊN TIMELINE:\n"
            + "\n".join(timeline_lines)
            + "\n\nTrả về JSON đúng cấu trúc:\n"
            "{\n"
            '  "parts": [\n'
            '    {\n'
            '      "part_index": 1,\n'
            '      "start_block_idx": 0,\n'
            '      "hook_question": "Tiêu đề ngắn gọn / câu hỏi khéo léo cho Đoạn 1?",\n'
            '      "hook_opening": "Mô tả hình ảnh/câu nói Hook ấn tượng ngay giây đầu tiên của Đoạn 1",\n'
            '      "main_content": "Diễn biến chính theo thứ tự thời gian của Đoạn 1"\n'
            '    },\n'
            '    {\n'
            '      "part_index": 2,\n'
            '      "start_block_idx": 5,\n'
            '      "hook_question": "Tiêu đề ngắn gọn / câu hỏi khéo léo cho Đoạn 2?",\n'
            '      "hook_opening": "Mô tả hình ảnh/câu nói Hook ấn tượng ngay giây đầu tiên của Đoạn 2",\n'
            '      "main_content": "Diễn biến chính theo thứ tự thời gian của Đoạn 2"\n'
            '    }\n'
            "  ]\n"
            "}"
        )
        try:
            res = llm.ask_json(sys_p, usr_p, job_dir=str(job_dir), prefer_tier="low")
            raw_parts = (res or {}).get("parts") if isinstance(res, dict) else None
            if isinstance(raw_parts, list) and len(raw_parts) >= eff_parts:
                parsed_cuts: list[int] = []
                for idx_p, item in enumerate(raw_parts[:eff_parts], start=1):
                    if not isinstance(item, dict):
                        continue
                    hq = " ".join(str(item.get("hook_question") or item.get("title") or "").split()).strip()
                    if len(hq) > 72:
                        hq = hq[:69].rsplit(" ", 1)[0].rstrip(" ,;:-") + ("?" if "?" in hq else "...")
                    if hq:
                        ai_hooks[idx_p] = hq
                    ho = " ".join(str(item.get("hook_opening") or "").split()).strip()
                    if ho:
                        ai_openings[idx_p] = ho
                    mc = " ".join(str(item.get("main_content") or "").split()).strip()
                    if mc:
                        ai_mains[idx_p] = mc
                    rs = str(item.get("reason") or ho or "").strip()
                    if rs:
                        ai_reasons[idx_p] = rs
                    if idx_p >= 2:
                        try:
                            parsed_cuts.append(int(item.get("start_block_idx")))
                        except (TypeError, ValueError):
                            pass

                # Validate strictly increasing, in-bounds, and every part >= floor_sec (default 70s = 1p10s after speed)
                n = len(blocks)
                if len(parsed_cuts) == eff_parts - 1:
                    valid = True
                    prev_c = 0
                    min_req_sec = max(floor_sec, (total_dur / eff_parts) * 0.35)
                    for k_i, c_idx in enumerate(parsed_cuts):
                        max_allowed = n - (eff_parts - 1 - k_i)
                        if not (prev_c < c_idx <= max_allowed):
                            valid = False
                            break
                        prev_t = blocks[prev_c]["start"]
                        cur_t = blocks[c_idx]["start"]
                        if cur_t - prev_t < min_req_sec:
                            valid = False
                            break
                        prev_c = c_idx
                    if valid and (total_dur - blocks[parsed_cuts[-1]]["start"]) >= min_req_sec:
                        ai_cuts = parsed_cuts
        except Exception as exc:
            logger.warning("⚠️ [PartSplitter] AI chọn điểm cắt gặp lỗi (%s) — dùng chia cân đối an toàn.", exc)

    final_cuts = ai_cuts if ai_cuts is not None else fallback_cuts
    start_indices = [0] + final_cuts

    markers: list[dict[str, Any]] = []
    for k in range(1, eff_parts + 1):
        b_start = start_indices[k - 1]
        t_start = blocks[b_start]["start"] if k > 1 else 0.0
        t_end = blocks[start_indices[k]]["start"] if k < eff_parts else total_dur
        if t_end <= t_start + 0.2:
            t_end = min(total_dur, t_start + 1.0)
        hq = ai_hooks.get(k, "").strip()
        label = f"{hq} - Part {k}" if hq else f"Part {k}"
        start_seg_idx = int(blocks[b_start]["orig_idx"])
        end_seg_idx = int(blocks[start_indices[k]]["orig_idx"]) if k < eff_parts else len(segment_manifest or [])
        markers.append({
            "part_index": k,
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "start_seg_idx": start_seg_idx,
            "end_seg_idx": end_seg_idx,
            "hook_question": hq,
            "hook_opening": ai_openings.get(k, ""),
            "main_content": ai_mains.get(k, ""),
            "label": label,
            "reason": ai_reasons.get(k, ""),
        })

    # Save structured Đoạn plan guide to job_dir/part_plan.txt for quick reference
    try:
        jdir = Path(job_dir)
        if jdir.is_dir():
            (jdir / "part_plan.txt").write_text(format_part_plan_text(markers), encoding="utf-8")
    except Exception:
        pass

    logger.info(
        "✂️ [Chia %d Part CapCut] %s",
        len(markers),
        " | ".join(f"P{m['part_index']} ({_fmt_mmss(m['start'])}–{_fmt_mmss(m['end'])})" for m in markers),
    )
    return markers
