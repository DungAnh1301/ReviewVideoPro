"""Pass 1 — Shot-First Story & Visual Comprehension Engine.

Reads the 5x5 high-res labeled Shot Contact Sheets (S001..Sxxx) + shot_timeline.txt
from ShotIndexer so AI tags real atomic `shot_ids` instead of guessing timestamps.
Automatically supports both:
- `chronological`: movies, stories, narrated videos with clear timeline progression.
- `non_linear`: visual-only / silent / music-only / highlight videos where content
  can be written freely and paired with the best matching visual shots from anywhere.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from core.config_manager import atomic_write_json
from review_engine.llm_client import LLMClient

logger = logging.getLogger("StoryComprehension")


def parse_srt_cues(srt_path: str | Path) -> list[dict[str, Any]]:
    """Parse an SRT file into [{start, end, text}]."""
    p = Path(srt_path)
    if not p.is_file():
        return []
    raw = p.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    cues: list[dict[str, Any]] = []
    ts_re = re.compile(
        r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
    )
    for b in blocks:
        lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        text_idx = 0
        for i, ln in enumerate(lines[:3]):
            m = ts_re.search(ln)
            if m:
                text_idx = i + 1
                break
        if not m:
            continue
        t0 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        t1 = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
        txt = " ".join(lines[text_idx:]).strip()
        txt = re.sub(r"<[^>]+>", "", txt)
        txt = re.sub(r"\[(?:music|applause|laughter|âm nhạc|vỗ tay)\]", "", txt, flags=re.IGNORECASE).strip()
        if txt:
            cues.append({"start": round(t0, 2), "end": round(t1, 2), "text": txt})
    return cues


def format_transcript_window(cues: list[dict[str, Any]], start_sec: float, end_sec: float, max_chars: int = 18000) -> str:
    """Format transcript cues inside [start_sec, end_sec] with [mm:ss] timestamps."""
    lines: list[str] = []
    total = 0
    for c in cues:
        if c["end"] < start_sec or c["start"] > end_sec:
            continue
        mm = int(c["start"] // 60)
        ss = int(c["start"] % 60)
        line = f"[{mm:02d}:{ss:02d}] {c['text']}"
        if total + len(line) > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines) if lines else "(Video không có lời thoại — dựa 100% vào hình ảnh các lưới shot 5×5.)"


class StoryComprehensionEngine:
    """Pass 1 of the Shot-First Adaptive Brain."""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def analyze(
        self,
        job_dir: str | Path,
        video_duration_sec: float,
        shot_catalog: dict[str, Any],
        srt_path: str | Path = "",
        source_title: str = "",
        language: str = "vi",
        mode_override: str = "auto",
        force: bool = False,
    ) -> dict[str, Any]:
        job_path = Path(job_dir)
        lang_tag = (language or "en").strip().lower().replace("-", "_")
        mode_tag = (mode_override or "auto").strip().lower()
        out_file = job_path / f"comprehension_v3_{lang_tag}.json"
        if out_file.is_file() and not force:
            try:
                cached = json.loads(out_file.read_text(encoding="utf-8"))
                if (
                    cached.get("schema_version", 1) >= 2
                    and cached.get("language") == lang_tag
                    and cached.get("mode_override") == mode_tag
                    and cached.get("shot_groups")
                    and cached.get("content_profile")
                ):
                    logger.info("♻️ Tái sử dụng kết quả Pass 1 Shot-First (%s).", out_file.name)
                    return cached
            except Exception:
                pass

        cues = parse_srt_cues(srt_path) if srt_path else []
        dur = max(10.0, float(video_duration_sec or 0.0))
        eff_mode = (
            mode_override.lower()
            if mode_override and mode_override.lower() in ("chronological", "non_linear")
            else str(shot_catalog.get("detected_mode") or "chronological")
        )
        sheets_dir = str(shot_catalog.get("sheets_dir") or "")

        usable_shots = [s for s in (shot_catalog.get("shots") or []) if s.get("usable")]
        shot_index_compact = "\n".join(
            f"{s['shot_id']} ({s['start']:.1f}s-{s['end']:.1f}s, {s['duration']:.1f}s)"
            + (f": {s['srt_text'][:140]}" if s.get("srt_text") else "")
            for s in usable_shots[:240]
        )

        transcript_text = format_transcript_window(cues, 0.0, dur, max_chars=20000)

        mode_hint = (
            "CHẾ ĐỘ PHI TUYẾN TÍNH — TUYỂN CHỌN CẢNH HAY (Video không tiếng / ít lời thoại): "
            "Video này gần như không có lời thoại -> đặt `narrative_mode: \"non_linear\"`. "
            "Chấm `visual_appeal` (1–10) cho từng nhóm cảnh và loại sạch mọi cảnh rác/quảng cáo/logo/intro/outro."
            if eff_mode == "non_linear"
            else "TỰ ĐÁNH GIÁ CHẾ ĐỘ KỂ (`narrative_mode` — BẠN QUYẾT ĐỊNH TỰ ĐỘNG DỰA TRÊN HÌNH + LỜI):\n"
            "- Đặt `narrative_mode: \"chronological\"` CHỈ KHI video có **CỐT TRUYỆN LIỀN MẠCH RÕ RÀNG** (phim truyện, anime, tài liệu, 1 trận đấu duy nhất từ hiệp 1 đến kết thúc, 1 thử thách/câu chuyện mà đảo thứ tự sẽ mất logic).\n"
            "- Đặt `narrative_mode: \"non_linear\"` KHI video **KHÔNG CÓ CỐT TRUYỆN LIỀN MẠCH** dù có rất nhiều tiếng nói/bình luận (VD: clip tổng hợp đấm nhau/MMA/boxing/highlight nhiều pha rời rạc mà bình luận viên chỉ hét/bình luận theo từng pha, top khoảnh khắc, showcase sản phẩm/ẩm thực/xăm/du lịch nói chuyện rời rạc, reaction).\n"
            "Đồng thời chấm `visual_appeal` (1–10) cho từng nhóm cảnh và loại sạch mọi cảnh logo, intro/outro, quảng cáo/sponsor, QR code, nút Subscribe, credit vào `unusable_shot_ids`."
        )

        system_prompt = (
            "Bạn là chuyên gia phân tích hình ảnh & nội dung video (Shot-First Analyst). "
            "Nhiệm vụ của bạn là xem các tấm lưới 5×5 (`shot_sheet_*.jpg`) và danh sách `S001..Sxxx` "
            "để lập bản đồ kho cảnh chính xác tuyệt đối theo mã `shot_id`.\n"
            "LƯU Ý ĐỌC ẢNH: Các ô dài hoặc chuyển động mạnh được ghép 2–3 khung hình liên tiếp (ngăn bằng vạch vàng từ trái sang phải = đầu → giữa → cuối của cùng 1 shot) để bạn thấy trọn chuỗi hành động!\n"
            "TUYỆT ĐỐI KHÔNG bịa đặt mã shot không tồn tại và KHÔNG bịa chi tiết trái với hình ảnh/lời thoại.\n"
            "Chỉ trả về DUY NHẤT 1 JSON object hợp lệ."
        )

        user_prompt = f"""
TIÊU ĐỀ NGUỒN: {source_title or 'Unknown'}
TỔNG THỜI LƯỢNG: {dur:.1f} giây | TỔNG SHOT DÙNG ĐƯỢC: {len(usable_shots)}
NGÔN NGỮ: {language}
{mode_hint}

DANH SÁCH ATOMIC SHOTS (mã Sxxx khớp với nhãn vàng trên lưới ảnh 5×5):
{shot_index_compact}

PHỤ ĐỀ / LỜI THOẠI GỐC (nếu có):
{transcript_text}

TRẢ VỀ JSON ĐÚNG SCHEMA:
{{
  "content_profile": {{
    "detected_genre": "thể loại chính xác (phim hành động, kinh dị, công nghệ, ẩm thực, thể thao, đời sống, highlight...)",
    "sub_genre": "nhánh phụ",
    "source_audio_type": "movie_dialogue | narrated_video | silent_or_music",
    "narrative_mode": "chronological | non_linear (CHỈ chọn chronological nếu sub/lời thoại tạo thành cốt truyện/kịch bản rõ ràng; nếu sub ít, rời rạc, chỉ là câu cảm thán/trò chuyện vụn hoặc nghe nhầm tiếng nhạc -> BẮT BUỘC chọn non_linear!)",
    "narrative_mode_reason": "lý do ngắn gọn 1 câu vì sao chọn chronological (có cốt truyện rõ) hay non_linear (không sub / sub rời rạc không rõ nghĩa)",
    "recommended_tone": "văn phong phù hợp nhất với chủ đề video này (VD: đời thường pha hài hước cà khịa | gần gũi đồng cảm dễ hiểu | tò mò khâm phục tay nghề | hồi hộp kịch tính | trầm lắng giàu cảm xúc)",
    "humor_allowed": true,
    "core_premise": "tóm tắt bản chất cốt lõi của video trong 2-3 câu",
    "emotional_palette": ["cảm xúc 1", "cảm xúc 2"],
    "target_audience": "nhóm khán giả mục tiêu",
    "character_bible": [
      {{"name": "tên nhân vật / chủ thể chính", "role": "vai trò & đặc điểm nhận diện hình ảnh"}}
    ],
    "best_hook_shot_ids": ["S120", "S185", "S095"],
    "unusable_shot_ids": ["S001", "S179"]
  }},
  "shot_groups": [
    {{
      "group_id": 1,
      "shot_ids": ["S003", "S004", "S005"],
      "visual_summary": "mô tả chính xác những gì thực sự nhìn thấy trên các shot này",
      "story_meaning": "ý nghĩa trong mạch nội dung / hành động chính",
      "visual_appeal": 8,
      "is_junk_or_promo": false,
      "intensity": 7,
      "mood": "suspense | funny | emotional | action | informative | dramatic | calm",
      "best_quote": {{
        "has_punchline": false,
        "start": 0.0,
        "end": 0.0,
        "quote": ""
      }}
    }}
  ]
}}

YÊU CẦU BẮT BUỘC:
- `shot_groups` phải phủ đều các cảnh ĐÁNG XEM của video (khoảng 18 đến 45 nhóm cảnh), mỗi nhóm gom 1–6 `shot_ids` cùng một hành động/bối cảnh cụ thể.
- CHẤM ĐIỂM `visual_appeal` (1–10) & `intensity` (1–10) THẬT NGHIÊM KHẮC ĐỂ CHẮT LỌC TINH HOA:
  * **9–10 điểm (TIER S — Gây sốc / Cao trào / Đắt giá nhất):** Pha hành động bùng nổ, cú twist/sự cố bất ngờ, biểu cảm sốc/đau đớn/vỡ òa cực mạnh, khoảnh khắc lột xác/thành phẩm mãn nhãn nhất.
  * **7–8 điểm (TIER A — Rất hay):** Hành động chính rõ nét, xung đột căng thẳng, thao tác kỹ thuật đẹp mắt.
  * **3–5 điểm (TIER B — Nối mạch / Bình thường):** Cảnh đứng nói chuyện, đi lại, chuẩn bị, chờ đợi — TUYỆT ĐỐI không cho điểm cao!
- `best_hook_shot_ids`: BẮT BUỘC chọn **4–6 mã shot TIER S (9–10 điểm) TÁO BẠO, GÂY TÒ MÒ MẠNH & HÚT MẮT NHẤT** toàn video — **ƯU TIÊN SỐ 1** cho các khung hình có độ tò mò thị giác cao nhất (ví dụ: vị trí nhạy cảm/khó/hiếm gặp như xăm/xỏ gần eo/thắt lưng/hông/kéo áo chuẩn bị thao tác, khoảnh khắc kim/máy chạm da, biểu cảm giật mình/căng thẳng/đỏ mặt/nhăn mặt cực rõ, pha bẻ khớp hoặc cú lật ngoạn mục nhất!). **CẤM TUYỆT ĐỐI** đưa cảnh người ngồi bàn nói chuyện, cảnh dụng cụ vô hồn, cảnh tay đeo găng đơn điệu hay cảnh chào hỏi đầu video vào `best_hook_shot_ids`!
- `recommended_tone` & `humor_allowed`: Phân tích kỹ sắc thái thật của video — đặt `humor_allowed: false` với chủ đề bi kịch/đau thương/kinh dị nặng/bệnh lý nhạy cảm; đặt `humor_allowed: true` với thể thao/võ thuật/drama/hài/thử thách/đời sống vui.
- CỰC KỲ NGHIÊM KHẮC VỚI CẢNH RÁC: Đưa TOÀN BỘ các shot có logo kênh, intro/outro, biển quảng cáo, sponsor, màn hình chữ/title card, QR code, thông tin liên hệ/MXH, nút Subscribe/End-screen, cảnh chào kênh đứng nói không có hành động hay vào `unusable_shot_ids` (và nếu lỡ nằm trong nhóm nào thì đặt `is_junk_or_promo: true`).
"""
        raw = self.llm.ask_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            job_dir=str(job_path),
            sheets_dir=sheets_dir,
            prefer_tier="low",
        )
        sanitized = self._sanitize(raw, shot_catalog, eff_mode)
        sanitized["language"] = lang_tag
        sanitized["mode_override"] = mode_tag
        mode_final = sanitized.get("narrative_mode", eff_mode)
        mode_reason = str((sanitized.get("content_profile") or {}).get("narrative_mode_reason") or "").strip()
        logger.info(
            "🧭 [AI Tự Đánh Giá Chế Độ] %s%s",
            "Tuyển chọn cảnh hay (non_linear)" if mode_final == "non_linear" else "Kể theo cốt truyện (chronological)",
            f" — {mode_reason}" if mode_reason else "",
        )
        atomic_write_json(out_file, sanitized)
        return sanitized

    @staticmethod
    def _sanitize(data: dict[str, Any], shot_catalog: dict[str, Any], default_mode: str) -> dict[str, Any]:
        valid_ids = {s["shot_id"]: s for s in (shot_catalog.get("shots") or []) if s.get("usable")}
        prof = data.get("content_profile") if isinstance(data.get("content_profile"), dict) else {}
        # If ShotIndexer detected non_linear (no/sparse speech), lock to non_linear so AI never forces dull timeline recap!
        if default_mode == "non_linear":
            prof["narrative_mode"] = "non_linear"
        else:
            prof["narrative_mode"] = str(prof.get("narrative_mode") or default_mode).strip().lower()
            if prof["narrative_mode"] not in ("chronological", "non_linear"):
                prof["narrative_mode"] = default_mode

        unusable_set = {sid for sid in (prof.get("unusable_shot_ids") or []) if sid in valid_ids}

        junk_keywords = (
            "logo", "intro card", "title card", "outro", "end screen", "end-screen",
            "subscribe", "sponsor", "quảng cáo", "advertisement", "promo", "qr code",
            "watermark", "credits", "credit roll", "follow us", "instagram", "tiktok handle",
            "channel bumper", "chào kênh", "màn hình chữ", "màn hình kết thúc",
        )

        groups_in = data.get("shot_groups") if isinstance(data.get("shot_groups"), list) else []
        clean_groups: list[dict[str, Any]] = []
        for idx, g in enumerate(groups_in, start=1):
            if not isinstance(g, dict):
                continue
            vis_txt = str(g.get("visual_summary") or "")
            story_txt = str(g.get("story_meaning") or "")
            blob = f"{vis_txt} {story_txt}".lower()
            is_junk = bool(g.get("is_junk_or_promo")) or any(kw in blob for kw in junk_keywords)
            raw_sids = [sid for sid in (g.get("shot_ids") or []) if sid in valid_ids]
            if is_junk:
                unusable_set.update(raw_sids)
                continue
            sids = [sid for sid in raw_sids if sid not in unusable_set]
            if not sids:
                continue
            starts = [valid_ids[sid]["start"] for sid in sids]
            ends = [valid_ids[sid]["end"] for sid in sids]
            v_app = int(max(1, min(10, int(g.get("visual_appeal") or g.get("intensity") or 6))))
            inten = int(max(1, min(10, int(g.get("intensity") or 5))))
            peak_score = round(v_app * 0.65 + inten * 0.35, 1)
            tier = "S" if peak_score >= 8.0 else ("A" if peak_score >= 6.5 else "B")
            clean_groups.append({
                "group_id": len(clean_groups) + 1,
                "shot_ids": sids,
                "start": round(min(starts), 2),
                "end": round(max(ends), 2),
                "total_dur": round(sum(valid_ids[sid]["duration"] for sid in sids), 2),
                "visual_summary": vis_txt,
                "story_meaning": story_txt,
                "visual_appeal": v_app,
                "intensity": inten,
                "peak_score": peak_score,
                "tier": tier,
                "mood": str(g.get("mood") or "dramatic").strip().lower(),
                "best_quote": g.get("best_quote") if isinstance(g.get("best_quote"), dict) else {},
            })

        prof["unusable_shot_ids"] = sorted(unusable_set)

        # Validate best_hook_shot_ids (top jaw-dropping shots for 00:00 opening; fallback to highest visual_appeal groups)
        best_hooks = [
            sid for sid in (prof.get("best_hook_shot_ids") or [])
            if sid in valid_ids and sid not in unusable_set
        ]
        if not best_hooks and clean_groups:
            dur_total = float(shot_catalog.get("duration_sec") or 0.0)
            ranked = sorted(
                clean_groups,
                key=lambda g: (
                    g.get("visual_appeal", 6),
                    1 if (dur_total > 60 and g.get("start", 0.0) >= dur_total * 0.15) else 0,
                    g.get("intensity", 5),
                ),
                reverse=True,
            )
            for g in ranked[:5]:
                if g.get("shot_ids"):
                    best_hooks.append(g["shot_ids"][0])
        prof["best_hook_shot_ids"] = best_hooks[:6]

        # Fallback grouping if AI returned empty groups
        if not clean_groups:
            usable_list = [s for s in (shot_catalog.get("shots") or []) if s.get("usable") and s["shot_id"] not in unusable_set]
            chunk_sz = max(2, len(usable_list) // 16)
            for i in range(0, len(usable_list), chunk_sz):
                ch = usable_list[i : i + chunk_sz]
                clean_groups.append({
                    "group_id": len(clean_groups) + 1,
                    "shot_ids": [s["shot_id"] for s in ch],
                    "start": ch[0]["start"],
                    "end": ch[-1]["end"],
                    "total_dur": round(sum(s["duration"] for s in ch), 2),
                    "visual_summary": " ".join(s.get("srt_text", "") for s in ch)[:200] or f"Nhóm cảnh {len(clean_groups) + 1}",
                    "story_meaning": "",
                    "intensity": 5,
                    "mood": "dramatic",
                    "best_quote": {},
                })

        return {
            "schema_version": 2,
            "duration_sec": shot_catalog.get("duration_sec", 0.0),
            "narrative_mode": prof["narrative_mode"],
            "content_profile": prof,
            "shot_groups": clean_groups,
        }

    @staticmethod
    def _pack_batches(
        uncached_indices: list[int],
        sheet_counts: dict[int, int],
        max_sheets: int = 8,
        max_videos: int = 8,
    ) -> list[list[int]]:
        """Pack uncached videos into the fewest possible batches up to `max_sheets` / `max_videos`."""
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_sheets = 0
        for i in uncached_indices:
            sc = max(1, int(sheet_counts.get(i, 1)))
            if cur and (cur_sheets + sc > max_sheets or len(cur) >= max_videos):
                batches.append(cur)
                cur = []
                cur_sheets = 0
            cur.append(i)
            cur_sheets += sc
        if cur:
            batches.append(cur)
        return batches

    def analyze_batch(
        self,
        items: list[dict[str, Any]],
        batch_work_dir: str | Path,
        language: str = "en",
        mode_override: str = "auto",
        max_sheets_per_batch: int = 8,
        max_videos_per_batch: int = 8,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        """Batch-analyze multiple source videos in as few CLI/API calls as possible (saves tokens & time).

        - Reuses individual `comprehension_v3_{lang}.json` cache for already-analyzed videos (0 tokens).
        - Packs uncached videos up to `max_sheets_per_batch` (default 8 sheets) per call.
        - Saves individual cache files per video after each batch so future runs stay instant.
        - Automatically falls back to single-video `analyze()` for any video missing from a batch response.
        """
        import shutil

        lang_tag = (language or "en").strip().lower().replace("-", "_")
        mode_tag = (mode_override or "auto").strip().lower()
        results: list[dict[str, Any] | None] = [None] * len(items)
        uncached_indices: list[int] = []
        sheet_counts: dict[int, int] = {}

        # Step 1: Load valid individual caches first (0 tokens!)
        for i, it in enumerate(items):
            jdir = Path(it["job_dir"])
            out_file = jdir / f"comprehension_v3_{lang_tag}.json"
            if out_file.is_file() and not force:
                try:
                    cached = json.loads(out_file.read_text(encoding="utf-8"))
                    if (
                        cached.get("schema_version", 1) >= 2
                        and cached.get("language") == lang_tag
                        and cached.get("mode_override") == mode_tag
                        and cached.get("shot_groups")
                        and cached.get("content_profile")
                    ):
                        results[i] = cached
                        continue
                except Exception:
                    pass
            uncached_indices.append(i)
            sdir = Path(str((it.get("shot_catalog") or {}).get("sheets_dir") or ""))
            sheets = sorted(sdir.glob("shot_sheet_*.jpg")) if sdir.is_dir() else []
            sheet_counts[i] = max(1, len(sheets))

        cached_cnt = len(items) - len(uncached_indices)
        if cached_cnt > 0:
            logger.info("♻️ [Batch Pass 1] Tái sử dụng cache cho %d/%d video (0 token).", cached_cnt, len(items))
        if not uncached_indices:
            return [r for r in results if r is not None]

        # Step 2: Pack uncached videos into max-density batches
        batches = self._pack_batches(
            uncached_indices,
            sheet_counts,
            max_sheets=max_sheets_per_batch,
            max_videos=max_videos_per_batch,
        )
        logger.info(
            "⚡ [Batch Pass 1] Gộp %d video chưa có cache thành %d lượt gọi AI (tối đa %d lưới/lượt để tiết kiệm token & thời gian)...",
            len(uncached_indices),
            len(batches),
            max_sheets_per_batch,
        )

        bw_dir = Path(batch_work_dir)
        bw_dir.mkdir(parents=True, exist_ok=True)

        def _process_one_batch(b_num: int, b_indices: list[int]) -> None:
            if len(b_indices) == 1:
                idx = b_indices[0]
                it = items[idx]
                results[idx] = self.analyze(
                    job_dir=it["job_dir"],
                    video_duration_sec=it["video_duration_sec"],
                    shot_catalog=it["shot_catalog"],
                    srt_path=it.get("srt_path") or "",
                    source_title=it.get("source_title") or "",
                    language=language,
                    mode_override=mode_override,
                    force=force,
                )
                return

            # Multi-video batch directory with sequentially numbered shot_sheet_XX.jpg
            b_dir = bw_dir / f"pass1_batch_{b_num:02d}"
            if b_dir.exists():
                shutil.rmtree(b_dir, ignore_errors=True)
            b_dir.mkdir(parents=True, exist_ok=True)

            sheet_seq = 0
            timeline_sections: list[str] = []
            video_prompt_blocks: list[str] = []
            key_to_idx: dict[str, int] = {}

            for local_pos, idx in enumerate(b_indices, start=1):
                bkey = f"B{local_pos}"
                key_to_idx[bkey] = idx
                it = items[idx]
                cat = it["shot_catalog"]
                dur = max(10.0, float(it.get("video_duration_sec") or 0.0))
                title = str(it.get("source_title") or f"Video {local_pos}")[:90]
                sdir = Path(str(cat.get("sheets_dir") or ""))
                src_sheets = sorted(sdir.glob("shot_sheet_*.jpg")) if sdir.is_dir() else []
                assigned_names: list[str] = []
                for sf in src_sheets:
                    sheet_seq += 1
                    dst_name = f"shot_sheet_{sheet_seq:02d}.jpg"
                    shutil.copy2(sf, b_dir / dst_name)
                    assigned_names.append(dst_name)

                usable_shots = [s for s in (cat.get("shots") or []) if s.get("usable")]
                shot_lines = "\n".join(
                    f"  {s['shot_id']} ({s['start']:.1f}s-{s['end']:.1f}s, {s['duration']:.1f}s)"
                    + (f": {s['srt_text'][:110]}" if s.get("srt_text") else "")
                    for s in usable_shots[:80]
                )
                cues = parse_srt_cues(it.get("srt_path") or "") if it.get("srt_path") else []
                tr_txt = format_transcript_window(cues, 0.0, dur, max_chars=2800)

                sec_hdr = f"=== {bkey}: {title} | Thời lượng: {dur:.1f}s | Lưới ảnh: {', '.join(assigned_names) or 'none'} ==="
                timeline_sections.append(f"{sec_hdr}\n{shot_lines}\n")
                video_prompt_blocks.append(
                    f"{sec_hdr}\nSHOTS ({len(usable_shots)}):\n{shot_lines}\nLỜI THOẠI GỐC:\n{tr_txt}\n"
                )

            (b_dir / "shot_timeline.txt").write_text("\n".join(timeline_sections), encoding="utf-8")

            sys_p = (
                "Bạn là chuyên gia phân tích hình ảnh & nội dung video (Shot-First Batch Analyst). "
                "Bạn nhận được NHIỀU video cùng lúc (B1, B2, ...), mỗi video gắn với đúng các tấm lưới 5×5 (`shot_sheet_XX.jpg`) đã chỉ rõ. "
                "Hãy xem kỹ từng lưới ảnh của từng video (ô có vạch vàng ngăn 2–3 khung hình = đầu → giữa → cuối của cùng 1 shot), "
                "lập bản đồ `content_profile` & `shot_groups` chính xác theo đúng `shot_id` (`S001..Sxxx`) của TỪNG video riêng biệt. "
                "TUYỆT ĐỐI KHÔNG trộn mã shot giữa các video khác nhau, KHÔNG bịa mã shot, loại sạch logo/quảng cáo/outro vào `unusable_shot_ids`. "
                "Chỉ trả về DUY NHẤT 1 JSON object hợp lệ."
            )
            keys_list = ", ".join(f'"{k}"' for k in key_to_idx.keys())
            usr_p = (
                f"NGÔN NGỮ: {language}\n"
                f"PHÂN TÍCH ĐỒNG THỜI {len(b_indices)} VIDEO ({keys_list}):\n\n"
                + "\n".join(video_prompt_blocks)
                + f"""
TRẢ VỀ JSON ĐÚNG SCHEMA (bắt buộc có đủ các khóa {keys_list}):
{{
  "videos": {{
    "B1": {{
      "content_profile": {{
        "detected_genre": "thể loại",
        "sub_genre": "nhánh phụ",
        "source_audio_type": "movie_dialogue | narrated_video | silent_or_music",
        "narrative_mode": "chronological | non_linear",
        "narrative_mode_reason": "lý do ngắn 1 câu",
        "recommended_tone": "văn phong phù hợp nhất",
        "humor_allowed": true,
        "core_premise": "tóm tắt cốt lõi 1-2 câu",
        "emotional_palette": ["cảm xúc 1", "cảm xúc 2"],
        "target_audience": "khán giả mục tiêu",
        "character_bible": [{{"name": "tên/mô tả", "role": "vai trò", "traits": "đặc điểm"}}],
        "best_hook_shot_ids": ["Sxxx", "Syyy"],
        "unusable_shot_ids": ["Szzz"]
      }},
      "shot_groups": [
        {{
          "group_id": 1,
          "shot_ids": ["S001", "S002"],
          "visual_summary": "mô tả đúng điều thấy trên hình",
          "story_meaning": "ý nghĩa hành động/câu chuyện",
          "visual_appeal": 8,
          "intensity": 7,
          "mood": "dramatic",
          "is_junk_or_promo": false,
          "best_quote": {{"text": "", "start": 0.0, "end": 0.0}}
        }}
      ]
    }}
  }}
}}
"""
            )

            logger.info(
                "🚀 [Batch Pass 1 — Lô %d/%d] Gửi gộp %d video (%d lưới ảnh 5×5) trong 1 lượt gọi AI...",
                b_num,
                len(batches),
                len(b_indices),
                sheet_seq,
            )
            try:
                raw_batch = self.llm.ask_json(
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    job_dir=str(b_dir),
                    sheets_dir=str(b_dir),
                    prefer_tier="low",
                )
                vids_map = raw_batch.get("videos") if isinstance(raw_batch, dict) else None
                if not isinstance(vids_map, dict):
                    vids_map = raw_batch if isinstance(raw_batch, dict) else {}

                for bkey, idx in key_to_idx.items():
                    v_data = vids_map.get(bkey)
                    if isinstance(v_data, dict) and isinstance(v_data.get("shot_groups"), list) and v_data.get("shot_groups"):
                        it = items[idx]
                        cat = it["shot_catalog"]
                        eff_m = (
                            mode_override.lower()
                            if mode_override and mode_override.lower() in ("chronological", "non_linear")
                            else str(cat.get("detected_mode") or "chronological")
                        )
                        sanitized = self._sanitize(v_data, cat, eff_m)
                        sanitized["language"] = lang_tag
                        sanitized["mode_override"] = mode_tag
                        out_file = Path(it["job_dir"]) / f"comprehension_v3_{lang_tag}.json"
                        atomic_write_json(out_file, sanitized)
                        results[idx] = sanitized
            except Exception as exc:
                logger.warning("⚠️ [Batch Pass 1 — Lô %d/%d] Gửi gộp lỗi (%s) → Tự fallback phân tích lẻ cho các video chưa xong.", b_num, len(batches), exc)

            # Fallback single-video analysis ONLY for any item missing from this batch
            for idx in b_indices:
                if results[idx] is None:
                    it = items[idx]
                    logger.info("🔄 [Fallback Pass 1] Phân tích riêng nguồn: %s", str(it.get("source_title") or "")[:55])
                    results[idx] = self.analyze(
                        job_dir=it["job_dir"],
                        video_duration_sec=it["video_duration_sec"],
                        shot_catalog=it["shot_catalog"],
                        srt_path=it.get("srt_path") or "",
                        source_title=it.get("source_title") or "",
                        language=language,
                        mode_override=mode_override,
                        force=force,
                    )

        # Run Pass 1 batches sequentially (single thread) so API proxies never throttle/queue concurrent Vision calls
        for b_num, b_idx in enumerate(batches, start=1):
            _process_one_batch(b_num, b_idx)

        return [r for r in results if r is not None]

    def analyze_packed_multi(
        self,
        combo_dir: str | Path,
        packed_sheets_dir: str | Path,
        merged_catalog: dict[str, Any],
        source_meta_list: list[dict[str, Any]],
        language: str = "en",
        force: bool = False,
    ) -> dict[str, Any]:
        """Single-Call Packed Pass 1 for Multi-Video Compilations (3-4 full 5x5 sheets -> 1 CLI call, ~60-90s!).

        Instead of sending 10 half-empty sheets and forcing AI to emit 10 duplicated profiles (~35 KB JSON),
        sends ONE dense set of 5x5 sheets with V1_S001..Vn_Sxxx labels and returns ONE compact comprehension JSON.
        """
        c_dir = Path(combo_dir)
        s_dir = Path(packed_sheets_dir)
        lang_tag = (language or "en").strip().lower().replace("-", "_")
        cache_file = c_dir / f"merged_comprehension_packed_{lang_tag}.json"

        if cache_file.is_file() and not force:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if (
                    cached.get("schema_version", 1) >= 3
                    and cached.get("shot_groups")
                    and cached.get("content_profile")
                ):
                    logger.info("♻️ [Packed Pass 1] Tái sử dụng %s (0 token).", cache_file.name)
                    return cached
            except Exception:
                pass

        n_vids = len(source_meta_list)
        sheet_files = sorted(s_dir.glob("shot_sheet_*.jpg"))
        total_dur = float(merged_catalog.get("duration_sec") or 0.0)
        src_lines = [
            f"- V{m['order']}: {m['title'][:75]} ({m['duration_sec']:.0f}s)"
            for m in source_meta_list
        ]

        sys_p = (
            "Bạn là Chuyên gia Phân tích Hình ảnh Video Tổng hợp (Shot-First Multi-Video Vision).\n"
            "BẠN ĐƯỢC CUNG CẤP CÁC LƯỚI ẢNH 5×5 ĐÃ NÉN KÍN CỦA NHIỀU VIDEO (`V1_S001`, `V2_S001`, ..., `Vn_Sxxx`).\n"
            "NHIỆM VỤ: Trả về ĐÚNG 1 JSON GỌN NHẸ duy nhất gồm:\n"
            "1. `content_profile`: 1 hồ sơ chung cho cả bộ video (chủ đề, văn phong cuốn hút, `humor_allowed`, `best_hook_shot_ids` PHẢI chọn những khung hình TÁO BẠO, GÂY TÒ MÒ MẠNH & HÚT MẮT NHẤT của `V1_Sxxx` — ưu tiên cảnh vị trí khó/nhạy cảm, thao tác chuẩn bị gây tò mò mạnh như kéo áo/gần thắt lưng/hông, khoảnh khắc kim/máy chạm da, hoặc biểu cảm giật mình/vỡ òa cực rõ; CẤM chọn cảnh dụng cụ/tay không/nói chuyện nhạt nhẽo làm Hook!, `unusable_shot_ids`).\n"
            "2. `shot_groups`: Với MỖI video `V1..Vn`, CHỈ cắt bỏ đoạn đầu NẾU nó là chờ đợi/chào hỏi/tĩnh nhàm chán — **CÒN NẾU 3–5 giây đầu clip ngắn đã có cảnh Hook táo bạo/hành động hay sẵn thì GIỮ LẠI NGAY!** Chọn **2–3 khối cảnh HAY NHẤT XUÔI THỜI GIAN** và **BẮT BUỘC đánh dấu `\"is_climax\": true` cho ĐÚNG 1 KHỐI HAY NHẤT / ĐẮT GIÁ NHẤT của từng video `Vk`** (nhóm `is_climax` nên gom 2–4 shot liền mạch nhau để kéo dài đã mắt!). "
            "TUYỆT ĐỐI KHÔNG trộn 2 video khác nhau trong cùng 1 nhóm (`shot_ids` trong 1 nhóm phải cùng 1 tiền tố `Vk_`).\n"
            "3. Mô tả ngắn gọn, chính xác điều thấy trên hình (mỗi câu <= 18 từ). Chỉ trả về JSON hợp lệ."
        )
        usr_p = f"""
NGÔN NGỮ: {language} | TỔNG SỐ VIDEO: {n_vids} | TỔNG THỜI LƯỢNG: {total_dur:.0f}s
DANH SÁCH VIDEO (THEO ĐÚNG THỨ TỰ V1 → V{n_vids}):
{chr(10).join(src_lines)}

TRẢ VỀ ĐÚNG 1 JSON GỌN NHẸ:
{{
  "content_profile": {{
    "source_audio_type": "movie_dialogue | narrated_video | silent_or_music",
    "narrative_mode": "multi_compilation",
    "recommended_tone": "văn phong phù hợp nhất",
    "humor_allowed": true,
    "core_premise": "tóm tắt chủ đề chung 1-2 câu",
    "character_bible": [{{"name": "nhân vật/người thợ", "role": "vai trò", "traits": "đặc điểm"}}],
    "best_hook_shot_ids": ["V1_Sxxx", "V1_Syyy", "V2_Szzz"],
    "unusable_shot_ids": ["Vk_Sxxx"]
  }},
  "shot_groups": [
    {{
      "video": "V1",
      "shot_ids": ["V1_S003", "V1_S004", "V1_S005"],
      "is_climax": true,
      "visual_summary": "mô tả ngắn gọn đúng hình",
      "story_meaning": "ý nghĩa hành động/cảm xúc",
      "visual_appeal": 9,
      "intensity": 8,
      "mood": "suspense",
      "is_junk_or_promo": false
    }}
  ]
}}
"""
        logger.info(
            "🚀 [Packed Pass 1] Gửi ĐÚNG 1 lượt gọi AI duy nhất cho %d video (%d lưới ảnh 5×5 nén kín)...",
            n_vids,
            len(sheet_files),
        )
        raw = self.llm.ask_json(
            system_prompt=sys_p,
            user_prompt=usr_p,
            job_dir=str(c_dir),
            sheets_dir=str(s_dir),
            prefer_tier="low",
        )

        # Sanitize & guarantee 100% prefix-pure chronological groups across V1..Vn
        all_usable = {s["shot_id"]: s for s in (merged_catalog.get("shots") or []) if s.get("usable")}
        prof = raw.get("content_profile") if isinstance(raw, dict) and isinstance(raw.get("content_profile"), dict) else {}
        unusable_set = {sid for sid in (prof.get("unusable_shot_ids") or []) if sid in all_usable}

        raw_groups = raw.get("shot_groups") if isinstance(raw, dict) and isinstance(raw.get("shot_groups"), list) else []
        clean_groups: list[dict[str, Any]] = []
        covered_vids: set[int] = set()
        title_by_idx = {m["order"]: m["title"][:60] for m in source_meta_list}

        for g in raw_groups:
            if not isinstance(g, dict) or g.get("is_junk_or_promo"):
                continue
            sids = [sid for sid in (g.get("shot_ids") or []) if sid in all_usable and sid not in unusable_set]
            if not sids:
                continue
            # Lock every group to its dominant video prefix Vk_ (never mix V1 & V2!)
            pref_counts: dict[str, int] = {}
            for sid in sids:
                pf = sid.split("_")[0] if "_" in sid else ""
                pref_counts[pf] = pref_counts.get(pf, 0) + 1
            dom_pref = max(pref_counts, key=pref_counts.get)
            sids = sorted(
                [sid for sid in sids if sid.startswith(dom_pref + "_")],
                key=lambda sid: float(all_usable[sid]["start"]),
            )
            if not sids:
                continue
            try:
                src_idx = int(dom_pref[1:])
            except Exception:
                src_idx = int(all_usable[sids[0]].get("source_index") or 1)
            covered_vids.add(src_idx)
            starts = [float(all_usable[sid]["start"]) for sid in sids]
            ends = [float(all_usable[sid]["end"]) for sid in sids]
            v_app = int(max(1, min(10, int(g.get("visual_appeal") or g.get("intensity") or 7))))
            inten = int(max(1, min(10, int(g.get("intensity") or 6))))
            peak_score = round(v_app * 0.65 + inten * 0.35, 1)
            tier = "S" if peak_score >= 8.0 else ("A" if peak_score >= 6.5 else "B")
            vis_txt = str(g.get("visual_summary") or "").strip()
            if not vis_txt.startswith(f"[Video {src_idx}]"):
                vis_txt = f"[Video {src_idx}] {vis_txt}"
            clean_groups.append({
                "group_id": 0,
                "source_index": src_idx,
                "source_title": title_by_idx.get(src_idx, f"Video {src_idx}"),
                "shot_ids": sids,
                "is_climax": bool(g.get("is_climax")),
                "start": round(min(starts), 2),
                "end": round(max(ends), 2),
                "total_dur": round(sum(float(all_usable[sid]["duration"]) for sid in sids), 2),
                "visual_summary": vis_txt,
                "story_meaning": str(g.get("story_meaning") or "").strip(),
                "visual_appeal": v_app,
                "intensity": inten,
                "peak_score": peak_score,
                "tier": "S" if (bool(g.get("is_climax")) or peak_score >= 8.0) else ("A" if peak_score >= 6.5 else "B"),
                "mood": str(g.get("mood") or "dramatic").strip().lower(),
                "best_quote": {},
            })

        # Ensure NO video V1..Vn is ever dropped even if AI skipped one
        for m in source_meta_list:
            v_idx = m["order"]
            if v_idx in covered_vids:
                continue
            v_shots = [
                s for s in (merged_catalog.get("shots") or [])
                if s.get("usable") and int(s.get("source_index") or 0) == v_idx and s["shot_id"] not in unusable_set
            ]
            if not v_shots:
                continue
            mid = max(1, len(v_shots) // 2)
            for chunk in (v_shots[:mid], v_shots[mid:]):
                if not chunk:
                    continue
                sids = [s["shot_id"] for s in chunk]
                clean_groups.append({
                    "group_id": 0,
                    "source_index": v_idx,
                    "source_title": title_by_idx.get(v_idx, f"Video {v_idx}"),
                    "shot_ids": sids,
                    "start": round(float(chunk[0]["start"]), 2),
                    "end": round(float(chunk[-1]["end"]), 2),
                    "total_dur": round(sum(float(s["duration"]) for s in chunk), 2),
                    "visual_summary": f"[Video {v_idx}] {m['title'][:60]}",
                    "story_meaning": "Diễn biến chính của video.",
                    "visual_appeal": 7,
                    "intensity": 7,
                    "peak_score": 7.0,
                    "tier": "A",
                    "mood": "dramatic",
                    "best_quote": {},
                })

        # Sort strictly V1 -> V2 -> ... -> Vn, chronological inside each video
        clean_groups.sort(key=lambda g: (int(g.get("source_index") or 0), float(g.get("start") or 0.0)))
        for gi, g in enumerate(clean_groups, start=1):
            g["group_id"] = gi

        # Prioritize V1_ hooks first for Link #1 Primary Hook rule
        raw_hooks = [sid for sid in (prof.get("best_hook_shot_ids") or []) if sid in all_usable and sid not in unusable_set]
        v1_hooks = [sid for sid in raw_hooks if sid.startswith("V1_")]
        other_hooks = [sid for sid in raw_hooks if not sid.startswith("V1_")]
        if not v1_hooks:
            v1_g = [g for g in clean_groups if g.get("source_index") == 1 and g.get("shot_ids")]
            if v1_g:
                v1_hooks = [v1_g[-1]["shot_ids"][-1]]
        merged_hooks = (v1_hooks[:4] + other_hooks[:4])[:8]

        source_summaries = [
            {
                "order": m["order"],
                "video": f"V{m['order']}",
                "role": "LINK HOOK CHÍNH + REVIEW ĐẦU TIÊN" if m["order"] == 1 else f"REVIEW THỨ #{m['order']}",
                "title": m["title"][:80],
                "premise": "",
                "duration_sec": round(float(m["duration_sec"]), 1),
            }
            for m in source_meta_list
        ]

        merged_prof = dict(prof)
        merged_prof["narrative_mode"] = "multi_compilation"
        merged_prof["best_hook_shot_ids"] = merged_hooks
        merged_prof["unusable_shot_ids"] = sorted(unusable_set)
        merged_prof["core_premise"] = str(prof.get("core_premise") or "").strip() or (
            f"Tổng hợp tinh hoa từ {n_vids} video cùng chủ đề: "
            + " | ".join(f"V{m['order']}: {m['title'][:50]}" for m in source_meta_list)
        )

        result = {
            "schema_version": 3,
            "duration_sec": round(total_dur, 2),
            "narrative_mode": "multi_compilation",
            "content_profile": merged_prof,
            "shot_groups": clean_groups,
            "multi_source_info": {
                "count": n_vids,
                "primary_hook_prefix": "V1_",
                "strict_source_order": True,
                "sources": source_summaries,
            },
        }
        atomic_write_json(cache_file, result)
        atomic_write_json(c_dir / "merged_comprehension.json", result)
        logger.info(
            "✅ [Packed Pass 1] Hoàn tất 1 lượt gọi AI cho %d video: %d nhóm cảnh sạch (V1→V%d).",
            n_vids,
            len(clean_groups),
            n_vids,
        )
        return result
