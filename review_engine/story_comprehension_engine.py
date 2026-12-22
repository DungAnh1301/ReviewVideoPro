"""Pass 1 — Shot-First Story & Visual Comprehension Engine.

Reads the 5x5 high-res labeled Shot Contact Sheets (S001..Sxxx) + shot_timeline.txt
from ShotIndexer so AI tags real atomic `shot_ids` instead of guessing timestamps.
Automatically supports both:
- `chronological`: movies, stories, narrated videos with clear timeline progression.
- `non_linear`: visual-only / silent / music-only / highlight videos where content
  can be written freely and paired with the best matching visual shots from anywhere.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from core.config_manager import atomic_write_json
from review_engine.llm_client import LLMClient

logger = logging.getLogger("StoryComprehension")

SANITIZER_VERSION = 2
JUNK_KEYWORDS = (
    "logo", "intro card", "title card", "outro", "end screen", "end-screen",
    "subscribe", "sponsor", "quảng cáo", "advertisement", "promo", "qr code",
    "watermark", "credits", "credit roll", "follow us", "instagram", "tiktok handle",
    "channel bumper", "chào kênh", "màn hình chữ", "màn hình kết thúc",
    "due to graphic content", "watch this part at", "watch full video at",
    "uncensored version", "patreon", "website card", "link in bio",
)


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


def _transcript_fingerprint(cues: list[dict[str, Any]], source_title: str = "") -> str:
    """Stable short SHA-256 fingerprint of normalized cues + title for cache validation."""
    h = hashlib.sha256()
    h.update((source_title or "").strip().encode("utf-8", errors="ignore"))
    for c in cues or []:
        if not isinstance(c, dict):
            continue
        h.update(f"|{c.get('start')}:{c.get('end')}:{str(c.get('text') or '').strip()}".encode("utf-8", errors="ignore"))
    return h.hexdigest()[:16]


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _validate_story_bible(bible: Any, dur: float, expected_fp: str = "") -> dict[str, Any]:
    """Shared strict validator for both fresh Pass 0.5 output and cached Story Bible JSON."""
    if not isinstance(bible, dict):
        return {}
    if expected_fp and str(bible.get("transcript_fingerprint") or "") != expected_fp:
        return {}
    if bible.get("complete") is False:
        return {}

    raw_chapters = bible.get("story_chapters")
    if not isinstance(raw_chapters, list) or not raw_chapters:
        return {}

    clean_chapters: list[dict[str, Any]] = []
    max_t = max(10.0, float(dur or 0.0)) + 2.0
    for ch in raw_chapters:
        if not isinstance(ch, dict):
            continue
        s = _safe_float(ch.get("start_sec"))
        e = _safe_float(ch.get("end_sec"))
        if s is None or e is None or s < 0.0 or e <= s or s > max_t:
            continue
        e = min(e, max_t)
        clean_chapters.append({
            "chapter_id": len(clean_chapters) + 1,
            "start_sec": round(s, 2),
            "end_sec": round(e, 2),
            "title": str(ch.get("title") or "").strip()[:120],
            "what_happens": str(ch.get("what_happens") or "").strip()[:300],
            "stakes_or_insight": str(ch.get("stakes_or_insight") or "").strip()[:240],
            "emotional_shift": str(ch.get("emotional_shift") or "").strip()[:120],
        })
    if not clean_chapters:
        return {}
    clean_chapters.sort(key=lambda x: (x["start_sec"], x["end_sec"]))
    for idx, ch in enumerate(clean_chapters, start=1):
        ch["chapter_id"] = idx

    valid_arch = {"action_drama", "storytelling_doc", "explainer_guide", "commentary_review"}
    arch = str(bible.get("story_archetype") or "storytelling_doc").strip().lower()
    if arch not in valid_arch:
        arch = "storytelling_doc"

    clean_quotes: list[dict[str, Any]] = []
    for q in (bible.get("key_quotes") if isinstance(bible.get("key_quotes"), list) else [])[:15]:
        if not isinstance(q, dict):
            continue
        qt = str(q.get("quote") or "").strip()
        if not qt:
            continue
        qs = _safe_float(q.get("start_sec"))
        qe = _safe_float(q.get("end_sec"))
        clean_quotes.append({
            "start_sec": round(qs, 2) if qs is not None and qs >= 0.0 else 0.0,
            "end_sec": round(qe, 2) if qe is not None and qe >= 0.0 else 0.0,
            "speaker": str(q.get("speaker") or "unknown").strip()[:60],
            "verified_speaker": bool(q.get("verified_speaker", False)),
            "quote": qt[:220],
            "why_it_matters": str(q.get("why_it_matters") or "").strip()[:160],
        })

    clean_chars: list[dict[str, Any]] = []
    for ch_b in (bible.get("character_bible") if isinstance(bible.get("character_bible"), list) else [])[:12]:
        if isinstance(ch_b, dict) and str(ch_b.get("name") or "").strip():
            clean_chars.append({
                "name": str(ch_b.get("name") or "").strip()[:80],
                "role": str(ch_b.get("role") or "").strip()[:200],
                "uncertainty_note": str(ch_b.get("uncertainty_note") or "").strip()[:120],
            })

    return {
        "schema_version": 1,
        "complete": True,
        "transcript_fingerprint": expected_fp or str(bible.get("transcript_fingerprint") or ""),
        "story_archetype": arch,
        "central_curiosity_question": str(bible.get("central_curiosity_question") or "").strip()[:240],
        "core_premise": str(bible.get("core_premise") or "").strip()[:400],
        "recommended_voice_style": str(bible.get("recommended_voice_style") or "").strip()[:200],
        "story_chapters": clean_chapters[:16],
        "key_quotes": clean_quotes,
        "character_bible": clean_chars,
    }


def extract_dialogue_snippets(
    cues: list[dict[str, Any]],
    start_sec: float,
    end_sec: float,
    max_chars: int = 220,
    pad_sec: float = 0.5,
) -> str:
    """Extract clean, deduplicated spoken dialogue overlapping [start_sec, end_sec].

    Strictly respects `max_chars` (including ellipsis) and safely handles malformed timestamps.
    """
    s_num = _safe_float(start_sec)
    e_num = _safe_float(end_sec)
    if not cues or s_num is None or e_num is None or e_num < s_num or max_chars < 10:
        return ""
    lo = max(0.0, s_num - pad_sec)
    hi = e_num + pad_sec
    pieces: list[str] = []
    prev_norm = ""
    prev_end = -1.0
    for c in cues:
        if not isinstance(c, dict):
            continue
        cs = _safe_float(c.get("start"))
        if cs is None:
            continue
        ce_raw = _safe_float(c.get("end"))
        ce = cs if ce_raw is None else max(cs, ce_raw)
        if ce < lo or cs > hi:
            continue
        raw_txt = re.sub(r"\s+", " ", str(c.get("text") or "")).strip()
        if not raw_txt:
            continue
        norm = raw_txt.lower()
        # Only deduplicate rolling YouTube ASR cues when adjacent/overlapping in time (<= 1.5s gap)
        is_adjacent = (prev_end >= 0.0 and cs <= prev_end + 1.5)
        if is_adjacent and (norm == prev_norm or (prev_norm and norm.startswith(prev_norm[:24]) and len(norm) <= len(prev_norm))):
            prev_end = max(prev_end, ce)
            continue
        if is_adjacent and prev_norm and norm.startswith(prev_norm) and pieces:
            pieces[-1] = raw_txt
            prev_norm = norm
            prev_end = max(prev_end, ce)
            continue
        pieces.append(raw_txt)
        prev_norm = norm
        prev_end = ce

    if not pieces:
        return ""

    joined = " ".join(pieces).strip()
    if len(joined) <= max_chars:
        return joined
    # Strictly respect max_chars including "..."
    budget = max(4, max_chars - 3)
    cut = joined[:max_chars]
    last_sent = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    if last_sent >= int(max_chars * 0.55):
        return cut[: last_sent + 1].strip()
    cut_b = joined[:budget]
    last_sp = cut_b.rfind(" ")
    if last_sp >= int(budget * 0.5):
        return cut_b[:last_sp].strip() + "..."
    return cut_b.strip() + "..."


def _chunk_transcript_cues(
    cues: list[dict[str, Any]],
    max_chunk_chars: int = 11000,
    overlap_sec: float = 15.0,
) -> list[tuple[float, float, str]]:
    """Split long transcripts (e.g. 20–40 min videos) into time-ordered overlapping chunks."""
    if not cues:
        return []
    chunks: list[tuple[float, float, str]] = []
    n = len(cues)
    i = 0
    while i < n:
        lines: list[str] = []
        total = 0
        start_t = float(cues[i].get("start") or 0.0)
        end_t = float(cues[i].get("end") or start_t)
        j = i
        while j < n:
            c = cues[j]
            cs = float(c.get("start") or 0.0)
            ce = float(c.get("end") or cs)
            mm, ss = int(cs // 60), int(cs % 60)
            line = f"[{mm:02d}:{ss:02d}] {c.get('text', '')}"
            if lines and total + len(line) + 1 > max_chunk_chars:
                break
            lines.append(line)
            total += len(line) + 1
            end_t = max(end_t, ce)
            j += 1
        chunks.append((round(start_t, 2), round(end_t, 2), "\n".join(lines)))
        if j >= n:
            break
        # Step back slightly for overlap_sec without risking an infinite loop
        next_i = j
        while next_i > i + 1 and float(cues[next_i - 1].get("start") or 0.0) > end_t - overlap_sec:
            next_i -= 1
        i = next_i if next_i > i else j
    return chunks


class StoryComprehensionEngine:
    """Pass 0.5 (Deep Story Bible) + Pass 1 (Vision Shot Mapper) of the Shot-First Brain."""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def _analyze_story_bible(
        self,
        job_path: Path,
        cues: list[dict[str, Any]],
        dur: float,
        source_title: str,
        language: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """Pass 0.5 (Text-only): Deep Story & Transcript Analyst BEFORE Vision.

        Reads the full SRT cleanly (auto-chunking 20-40 min transcripts) so AI understands
        the true genre, central curiosity question, chapter arc, characters, and verbatim key quotes
        without being cognitively overloaded by 250 contact-sheet thumbnails.
        """
        if not cues or len(cues) < 6:
            return {}
        total_text_len = sum(len(str(c.get("text") or "")) for c in cues)
        if total_text_len < 180:
            return {}

        lang_tag = (language or "en").strip().lower().replace("-", "_")
        tx_fp = _transcript_fingerprint(cues, source_title)
        bible_file = job_path / f"story_bible_v1_{lang_tag}.json"
        if bible_file.is_file() and not force:
            try:
                cached = json.loads(bible_file.read_text(encoding="utf-8"))
                validated_cache = _validate_story_bible(cached, dur, expected_fp=tx_fp)
                if validated_cache:
                    logger.info("♻️ Tái sử dụng Pass 0.5 Story Bible (%s).", bible_file.name)
                    return validated_cache
            except Exception:
                pass

        sys_p = (
            "Bạn là Biên tập viên Nội dung & Nhà phân tích Kịch bản YouTube chuyên sâu (Deep Story Analyst — Pass 0.5).\n"
            "Nhiệm vụ của bạn là đọc kỹ PHỤ ĐỀ GỐC có mốc thời gian để hiểu THẬT SÂU video đang nói về chuyện gì, "
            "phân loại đúng thể loại nội dung, tìm câu hỏi tò mò xuyên suốt, chia bản đồ chương truyện, "
            "và trích nguyên văn các câu thoại đắt giá nhất.\n"
            "QUY TẮC BẮT BUỘC:\n"
            "1. TUYỆT ĐỐI KHÔNG bịa sự kiện, động cơ hay tên người nói nếu phụ đề không thể hiện rõ "
            "(nếu không chắc ai nói, đặt `speaker: \"unknown\"`, `verified_speaker: false`).\n"
            "2. Mọi `key_quotes` phải trích NGUYÊN VĂN từ phụ đề kèm đúng `start_sec`/`end_sec`.\n"
            "3. Phân loại đúng `story_archetype` để không ép video giải thích/bình luận thành drama cãi vã:\n"
            "   - `action_drama`: tình huống đời thực căng thẳng, tranh chấp, bắt giữ, phim hành động, sự cố bất ngờ.\n"
            "   - `storytelling_doc`: kể chuyện, phim tài liệu, hành trình nhân vật, câu chuyện cảm động/lịch sử.\n"
            "   - `explainer_guide`: giới thiệu, giải thích kiến thức, hướng dẫn, khám phá sự thật/khoa học/công nghệ.\n"
            "   - `commentary_review`: bình luận, phân tích, đánh giá sản phẩm/phim/sự kiện, góc nhìn cá nhân.\n"
            "Chỉ trả về DUY NHẤT 1 JSON object hợp lệ."
        )

        # Scale chunk size dynamically if transcript is extra-long so we NEVER silently drop the ending!
        chunk_budget = 11000
        chunks = _chunk_transcript_cues(cues, max_chunk_chars=chunk_budget, overlap_sec=15.0)
        if len(chunks) > 8:
            chunk_budget = max(14000, int(total_text_len / 7) + 1500)
            chunks = _chunk_transcript_cues(cues, max_chunk_chars=chunk_budget, overlap_sec=15.0)

        try:
            if len(chunks) <= 1:
                full_tx = chunks[0][2] if chunks else format_transcript_window(cues, 0.0, dur, max_chars=14000)
                usr_p = f"""
TIÊU ĐỀ GỐC: {source_title or 'Unknown'}
TỔNG THỜI LƯỢNG: {dur:.1f} giây | NGÔN NGỮ ĐẦU RA PHÂN TÍCH: {language}

PHỤ ĐỀ GỐC CÓ MỐC THỜI GIAN ([mm:ss]):
{full_tx}

TRẢ VỀ JSON ĐÚNG SCHEMA:
{{
  "story_archetype": "action_drama | storytelling_doc | explainer_guide | commentary_review",
  "central_curiosity_question": "1 câu hỏi tò mò sắc bén xuyên suốt khiến người xem muốn xem tới cuối video",
  "core_premise": "Tóm tắt bản chất thật của video trong 2-3 câu (nói rõ chuyện gì/luận điểm gì, không chung chung)",
  "recommended_voice_style": "Phong cách kể phù hợp nhất cho người kể chuyện YouTube (VD: trực diện dí dỏm, kể chuyện cuốn hút giàu nhịp điệu, phân tích sắc sảo gần gũi...)",
  "story_chapters": [
    {{
      "chapter_id": 1,
      "start_sec": 0.0,
      "end_sec": 90.0,
      "title": "Tên ngắn gọn của đoạn diễn biến",
      "what_happens": "Tóm tắt thực chất chuyện gì xảy ra / ý chính được trình bày trong đoạn này",
      "stakes_or_insight": "Điểm mấu chốt / mâu thuẫn / sự thật thú vị nhất của đoạn này",
      "emotional_shift": "Trạng thái cảm xúc chuyển đổi (VD: tò mò -> căng thẳng, nghi ngờ -> bất ngờ)"
    }}
  ],
  "key_quotes": [
    {{
      "start_sec": 0.0,
      "end_sec": 5.0,
      "speaker": "tên nhân vật hoặc unknown",
      "verified_speaker": false,
      "quote": "Trích nguyên văn câu thoại đắt giá từ phụ đề",
      "why_it_matters": "Vì sao câu này đắt giá trong mạch kể"
    }}
  ],
  "character_bible": [
    {{"name": "Tên hoặc vai trò", "role": "Vai trò rõ ràng theo phụ đề", "uncertainty_note": ""}}
  ]
}}
"""
                bible_raw = self.llm.ask_json(sys_p, usr_p, job_dir=str(job_path), prefer_tier="medium")
            else:
                # Auto-chunked analysis covering 100% of long 20-60+ min videos (never drops the ending!)
                logger.info("📚 [Pass 0.5 Story Bible] Phụ đề dài (%d khúc) — phân tích trọn vẹn từng đoạn rồi tổng hợp...", len(chunks))
                part_summaries: list[dict[str, Any]] = []
                failed_chunks = 0
                for idx_c, (c_s, c_e, c_tx) in enumerate(chunks, start=1):
                    part_usr = f"""
TIÊU ĐỀ GỐC: {source_title or 'Unknown'} | PHẦN {idx_c}/{len(chunks)} ({c_s:.0f}s - {c_e:.0f}s)
PHỤ ĐỀ ĐOẠN NÀY:
{c_tx}

TRẢ VỀ JSON NGẮN GỌN:
{{
  "chapters": [
    {{"start_sec": {c_s:.1f}, "end_sec": {c_e:.1f}, "title": "...", "what_happens": "...", "stakes_or_insight": "...", "emotional_shift": "..."}}
  ],
  "key_quotes": [
    {{"start_sec": 0.0, "end_sec": 0.0, "speaker": "unknown", "verified_speaker": false, "quote": "nguyên văn", "why_it_matters": "..."}}
  ],
  "characters": [{{"name": "...", "role": "...", "uncertainty_note": ""}}]
}}
"""
                    try:
                        part = self.llm.ask_json(sys_p, part_usr, job_dir=str(job_path), prefer_tier="low")
                        if isinstance(part, dict):
                            part_summaries.append(part)
                        else:
                            failed_chunks += 1
                    except Exception as ch_exc:
                        logger.warning("⚠️ Pass 0.5 chunk %d/%d lỗi (%s).", idx_c, len(chunks), ch_exc)
                        failed_chunks += 1

                if failed_chunks > 0 or len(part_summaries) < len(chunks):
                    logger.warning(
                        "⚠️ Pass 0.5 thiếu %d/%d khúc — không thay thế raw transcript ở Pass 1.",
                        failed_chunks,
                        len(chunks),
                    )
                    return {}

                synth_usr = f"""
TIÊU ĐỀ GỐC: {source_title or 'Unknown'} | TỔNG THỜI LƯỢNG: {dur:.1f}s | NGÔN NGỮ: {language}
DỮ LIỆU ĐÃ PHÂN TÍCH TỪ ĐỦ {len(part_summaries)}/{len(chunks)} KHÚC PHỤ ĐỀ:
{json.dumps(part_summaries, ensure_ascii=False)}

HÃY TỔNG HỢP THÀNH 1 STORY BIBLE THỐNG NHẤT ĐÚNG SCHEMA:
{{
  "story_archetype": "action_drama | storytelling_doc | explainer_guide | commentary_review",
  "central_curiosity_question": "1 câu hỏi tò mò xuyên suốt video",
  "core_premise": "Tóm tắt bản chất thật của video trong 2-3 câu",
  "recommended_voice_style": "Phong cách kể tự nhiên phù hợp nhất",
  "story_chapters": [
    {{"chapter_id": 1, "start_sec": 0.0, "end_sec": 90.0, "title": "...", "what_happens": "...", "stakes_or_insight": "...", "emotional_shift": "..."}}
  ],
  "key_quotes": [
    {{"start_sec": 0.0, "end_sec": 5.0, "speaker": "unknown", "verified_speaker": false, "quote": "nguyên văn", "why_it_matters": "..."}}
  ],
  "character_bible": [
    {{"name": "...", "role": "...", "uncertainty_note": ""}}
  ]
}}
"""
                bible_raw = self.llm.ask_json(sys_p, synth_usr, job_dir=str(job_path), prefer_tier="medium")

            if isinstance(bible_raw, dict):
                bible_raw["complete"] = True
                bible_raw["transcript_fingerprint"] = tx_fp
            bible = _validate_story_bible(bible_raw, dur, expected_fp=tx_fp)
            if not bible:
                return {}

            try:
                atomic_write_json(bible_file, bible)
            except Exception as w_exc:
                logger.warning("⚠️ Không ghi được cache Story Bible (%s) — vẫn dùng kết quả hợp lệ.", w_exc)

            logger.info(
                "📖 [Pass 0.5 Story Bible] Hoàn tất (100%% transcript): thể loại=%s | %d chương | %d câu thoại đắt giá.",
                bible["story_archetype"],
                len(bible["story_chapters"]),
                len(bible["key_quotes"]),
            )
            return bible
        except Exception as exc:
            logger.warning("⚠️ Pass 0.5 Story Bible lỗi (%s) — tiếp tục với Pass 1 tiêu chuẩn.", exc)
            return {}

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
        raw_file = job_path / f"comprehension_raw_{lang_tag}.json"
        cues = parse_srt_cues(srt_path) if srt_path else []
        tx_fp = _transcript_fingerprint(cues, source_title)
        eff_mode = (
            mode_override.lower()
            if mode_override and mode_override.lower() in ("chronological", "non_linear")
            else str(shot_catalog.get("detected_mode") or "chronological")
        )
        if out_file.is_file() and not force:
            try:
                cached = json.loads(out_file.read_text(encoding="utf-8"))
                if (
                    cached.get("schema_version", 1) >= 3
                    and cached.get("language") == lang_tag
                    and cached.get("mode_override") == mode_tag
                    and cached.get("transcript_fingerprint") == tx_fp
                    and cached.get("shot_groups")
                    and cached.get("content_profile")
                ):
                    if int(cached.get("sanitizer_version") or 0) != SANITIZER_VERSION:
                        raw_src = (
                            json.loads(raw_file.read_text(encoding="utf-8"))
                            if raw_file.is_file()
                            else copy.deepcopy(cached)
                        )
                        refreshed = self._sanitize(
                            raw_src,
                            shot_catalog,
                            eff_mode,
                            cues=cues,
                            story_bible=cached.get("story_bible"),
                        )
                        refreshed["language"] = lang_tag
                        refreshed["mode_override"] = mode_tag
                        refreshed["transcript_fingerprint"] = tx_fp
                        atomic_write_json(out_file, refreshed)
                        logger.info(
                            "♻️ Đã làm sạch lại cache %s theo bộ lọc mới (v%d).",
                            out_file.name,
                            SANITIZER_VERSION,
                        )
                        return refreshed
                    logger.info("♻️ Tái sử dụng kết quả Pass 0.5 + Pass 1 (%s).", out_file.name)
                    return cached
            except Exception:
                pass

        dur = max(10.0, float(video_duration_sec or 0.0))
        sheets_dir = str(shot_catalog.get("sheets_dir") or "")

        # Pass 0.5 (Text-only): Deep Story & Transcript Analyst BEFORE Vision
        story_bible = self._analyze_story_bible(
            job_path=job_path,
            cues=cues,
            dur=dur,
            source_title=source_title,
            language=language,
            force=force,
        )

        usable_shots = [s for s in (shot_catalog.get("shots") or []) if s.get("usable")]
        srt_clip_len = 85 if story_bible else 140
        shot_index_compact = "\n".join(
            f"{s['shot_id']} ({s['start']:.1f}s-{s['end']:.1f}s, {s['duration']:.1f}s)"
            + (f": {s['srt_text'][:srt_clip_len]}" if s.get("srt_text") else "")
            for s in usable_shots[:240]
        )

        if story_bible:
            story_context_block = (
                "BẢN ĐỒ CÂU CHUYỆN TỪ PASS 0.5 (ĐÃ ĐỌC KỸ PHỤ ĐỀ GỐC — HÃY TẬP TRUNG 100% VÀO SOI HÌNH & KHỚP CẢNH):\n"
                + json.dumps(
                    {
                        "story_archetype": story_bible.get("story_archetype"),
                        "central_curiosity_question": story_bible.get("central_curiosity_question"),
                        "core_premise": story_bible.get("core_premise"),
                        "character_bible": story_bible.get("character_bible"),
                        "story_chapters": story_bible.get("story_chapters"),
                        "key_quotes": (story_bible.get("key_quotes") or [])[:10],
                    },
                    ensure_ascii=False,
                )
            )
        else:
            transcript_text = format_transcript_window(cues, 0.0, dur, max_chars=20000)
            story_context_block = f"PHỤ ĐỀ / LỜI THOẠI GỐC (nếu có):\n{transcript_text}"

        mode_hint = (
            "CHẾ ĐỘ PHI TUYẾN TÍNH — TUYỂN CHỌN CẢNH HAY (Video không tiếng / ít lời thoại): "
            "Video này gần như không có lời thoại -> đặt `narrative_mode: \"non_linear\"`. "
            "Chấm `visual_appeal` (1–10) cho từng nhóm cảnh và loại sạch mọi cảnh rác/quảng cáo/logo/intro/outro."
            if eff_mode == "non_linear"
            else "TỰ ĐÁNH GIÁ CHẾ ĐỘ KỂ (`narrative_mode` — BẠN QUYẾT ĐỊNH TỰ ĐỘNG DỰA TRÊN HÌNH + LỜI):\n"
            "- Đặt `narrative_mode: \"chronological\"` CHỈ KHI video có **CỐT TRUYỆN LIỀN MẠCH RÕ RÀNG** (phim truyện, anime, tài liệu, 1 trận đấu duy nhất từ hiệp 1 đến kết thúc, 1 thử thách/câu chuyện mà đảo thứ tự sẽ mất logic).\n"
            "- Đặt `narrative_mode: \"non_linear\"` KHI video **KHÔNG CÓ CỐT TRUYỆN LIỀN MẠCH** dù có tiếng nói/bình luận (VD: buổi massage/kéo giãn/chiropractic chỉ nhắc lặp đi lặp lại 'hít vào, thở ra, thư giãn', clip tổng hợp đấm nhau/MMA/boxing/highlight nhiều pha rời rạc, top khoảnh khắc, showcase sản phẩm/ẩm thực/xăm/du lịch nói chuyện rời rạc, reaction).\n"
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

{story_context_block}

TRẢ VỀ JSON ĐÚNG SCHEMA:
{{
  "content_profile": {{
    "detected_genre": "thể loại chính xác (phim hành động, kinh dị, công nghệ, ẩm thực, thể thao, đời sống, highlight...)",
    "sub_genre": "nhánh phụ",
    "source_audio_type": "movie_dialogue | narrated_video | silent_or_music",
    "narrative_mode": "chronological | non_linear (CHỈ chọn chronological nếu sub/lời thoại tạo thành cốt truyện/kịch bản rõ ràng; nếu sub ít, rời rạc, chỉ là câu cảm thán/trò chuyện vụn hoặc nghe nhầm tiếng nhạc -> BẮT BUỘC chọn non_linear!)",
    "nosub_subtype": "process_transformation | highlight_showcase (CHỈ dùng khi non_linear: chọn process_transformation nếu video là 1 quá trình biến hình/làm nghề liền mạch như xăm hình, nấu ăn, phục chế, vẽ tranh, làm tóc, DIY; chọn highlight_showcase nếu là các pha highlight rời rạc hoặc chưa đủ căn cứ)",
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
      "visual_role": "action_peak | reaction | evidence_detail | talking_head | broll | before_setup | occluded",
      "human_hook_detail": "1 chi tiết đời thường/biểu cảm/độ khó thú vị nhìn thấy rõ trên hình (để trống nếu không có)",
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
- `recommended_tone` & `humor_allowed`: Phân tích kỹ sắc thái thật của video — CHỈ đặt `humor_allowed: false` khi chủ đề thực sự nhạy cảm/nghiêm túc (bi kịch, tang lễ, tai nạn nặng, tội phạm, bệnh hiểm nghèo, kinh dị nặng, tin tức/tài liệu lịch sử nghiêm trọng); BẮT BUỘC đặt `humor_allowed: true` cho mọi video ASMR, massage, cắt tóc, chăm sóc cơ thể, làm nghề/thủ công, nấu ăn, phục chế, thể thao, drama, phim giải trí và đời sống!
- CỰC KỲ CHUẨN XÁC VỚI `unusable_shot_ids` (CHỈ RÁC THẬT): Đưa các shot có logo kênh, intro/outro, biển quảng cáo, sponsor, màn hình chữ/title card, QR code, nút Subscribe/End-screen, cảnh mờ rung nặng, hoặc cảnh bị người/vật che khuất hoàn toàn chủ thể (`visual_role: "occluded"`) vào `unusable_shot_ids`.
- ⚠️ TUYỆT ĐỐI KHÔNG ném toàn bộ đoạn **Before / Chuẩn bị / Dán mẫu / Nguyên liệu ban đầu** của video biến hình vào `unusable_shot_ids`! Hãy giữ lại ít nhất **1–2 nhóm mốc Before đại diện** gắn nhãn `visual_role: "before_setup"` (để người xem thấy rõ màn lột xác Trước → Sau!).
"""
        raw = self.llm.ask_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            job_dir=str(job_path),
            sheets_dir=sheets_dir,
            prefer_tier=("medium" if eff_mode == "non_linear" else "low"),
        )
        atomic_write_json(raw_file, raw)
        sanitized = self._sanitize(raw, shot_catalog, eff_mode, cues=cues, story_bible=story_bible)
        sanitized["language"] = lang_tag
        sanitized["mode_override"] = mode_tag
        sanitized["transcript_fingerprint"] = tx_fp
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
    def _sanitize(
        data: dict[str, Any],
        shot_catalog: dict[str, Any],
        default_mode: str,
        cues: list[dict[str, Any]] | None = None,
        story_bible: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data = copy.deepcopy(data) if isinstance(data, dict) else {}
        cues = cues or []
        story_bible = copy.deepcopy(story_bible) if isinstance(story_bible, dict) else {}
        valid_ids = {s["shot_id"]: s for s in (shot_catalog.get("shots") or []) if s.get("usable")}
        prof = data.get("content_profile") if isinstance(data.get("content_profile"), dict) else {}
        if story_bible:
            if story_bible.get("story_archetype") and not prof.get("story_archetype"):
                prof["story_archetype"] = str(story_bible["story_archetype"])
            if story_bible.get("central_curiosity_question") and not prof.get("central_curiosity_question"):
                prof["central_curiosity_question"] = str(story_bible["central_curiosity_question"])
            if story_bible.get("recommended_voice_style") and not prof.get("recommended_tone"):
                prof["recommended_tone"] = str(story_bible["recommended_voice_style"])
        # If ShotIndexer detected non_linear (no/sparse speech), lock to non_linear so AI never forces dull timeline recap!
        if default_mode == "non_linear":
            prof["narrative_mode"] = "non_linear"
        else:
            prof["narrative_mode"] = str(prof.get("narrative_mode") or default_mode).strip().lower()
            if prof["narrative_mode"] not in ("chronological", "non_linear"):
                prof["narrative_mode"] = default_mode

        raw_subtype = str(prof.get("nosub_subtype") or "").strip().lower()
        if prof["narrative_mode"] == "non_linear":
            prof["nosub_subtype"] = (
                raw_subtype if raw_subtype in ("process_transformation", "highlight_showcase") else "highlight_showcase"
            )
        else:
            prof["nosub_subtype"] = ""

        unusable_set = {sid for sid in (prof.get("unusable_shot_ids") or []) if sid in valid_ids}
        # Sol R5 65% Over-Pruning Guard: warn if Vision pruned >65% of valid shots, while keeping explicit junk removed
        if len(valid_ids) >= 20 and len(unusable_set) > int(len(valid_ids) * 0.65):
            prof["over_pruned_warning"] = (
                f"Vision marked {len(unusable_set)}/{len(valid_ids)} shots unusable (>65%)"
            )
            logger.warning(
                "⚠️ [Over-Pruning Guard] Vision loại %d/%d shot (>65%%) — giữ lại các nhóm before_setup hợp lệ nếu có.",
                len(unusable_set),
                len(valid_ids),
            )

        groups_in = data.get("shot_groups") if isinstance(data.get("shot_groups"), list) else []
        clean_groups: list[dict[str, Any]] = []
        for idx, g in enumerate(groups_in, start=1):
            if not isinstance(g, dict):
                continue
            vis_txt = str(g.get("visual_summary") or "")
            story_txt = str(g.get("story_meaning") or "")
            blob = f"{vis_txt} {story_txt}".lower()
            is_junk = bool(g.get("is_junk_or_promo")) or any(kw in blob for kw in JUNK_KEYWORDS)
            raw_sids = [sid for sid in (g.get("shot_ids") or []) if sid in valid_ids]
            if is_junk:
                unusable_set.update(raw_sids)
                continue
            v_role = str(g.get("visual_role") or "broll").strip().lower()
            if v_role not in ("action_peak", "reaction", "evidence_detail", "talking_head", "broll", "before_setup", "occluded"):
                v_role = "broll"
            sids = [sid for sid in raw_sids if sid not in unusable_set]
            # Preserve legitimate before_setup groups even if Vision accidentally listed their shots in unusable_shot_ids
            if v_role == "before_setup" and not is_junk and not sids and raw_sids:
                sids = raw_sids
                unusable_set.difference_update(raw_sids)
            if not sids:
                continue
            starts = [valid_ids[sid]["start"] for sid in sids]
            ends = [valid_ids[sid]["end"] for sid in sids]
            v_app = int(max(1, min(10, int(g.get("visual_appeal") or g.get("intensity") or 6))))
            inten = int(max(1, min(10, int(g.get("intensity") or 5))))
            peak_score = round(v_app * 0.65 + inten * 0.35, 1)
            tier = "S" if peak_score >= 8.0 else ("A" if peak_score >= 6.5 else "B")
            g_start = round(min(starts), 2)
            g_end = round(max(ends), 2)
            dlg_snip = extract_dialogue_snippets(cues, g_start, g_end, max_chars=220) if cues else ""
            raw_pz = str(g.get("peak_zone") or "").strip().lower()
            p_zone = raw_pz if raw_pz in ("early", "middle", "late") else ("late" if v_role == "reaction" else "middle")
            clean_groups.append({
                "group_id": len(clean_groups) + 1,
                "shot_ids": sids,
                "start": g_start,
                "end": g_end,
                "total_dur": round(sum(valid_ids[sid]["duration"] for sid in sids), 2),
                "visual_summary": vis_txt,
                "story_meaning": story_txt,
                "visual_role": v_role,
                "peak_zone": p_zone,
                "human_hook_detail": str(g.get("human_hook_detail") or "").strip()[:160],
                "dialogue_snippets": dlg_snip,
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
                    "visual_role": "broll",
                    "dialogue_snippets": extract_dialogue_snippets(cues, ch[0]["start"], ch[-1]["end"], max_chars=220) if cues else "",
                    "intensity": 5,
                    "mood": "dramatic",
                    "best_quote": {},
                })

        return {
            "schema_version": 3,
            "sanitizer_version": SANITIZER_VERSION,
            "duration_sec": shot_catalog.get("duration_sec", 0.0),
            "narrative_mode": prof["narrative_mode"],
            "content_profile": prof,
            "story_bible": story_bible,
            "shot_groups": clean_groups,
        }

    @staticmethod
    def _pack_batches(
        uncached_indices: list[int],
        sheet_counts: dict[int, int],
        max_sheets: int = 5,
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
        max_sheets_per_batch: int = 5,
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
        raw_cache_file = c_dir / f"merged_comprehension_raw_{lang_tag}.json"
        total_dur = float(merged_catalog.get("duration_sec") or 0.0)

        if cache_file.is_file() and not force:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if (
                    cached.get("schema_version", 1) >= 4
                    and cached.get("shot_groups")
                    and cached.get("content_profile")
                ):
                    if int(cached.get("sanitizer_version") or 0) != SANITIZER_VERSION:
                        raw_src = (
                            json.loads(raw_cache_file.read_text(encoding="utf-8"))
                            if raw_cache_file.is_file()
                            else copy.deepcopy(cached)
                        )
                        refreshed = self._sanitize_packed_multi(
                            raw_src,
                            merged_catalog=merged_catalog,
                            source_meta_list=source_meta_list,
                            total_dur=total_dur,
                        )
                        atomic_write_json(cache_file, refreshed)
                        atomic_write_json(c_dir / "merged_comprehension.json", refreshed)
                        logger.info(
                            "♻️ [Packed Pass 1] Đã làm sạch lại cache %s (v%d).",
                            cache_file.name,
                            SANITIZER_VERSION,
                        )
                        return refreshed
                    logger.info("♻️ [Packed Pass 1] Tái sử dụng %s (0 token).", cache_file.name)
                    return cached
            except Exception:
                pass

        n_vids = len(source_meta_list)
        sheet_files = sorted(s_dir.glob("shot_sheet_*.jpg"))

        sys_p = (
            "Bạn là Chuyên gia Phân tích Hình ảnh Video Tổng hợp (Shot-First Multi-Video Vision).\n"
            "BẠN ĐƯỢC CUNG CẤP CÁC LƯỚI ẢNH 5×5 ĐÃ NÉN KÍN CỦA NHIỀU VIDEO (`V1_S001`, `V2_S001`, ..., `Vn_Sxxx`).\n"
            "NHIỆM VỤ: Trả về ĐÚNG 1 JSON GỌN NHẸ duy nhất gồm:\n"
            "1. `content_profile`: 1 hồ sơ chung cho cả bộ video (`recommended_tone`, `humor_allowed` đặt false nếu là bi kịch/tai nạn nặng, `best_hook_shot_ids` PHẢI chọn những khung hình TÁO BẠO, GÂY TÒ MÒ MẠNH & HÚT MẮT NHẤT — ưu tiên `V1_Sxxx` làm Hook chính; CẤM chọn cảnh dụng cụ/tay không/nói chuyện nhạt nhẽo làm Hook!, `unusable_shot_ids`).\n"
            "2. `per_source_brief`: Với MỖI video `Vk` trong danh sách, trích ĐÚNG 1 dòng bản sắc riêng:\n"
            "   - `distinctive_detail`: 1 chi tiết hình ảnh CỤ THỂ phân biệt clip này với các clip khác (tuyệt đối không tả chung chung!).\n"
            "   - `human_hook_detail`: 1 chi tiết đời thường/biểu cảm buồn cười/phản ứng người ngồi cạnh/tốc độ bất ngờ nhìn thấy RÕ trên hình để người kể chuyện có thể bình luận & trêu đùa duyên dáng (nếu không có thì để trống).\n"
            "   - `verified_topic_label`: CHỈ lấy tên cụ thể từ tiêu đề gốc NẾU hình ảnh xác nhận khớp (nếu tiêu đề clickbait/không đủ căn cứ → để chuỗi rỗng \"\", KHÔNG bịa!).\n"
            "   - `peak_moment_shot_id`: mã `Vk_Sxxx` đắt giá nhất của riêng `Vk`.\n"
            "3. `shot_groups`: Với MỖI video `Vk`, chọn **1–3 khối cảnh HAY NHẤT XUÔI THỜI GIAN** (cắt bỏ cảnh chờ/chào hỏi/tĩnh chán; giữ lại mở đầu nếu mở đầu đã hay sẵn) và đánh dấu `\"is_climax\": true` cho ĐÚNG 1 khối hay nhất của từng `Vk`. TUYỆT ĐỐI KHÔNG trộn 2 video khác nhau trong cùng 1 nhóm.\n"
            "Chỉ trả về JSON hợp lệ."
        )

        def _build_usr_prompt(meta_subset: list[dict[str, Any]]) -> str:
            sub_lines = [
                f"- V{m['order']}: {m['title'][:75]} ({m['duration_sec']:.0f}s)"
                for m in meta_subset
            ]
            v_start, v_end = meta_subset[0]["order"], meta_subset[-1]["order"]
            return f"""
NGÔN NGỮ: {language} | LÔ VIDEO: V{v_start} → V{v_end} ({len(meta_subset)}/{n_vids} video) | TỔNG THỜI LƯỢNG BỘ: {total_dur:.0f}s
DANH SÁCH VIDEO TRONG LÔ NÀY:
{chr(10).join(sub_lines)}

TRẢ VỀ ĐÚNG 1 JSON GỌN NHẸ:
{{
  "content_profile": {{
    "detected_genre": "thể loại chính xác của bộ video (cắt tóc, ASMR chăm sóc, ẩm thực, thể thao, hài, công nghệ, phim...)",
    "story_archetype": "action_drama | storytelling_doc | explainer_guide | commentary_review",
    "source_audio_type": "movie_dialogue | narrated_video | silent_or_music",
    "narrative_mode": "multi_compilation",
    "recommended_tone": "văn phong thoải mái, tự nhiên phù hợp nhất",
    "humor_allowed": true,
    "core_premise": "tóm tắt chủ đề chung 1-2 câu",
    "character_bible": [{{"name": "nhân vật/người thợ", "role": "vai trò", "traits": "đặc điểm"}}],
    "best_hook_shot_ids": ["V{v_start}_Sxxx"],
    "unusable_shot_ids": ["Vk_Sxxx"]
  }},
  "per_source_brief": [
    {{
      "video": "V{v_start}",
      "distinctive_detail": "1 chi tiết hình ảnh cụ thể phân biệt clip này",
      "human_hook_detail": "1 biểu cảm/phản ứng/chi tiết đời thường dễ bắt chuyện trêu nhẹ (nếu thấy rõ)",
      "verified_topic_label": "tên cụ thể từ tiêu đề NẾU hình ảnh xác nhận khớp, không thì để rỗng",
      "peak_moment_shot_id": "V{v_start}_Sxxx"
    }}
  ],
  "shot_groups": [
    {{
      "video": "V{v_start}",
      "shot_ids": ["V{v_start}_S003", "V{v_start}_S004"],
      "is_climax": true,
      "visual_summary": "mô tả ngắn gọn, cụ thể đúng hình",
      "story_meaning": "ý nghĩa hành động/cảm xúc",
      "human_hook_detail": "chi tiết dễ bình luận tự nhiên (nếu có)",
      "visual_appeal": 9,
      "intensity": 8,
      "mood": "suspense",
      "is_junk_or_promo": false
    }}
  ]
}}
"""

        # Smart Vision Batching (Sol CRITICAL #2 fix):
        # Map every shot_sheet_XX.jpg directly from `merged_catalog["shots"]` (25 tiles/sheet) so each batch
        # gets the EXACT contact sheets containing ALL shots of its assigned videos (zero misaligned sheets!).
        raw_responses: list[dict[str, Any]] = []
        if n_vids >= 7 and len(sheet_files) >= 4:
            import shutil as _shutil

            usable_ordered = [s for s in (merged_catalog.get("shots") or []) if s.get("usable")]
            src_to_sheet_indices: dict[int, set[int]] = {}
            for s_pos, sh in enumerate(usable_ordered):
                s_idx = int(sh.get("source_index") or 0)
                if s_idx <= 0:
                    sid = str(sh.get("shot_id") or "")
                    pf = sid.split("_")[0] if "_" in sid else ""
                    s_idx = int(pf[1:]) if pf.startswith("V") and pf[1:].isdigit() else 1
                sh_i = min(len(sheet_files) - 1, s_pos // 25)
                src_to_sheet_indices.setdefault(s_idx, set()).add(sh_i)

            mid_v = n_vids // 2
            meta_b1 = source_meta_list[:mid_v]
            meta_b2 = source_meta_list[mid_v:]
            idx_b1 = sorted({si for m in meta_b1 for si in src_to_sheet_indices.get(m["order"], set())})
            idx_b2 = sorted({si for m in meta_b2 for si in src_to_sheet_indices.get(m["order"], set())})
            sheets_b1 = [sheet_files[i] for i in idx_b1] if idx_b1 else sheet_files[: max(1, len(sheet_files) // 2)]
            sheets_b2 = [sheet_files[i] for i in idx_b2] if idx_b2 else sheet_files[max(1, len(sheet_files) // 2) :]
            batch_specs = [(meta_b1, sheets_b1), (meta_b2, sheets_b2)]
            logger.info(
                "🚀 [Packed Pass 1 — 2 Lô Vision Medium] Tách %d video theo manifest shot→sheet (Lô 1: %d video/%d ảnh, Lô 2: %d video/%d ảnh)...",
                n_vids,
                len(meta_b1),
                len(sheets_b1),
                len(meta_b2),
                len(sheets_b2),
            )
            for b_idx, (b_meta, b_sheets) in enumerate(batch_specs, start=1):
                b_dir = s_dir / f"_batch_{b_idx}"
                b_dir.mkdir(parents=True, exist_ok=True)
                for old_f in b_dir.glob("*.jpg"):
                    try:
                        old_f.unlink()
                    except Exception:
                        pass
                for sf in b_sheets:
                    _shutil.copy2(sf, b_dir / sf.name)
                part = self.llm.ask_json(
                    system_prompt=sys_p,
                    user_prompt=_build_usr_prompt(b_meta),
                    job_dir=str(c_dir),
                    sheets_dir=str(b_dir),
                    prefer_tier="medium",
                )
                if isinstance(part, dict):
                    raw_responses.append(part)
        else:
            logger.info(
                "🚀 [Packed Pass 1 — Medium] Gửi 1 lượt Vision mức medium cho %d video (%d lưới ảnh 5×5)...",
                n_vids,
                len(sheet_files),
            )
            single = self.llm.ask_json(
                system_prompt=sys_p,
                user_prompt=_build_usr_prompt(source_meta_list),
                job_dir=str(c_dir),
                sheets_dir=str(s_dir),
                prefer_tier="medium",
            )
            if isinstance(single, dict):
                raw_responses.append(single)

        # Merge batch responses cleanly
        raw: dict[str, Any] = {"content_profile": {}, "per_source_brief": [], "shot_groups": []}
        for part in raw_responses:
            p_prof = part.get("content_profile") if isinstance(part.get("content_profile"), dict) else {}
            if not raw["content_profile"]:
                raw["content_profile"] = dict(p_prof)
            else:
                # Merge hooks, unusable_shot_ids, and conservative humor_allowed
                raw["content_profile"]["best_hook_shot_ids"] = list(
                    raw["content_profile"].get("best_hook_shot_ids") or []
                ) + list(p_prof.get("best_hook_shot_ids") or [])
                raw["content_profile"]["unusable_shot_ids"] = list(
                    raw["content_profile"].get("unusable_shot_ids") or []
                ) + list(p_prof.get("unusable_shot_ids") or [])
                if p_prof.get("humor_allowed") is False:
                    raw["content_profile"]["humor_allowed"] = False
            if isinstance(part.get("per_source_brief"), list):
                raw["per_source_brief"].extend(part["per_source_brief"])
            if isinstance(part.get("shot_groups"), list):
                raw["shot_groups"].extend(part["shot_groups"])

        atomic_write_json(raw_cache_file, raw)
        result = self._sanitize_packed_multi(
            raw,
            merged_catalog=merged_catalog,
            source_meta_list=source_meta_list,
            total_dur=total_dur,
        )
        atomic_write_json(cache_file, result)
        atomic_write_json(c_dir / "merged_comprehension.json", result)
        logger.info(
            "✅ [Packed Pass 1] Hoàn tất phân tích %d video (%d lô Vision medium): %d nhóm cảnh sạch (V1→V%d).",
            n_vids,
            len(raw_responses),
            len(result.get("shot_groups") or []),
            n_vids,
        )
        return result

    @staticmethod
    def _sanitize_packed_multi(
        raw: dict[str, Any],
        merged_catalog: dict[str, Any],
        source_meta_list: list[dict[str, Any]],
        total_dur: float,
    ) -> dict[str, Any]:
        """Deterministic, idempotent sanitizer for multi-video packed comprehension."""
        raw = copy.deepcopy(raw) if isinstance(raw, dict) else {}
        n_vids = len(source_meta_list)
        all_usable = {s["shot_id"]: s for s in (merged_catalog.get("shots") or []) if s.get("usable")}
        prof = raw.get("content_profile") if isinstance(raw.get("content_profile"), dict) else {}
        unusable_set = {sid for sid in (prof.get("unusable_shot_ids") or []) if sid in all_usable}

        raw_groups = raw.get("shot_groups") if isinstance(raw.get("shot_groups"), list) else []
        clean_groups: list[dict[str, Any]] = []
        covered_vids: set[int] = set()
        title_by_idx = {m["order"]: m["title"][:60] for m in source_meta_list}

        for g in raw_groups:
            if not isinstance(g, dict):
                continue
            vis_raw = str(g.get("visual_summary") or "")
            story_raw = str(g.get("story_meaning") or "")
            blob = f"{vis_raw} {story_raw}".lower()
            if bool(g.get("is_junk_or_promo")) or any(kw in blob for kw in JUNK_KEYWORDS):
                unusable_set.update(sid for sid in (g.get("shot_ids") or []) if sid in all_usable)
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
                "human_hook_detail": str(g.get("human_hook_detail") or "").strip()[:160],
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
        merged_prof["detected_genre"] = str(prof.get("detected_genre") or "").strip()
        merged_prof["story_archetype"] = str(prof.get("story_archetype") or "").strip()
        merged_prof["best_hook_shot_ids"] = merged_hooks
        merged_prof["unusable_shot_ids"] = sorted(unusable_set)
        merged_prof["core_premise"] = str(prof.get("core_premise") or "").strip() or (
            f"Tổng hợp tinh hoa từ {n_vids} video cùng chủ đề: "
            + " | ".join(f"V{m['order']}: {m['title'][:50]}" for m in source_meta_list)
        )

        # Sanitize per_source_brief (Sol R5 contract: verified shots only, allow empty/insufficient_evidence, never invent!)
        brief_by_vk: dict[str, dict[str, Any]] = {}
        for item in (raw.get("per_source_brief") if isinstance(raw.get("per_source_brief"), list) else []):
            if not isinstance(item, dict):
                continue
            vk = str(item.get("video") or "").strip().upper()
            if not vk.startswith("V") or not vk[1:].isdigit():
                continue
            peak_sid = str(item.get("peak_moment_shot_id") or "").strip()
            if peak_sid not in all_usable or peak_sid in unusable_set or not peak_sid.startswith(vk + "_"):
                peak_sid = ""
            brief_by_vk[vk] = {
                "video": vk,
                "distinctive_detail": str(item.get("distinctive_detail") or "").strip()[:180],
                "human_hook_detail": str(item.get("human_hook_detail") or "").strip()[:180],
                "verified_topic_label": str(item.get("verified_topic_label") or "").strip()[:80],
                "peak_moment_shot_id": peak_sid,
            }
        clean_briefs: list[dict[str, Any]] = []
        for m in source_meta_list:
            vk = f"V{m['order']}"
            clean_briefs.append(
                brief_by_vk.get(
                    vk,
                    {
                        "video": vk,
                        "distinctive_detail": "",
                        "human_hook_detail": "",
                        "verified_topic_label": "",
                        "peak_moment_shot_id": "",
                    },
                )
            )

        result = {
            "schema_version": 4,
            "sanitizer_version": SANITIZER_VERSION,
            "duration_sec": round(total_dur, 2),
            "narrative_mode": "multi_compilation",
            "content_profile": merged_prof,
            "per_source_brief": clean_briefs,
            "shot_groups": clean_groups,
            "multi_source_info": {
                "count": n_vids,
                "primary_hook_prefix": "V1_",
                "strict_source_order": True,
                "sources": source_summaries,
            },
        }
        return result
