"""Viral TikTok / YouTube Hook Title + Hashtag Generator & Persistent Copy Pack (`title_hook_ai.py`).

Generates scroll-stopping, concise Hook Titles (8–14 words, <= 78 chars so they NEVER chop mid-sentence)
plus 5 niche-targeted `#hashtags` ready for 1-click Copy & Paste onto TikTok / Reels / YouTube Shorts.

Works seamlessly across BOTH modes:
- `🎙️ Review Kể Chuyện (Giọng AI)` (1-link & multi-link)
- `✂️ Thu Gọn Gốc — Không thêm giọng AI` (1-link & multi-link)
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

from core.config_manager import DATA_DIR, OUTPUT_DIR, atomic_write_json
from review_engine.llm_client import LLMClient

logger = logging.getLogger("TitleHookAI")

DEFAULT_QUESTION_HOOK_PROMPT = (
    "Dựa vào:\n"
    "- Mở đầu ấn tượng (Hook): khoảnh khắc đắt giá nhất giữ chân người xem ngay 3 giây đầu.\n"
    "- Nội dung chính: điểm kịch tính / thú vị nhất xuyên suốt TOÀN BỘ video (KHÔNG chia part).\n\n"
    "YÊU CẦU ĐẶT TITLE — CÂU HỎI KHÉO LÉO, TỰ NHIÊN DÀNH CHO NGƯỜI XEM:\n"
    "- Đặt 1 câu hỏi thật KHÉO LÉO, đời thường, chạm đúng tâm lý người xem để họ đọc lướt 1 giây là tò mò muốn xem hết và muốn bình luận (ngắn gọn 8–13 từ, tối đa 75 ký tự, kết thúc trọn câu bằng dấu '?').\n"
    "- TUYỆT ĐỐI KHÔNG DẬP KHUÔN công nghiệp kiểu bài nào cũng mở đầu sáo rỗng ('Bạn có dám...', 'Nếu là bạn...', 'Would you ever...'). "
    "Hãy linh hoạt chọn góc hỏi tự nhiên nhất với riêng nội dung video này: có thể gợi tranh luận/chọn phe, khơi cảm giác đồng cảm, thử độ tinh mắt, đặt nghi vấn về chi tiết bất ngờ, hoặc hỏi tu từ đầy ẩn ý như creator thật trò chuyện với khán giả.\n"
    "- Xoáy thẳng vào chi tiết đắt giá / nghịch lý / cú lật nhất — KHÔNG viết câu kể hay cảm thán ('!'), KHÔNG tiết lộ sẵn kết quả."
)

SHOCK_TWIST_PROMPT = (
    "Dựa vào khoảnh khắc Mở đầu ấn tượng (Hook) và cú lật / nghịch lý đắt giá nhất trong toàn video (KHÔNG chia part):\n"
    "- Đặt 1 câu Hook GIẬT TÍT NGẮN GẮT (8–13 từ, tối đa 75 ký tự) xoáy thẳng vào sự trớ trêu / pha quay xe không ai ngờ.\n"
    "- Cấm viết câu dài rườm rà hay làm lộ sẵn đáp án cuối video."
)

STORY_CURIOSITY_PROMPT = (
    "Dựa vào Mở đầu ấn tượng (Hook) và hành trình kịch tính nhất trong toàn video (KHÔNG chia part):\n"
    "- Đặt 1 câu hỏi Kể chuyện Gợi Bí Ẩn ngắn gọn, giàu cảm xúc (8–13 từ, tối đa 75 ký tự, kết thúc bằng '?'), khiến người xem phải ở lại tới giây cuối."
)

TITLE_STYLE_PRESETS: dict[str, dict[str, str]] = {
    "question_hook": {
        "label": "❓ Câu hỏi đặt cho người xem + Hashtag (Mặc định)",
        "prompt": DEFAULT_QUESTION_HOOK_PROMPT,
    },
    "shock_twist": {
        "label": "⚡ Nghịch lý / Cú lật gây sốc (Giật tít gắt, không lộ kết)",
        "prompt": SHOCK_TWIST_PROMPT,
    },
    "story_curiosity": {
        "label": "🎬 Câu hỏi Kể chuyện Kịch tính / Bí ẩn bỏ lửng",
        "prompt": STORY_CURIOSITY_PROMPT,
    },
    "custom": {
        "label": "✍️ Tự chỉnh sửa Prompt đặt Title riêng",
        "prompt": DEFAULT_QUESTION_HOOK_PROMPT,
    },
    "keep_original": {
        "label": "📌 Giữ nguyên Title gốc của video",
        "prompt": "",
    },
}

_LOCALE_TO_LANGUAGE_NAME: dict[str, str] = {
    "vi": "Tiếng Việt (Vietnamese)",
    "en": "English",
    "ja": "日本語 (Japanese)",
    "ko": "한국어 (Korean)",
    "zh": "中文 (Chinese)",
    "es": "Español (Spanish)",
    "fr": "Français (French)",
    "de": "Deutsch (German)",
    "pt": "Português (Portuguese)",
    "ru": "Русский (Russian)",
    "th": "ภาษาไทย (Thai)",
    "id": "Bahasa Indonesia",
}

_PART_PREFIX_RE = re.compile(
    r"^\s*(?:(?:đoạn|phần|tập|part|ep|episode|clip)\s*\d+\s*[:\-–—.|]\s*)+",
    re.IGNORECASE,
)
_VIET_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)
_DANGLING_TAIL_WORDS: frozenset[str] = frozenset({
    "and", "or", "but", "while", "when", "where", "because", "although", "though",
    "of", "for", "with", "without", "to", "in", "on", "at", "by", "from", "into",
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "their",
    "và", "hoặc", "nhưng", "khi", "mà", "của", "cho", "với", "tại", "trong", "để", "những", "các",
})

PUBLISH_HISTORY_FILENAME = "published_titles_history.json"
MASTER_COPY_TXT_FILENAME = "DANH_SACH_COPY_TITLE_TIKTOK.txt"


def get_preset_prompt(style_key: str) -> str:
    st = (style_key or "question_hook").strip().lower()
    return TITLE_STYLE_PRESETS.get(st, TITLE_STYLE_PRESETS["question_hook"]).get("prompt", DEFAULT_QUESTION_HOOK_PROMPT)


def resolve_title_language(
    work_mode: str,
    country_locale: str = "vi-VN",
    subtitle_mode: str = "original",
    sample_text: str = "",
) -> str:
    """Determine exact human-readable target language for the generated title."""
    loc_code = (country_locale or "en-US").strip().split("-")[0].lower()
    wmode = (work_mode or "review").strip().lower()
    sub_m = (subtitle_mode or "original").strip().lower()

    if wmode != "condense" or sub_m == "translate":
        return _LOCALE_TO_LANGUAGE_NAME.get(loc_code, f"Ngôn ngữ mã '{country_locale}'")

    probe = (sample_text or "").strip()
    if probe:
        if len(_VIET_DIACRITIC_RE.findall(probe)) >= 3:
            return _LOCALE_TO_LANGUAGE_NAME["vi"]
        if re.search(r"[\u3040-\u30ff]", probe):
            return _LOCALE_TO_LANGUAGE_NAME["ja"]
        if re.search(r"[\uac00-\ud7af]", probe):
            return _LOCALE_TO_LANGUAGE_NAME["ko"]
        if re.search(r"[\u4e00-\u9fff]", probe):
            return _LOCALE_TO_LANGUAGE_NAME["zh"]
        if re.search(r"[\u0400-\u04ff]", probe):
            return _LOCALE_TO_LANGUAGE_NAME["ru"]
        if re.search(r"[\u0e00-\u0e7f]", probe):
            return _LOCALE_TO_LANGUAGE_NAME["th"]
        ascii_words = re.findall(r"\b[A-Za-z]{3,}\b", probe)
        if len(ascii_words) >= 8 and len(_VIET_DIACRITIC_RE.findall(probe)) == 0:
            return _LOCALE_TO_LANGUAGE_NAME["en"]

    return _LOCALE_TO_LANGUAGE_NAME.get(loc_code, "Tiếng Việt (Vietnamese)")


def clean_generated_title_text(raw_title: str, ensure_question_mark: bool = False) -> str:
    """Strip quotes, part-numbering artifacts, fullwidth question marks, and dangling tail words."""
    txt = unicodedata.normalize("NFC", str(raw_title or "")).strip()
    txt = txt.replace("\r", " ").replace("\n", " ")
    # Always normalize fullwidth `？` -> standard `?` for clean copy-paste onto TikTok/YouTube!
    txt = txt.replace("？", "?").replace("！", "!")
    txt = txt.strip("\"'“”‘’` ")
    txt = _PART_PREFIX_RE.sub("", txt).strip()
    txt = re.sub(r"\[\s*\d{1,2}:\d{2}(?:\s*-\s*\d{1,2}:\d{2})?\s*\]", "", txt)
    # Strip any accidental inline #hashtags from the title itself (hashtags are kept separately!)
    txt = re.sub(r"(?:\s+#[\wÀ-ỹ]+)+\s*$", "", txt).strip()
    txt = re.sub(r"\s+", " ", txt).strip(" -–—|:")
    if ensure_question_mark and txt and not txt.endswith("?"):
        txt = txt.rstrip(".…;:!") + "?"
    return txt


def normalize_hashtags(raw_tags: Any, fallback_title: str = "", target_language: str = "") -> list[str]:
    """Normalize hashtags into 4–6 clean `#lowercase` tags without spaces or duplicates."""
    tokens: list[str] = []
    if isinstance(raw_tags, str):
        tokens = re.findall(r"#?[\wÀ-ỹ]{2,28}", raw_tags)
    elif isinstance(raw_tags, list):
        for item in raw_tags:
            tokens.extend(re.findall(r"#?[\wÀ-ỹ]{2,28}", str(item or "")))

    clean: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        body = t.lstrip("#").strip("_").lower()
        # Strip Vietnamese accents in hashtags if user wants clean universal tags, or keep alphanumeric
        body_ascii = "".join(
            ch for ch in unicodedata.normalize("NFKD", body.replace("đ", "d"))
            if ch.isalnum()
        )
        tag_core = body_ascii if len(body_ascii) >= 2 else body
        if len(tag_core) < 2 or tag_core.isdigit():
            continue
        if tag_core not in seen:
            seen.add(tag_core)
            clean.append(f"#{tag_core}")
        if len(clean) >= 6:
            break

    if len(clean) < 4:
        for fb in infer_fallback_hashtags(fallback_title, target_language=target_language):
            core = fb.lstrip("#").lower()
            if core not in seen:
                seen.add(core)
                clean.append(fb)
            if len(clean) >= 5:
                break
    return clean[:6]


def infer_fallback_hashtags(title_or_context: str, target_language: str = "") -> list[str]:
    """Infer sensible topic-matched TikTok hashtags when none were stored (e.g. backfilling existing outputs)."""
    low = (title_or_context or "").lower()
    is_vi = bool(_VIET_DIACRITIC_RE.search(low)) or "việt" in (target_language or "").lower()

    if is_vi:
        if any(k in low for k in ("án mạng", "hung thủ", "ngoại phạm", "conan", "trinh thám", "bí ẩn")):
            return ["#reviewphim", "#trinhtham", "#conan", "#tomtatphim", "#xuhuong"]
        if any(k in low for k in ("xe", "động cơ", "phục hồi", "gara")):
            return ["#phuchoixe", "#xeco", "#oto", "#thoxe", "#xuhuong"]
        return ["#reviewvideo", "#khampha", "#xuhuong", "#viral", "#fyp"]

    if any(k in low for k in ("piercing", "jewelry", "piercer", "nostril", "navel")):
        return ["#piercing", "#piercingcheck", "#funnyreactions", "#bestfriend", "#fyp"]
    if any(k in low for k in ("tattoo", "ink", "stencil", "purple lines", "portrait")):
        return ["#tattoo", "#tattooprocess", "#inked", "#tattooartist", "#fyp"]
    if any(k in low for k in ("7.3", "engine", "rebuild", "diesel", "mechanic", "dave")):
        return ["#mechanic", "#diesel", "#engineteardown", "#automotive", "#fyp"]
    if any(k in low for k in ("car", "garage", "truck", "corvair", "chevy", "restor")):
        return ["#carrestoration", "#classiccars", "#barnfind", "#trucklife", "#fyp"]
    if any(k in low for k in ("pan", "cook", "steak", "kitchen", "chef", "food")):
        return ["#cooking", "#kitchenhacks", "#foodreview", "#steak", "#fyp"]
    return ["#storytime", "#mustwatch", "#viral", "#trending", "#fyp"]


def build_tiktok_caption(title: str, hashtags: list[str] | None = None, target_language: str = "") -> str:
    """Combine clean human title + normalized hashtags into a single 1-click TikTok/Reels/Shorts caption."""
    clean_t = clean_generated_title_text(title, ensure_question_mark=False) or "Video"
    tags = normalize_hashtags(hashtags or [], fallback_title=clean_t, target_language=target_language)
    return f"{clean_t} {' '.join(tags)}".strip()


def format_windows_video_title(raw_title: str, max_chars: int = 86) -> str:
    """Convert a human/clickbait title into a clean, readable Windows NTFS file/folder/CapCut name.

    - Converts ASCII `?` -> Fullwidth `？` (`U+FF1F`, legal on Windows NTFS).
    - Truncates ONLY on whole-word boundaries AND strips dangling tail prepositions/conjunctions
      (like `While`, `Of`, `The`, `And`) so folder names NEVER read like cut-off nonsense!
    """
    txt = unicodedata.normalize("NFC", str(raw_title or "")).strip()
    if not txt:
        return "Video"

    had_qmark = txt.endswith(("?", "？"))
    had_emark = txt.endswith(("!", "！"))

    txt = txt.replace("?", "？")
    txt = re.sub(r"\s*:\s*", " - ", txt)
    txt = re.sub(r"[/\\|]+", " - ", txt)
    txt = txt.replace('"', "'")
    txt = re.sub(r"[<>*\x00-\x1f]+", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" ._-")
    if not txt:
        return "Video"

    limit = max(24, int(max_chars or 86))
    if len(txt) <= limit:
        return txt

    tail_punct = "？" if had_qmark else ("!" if had_emark else "")
    cut_budget = limit - len(tail_punct)
    sliced = txt[:cut_budget].rstrip()
    last_space = sliced.rfind(" ")
    if last_space >= max(12, cut_budget // 2):
        sliced = sliced[:last_space].rstrip(" ,;:-–—")
    else:
        sliced = sliced.rstrip(" ,;:-–—")

    # Strip dangling prepositions / conjunctions / articles at the cut point
    words = sliced.split()
    while len(words) > 4 and words[-1].strip(".,;:-–—'\"?!？").lower() in _DANGLING_TAIL_WORDS:
        words.pop()
    sliced = " ".join(words).rstrip(" ,;:-–—")
    return f"{sliced}{tail_punct}".strip(" .") or "Video"


def allocate_output_mp4_path(output_root: Path, title: str, run_index: int = 1) -> tuple[Path, Path]:
    """Allocate `OUTPUT_DIR / <Clean Title Folder> / <Clean Title>.mp4` cleanly."""
    safe_base = format_windows_video_title(title, max_chars=84)
    video_out_dir = output_root / safe_base
    video_out_dir.mkdir(parents=True, exist_ok=True)

    if int(run_index or 1) <= 1:
        cand = video_out_dir / f"{safe_base}.mp4"
        if not cand.exists():
            return video_out_dir, cand

    v_num = max(2, int(run_index or 2))
    while True:
        cand = video_out_dir / f"{safe_base} (v{v_num}).mp4"
        if not cand.exists():
            return video_out_dir, cand
        v_num += 1


def generate_viral_post_pack(
    llm: LLMClient,
    job_dir: str | Path,
    source_title: str,
    hook_context: str,
    body_context: str,
    target_language: str,
    title_style: str = "question_hook",
    custom_title_prompt: str = "",
    prev_titles: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a concise TikTok/YouTube Hook Title + 5 Niche `#hashtags` + full `tiktok_caption` in 1 LLM call."""
    style_key = (title_style or "question_hook").strip().lower()
    if style_key == "keep_original":
        clean_orig = clean_generated_title_text(source_title, ensure_question_mark=False) or "Video"
        tags = infer_fallback_hashtags(f"{clean_orig} {hook_context}", target_language=target_language)
        pack = {
            "title": clean_orig,
            "hashtags": tags,
            "tiktok_caption": build_tiktok_caption(clean_orig, tags, target_language=target_language),
        }
        _save_sidecar_pack(job_dir, pack)
        return pack

    user_rule = (custom_title_prompt or "").strip() or get_preset_prompt(style_key)
    wants_question = (
        style_key in ("question_hook", "story_curiosity")
        or "câu hỏi" in user_rule.lower()
        or "?" in user_rule
    )

    avoid_note = ""
    clean_prev = [str(t).strip() for t in (prev_titles or []) if str(t).strip()]
    if clean_prev:
        avoid_note = f"\n⚠️ CẤM TRÙNG LẶP CẤU TRÚC HOẶC Ý TƯỞNG VỚI TIÊU ĐỀ CŨ: {json.dumps(clean_prev[-6:], ensure_ascii=False)}\n"

    question_hard_rule = (
        "\n- BẮT BUỘC: Cả 3 `candidates` và `best_title` PHẢI là CÂU HỎI khéo léo hướng tới người xem (kết thúc bằng '?'), "
        "3 phương án phải dùng 3 góc hỏi & cách mở đầu hoàn toàn khác nhau — cấm lặp khuôn mẫu máy móc (như spam 'Would you ever...' / 'Bạn có dám...'), cấm viết câu kể hay kết thúc bằng '!'."
        if wants_question
        else ""
    )

    sys_p = (
        "Bạn là Chuyên Gia Viết Hook Caption TikTok / YouTube Shorts Triệu View.\n"
        "NHIỆM VỤ:\n"
        "1) Viết 1 `best_title` NGẮN GỌN, SẮC BÉN (chỉ 8–13 từ, TUYỆT ĐỐI KHÔNG QUÁ 76 KÝ TỰ để hiển thị trọn vẹn không bao giờ bị cắt cụt chữ!). "
        "KHÔNG đánh số 'Đoạn 1 / Part 1', KHÔNG chèn mốc giờ '[00:00]', KHÔNG viết câu dài lê thê kiểu văn viết.\n"
        "2) Chọn đúng 5 `hashtags` (#...) sát ngách nội dung nhất giúp TikTok/Shorts phân phối chuẩn tệp người xem.\n"
        f"NGÔN NGỮ BẮT BUỘC CỦA TITLE: **{target_language}**.\n\n"
        f"QUY TẮC ĐẶT TITLE:\n{user_rule}"
        f"{question_hard_rule}\n"
        f"{avoid_note}"
        "Chỉ trả về DUY NHẤT một JSON object hợp lệ."
    )

    usr_p = (
        f"TIÊU ĐỀ GỐC THAM KHẢO: {source_title}\n"
        f"NGÔN NGỮ ĐẦU RA: {target_language}\n\n"
        f"🔥 MỞ ĐẦU ẤN TƯỢNG (HOOK 3 GIÂY ĐẦU):\n{(hook_context or '')[:700]}\n\n"
        f"🎬 DIỄN BIẾN & ĐIỂM ĐẮT GIÁ NHẤT TOÀN VIDEO:\n{(body_context or '')[:1800]}\n\n"
        "Hãy nháp 3 phương án ngắn gắt (<= 75 ký tự), chọn ĐÚNG 1 câu `best_title` cuốn nhất (không bao giờ lửng câu!) kèm 5 `hashtags`:\n"
        "{\n"
        '  "hook_highlight": "1 câu ngắn tóm tắt điểm giữ chân ngay giây đầu",\n'
        '  "candidates": ["Câu hỏi ngắn 1?", "Câu hỏi ngắn 2?", "Câu hỏi ngắn 3?"],\n'
        '  "best_title": "Câu hỏi xuất sắc nhất đặt cho người xem (8-13 từ, <= 75 ký tự, kết thúc bằng ?)",\n'
        '  "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"]\n'
        "}"
    )

    try:
        res = llm.ask_json(sys_p, usr_p, job_dir=str(job_dir), prefer_tier="low")
        if isinstance(res, dict):
            raw_cand_list = [str(c or "").strip() for c in (res.get("candidates") or []) if str(c or "").strip()]
            raw_best = str(res.get("best_title") or "").strip()
            candidates_raw = [
                clean_generated_title_text(c, ensure_question_mark=wants_question)
                for c in raw_cand_list
            ]
            # If question mode is active and raw_best forgot '?', prefer a candidate that was genuinely written as a question!
            picked = clean_generated_title_text(raw_best, ensure_question_mark=wants_question)
            if wants_question and raw_best and not raw_best.rstrip("\"'“” ").endswith(("?", "？")):
                native_q = [
                    clean_generated_title_text(c, ensure_question_mark=True)
                    for c in raw_cand_list
                    if c.rstrip("\"'“” ").endswith(("?", "？"))
                ]
                native_q = [c for c in native_q if 12 <= len(c) <= 82]
                if native_q:
                    picked = native_q[0]
            # If best_title exceeded 82 chars while a punchier <= 80-char candidate exists, prefer the punchier complete candidate!
            if len(picked) > 82:
                short_cands = [c for c in candidates_raw if 12 <= len(c) <= 80]
                if short_cands:
                    picked = short_cands[0]
            if not picked and candidates_raw:
                picked = candidates_raw[0]
            if len(picked) >= 6:
                tags = normalize_hashtags(
                    res.get("hashtags") or [],
                    fallback_title=f"{picked} {source_title}",
                    target_language=target_language,
                )
                pack = {
                    "title": picked,
                    "hashtags": tags,
                    "tiktok_caption": build_tiktok_caption(picked, tags, target_language=target_language),
                }
                logger.info("🏷️ [Title & Hashtag TikTok] %s", pack["tiktok_caption"])
                _save_sidecar_pack(job_dir, pack)
                return pack
    except Exception as exc:
        logger.warning("⚠️ Đặt Title giật tít riêng gặp lỗi nhẹ (%s), dùng tiêu đề kịch bản sẵn có.", exc)

    fallback_t = clean_generated_title_text(source_title, ensure_question_mark=False) or "Video"
    fb_tags = infer_fallback_hashtags(f"{fallback_t} {hook_context}", target_language=target_language)
    pack = {
        "title": fallback_t,
        "hashtags": fb_tags,
        "tiktok_caption": build_tiktok_caption(fallback_t, fb_tags, target_language=target_language),
    }
    _save_sidecar_pack(job_dir, pack)
    return pack


def _save_sidecar_pack(job_dir: str | Path, pack: dict[str, Any]) -> None:
    try:
        if job_dir:
            p = Path(job_dir)
            if p.is_dir():
                atomic_write_json(p / "publish_pack.json", pack)
    except Exception:
        pass


def load_sidecar_pack(job_dir: str | Path, fallback_title: str = "", target_language: str = "") -> dict[str, Any]:
    """Load `publish_pack.json` written during `generate_clickbait_title`, or synthesize clean hashtags."""
    try:
        if job_dir:
            fp = Path(job_dir) / "publish_pack.json"
            if fp.is_file():
                data = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(data, dict) and str(data.get("title") or "").strip():
                    return data
    except Exception:
        pass
    clean_t = clean_generated_title_text(fallback_title, ensure_question_mark=False) or "Video"
    tags = infer_fallback_hashtags(clean_t, target_language=target_language)
    return {
        "title": clean_t,
        "hashtags": tags,
        "tiktok_caption": build_tiktok_caption(clean_t, tags, target_language=target_language),
    }


def generate_clickbait_title(
    llm: LLMClient,
    job_dir: str | Path,
    source_title: str,
    hook_context: str,
    body_context: str,
    target_language: str,
    title_style: str = "question_hook",
    custom_title_prompt: str = "",
    prev_titles: list[str] | None = None,
) -> str:
    """Backward-compatible entry point: generates BOTH Title + Hashtags sidecar, returns clean `title` string."""
    pack = generate_viral_post_pack(
        llm=llm,
        job_dir=job_dir,
        source_title=source_title,
        hook_context=hook_context,
        body_context=body_context,
        target_language=target_language,
        title_style=title_style,
        custom_title_prompt=custom_title_prompt,
        prev_titles=prev_titles,
    )
    return str(pack.get("title") or "Video")


def save_publish_copy_pack(
    title: str,
    video_out_dir: Path | str,
    job_dir: Path | str = "",
    capcut_draft_path: str = "",
    work_mode: str = "review",
    target_language: str = "",
    hashtags: list[str] | None = None,
    data_dir: Path = DATA_DIR,
    output_root: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Persist `tiktok_caption.txt` inside the video folder + update global 1-click Copy History JSON & TXT."""
    sidecar = load_sidecar_pack(job_dir, fallback_title=title, target_language=target_language)
    clean_t = clean_generated_title_text(title or sidecar.get("title") or "Video", ensure_question_mark=False)
    eff_tags = normalize_hashtags(hashtags or sidecar.get("hashtags") or [], fallback_title=clean_t, target_language=target_language)
    caption = build_tiktok_caption(clean_t, eff_tags, target_language=target_language)

    out_folder = Path(video_out_dir) if video_out_dir else (output_root / format_windows_video_title(clean_t, max_chars=84))
    out_folder.mkdir(parents=True, exist_ok=True)

    cc_name = Path(capcut_draft_path).name if capcut_draft_path else out_folder.name
    cc_export_hint = cc_name[:45].rstrip()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    txt_file = out_folder / "tiktok_caption.txt"
    txt_body = (
        "============================================================\n"
        "📋 COPY DÁN NGAY LÊN TIKTOK / REELS / SHORTS (TITLE + TAG):\n"
        "============================================================\n"
        f"{caption}\n\n"
        "------------------------------------------------------------\n"
        "🎬 CHỈ TIÊU ĐỀ (DÙNG CHO YOUTUBE DÀI):\n"
        f"{clean_t}\n\n"
        "🏷️ BỘ HASHTAG RIÊNG:\n"
        f"{' '.join(eff_tags)}\n\n"
        f"📦 Tên dự án CapCut PC : {cc_name}\n"
        f"💡 Tên file khi xuất từ CapCut ra Videos thường bắt đầu bằng: {cc_export_hint}\n"
        f"🕒 Thời điểm tạo       : {now_str}\n"
    )
    txt_file.write_text(txt_body, encoding="utf-8")

    entry = {
        "created_at": now_str,
        "title": clean_t,
        "hashtags": eff_tags,
        "tiktok_caption": caption,
        "work_mode": work_mode,
        "capcut_name": cc_name,
        "capcut_export_prefix": cc_export_hint,
        "output_dir": str(out_folder),
        "caption_txt_path": str(txt_file),
    }

    hist = load_publish_history(output_root=output_root, data_dir=data_dir)
    # Deduplicate by exact clean_t so re-saving updates in place at the top
    hist = [h for h in hist if str(h.get("title") or "").strip().lower() != clean_t.lower()]
    hist.insert(0, entry)
    hist = hist[:200]
    atomic_write_json(data_dir / PUBLISH_HISTORY_FILENAME, hist)
    _write_master_copy_txt(hist, output_root / MASTER_COPY_TXT_FILENAME)
    return entry


def _write_master_copy_txt(hist: list[dict[str, Any]], master_txt_path: Path) -> None:
    try:
        master_txt_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "=========================================================================",
            "📋 DANH SÁCH COPY NHANH CAPTION TIKTOK & TITLE YOUTUBE (MỚI NHẤT Ở TRÊN)",
            "=========================================================================",
            "",
        ]
        for idx, item in enumerate(hist[:80], start=1):
            lines.append(f"[{idx}] ({item.get('created_at', '')})  Dự án CapCut: {item.get('capcut_name', '')}")
            lines.append(f"👉 Copy TikTok : {item.get('tiktok_caption', '')}")
            lines.append(f"👉 Chỉ Title   : {item.get('title', '')}")
            lines.append("-" * 73)
        master_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass


def load_publish_history(output_root: Path = OUTPUT_DIR, data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Load saved publish history and auto-backfill any existing folders in `output/` (including tonight's videos!)."""
    hist_path = data_dir / PUBLISH_HISTORY_FILENAME
    items: list[dict[str, Any]] = []
    if hist_path.is_file():
        try:
            loaded = json.loads(hist_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                items = [x for x in loaded if isinstance(x, dict) and str(x.get("title") or "").strip()]
        except Exception:
            items = []

    known_dirs = {str(x.get("output_dir") or "").lower() for x in items if x.get("output_dir")}
    known_titles = {str(x.get("title") or "").strip().lower() for x in items}

    # Auto-backfill from existing `output/*` folders sorted oldest -> newest so newest end up right behind live items
    added_any = False
    if output_root.is_dir():
        dirs = sorted(
            [d for d in output_root.iterdir() if d.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        backfilled: list[dict[str, Any]] = []
        for d in dirs[:40]:
            if str(d).lower() in known_dirs:
                continue
            raw_t = d.name
            wmode = "review"
            qa_files = list(d.glob("*_qa.json"))
            if qa_files:
                try:
                    qa = json.loads(qa_files[0].read_text(encoding="utf-8"))
                    if qa.get("work_mode") == "smart_condense" or "selection_plan" in qa:
                        wmode = "condense"
                        sp_t = str((qa.get("selection_plan") or {}).get("title") or "").strip()
                        if sp_t:
                            raw_t = sp_t
                except Exception:
                    pass
            clean_t = clean_generated_title_text(raw_t.replace("_", " "), ensure_question_mark=False)
            if not clean_t or clean_t.lower() in known_titles:
                continue
            known_titles.add(clean_t.lower())
            tags = infer_fallback_hashtags(clean_t)
            caption = build_tiktok_caption(clean_t, tags)
            ts_str = datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            txt_fp = d / "tiktok_caption.txt"
            if not txt_fp.is_file():
                try:
                    txt_fp.write_text(
                        f"📋 COPY DÁN NGAY LÊN TIKTOK / SHORTS:\n{caption}\n\n🎬 CHỈ TITLE:\n{clean_t}\n",
                        encoding="utf-8",
                    )
                except Exception:
                    pass
            backfilled.append({
                "created_at": ts_str,
                "title": clean_t,
                "hashtags": tags,
                "tiktok_caption": caption,
                "work_mode": wmode,
                "capcut_name": d.name,
                "capcut_export_prefix": d.name[:45].rstrip(),
                "output_dir": str(d),
                "caption_txt_path": str(txt_fp),
            })
            added_any = True
        if backfilled:
            items = items + backfilled
            items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
            items = items[:200]
            try:
                atomic_write_json(hist_path, items)
                _write_master_copy_txt(items, output_root / MASTER_COPY_TXT_FILENAME)
            except Exception:
                pass
    elif added_any:
        try:
            atomic_write_json(hist_path, items)
        except Exception:
            pass

    return items
