"""Smart Condenser (`✂️ Thu Gọn Gốc — Giữ Tiếng Gốc, Không Thêm Giọng AI`).

Implements the Carbon + Sol Consensus Architecture:
- Long Continuous Blocks ("Ít nhát cắt — Cấm băm nhỏ"): dynamic `max_segments` ceiling & `min_block_sec`.
- Acoustic/Utterance Boundary Safety: merges speech cues with `< 120ms` gap so cuts NEVER slice syllables.
- Protected Spans & Transitive Dependency Closure: preserves opening context, action/question, and punchline/payoff.
- Exact Branch-and-Bound Solver with capped gap-bridging (`5s..18s` max) & honest post-bridge duration accounting.
- Immutable `SelectionPlan` + Exact Subtitle Time Mapper (`t_new = P_i + (t_src - a_i) / s_i`) supporting
  `original`, `translate`, and `off` subtitle modes.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.config_manager import atomic_write_json
from review_engine.llm_client import LLMClient
from review_engine.story_comprehension_engine import JUNK_KEYWORDS, parse_srt_cues

logger = logging.getLogger("SmartCondenser")

VALID_CHAPTER_ROLES = frozenset({
    "hook_flash",
    "intro_junk",
    "setup",
    "core_scene",
    "climax_scene",
    "resolution",
    "outro_ad",
})
JUNK_ROLES = frozenset({"intro_junk", "outro_ad"})


@dataclass(frozen=True)
class ProtectedSpan:
    start_sec: float
    end_sec: float
    reason: str = ""


@dataclass(frozen=True)
class CandidateWindow:
    start_sec: float
    end_sec: float
    label: str = "full"  # full | medium | tight

    @property
    def duration_sec(self) -> float:
        return round(max(0.0, self.end_sec - self.start_sec), 3)


@dataclass
class MacroChapter:
    chapter_id: int
    source_index: int
    source_id: str
    source_video: str
    start_sec: float
    end_sec: float
    role: str  # intro_junk | setup | core_scene | climax_scene | resolution | outro_ad
    score: float
    summary: str = ""
    protected_spans: list[ProtectedSpan] = field(default_factory=list)
    candidate_windows: list[CandidateWindow] = field(default_factory=list)
    depends_on: list[int] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return round(max(0.0, self.end_sec - self.start_sec), 3)


@dataclass
class SelectedBlock:
    block_index: int
    source_index: int
    source_id: str
    source_video: str
    src_start: float
    src_end: float
    out_start: float
    out_end: float
    speed: float = 1.0
    role: str = "core_scene"
    summary: str = ""
    chapter_ids: list[int] = field(default_factory=list)

    @property
    def src_duration_sec(self) -> float:
        return round(max(0.0, self.src_end - self.src_start), 3)

    @property
    def out_duration_sec(self) -> float:
        return round(max(0.0, self.out_end - self.out_start), 3)


@dataclass
class SelectionPlan:
    mode: str  # single_speech | single_visual | multi_condense
    total_source_dur_sec: float
    keep_percent: float
    target_src_dur_sec: float
    actual_src_dur_sec: float
    final_speed: float
    est_output_dur_sec: float
    max_segments_ceiling: int
    min_block_sec: float
    blocks: list[SelectedBlock] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    title: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_long_block_limits(
    total_src_dur: float,
    target_src_dur: float,
    is_multi_source: bool = False,
    source_count: int = 1,
) -> dict[str, float | int]:
    """Compute Sol's upper-bound segment count, minimum block length, and capped bridge gap."""
    d_src = max(1.0, float(total_src_dur or 1.0))
    t_tgt = max(1.0, min(d_src, float(target_src_dur or d_src * 0.5)))

    if is_multi_source and source_count >= 2:
        return {
            "max_segments": max(1, int(source_count)),
            "min_block_sec": round(min(t_tgt, 4.0), 2),
            "max_bridge_gap_sec": 0.0,
            "l_pref_sec": round(t_tgt / max(1, source_count), 2),
        }

    if d_src <= 90.0:
        return {
            "max_segments": 1,
            "min_block_sec": round(min(t_tgt, max(4.0, t_tgt * 0.65)), 2),
            "max_bridge_gap_sec": 5.0,
            "l_pref_sec": round(t_tgt, 2),
        }

    l_pref = max(45.0, min(180.0, 0.12 * d_src))
    max_segs = min(5, max(1, int(math.floor(t_tgt / l_pref))))
    min_blk = min(t_tgt, max(12.0, min(0.06 * d_src, 0.50 * t_tgt, 90.0)))
    bridge_gap = max(5.0, min(18.0, 0.01 * d_src))
    return {
        "max_segments": int(max_segs),
        "min_block_sec": round(min_blk, 2),
        "max_bridge_gap_sec": round(bridge_gap, 2),
        "l_pref_sec": round(l_pref, 2),
    }


_ABBREV_TAIL_RE = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|st|no|tp|ths|ts|pgs|gs|ks|bs|vs|etc)|v\.v)\.\s*$",
    re.IGNORECASE,
)
_SENT_TERMINAL_CHARS = frozenset({".", "!", "?", "…", "。", "！", "？"})
_CLOSING_WRAPPERS = "\"'”’)]}»"


def _ends_complete_sentence(text: str) -> bool:
    """Return True if normalized text ends with a real sentence terminal (handling closing quotes & abbreviations)."""
    norm = unicodedata.normalize("NFC", str(text or "")).strip()
    if not norm:
        return False
    stripped = norm.rstrip(_CLOSING_WRAPPERS).rstrip()
    if not stripped:
        return False
    if _ABBREV_TAIL_RE.search(stripped):
        return False
    if stripped[-1] in _SENT_TERMINAL_CHARS:
        # Single-letter initial like "A." is not a sentence end
        if stripped[-1] == "." and re.search(r"(?:^|\s)[A-Za-zÀ-ỹ]\.$", stripped):
            return False
        return True
    return False


def _is_short_interjection_or_opener(text: str) -> bool:
    """Detect tiny standalone cues (<= 10 chars, <= 2 words) such as 'Ơ,', 'À,', 'Khoan,', 'Không.', 'Đúng!'."""
    norm = unicodedata.normalize("NFC", str(text or "")).strip()
    core = re.sub(r"[\s,.!?…\"'”’()\[\]\-–—]+", " ", norm).strip()
    if not core:
        return False
    words = core.split()
    return len(core) <= 10 and len(words) <= 2


def _has_trailing_transition_clause(text: str) -> bool:
    """Detect cues where a short 1-4 word transition opener ('By Tuesday,', 'At school,', 'Next morning,') dangles after a sentence."""
    norm = unicodedata.normalize("NFC", str(text or "")).strip()
    if not norm:
        return False
    if not _ends_complete_sentence(norm):
        return True
    # Check if there is an unfinished clause after the last sentence terminal (handled above), or comma-terminated short opener
    parts = re.split(r"[.!?…]+[\"'”’)]*\s+", norm)
    if len(parts) >= 2:
        tail = parts[-1].strip()
        if tail and not _ends_complete_sentence(tail) and len(tail.split()) <= 5:
            return True
    return False


def _is_dangling_opener(text: str) -> bool:
    """Detect unpunctuated/comma-terminated turn-opening fillers ('Ơ,', 'Ờ,', 'À,', 'Ủa,') that must NOT dangle at a cut tail."""
    if not _is_short_interjection_or_opener(text):
        return False
    return not _ends_complete_sentence(text)


def build_utterance_atoms(
    cues: list[dict[str, Any]],
    duration_sec: float,
    min_cut_gap_sec: float = 0.12,
    source_id: str = "V1",
) -> list[dict[str, Any]]:
    """Merge speech cues into safe Utterance Atoms while preserving unpadded `member_cues` & sentence boundaries.

    Universal M1 rules:
    - Never fuses a new turn-opener/sentence across a completed sentence boundary unless timestamps overlap (< 40ms).
    - Keeps short standalone replies/openers ('Không.', 'Đúng!', 'Ơ,') clean instead of gluing them onto the tail of a prior sentence.
    """
    dur = max(0.5, float(duration_sec or 0.5))
    if not cues:
        return []

    cleaned: list[dict[str, Any]] = []
    for c in sorted(cues, key=lambda x: (float(x.get("start") or 0.0), float(x.get("end") or 0.0))):
        try:
            s = float(c.get("start") or 0.0)
            e = float(c.get("end") or s)
            if not (math.isfinite(s) and math.isfinite(e)):
                continue
            s = max(0.0, min(dur, s))
            e = max(s, min(dur, e))
        except Exception:
            continue
        txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(c.get("text") or "")).strip())
        if not txt or e <= s + 0.02:
            continue
        cleaned.append({
            "start": round(s, 3),
            "end": round(e, 3),
            "text": txt,
            "source_id": str(c.get("source_id") or source_id or "V1"),
        })

    if not cleaned:
        return []

    first_cue = dict(cleaned[0])
    atoms: list[dict[str, Any]] = [{
        **first_cue,
        "member_cues": [{"start": first_cue["start"], "end": first_cue["end"], "text": first_cue["text"]}],
    }]

    for nxt in cleaned[1:]:
        prev = atoms[-1]
        same_src = (nxt["source_id"] == prev["source_id"])
        gap = nxt["start"] - prev["end"]  # measured strictly on unpadded cue timestamps
        prev_span = prev["end"] - prev["start"]
        ends_sent = _ends_complete_sentence(prev["text"])
        nxt_is_short = _is_short_interjection_or_opener(nxt["text"])
        prev_is_dangling = _is_dangling_opener(prev["text"])

        should_merge = False
        if same_src:
            if ends_sent:
                # Completed sentence: ONLY merge true rolling-ASR overlap (< 40ms) when nxt is NOT a new short opener/reply
                if gap < 0.04 and not nxt_is_short and prev_span < 12.0:
                    should_merge = True
            elif prev_is_dangling:
                # Standalone short opener ('Ơ,') without terminal punctuation: never absorb if pause >= 0.30s or nxt is another standalone reply
                if 0.0 <= gap < min_cut_gap_sec and not _ends_complete_sentence(nxt["text"]):
                    should_merge = True
            elif nxt_is_short and gap >= 0.04:
                # Keep short interjection/reply separate so AI can include/exclude it cleanly
                should_merge = False
            elif gap < min_cut_gap_sec or (gap < 0.30 and prev_span < 16.0):
                should_merge = True

        if should_merge:
            prev["end"] = round(max(prev["end"], nxt["end"]), 3)
            if nxt["text"].lower() not in prev["text"].lower():
                prev["text"] = f"{prev['text']} {nxt['text']}".strip()
            prev["member_cues"].append({"start": nxt["start"], "end": nxt["end"], "text": nxt["text"]})
        else:
            if same_src and prev["end"] > nxt["start"]:
                # Resolve slight unmerged cue overlap cleanly at midpoint without collapsing cues
                mid_t = round((max(prev["start"] + 0.04, nxt["start"]) + prev["end"]) * 0.5, 3)
                prev["end"] = max(prev["start"] + 0.04, min(prev["end"], mid_t))
            atoms.append({
                **dict(nxt),
                "member_cues": [{"start": nxt["start"], "end": nxt["end"], "text": nxt["text"]}],
            })

    # Attach safe cut_in / cut_out margins strictly inside adjacent inter-atom gaps (NEVER encroaching words!)
    n = len(atoms)
    for i, a in enumerate(atoms):
        prev_end = atoms[i - 1]["end"] if (i > 0 and atoms[i - 1]["source_id"] == a["source_id"]) else 0.0
        next_start = atoms[i + 1]["start"] if (i + 1 < n and atoms[i + 1]["source_id"] == a["source_id"]) else dur
        gap_before = max(0.0, a["start"] - prev_end)
        gap_after = max(0.0, next_start - a["end"])
        pad_in = min(0.22, gap_before * 0.45) if i > 0 else min(0.25, gap_before)
        pad_out = min(0.28, gap_after * 0.45) if i + 1 < n else min(0.30, gap_after)
        a["safe_in"] = round(max(prev_end, a["start"] - pad_in), 3)
        a["safe_out"] = round(min(next_start, a["end"] + pad_out), 3)
        a["atom_id"] = f"u_{i + 1:04d}"
    return atoms


def _fmt_mmss(sec: float) -> str:
    s = max(0.0, float(sec or 0.0))
    mm = int(s // 60)
    ss = s - mm * 60
    return f"{mm:02d}:{ss:04.1f}"


def build_editorial_timeline_atoms(
    utterance_atoms: list[dict[str, Any]],
    shots: list[dict[str, Any]],
    duration_sec: float,
    heatmap: list[dict[str, Any]] | None = None,
    source_id: str = "V1",
    min_visual_span_sec: float = 1.8,
) -> list[dict[str, Any]]:
    """Build a unified chronological Atom Timeline (`a_0001..a_NNNN`) covering BOTH speech turns and non-speech visual spans.

    Universal M1 + M3 + M5 design:
    - Preserves `member_cues` (unpadded original cue timings) and `source_id` on every speech atom.
    - Never glues a new turn opener ('Ơ,', 'À,', 'Khoan,') or standalone reply ('Không.', 'Đúng!') onto a finished sentence.
    - Emits non-speech visual/action intervals `>= 1.8s` (lowered from 2.5s so quick sports goals, physical state-change actions,
      and silent reactions are selectable atoms alongside OP/ED/eyecatches).
    """
    dur = max(1.0, float(duration_sec or 1.0))
    hm = heatmap or []
    v_min = max(1.2, float(min_visual_span_sec or 1.8))

    def _hm_peak(s0: float, s1: float) -> float:
        if not hm or s1 <= s0:
            return 0.0
        vals = [
            float(m.get("score") or 0.0)
            for m in hm
            if min(s1, float(m.get("end") or 0.0)) > max(s0, float(m.get("start") or 0.0))
        ]
        return max(vals) if vals else 0.0

    shot_intervals = sorted(
        [
            (max(0.0, float(sh.get("start") or 0.0)), min(dur, float(sh.get("end") or 0.0)))
            for sh in (shots or [])
            if isinstance(sh, dict) and float(sh.get("end") or 0.0) > float(sh.get("start") or 0.0) + 0.1
        ],
        key=lambda x: x[0],
    )

    def _count_shots_in(s0: float, s1: float) -> int:
        return sum(1 for a, b in shot_intervals if min(s1, b) - max(s0, a) > 0.25)

    # Group micro-utterances into clean conversational sentence turns (~3s–10s) while respecting sentence & turn-opener boundaries
    grouped_speech: list[dict[str, Any]] = []
    for ua in utterance_atoms:
        ua_copy = copy.deepcopy(ua)
        ua_copy.setdefault("source_id", source_id)
        ua_copy.setdefault("member_cues", [{"start": ua_copy["start"], "end": ua_copy["end"], "text": ua_copy["text"]}])
        if not grouped_speech:
            grouped_speech.append(ua_copy)
            continue
        prev = grouped_speech[-1]
        same_src = (ua_copy.get("source_id") == prev.get("source_id"))
        gap = ua_copy["start"] - prev["end"]  # strictly unpadded gap!
        prev_dur = prev["end"] - prev["start"]
        merged_span = ua_copy["end"] - prev["start"]
        prev_ends_sent = _ends_complete_sentence(prev["text"])
        ua_is_short = _is_short_interjection_or_opener(ua_copy["text"])
        prev_is_short = _is_short_interjection_or_opener(prev["text"])

        can_group = (
            same_src
            and 0.0 <= gap < 0.65
            and merged_span <= 10.0
            and len(prev["text"]) + len(ua_copy["text"]) <= 175
        )
        if can_group:
            # 1) Never append a standalone short opener/reply ('Ơ,', 'Không.') onto the tail of a preceding clause/sentence!
            if ua_is_short:
                can_group = False
            # 2) Never bridge across a completed sentence of meaningful length or pause (preserves clean cut points without exploding sports exclamations)
            elif prev_ends_sent and (prev_dur >= 1.15 or len(prev["text"]) >= 16 or gap >= 0.18):
                can_group = False
            # 3) If prev itself was a standalone short reply ('Không.', 'Đúng!') or had >= 0.35s pause, keep it selectable on its own
            elif prev_is_short and (prev_ends_sent or gap >= 0.35):
                can_group = False

        if can_group:
            prev["end"] = ua_copy["end"]
            prev["safe_out"] = ua_copy["safe_out"]
            prev["text"] = f"{prev['text']} {ua_copy['text']}".strip()
            prev["member_cues"].extend(ua_copy["member_cues"])
        else:
            grouped_speech.append(ua_copy)

    raw_items: list[dict[str, Any]] = []

    def _emit_visual_span(v_s: float, v_e: float, raw_span_hint: float | None = None) -> None:
        span = v_e - v_s
        eff_span = raw_span_hint if raw_span_hint is not None else span
        if span < 1.1 or eff_span < v_min:
            return
        # On pure visual videos (or long >45s non-speech stretches), subdivide along scene cuts every ~18-35s
        if not grouped_speech or span > 45.0:
            cuts_inside = [
                b for a, b in shot_intervals
                if v_s + 8.0 <= b <= v_e - 8.0
            ]
            cur = v_s
            target_step = 18.0 if not grouped_speech else 35.0
            for c_pt in cuts_inside:
                if c_pt - cur >= target_step:
                    n_sh = max(1, _count_shots_in(cur, c_pt))
                    raw_items.append({
                        "kind": "visual",
                        "source_id": source_id,
                        "start": round(cur, 3),
                        "end": round(c_pt, 3),
                        "safe_in": round(cur, 3),
                        "safe_out": round(c_pt, 3),
                        "n_shots": n_sh,
                        "member_cues": [],
                        "text": f"[HÌNH ẢNH / NHẠC KHÔNG LỜI — {c_pt - cur:.1f}s, {n_sh} cảnh]",
                    })
                    cur = c_pt
            if v_e - cur >= v_min:
                n_sh = max(1, _count_shots_in(cur, v_e))
                raw_items.append({
                    "kind": "visual",
                    "source_id": source_id,
                    "start": round(cur, 3),
                    "end": round(v_e, 3),
                    "safe_in": round(cur, 3),
                    "safe_out": round(v_e, 3),
                    "n_shots": n_sh,
                    "member_cues": [],
                    "text": f"[HÌNH ẢNH / NHẠC KHÔNG LỜI — {v_e - cur:.1f}s, {n_sh} cảnh]",
                })
        else:
            n_sh = max(1, _count_shots_in(v_s, v_e))
            raw_items.append({
                "kind": "visual",
                "source_id": source_id,
                "start": round(v_s, 3),
                "end": round(v_e, 3),
                "safe_in": round(v_s, 3),
                "safe_out": round(v_e, 3),
                "n_shots": n_sh,
                "member_cues": [],
                "text": f"[KHOẢNG KHÔNG THOẠI / HÀNH ĐỘNG / CHUYỂN CẢNH — {span:.1f}s, {n_sh} cảnh]",
            })

    if not grouped_speech:
        _emit_visual_span(0.0, dur)
    else:
        if grouped_speech[0]["safe_in"] >= v_min:
            _emit_visual_span(0.0, grouped_speech[0]["safe_in"])
        for idx, sp in enumerate(grouped_speech):
            raw_items.append({
                "kind": "speech",
                "source_id": sp.get("source_id", source_id),
                "start": sp["start"],
                "end": sp["end"],
                "safe_in": sp["safe_in"],
                "safe_out": sp["safe_out"],
                "n_shots": max(1, _count_shots_in(sp["start"], sp["end"])),
                "member_cues": sp.get("member_cues") or [],
                "text": sp["text"],
            })
            if idx + 1 < len(grouped_speech):
                g_s = sp["safe_out"]
                g_e = grouped_speech[idx + 1]["safe_in"]
                raw_silence = grouped_speech[idx + 1]["start"] - sp["end"]
                if raw_silence >= v_min and g_e - g_s >= 1.1:
                    _emit_visual_span(g_s, g_e, raw_span_hint=raw_silence)
        if dur - grouped_speech[-1]["end"] >= v_min and dur - grouped_speech[-1]["safe_out"] >= 1.1:
            _emit_visual_span(grouped_speech[-1]["safe_out"], dur, raw_span_hint=(dur - grouped_speech[-1]["end"]))

    timeline_atoms: list[dict[str, Any]] = []
    for i, it in enumerate(raw_items, start=1):
        aid = f"a_{i:04d}"
        hm_sc = _hm_peak(it["start"], it["end"])
        timeline_atoms.append({
            "atom_id": aid,
            "index": i,
            "kind": it["kind"],
            "source_id": it.get("source_id", source_id),
            "start": it["start"],
            "end": it["end"],
            "safe_in": it["safe_in"],
            "safe_out": it["safe_out"],
            "n_shots": it.get("n_shots", 1),
            "member_cues": it.get("member_cues") or [],
            "text": it["text"],
            "heatmap": round(hm_sc, 2),
        })
    return timeline_atoms


def _parse_atom_index(val: Any, id_to_idx: dict[str, int], max_idx: int) -> int | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        k = int(val)
        return k if 1 <= k <= max_idx else None
    s = str(val).strip().lower()
    if s in id_to_idx:
        return id_to_idx[s]
    m = re.search(r"(\d+)", s)
    if m:
        k = int(m.group(1))
        if 1 <= k <= max_idx:
            return k
    return None


CONDENSE_VARIANT_STRATEGIES: list[dict[str, str]] = [
    {
        "key": "flash_forward_hook",
        "name": "Đảo Ngược Pha Đỉnh (Flash-Forward Hook)",
        "rule": (
            "Bản #1 (KHÁC BIỆT NGAY TỪ GIÂY ĐẦU — FLASH-FORWARD): Đưa ĐÚNG 1 đoạn ngắn đắt giá/kịch tính nhất ở giữa hoặc gần cuối (khoảng 7–14 giây, đặt role='hook_flash') "
            "lên làm đoạn ĐẦU TIÊN để khóa chân người xem & khác hẳn 99% tool cắt xuôi ngoài kia, sau đó mới quay lại cắt gọn mạch giải thích từ đầu đến kết cục!"
        ),
    },
    {
        "key": "conflict_reaction_cut",
        "name": "Góc Sự Cố, Căng Thẳng & Phản Ứng",
        "rule": (
            "Bản #2 (XOÁY VÀO SỰ CỐ & PHẢN ỨNG): Bỏ sạch đoạn mở bài êm ả; "
            "nhảy thẳng vào pha gặp trục trặc, thử thách, biểu cảm bất ngờ, câu thoại căng thẳng/hài hước nhất mà bản trước lướt qua."
        ),
    },
    {
        "key": "detail_discovery_cut",
        "name": "Góc Chi Tiết Ẩn & Bước Ngoặt Kỹ Thuật",
        "rule": (
            "Bản #3 (KHAI THÁC CHI TIẾT MỚI ÍT TRÙNG): Ưu tiên chọn các đoạn hội thoại, thao tác tinh tế, hậu trường hoặc manh mối/bước ngoặt "
            "CHƯA XUẤT HIỆN ở các bản trước (giảm tối đa trùng lặp thời gian với các bản cũ nhưng vẫn đủ mạch hiểu & kết quả)."
        ),
    },
    {
        "key": "fast_contrast_cut",
        "name": "Nhịp Nhanh Đối Lập Trước–Sau",
        "rule": (
            "Bản #4 (ĐỐI LẬP TRƯỚC–SAU NHỊP NHANH): Mở thẳng bằng sự tương phản mạnh giữa trạng thái ban đầu và biến cố lớn nhất, "
            "cắt nhịp sắc gọn tập trung vào các bước chuyển trạng thái quyết định thay vì giữ các đoạn đệm dài."
        ),
    },
    {
        "key": "chronological_story",
        "name": "Mạch Chuẩn Mở–Thân–Kết",
        "rule": (
            "Bản #5 (Mạch xuôi thời gian cô đọng): Vào gọn vấn đề chính → đẩy dần diễn biến & cao trào → khép trọn vẹn bằng kết quả/cú lật cuối."
        ),
    },
]


def _get_condense_variant_strategy(run_index: int) -> dict[str, str]:
    idx = max(0, int(run_index or 1) - 1) % len(CONDENSE_VARIANT_STRATEGIES)
    return CONDENSE_VARIANT_STRATEGIES[idx]


def _build_condense_variant_prompt_block(
    run_index: int,
    variant_history: list[dict[str, Any]] | None,
) -> tuple[dict[str, str], str]:
    strat = _get_condense_variant_strategy(run_index)
    hist = [h for h in (variant_history or []) if isinstance(h, dict)]
    if int(run_index or 1) <= 1 and not hist:
        block = (
            f"\n🎬 KIỂU KỊCH BẢN MỞ ĐẦU ĐỘC BẢN (KHÁC HẲN TOOL CẮT XUÔI THÔNG THƯỜNG): **{strat['name']}**\n"
            f"  → {strat['rule']}\n"
        )
        return strat, block
    prev_lines: list[str] = []
    for h in hist[-4:]:
        r_idx = h.get("run_index", "?")
        st_name = h.get("edit_strategy") or h.get("angle") or ""
        hk = h.get("hook_range") or ""
        kr = h.get("kept_ranges") or []
        kr_str = ", ".join(str(x) for x in kr[:8]) if isinstance(kr, list) else str(kr)
        prev_lines.append(f"  - Bản #{r_idx} ({st_name}): Mở đầu={hk} | Các đoạn đã cắt=[{kr_str}]")
    hist_txt = "\n".join(prev_lines) if prev_lines else "  (Đã có bản dựng trước — bắt buộc đổi hoàn toàn góc cắt!)"
    block = (
        f"\n🎭 CHẾ ĐỘ ĐA BIẾN THỂ CHỐNG TRÙNG LẶP — ĐÂY LÀ PHIÊN BẢN #{run_index} TỪ CÙNG 1 VIDEO GỐC!\n"
        f"• KIỂU KỊCH BẢN BẮT BUỘC CHO BẢN #{run_index}: **{strat['name']}**\n"
        f"  → {strat['rule']}\n"
        f"• CÁC BẢN TRƯỚC ĐÃ DỰNG (CẤM LẶP LẠI CÙNG ĐOẠN MỞ ĐẦU & TRÁNH CẮT Y HỆT):\n{hist_txt}\n"
        "• YÊU CẦU CHỐNG GẬY TRÙNG LẶP: Bắt buộc chọn điểm mở đầu (`segments[0]`) KHÁC HẲN bản trước và ưu tiên khai thác các mảng diễn biến chưa dùng nhiều để người xem thấy đây là một kịch bản dựng hoàn toàn mới!\n"
    )
    return strat, block


def _atoms_safe_to_heal_micro_gap(omitted_atoms: list[dict[str, Any]]) -> bool:
    """Return True if a short (<8s) omitted gap between two kept story segments is pure narrative tissue (no ads/signoff/stumble)."""
    if not omitted_atoms:
        return True
    for a in omitted_atoms:
        txt = str(a.get("text") or "").strip()
        if not txt:
            continue
        if _YOUTUBE_SIGNOFF_OUTRO_RE.search(txt) or _NEXT_EP_PREVIEW_RE.search(txt):
            return False
        if _DISPOSABLE_FILLER_RE.match(txt):
            return False
        low = txt.lower()
        if any(jk in low for jk in JUNK_KEYWORDS):
            return False
    return True


def resolve_ai_atom_segments(
    raw_segments: list[dict[str, Any]],
    timeline_atoms: list[dict[str, Any]],
    duration_sec: float,
    target_src_budget: float | None = None,
    max_adjacent_breath_gap_sec: float = 2.5,
    min_meaningful_cut_gap_sec: float = 8.0,
) -> list[dict[str, Any]]:
    """Deterministically resolve AI-chosen `{start_atom, end_atom}` segments to exact safe timestamps.

    Universal M2 + M5 invariants:
    - NO arbitrary `max_segments`, `min_block_sec`, or `max_block_sec` handcuffs.
    - NEVER restores ANY atom (`speech` or `visual`) that the AI Director intentionally skipped
      (zero `< 0.35s` loophole — protects Podcast/Vlog verbal stumble & cough removals 100%!).
    - Only bridges pure inter-atom breath/music pauses (`0 < gap <= 2.5s`) when `start_idx == prev.end_idx + 1`
      (zero omitted atoms in between), same `source_id`, and within duration budget!
    """
    if not timeline_atoms or not raw_segments:
        return []
    n_atoms = len(timeline_atoms)
    id_to_idx = {a["atom_id"].lower(): a["index"] for a in timeline_atoms}
    dur = max(1.0, float(duration_sec or 1.0))

    parsed: list[dict[str, Any]] = []
    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        s_idx = _parse_atom_index(item.get("start_atom") or item.get("from_atom"), id_to_idx, n_atoms)
        e_idx = _parse_atom_index(item.get("end_atom") or item.get("to_atom"), id_to_idx, n_atoms)

        # Graceful fallback if LLM emitted raw start/end timestamps instead of atom IDs
        if s_idx is None and item.get("start") is not None:
            try:
                ts = float(item["start"])
                if math.isfinite(ts):
                    s_idx = min(timeline_atoms, key=lambda a: abs(a["safe_in"] - ts))["index"]
            except Exception:
                pass
        if e_idx is None and item.get("end") is not None:
            try:
                te = float(item["end"])
                if math.isfinite(te):
                    e_idx = min(timeline_atoms, key=lambda a: abs(a["safe_out"] - te))["index"]
            except Exception:
                pass

        if s_idx is None or e_idx is None:
            continue
        if e_idx < s_idx:
            s_idx, e_idx = e_idx, s_idx

        # Trim trailing dangling opener atom ('Ơ,', 'À,') if AI accidentally stopped right on a turn-opener before a cut!
        while e_idx > s_idx and timeline_atoms[e_idx - 1].get("kind") == "speech" and _is_dangling_opener(timeline_atoms[e_idx - 1].get("text", "")):
            e_idx -= 1

        a_start = timeline_atoms[s_idx - 1]
        a_end = timeline_atoms[e_idx - 1]
        src_id = str(a_start.get("source_id") or "V1")
        src_s = max(0.0, min(dur, float(a_start["safe_in"])))
        src_e = max(src_s + 0.3, min(dur, float(a_end["safe_out"])))
        if src_e - src_s < 0.8:
            continue

        role = str(item.get("role") or "core_scene").strip().lower()
        if role not in VALID_CHAPTER_ROLES or role in JUNK_ROLES:
            role = "core_scene"
        summary = str(item.get("summary") or item.get("reason") or "").strip()

        parsed.append({
            "source_id": src_id,
            "start_idx": s_idx,
            "end_idx": e_idx,
            "src_start": round(src_s, 3),
            "src_end": round(src_e, 3),
            "role": role,
            "summary": summary,
        })

    if not parsed:
        return []

    parsed.sort(key=lambda x: (x["source_id"], x["src_start"], x["src_end"]))

    raw_kept_total = sum(max(0.0, p["src_end"] - p["src_start"]) for p in parsed)
    budget_ceiling = (float(target_src_budget) * 1.10) if (target_src_budget and target_src_budget > 0) else float("inf")
    added_breath_total = 0.0

    resolved: list[dict[str, Any]] = []
    for seg in parsed:
        if not resolved:
            resolved.append(seg)
            continue
        prev = resolved[-1]
        same_src = (seg["source_id"] == prev["source_id"])
        gap = seg["src_start"] - prev["src_end"]
        zero_omitted_atoms = same_src and (seg["start_idx"] <= prev["end_idx"] + 1)
        omitted_slice = (
            timeline_atoms[prev["end_idx"] : max(prev["end_idx"], seg["start_idx"] - 1)]
            if (same_src and seg["start_idx"] > prev["end_idx"] + 1)
            else []
        )
        can_heal_micro_hole = (
            same_src
            and 0.02 < gap < float(min_meaningful_cut_gap_sec or 12.0)
            and prev.get("role") != "hook_flash"
            and seg.get("role") != "hook_flash"
            and _atoms_safe_to_heal_micro_gap(omitted_slice)
        )
        within_budget = (raw_kept_total + added_breath_total + max(0.0, gap)) <= budget_ceiling

        if same_src and (
            gap <= 0.02
            or ((zero_omitted_atoms and gap <= max_adjacent_breath_gap_sec or can_heal_micro_hole) and within_budget)
        ):
            if gap > 0.02:
                added_breath_total += gap
            if seg["end_idx"] > prev["end_idx"]:
                prev["end_idx"] = seg["end_idx"]
                prev["src_end"] = max(prev["src_end"], seg["src_end"])
            if seg["role"] in ("climax_scene", "resolution", "setup") and prev["role"] == "core_scene":
                prev["role"] = seg["role"]
            if seg["summary"] and seg["summary"] not in prev["summary"]:
                prev["summary"] = f"{prev['summary']} | {seg['summary']}".strip(" |")
        else:
            if same_src and seg["src_start"] < prev["src_end"]:
                # Trim start to non-overlapping atom boundary
                while seg["start_idx"] <= seg["end_idx"] and timeline_atoms[seg["start_idx"] - 1]["safe_in"] < prev["src_end"] - 0.02:
                    seg["start_idx"] += 1
                if seg["start_idx"] > seg["end_idx"]:
                    continue
                seg["src_start"] = round(max(prev["src_end"], timeline_atoms[seg["start_idx"] - 1]["safe_in"]), 3)
                if seg["src_end"] - seg["src_start"] < 1.0:
                    continue
            resolved.append(seg)

    return resolved


_NEXT_EP_PREVIEW_RE = re.compile(
    r"(?:tập\s+tiếp\s+theo|giới\s+thiệu\s+tập\s+sau|hẹn\s+gặp\s+lại\s+ở\s+tập|next\s+episode|next\s+time\s+on|次回予告)",
    re.IGNORECASE,
)

_YOUTUBE_SIGNOFF_OUTRO_RE = re.compile(
    r"(?:\bthanks\s+(?:so\s+much\s+)?for\s+watching\b"
    r"|\bthank\s+you\s+(?:guys\s+|all\s+|so\s+much\s+)?for\s+watching\b"
    r"|\bsee\s+you\s+(?:guys\s+|all\s+)?in\s+the\s+next\s+(?:video|one|episode)\b"
    r"|\bdon'?t\s+forget\s+to\s+(?:like|subscribe)\b"
    r"|\b(?:hit|smash)\s+(?:that\s+|the\s+)?(?:like|subscribe)\s+button\b"
    r"|cảm\s+ơn\s+(?:các\s+bạn|mọi\s+người|anh\s+em)\s+đã\s+(?:xem|theo\s+dõi)"
    r"|hẹn\s+gặp\s+lại\s+(?:các\s+bạn|mọi\s+người)?\s*(?:ở|trong)?\s*video\s+(?:sau|tiếp\s+theo|kế\s+tiếp)"
    r"|nhớ\s+(?:bấm|ấn|nhấn)?\s*đăng\s+ký\s+kênh)",
    re.IGNORECASE,
)

_PROTECTED_PLOT_CLUE_RE = re.compile(
    r"(?:\b(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\s*(?:giờ|phút|tiếng|ngày|triệu|tỷ|đô|usd)\b"
    r"|hôm\s+qua|hôm\s+nay|ngày\s+mai|ngoại\s+phạm|bằng\s+chứng|vân\s+tay|dấu\s+dân\s+tay|hung\s+thủ|hôn\s+thủ"
    r"|thủ\s+phạm|nạn\s+nhân|hiện\s+trường|kế\s+hoạch|âm\s+mưu|tai\s+nạn|nhân\s+chứng|hộp\s+quẹt|hợp\s+huyệt"
    r"|dây\s+thừng|găng\s+tay|răng\s+giả|cây\s+bút|kết\s+luận|tức\s+là|nói\s+tóm\s+lại|chứng\s+tỏ|nguyên\s+nhân"
    r"|từ\s+bỏ|thú\s+nhận|sự\s+thật|because|evidence|alibi|fingerprint|culprit|victim|witness|therefore)",
    re.IGNORECASE,
)

_DISPOSABLE_FILLER_RE = re.compile(
    r"^(?:hả|ơ|ờ|ủa|á|à|ừ|ừm|dạ|vâng|alo|sao\s+cơ|cái\s+gì|thiệt\s+hả|thật\s+sao|không\s+lẽ|khoan\s+đã"
    r"|chờ\s+chút|bình\s+tĩnh|lẹ\s+lên|đi\s+thôi|được\s+hả|vậy\s+hả|đúng\s+rồi|đúng\s+vậy|không\s+thể\s+nào"
    r"|xin\s+lỗi|cảm\s+ơn|trời\s+ơi|chết\s+tiệt|wait|what|really|hold\s+on|oh\s+my\s+god|no\s+way)[\s,!.?…]*$",
    re.IGNORECASE,
)

_COMMON_VN_CAP_WORDS = frozenset({
    "anh", "em", "cô", "chú", "bác", "ông", "bà", "tôi", "mình", "chúng", "tụi", "mấy", "người",
    "nhưng", "vậy", "nếu", "khi", "trong", "ngoài", "trên", "dưới", "theo", "tại", "bởi", "còn",
    "không", "đúng", "phải", "chắc", "hình", "có", "là", "đã", "đang", "sẽ", "rồi", "thì", "mà",
})


def _cue_semantic_keep_cost(text: str) -> float:
    """Estimate semantic cost of skipping a single short cue inside an overlong block (lower = safer to skip)."""
    norm = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(text or "")).strip())
    if not norm:
        return 0.0
    words = norm.split()
    n_words = len(words)
    cost = min(14.0, n_words * 0.65)

    if _DISPOSABLE_FILLER_RE.match(norm) or (_is_short_interjection_or_opener(norm) and not re.search(r"\d", norm)):
        cost -= 8.0
    elif n_words <= 7 and norm.endswith(("?", "!", "…")) and not re.search(r"\d", norm):
        cost -= 3.0

    if re.search(r"\d", norm):
        cost += 36.0
    if _PROTECTED_PLOT_CLUE_RE.search(norm):
        cost += 32.0

    # Detect internal capitalized proper nouns (excluding first word of sentence)
    for w in words[1:]:
        clean_w = re.sub(r"^[^\wÀ-ỹ]+|[^\wÀ-ỹ]+$", "", w)
        if len(clean_w) >= 2 and clean_w[0].isupper() and clean_w.lower() not in _COMMON_VN_CAP_WORDS:
            cost += 14.0
            break

    return max(0.2, round(cost, 2))


def _strip_youtube_signoff_cues(
    resolved_segments: list[dict[str, Any]],
    timeline_atoms: list[dict[str, Any]],
    duration_sec: float,
) -> list[dict[str, Any]]:
    """Snip out leaked YouTube sign-off/subscribe lines ('Thanks for watching, see you in the next video') in the tail 35%."""
    if not resolved_segments or not timeline_atoms or duration_sec < 45.0:
        return resolved_segments

    signoff_zone = float(duration_sec) * 0.65
    cleaned: list[dict[str, Any]] = []

    for seg in resolved_segments:
        if float(seg["src_end"]) < signoff_zone:
            cleaned.append(seg)
            continue

        s_idx = max(1, int(seg.get("start_idx", 1)))
        e_idx = min(len(timeline_atoms), int(seg.get("end_idx", s_idx)))
        seg_atoms = [
            a for a in timeline_atoms[s_idx - 1 : e_idx]
            if a.get("source_id", "V1") == seg.get("source_id", "V1")
        ]
        if not seg_atoms:
            cleaned.append(seg)
            continue

        # Check if any atom inside `seg` contains a channel sign-off phrase
        bad_atom_indices = {
            int(a["index"])
            for a in seg_atoms
            if float(a["start"]) >= signoff_zone and _YOUTUBE_SIGNOFF_OUTRO_RE.search(str(a.get("text") or ""))
        }
        if not bad_atom_indices:
            cleaned.append(seg)
            continue

        # Split `seg` cleanly around the sign-off atom(s), keeping valid story/action before & after!
        cur_run: list[dict[str, Any]] = []

        def _flush_run(run_atoms: list[dict[str, Any]]) -> None:
            if not run_atoms:
                return
            r_s = round(max(float(seg["src_start"]), float(run_atoms[0].get("safe_in", run_atoms[0]["start"]))), 3)
            r_e = round(min(float(seg["src_end"]), float(run_atoms[-1].get("safe_out", run_atoms[-1]["end"]))), 3)
            if r_e - r_s >= 2.2:
                ns = copy.deepcopy(seg)
                ns["src_start"] = r_s
                ns["src_end"] = r_e
                ns["start_idx"] = int(run_atoms[0]["index"])
                ns["end_idx"] = int(run_atoms[-1]["index"])
                cleaned.append(ns)

        for a in seg_atoms:
            if int(a["index"]) in bad_atom_indices:
                logger.info(
                    "🛡️ [Outro Sign-Off Guard] Đã cắt bỏ câu chào tạm biệt/Subscribe bị lọt lúc %.1fs: '%s'",
                    float(a["start"]),
                    str(a.get("text") or "")[:75],
                )
                _flush_run(cur_run)
                cur_run = []
            else:
                cur_run.append(a)
        _flush_run(cur_run)

    return cleaned or resolved_segments


def _audit_local_density_hotspots(
    resolved_segs: list[dict[str, Any]],
    duration_sec: float,
    window_sec: float = 120.0,
    max_density: float = 0.58,
) -> list[tuple[float, float, float]]:
    """General-purpose ReuseAuditor: find any source window >= `window_sec` where kept density exceeds `max_density`.

    Works universally across all video genres (restoration, storm, anime, vlog, documentary) without any
    hardcoded genre rules or rigid 3-part splits. Returns merged hotspot ranges `[(start, end, density), ...]`.
    """
    dur = float(duration_sec or 0.0)
    if dur < max(window_sec * 2.2, 260.0) or not resolved_segs:
        return []

    ivs = sorted(
        [(float(s["src_start"]), float(s["src_end"])) for s in resolved_segs if float(s["src_end"]) > float(s["src_start"])]
    )
    if not ivs:
        return []

    raw_hot: list[tuple[float, float, float]] = []
    step = 30.0
    t = 0.0
    while t + window_sec <= dur + 1.0:
        w0 = t
        w1 = min(dur, t + window_sec)
        w_len = w1 - w0
        if w_len < window_sec * 0.85:
            break
        kept = 0.0
        for s0, s1 in ivs:
            if s1 <= w0:
                continue
            if s0 >= w1:
                break
            kept += min(w1, s1) - max(w0, s0)
        dens = kept / w_len
        if dens > max_density:
            raw_hot.append((w0, w1, dens))
        t += step

    if not raw_hot:
        return []

    # Merge overlapping hotspot windows into clean contiguous spans
    merged: list[list[float]] = []
    for w0, w1, dens in raw_hot:
        if merged and w0 <= merged[-1][1] + 5.0:
            merged[-1][1] = max(merged[-1][1], w1)
            merged[-1][2] = max(merged[-1][2], dens)
        else:
            merged.append([w0, w1, dens])

    out: list[tuple[float, float, float]] = []
    for h0, h1, _ in merged:
        kept_span = sum(max(0.0, min(h1, s1) - max(h0, s0)) for s0, s1 in ivs)
        out.append((round(h0, 1), round(h1, 1), round(kept_span / max(1.0, h1 - h0), 3)))
    return out


def trim_tail_episode_preview(
    resolved_segments: list[dict[str, Any]],
    timeline_atoms: list[dict[str, Any]],
    duration_sec: float,
    shot_catalog: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Strip leaked YouTube sign-offs AND Next-Episode Preview scenes (`次回予告` / `Tập tiếp theo`) at the tail."""
    if not resolved_segments or not timeline_atoms:
        return resolved_segments

    resolved_segments = _strip_youtube_signoff_cues(resolved_segments, timeline_atoms, duration_sec)
    if duration_sec < 180.0:
        return resolved_segments

    dur = float(duration_sec)
    tail_zone_start = dur * 0.82
    out_segs = copy.deepcopy(resolved_segments)

    # 1) Drop any segment whose own text explicitly announces next-episode preview in the tail zone
    while out_segs:
        last = out_segs[-1]
        if float(last["src_start"]) < tail_zone_start:
            break
        seg_atoms = timeline_atoms[max(0, last["start_idx"] - 1) : min(len(timeline_atoms), last["end_idx"])]
        joined = " ".join(str(a.get("text") or "") for a in seg_atoms)
        if _NEXT_EP_PREVIEW_RE.search(joined) and (float(last["src_end"]) - float(last["src_start"])) <= 45.0:
            out_segs.pop()
        else:
            break

    if not out_segs:
        return resolved_segments

    # 2) Find earliest explicit preview marker atom in the tail zone (`>= 82%` of video)
    preview_marker_start: float | None = None
    for a in timeline_atoms:
        if float(a["start"]) >= tail_zone_start and _NEXT_EP_PREVIEW_RE.search(str(a.get("text") or "")):
            preview_marker_start = float(a["start"])
            break

    last = out_segs[-1]
    if float(last["src_end"]) < tail_zone_start:
        return out_segs

    # Gather main-story vocabulary from the first 82% of the episode
    main_vocab: set[str] = set()
    for a in timeline_atoms:
        if float(a["end"]) <= tail_zone_start and a.get("kind") == "speech":
            for tok in re.findall(r"[A-Za-zÀ-ỹ0-9]{3,}", str(a.get("text") or "")):
                main_vocab.add(tok.lower())

    last_atoms = [
        a for a in timeline_atoms[max(0, last["start_idx"] - 1) : min(len(timeline_atoms), last["end_idx"])]
        if a.get("source_id", "V1") == last.get("source_id", "V1")
    ]
    if not last_atoms:
        return out_segs

    # Flatten member cues inside `last`
    cues_in_last: list[dict[str, Any]] = []
    for a in last_atoms:
        if a.get("kind") == "speech":
            if _NEXT_EP_PREVIEW_RE.search(str(a.get("text") or "")):
                preview_marker_start = min(preview_marker_start or dur, float(a["start"]))
                continue
            mc = a.get("member_cues") or [{"start": a["start"], "end": a["end"], "text": a["text"]}]
            for c in mc:
                if not _NEXT_EP_PREVIEW_RE.search(str(c.get("text") or "")):
                    cues_in_last.append({
                        "start": float(c["start"]),
                        "end": float(c["end"]),
                        "text": str(c.get("text") or ""),
                        "atom_index": int(a["index"]),
                    })

    if not cues_in_last:
        return out_segs

    # Clamp hard before explicit preview_marker_start if `last` bled past it
    if preview_marker_start is not None and float(last["src_end"]) > preview_marker_start - 0.1:
        kept_before = [c for c in cues_in_last if c["end"] <= preview_marker_start - 0.1]
        if kept_before:
            last["src_end"] = round(min(preview_marker_start - 0.15, kept_before[-1]["end"] + 0.35), 3)
            last["end_idx"] = kept_before[-1]["atom_index"]
            cues_in_last = kept_before

    # Check if a pre-marker cold preview scene (10s–30s right before `preview_marker_start`) leaked onto the end of `last`!
    if preview_marker_start is not None and (preview_marker_start - float(last["src_end"])) <= 8.0 and len(cues_in_last) >= 2:
        shot_cuts = sorted(
            float(s.get("end") or 0.0)
            for s in ((shot_catalog or {}).get("shots") or [])
            if isinstance(s, dict)
        )
        best_trim_end: float | None = None
        best_trim_atom_idx: int | None = None
        # Scan EARLIEST-FIRST within the final 30s so we cut right where the preview scene BEGINS (not mid-preview!)
        for split_k in range(1, len(cues_in_last)):
            prev_c = cues_in_last[split_k - 1]
            tail_cues = cues_in_last[split_k:]
            tail_span = float(last["src_end"]) - tail_cues[0]["start"]
            if tail_span > 30.0:
                continue
            if tail_span < 4.5:
                break
            pause_gap = tail_cues[0]["start"] - prev_c["end"]
            if pause_gap < 0.85:
                continue
            # Check for novel capitalized/alphanumeric entities in `tail_cues` absent from `main_vocab`
            tail_txt = " ".join(c["text"] for c in tail_cues)
            novel_entities = [
                tok for tok in re.findall(r"\b(?:[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9]{2,}|[A-Za-z]*\d+[A-Za-z0-9]*)\b", tail_txt)
                if tok.lower() not in main_vocab and tok.lower() not in _COMMON_VN_CAP_WORDS
            ]
            if len(novel_entities) >= 2:
                # Snap cleanly to a shot cut inside `[prev_c.end, tail_cues[0].start]` if available!
                cand_cuts = [sc for sc in shot_cuts if prev_c["end"] + 0.1 <= sc <= tail_cues[0]["start"] + 0.05]
                best_trim_end = round(cand_cuts[-1] if cand_cuts else min(tail_cues[0]["start"] - 0.12, prev_c["end"] + 0.55), 3)
                best_trim_atom_idx = prev_c["atom_index"]
                logger.info(
                    "🛡️ [Preview Sentinel] Đã cắt bỏ %.1fs cảnh giới thiệu tập sau lọt cuối tập (phát hiện thực thể lạ %s trước mốc Preview).",
                    float(last["src_end"]) - best_trim_end,
                    novel_entities[:3],
                )
                break

        if best_trim_end is not None and best_trim_end > float(last["src_start"]) + 3.0:
            last["src_end"] = best_trim_end
            if best_trim_atom_idx is not None:
                last["end_idx"] = max(int(last["start_idx"]), best_trim_atom_idx)

    return out_segs


def enforce_anti_strike_breathing_gaps(
    resolved_segments: list[dict[str, Any]],
    timeline_atoms: list[dict[str, Any]],
    duration_sec: float,
    shot_catalog: dict[str, Any] | None = None,
    target_chunk_src_sec: float = 19.0,
    max_chunk_src_sec: float = 20.0,
    min_skip_gap_sec: float = 2.8,
    max_skip_gap_sec: float = 4.5,
    min_subblock_src_sec: float = 11.0,
    run_index: int = 1,
) -> list[dict[str, Any]]:
    """Enforce max ~20s source segments by splitting cleanly on COMPLETE SENTENCE boundaries or SHOT CUTS.

    Never relies solely on >=3s silence (which caused 60-95s unbroken vlog chunks!):
    1. If a clean non-speech gap (`>= min_skip_gap_sec`) exists inside `[cur_s + 12s .. cur_s + 20s]`, use it.
    2. Otherwise, split strictly on a COMPLETE SENTENCE atom boundary (`safe_out`) nearest `cur_s + 18s`
       (skipping 1 short filler/transition sentence `~2.0s–5.0s` when safe, or cleanly starting at the next
       complete sentence `safe_in` — NEVER slicing mid-word or mid-sentence!).
    3. On visual-only stretches without speech atoms, snap to the nearest `shot_cut` around `cur_s + 18s`.
    """
    if not resolved_segments or not timeline_atoms:
        return resolved_segments

    # Cadence Phase Shift per run_index so re-rendering the same video NEVER lands on identical cut timestamps,
    # while keeping every chunk substantial (~16–19.8s source, NEVER dropping to choppy 8–11s fragments!).
    _cadence_profiles = (
        (19.0, 20.0, 3.2),  # Run #1
        (17.2, 19.2, 3.5),  # Run #2
        (18.2, 19.8, 2.9),  # Run #3
        (16.5, 18.8, 3.8),  # Run #4
        (18.6, 20.0, 3.3),  # Run #5
    )
    r_idx = max(1, int(run_index or 1))
    if r_idx > 1:
        prof_tgt, prof_max, target_skip_sec = _cadence_profiles[(r_idx - 1) % len(_cadence_profiles)]
        target_chunk_src_sec = min(float(target_chunk_src_sec), prof_tgt)
        max_chunk_src_sec = min(float(max_chunk_src_sec), prof_max)
    else:
        target_skip_sec = 3.2

    dur = max(1.0, float(duration_sec or 1.0))
    guard_sec = 0.15
    min_raw_silence = min_skip_gap_sec + 2.0 * guard_sec  # e.g. 2.8 + 0.30 = 3.10s of pure non-speech needed

    shot_cuts = sorted(
        {
            round(float(s.get(k) or 0.0), 3)
            for s in ((shot_catalog or {}).get("shots") or [])
            if isinstance(s, dict)
            for k in ("start", "end")
            if 0.1 < float(s.get(k) or 0.0) < dur - 0.1
        }
    )

    result: list[dict[str, Any]] = []

    for seg in resolved_segments:
        seg_s = float(seg["src_start"])
        seg_e = float(seg["src_end"])
        if seg_e - seg_s <= max_chunk_src_sec:
            result.append(copy.deepcopy(seg))
            continue

        src_id = str(seg.get("source_id") or "V1")
        s_idx = max(1, int(seg.get("start_idx") or 1))
        e_idx = min(len(timeline_atoms), max(s_idx, int(seg.get("end_idx") or len(timeline_atoms))))

        # Merge overlapping/adjacent spoken cues inside `[seg_s, seg_e]` into protected speech intervals
        raw_speech_ivs: list[tuple[float, float, int]] = []
        for a in timeline_atoms[s_idx - 1 : e_idx]:
            if str(a.get("source_id") or "V1") != src_id or a.get("kind") != "speech":
                continue
            mcs = a.get("member_cues") or [{"start": a["start"], "end": a["end"], "text": a["text"]}]
            for mc in mcs:
                cs = max(seg_s, float(mc.get("start") or a["start"]))
                ce = min(seg_e, float(mc.get("end") or a["end"]))
                txt = str(mc.get("text") or "").strip()
                if ce > cs + 0.03 and txt:
                    raw_speech_ivs.append((round(cs, 3), round(ce, 3), int(a["index"])))

        raw_speech_ivs.sort(key=lambda x: (x[0], x[1]))
        speech_ivs: list[list[Any]] = []
        for cs, ce, a_i in raw_speech_ivs:
            if speech_ivs and cs <= speech_ivs[-1][1] + 0.05:
                speech_ivs[-1][1] = max(speech_ivs[-1][1], ce)
                speech_ivs[-1][2] = max(speech_ivs[-1][2], a_i)
            else:
                speech_ivs.append([cs, ce, a_i])

        # Build all pure non-speech intervals `[ns_s, ns_e]` inside `[seg_s, seg_e]` (with guard around speech!)
        non_speech_spans: list[tuple[float, float, int, int]] = []  # (safe_ns_s, safe_ns_e, prev_atom_idx, next_atom_idx)
        if not speech_ivs:
            non_speech_spans.append((seg_s, seg_e, s_idx, e_idx))
        else:
            if speech_ivs[0][0] - seg_s >= min_raw_silence - guard_sec:
                ns_e0 = round(speech_ivs[0][0] - guard_sec, 3)
                if ns_e0 - seg_s >= min_skip_gap_sec:
                    non_speech_spans.append((seg_s, ns_e0, s_idx, int(speech_ivs[0][2])))
            for k in range(len(speech_ivs) - 1):
                raw_g0 = float(speech_ivs[k][1])
                raw_g1 = float(speech_ivs[k + 1][0])
                if raw_g1 - raw_g0 >= min_raw_silence:
                    ns_0 = round(raw_g0 + guard_sec, 3)
                    ns_1 = round(raw_g1 - guard_sec, 3)
                    if ns_1 - ns_0 >= min_skip_gap_sec:
                        non_speech_spans.append((ns_0, ns_1, int(speech_ivs[k][2]), int(speech_ivs[k + 1][2])))
            if seg_e - float(speech_ivs[-1][1]) >= min_raw_silence - guard_sec:
                ns_s_end = round(float(speech_ivs[-1][1]) + guard_sec, 3)
                if seg_e - ns_s_end >= min_skip_gap_sec:
                    non_speech_spans.append((ns_s_end, seg_e, int(speech_ivs[-1][2]), e_idx))

        cur_s = seg_s
        cur_atom_s = s_idx

        while seg_e - cur_s > max_chunk_src_sec:
            # Find the first usable non-speech span starting at `>= cur_s + 12.0s` (or overlapping `cur_s + 16..20s`)
            chosen_cut: tuple[float, float, int, int] | None = None
            for ns_s, ns_e, a_left, a_right in non_speech_spans:
                if ns_s > cur_s + max_chunk_src_sec:
                    break
                if ns_e <= cur_s + min_subblock_src_sec:
                    continue
                # Case A: Non-speech / visual stretch -> split SEAMLESSLY (cut_in == cut_out) at a real camera shot cut!
                # NEVER punch artificial 3.2s visual holes in the middle of a kept action/restoration scene!
                rem_span = seg_e - cur_s
                min_lead = min_subblock_src_sec if rem_span <= 26.0 else 15.0
                earliest_out = max(cur_s + min_lead, ns_s)
                latest_out = min(ns_e, seg_e - min_subblock_src_sec, cur_s + max_chunk_src_sec)
                if earliest_out <= latest_out:
                    target_here = (rem_span * 0.5) if rem_span <= 26.0 else target_chunk_src_sec
                    ideal_out = min(latest_out, max(earliest_out, cur_s + target_here))
                    cand_shots = [sc for sc in shot_cuts if earliest_out <= sc <= latest_out]
                    cut_pt = round(min(cand_shots, key=lambda t: abs(t - ideal_out)) if cand_shots else ideal_out, 3)
                    if (cut_pt - cur_s) >= min_subblock_src_sec * 0.8 and (seg_e - cut_pt) >= min_subblock_src_sec * 0.8:
                        chosen_cut = (cut_pt, cut_pt, a_left, a_right)
                        break

            if chosen_cut is None:
                # Continuous speech or giant merged atom (e.g. 53s-66s atom containing 30+ member_cues):
                # Drill straight into individual `member_cues` inside `[cur_s, seg_e]` so we ALWAYS cut cleanly
                # on a real phrase/sentence boundary <= max_chunk_src_sec (NEVER leaving 50s-90s blobs!).
                rem_span = seg_e - cur_s
                ideal_t = cur_s + (rem_span * 0.5 if rem_span <= 26.0 else target_chunk_src_sec)

                # Flatten all atomic cues inside this segment's timeline_atoms
                flat_cues: list[dict[str, Any]] = []
                for a in timeline_atoms[max(0, cur_atom_s - 1) : e_idx]:
                    if str(a.get("source_id") or "V1") != src_id:
                        continue
                    a_idx = int(a["index"])
                    mcs = a.get("member_cues") or [{"start": a["safe_in"], "end": a["safe_out"], "text": a.get("text", "")}]
                    for mc in mcs:
                        cs = max(cur_s, float(mc.get("start") if mc.get("start") is not None else a["safe_in"]))
                        ce = min(seg_e, float(mc.get("end") if mc.get("end") is not None else a["safe_out"]))
                        if ce > cs + 0.05:
                            flat_cues.append({
                                "start": round(cs, 3),
                                "end": round(ce, 3),
                                "text": str(mc.get("text") or "").strip(),
                                "atom_idx": a_idx,
                            })
                flat_cues.sort(key=lambda c: (c["start"], c["end"]))

                # Candidate cut-out points at the end of a cue within [cur_s + min_subblock .. seg_e - min_subblock]
                valid_outs = [
                    (i, c) for i, c in enumerate(flat_cues)
                    if c["end"] > cur_s + min_subblock_src_sec
                    and c["end"] < seg_e - min_subblock_src_sec * 0.65
                ]
                in_win = [(i, c) for i, c in valid_outs if c["end"] <= cur_s + max_chunk_src_sec + 1.5]
                cand_pool = in_win if in_win else valid_outs

                if cand_pool:
                    def _nearest_shot_dist(t_sec: float) -> tuple[float, float | None]:
                        if not shot_cuts:
                            return 999.0, None
                        best_sc = min(shot_cuts, key=lambda sc: abs(sc - t_sec))
                        return abs(best_sc - t_sec), best_sc

                    # Score every sentence-end boundary by:
                    # 1) Golden intersection: ends sentence/pause AND lands right in a real scene-cut zone (<= 0.65s from shot_cut)
                    # 2) Clean sentence ending (. ? !) or natural breath pause (>= 0.12s)
                    # 3) Closeness to ideal_t (~18s)
                    def _score_cut_out(ic: tuple[int, dict[str, Any]]) -> tuple[int, float]:
                        idx_c, c_obj = ic
                        t_end = float(c_obj["end"])
                        txt_c = str(c_obj.get("text") or "")
                        is_sent = _ends_complete_sentence(txt_c) and not _has_trailing_transition_clause(txt_c)
                        has_dangling = _has_trailing_transition_clause(txt_c)
                        gap_nxt = (flat_cues[idx_c + 1]["start"] - t_end) if (idx_c + 1 < len(flat_cues)) else 0.5
                        has_pause = gap_nxt >= 0.12
                        d_sc, _ = _nearest_shot_dist(t_end)
                        near_shot = d_sc <= 0.65
                        if is_sent and near_shot:
                            tier = 0  # Hạng 1: Vừa kết trọn câu (. ? !) VỪA đúng vùng chuyển cảnh!
                        elif is_sent:
                            tier = 1  # Hạng 2: Kết trọn câu (. ? !), không dính cụm mở câu sau
                        elif not has_dangling and near_shot and has_pause:
                            tier = 2
                        elif not has_dangling and has_pause:
                            tier = 3
                        else:
                            tier = 5  # Phạt nặng các cue kết lửng bằng dấu phẩy ('By Tuesday,', 'At school,')
                        penalty = 25.0 if has_dangling else 0.0
                        return (tier, abs(t_end - ideal_t) + min(d_sc, 2.0) * 0.6 + penalty)

                    left_i, left_c = min(cand_pool, key=_score_cut_out)
                    raw_left_end = float(left_c["end"])
                    nxt_start_lim = float(flat_cues[left_i + 1]["start"]) if (left_i + 1 < len(flat_cues)) else seg_e
                    left_idx = left_c["atom_idx"]

                    next_cues = [
                        c for c in flat_cues[left_i + 1 :]
                        if c["start"] >= raw_left_end - 0.05
                        and c["start"] <= seg_e - min_subblock_src_sec * 0.65
                    ]
                    if next_cues:
                        right_c = next_cues[0]
                        raw_right_start = max(raw_left_end, float(right_c["start"]))
                        breath_span = raw_right_start - raw_left_end
                        # Seamless Mid-Breath Split: keep 100% of natural breath (cut_out == cut_in at shot_cut or breath midpoint)
                        # so zero words & zero breath pauses are lost while still splitting into <=20s variable-speed clips!
                        if 0.0 <= breath_span <= 2.5:
                            d_sc_b, sc_b = _nearest_shot_dist(0.5 * (raw_left_end + raw_right_start))
                            if sc_b is not None and (raw_left_end - 0.02) <= sc_b <= (raw_right_start + 0.02):
                                seam_t = round(sc_b, 3)
                            else:
                                seam_t = round(0.5 * (raw_left_end + raw_right_start), 3)
                            cut_out = seam_t
                            cut_in = seam_t
                        else:
                            cut_out = round(raw_left_end, 3)
                            cut_in = round(raw_right_start, 3)
                        right_idx = right_c["atom_idx"]
                        if cut_out > cur_s + 3.0 and seg_e - cut_in >= 3.0:
                            chosen_cut = (cut_out, cut_in, left_idx, right_idx)

                # Visual-only fallback: snap directly to nearest shot_cut around ideal_t
                if chosen_cut is None:
                    sc_pool = [
                        sc for sc in shot_cuts
                        if cur_s + min_subblock_src_sec <= sc <= min(cur_s + max_chunk_src_sec, seg_e - min_subblock_src_sec)
                    ]
                    if sc_pool:
                        cut_out = round(min(sc_pool, key=lambda t: abs(t - ideal_t)), 3)
                        cut_in = cut_out  # Seamless split at shot_cut — never punch artificial visual holes!
                        chosen_cut = (cut_out, cut_in, cur_atom_s, cur_atom_s)

            if chosen_cut is None:
                break

            cut_out, cut_in, left_a_end, right_a_start = chosen_cut
            sub_seg = copy.deepcopy(seg)
            sub_seg["src_start"] = round(cur_s, 3)
            sub_seg["src_end"] = round(cut_out, 3)
            sub_seg["start_idx"] = cur_atom_s
            sub_seg["end_idx"] = max(cur_atom_s, left_a_end)
            result.append(sub_seg)

            cur_s = round(cut_in, 3)
            cur_atom_s = min(e_idx, max(cur_atom_s, right_a_start))

        if seg_e - cur_s >= 1.2:
            tail_seg = copy.deepcopy(seg)
            tail_seg["src_start"] = round(cur_s, 3)
            tail_seg["src_end"] = round(seg_e, 3)
            tail_seg["start_idx"] = cur_atom_s
            tail_seg["end_idx"] = e_idx
            result.append(tail_seg)

    return result


def apply_safe_final_tail_pad(
    resolved_segments: list[dict[str, Any]],
    timeline_atoms: list[dict[str, Any]],
    duration_sec: float,
    final_speed: float = 1.0,
    target_out_tail_sec: float = 0.45,
    target_src_budget: float | None = None,
) -> list[dict[str, Any]]:
    """Give the final kept segment ~0.45s of natural output breath (`0.45 * speed` in source domain) without bleeding into unkept atoms/ED."""
    if not resolved_segments or not timeline_atoms:
        return resolved_segments
    dur = max(1.0, float(duration_sec or 1.0))
    r = max(0.5, min(2.0, float(final_speed or 1.0)))
    req_src_pad = round(max(0.20, float(target_out_tail_sec or 0.45)) * r, 3)

    out_segs = copy.deepcopy(resolved_segments)
    last = out_segs[-1]
    e_idx = int(last.get("end_idx") or len(timeline_atoms))
    last_atom = timeline_atoms[min(len(timeline_atoms), max(1, e_idx)) - 1]
    speech_end = float(last_atom.get("end") or last["src_end"])

    # Hard ceiling: start of the very next unkept atom (minus 50ms safety) or source duration
    hard_cap = dur
    if e_idx < len(timeline_atoms):
        nxt_atom = timeline_atoms[e_idx]
        if nxt_atom.get("source_id", "V1") == last.get("source_id", "V1"):
            hard_cap = min(dur, max(speech_end, float(nxt_atom["start"]) - 0.05))

    desired_end = min(hard_cap, max(float(last["src_end"]), speech_end + req_src_pad))
    extra = desired_end - float(last["src_end"])
    if extra > 0.01:
        if target_src_budget and target_src_budget > 0:
            cur_tot = sum(max(0.0, s["src_end"] - s["src_start"]) for s in out_segs)
            if cur_tot + extra > target_src_budget * 1.12:
                extra = max(0.0, target_src_budget * 1.12 - cur_tot)
                desired_end = float(last["src_end"]) + extra
        last["src_end"] = round(min(dur, desired_end), 3)
    return out_segs


def enforce_subtitle_invariants(
    cues: list[dict[str, Any]],
    total_out_dur_sec: float | None = None,
    epsilon_sec: float = 0.02,
) -> list[dict[str, Any]]:
    """Enforce `0 <= start < end <= total_out_dur` and non-overlapping single-stream timestamps without creating <=0ms cues."""
    if not cues:
        return []
    max_t = float(total_out_dur_sec) if (total_out_dur_sec is not None and total_out_dur_sec > 0.2) else None
    eps = max(0.0, float(epsilon_sec or 0.0))

    normed: list[dict[str, Any]] = []
    for c in cues:
        txt = re.sub(r"\s+", " ", str(c.get("text") or "")).strip()
        if not txt:
            continue
        try:
            s = float(c.get("start") or 0.0)
            e = float(c.get("end") or (s + 0.3))
            if not (math.isfinite(s) and math.isfinite(e)):
                continue
        except Exception:
            continue
        s = max(0.0, s)
        if max_t is not None:
            if s >= max_t - 0.05:
                continue
            e = min(max_t, e)
        e = max(s + 0.14, e)
        if max_t is not None and e > max_t:
            e = max_t
            if e - s < 0.08:
                continue
        item = dict(c)
        item["start"] = round(s, 3)
        item["end"] = round(e, 3)
        item["text"] = txt
        normed.append(item)

    if not normed:
        return []

    normed.sort(key=lambda x: (x["start"], x["end"]))
    clean: list[dict[str, Any]] = [normed[0]]
    for cur in normed[1:]:
        prev = clean[-1]
        allowed_prev_end = round(cur["start"] - eps, 3)
        if prev["end"] > allowed_prev_end:
            if allowed_prev_end >= prev["start"] + 0.14:
                prev["end"] = allowed_prev_end
                clean.append(cur)
            else:
                # Near-simultaneous start where clamping would crush prev below 140ms -> merge text safely!
                if cur["text"].lower() not in prev["text"].lower():
                    prev["text"] = f"{prev['text']} {cur['text']}".strip()
                prev["end"] = round(max(prev["end"], cur["end"]), 3)
        else:
            clean.append(cur)
    return clean


def merge_readable_subtitle_cues(
    cues: list[dict[str, Any]],
    max_chars: int = 64,
    max_dur_sec: float = 4.2,
    max_gap_sec: float = 0.35,
    total_out_dur_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Merge tiny 0.17s ASR word fragments into smooth, readable subtitle phrases within each cut block."""
    if not cues:
        return []
    merged: list[dict[str, Any]] = []

    for c in cues:
        txt = re.sub(r"\s+", " ", str(c.get("text") or "")).strip()
        if not txt:
            continue
        s = round(float(c.get("start") or 0.0), 3)
        e = round(max(s + 0.18, float(c.get("end") or (s + 0.5))), 3)
        b_idx = c.get("block_index")

        if merged:
            prev = merged[-1]
            same_blk = (prev.get("block_index") == b_idx)
            gap = s - prev["end"]
            comb_dur = e - prev["start"]
            comb_txt = f"{prev['text']} {txt}".strip()
            prev_dur = prev["end"] - prev["start"]
            prev_ended_sentence = _ends_complete_sentence(prev["text"]) and prev_dur >= 0.85 and len(prev["text"]) >= 14

            if (
                same_blk
                and gap <= max_gap_sec
                and comb_dur <= max_dur_sec
                and len(comb_txt) <= max_chars
                and not prev_ended_sentence
            ):
                prev["end"] = max(prev["end"], e)
                prev["text"] = comb_txt
                continue

        merged.append({
            "start": s,
            "end": e,
            "text": txt,
            "block_index": b_idx,
        })

    # Ensure ultra-short flash cues (< 0.60s) get gentle readable tail up to next cue start
    for i, item in enumerate(merged):
        dur_i = item["end"] - item["start"]
        if dur_i < 0.60:
            nxt_s = merged[i + 1]["start"] - 0.03 if (i + 1 < len(merged) and merged[i + 1].get("block_index") == item.get("block_index")) else item["end"] + 0.35
            if nxt_s > item["end"]:
                item["end"] = round(min(item["start"] + 0.65, nxt_s), 3)

    return enforce_subtitle_invariants(merged, total_out_dur_sec=total_out_dur_sec, epsilon_sec=0.02)


def snap_interval_to_safe_boundaries(
    raw_start: float,
    raw_end: float,
    atoms: list[dict[str, Any]],
    shot_cuts: list[float],
    duration_sec: float,
) -> tuple[float, float]:
    """Snap [raw_start, raw_end] outward to safe utterance boundaries (if speech) or scene cuts (if visual)."""
    dur = max(0.5, float(duration_sec or 0.5))
    s = max(0.0, min(dur, float(raw_start)))
    e = max(s + 0.4, min(dur, float(raw_end)))

    if atoms:
        # Include any utterance atom meaningfully overlapped by [s, e] so no sentence is sliced in half!
        overlapping = [
            a for a in atoms
            if min(e, a["end"]) - max(s, a["start"]) > min(0.20, (a["end"] - a["start"]) * 0.25)
        ]
        if overlapping:
            s = min(s, overlapping[0]["safe_in"])
            e = max(e, overlapping[-1]["safe_out"])
        return round(max(0.0, s), 3), round(min(dur, max(s + 0.5, e)), 3)

    if shot_cuts:
        cuts = sorted({0.0, dur, *[max(0.0, min(dur, float(c))) for c in shot_cuts]})
        near_s = min(cuts, key=lambda c: abs(c - s))
        near_e = min(cuts, key=lambda c: abs(c - e))
        if abs(near_s - s) <= 1.2:
            s = near_s
        if abs(near_e - e) <= 1.2 and near_e > s + 0.8:
            e = near_e
    return round(max(0.0, s), 3), round(min(dur, max(s + 0.5, e)), 3)


def generate_chapter_trim_windows(
    start_sec: float,
    end_sec: float,
    protected_spans: list[ProtectedSpan],
    atoms: list[dict[str, Any]],
    shot_cuts: list[float],
    duration_sec: float,
    min_block_sec: float,
) -> list[CandidateWindow]:
    """Pre-generate up to 3 valid candidate windows (`full`, `medium`, `tight`) covering all `protected_spans`."""
    f_s, f_e = snap_interval_to_safe_boundaries(start_sec, end_sec, atoms, shot_cuts, duration_sec)
    full_win = CandidateWindow(f_s, f_e, "full")
    windows: list[CandidateWindow] = [full_win]

    if full_win.duration_sec <= max(min_block_sec * 1.15, 18.0):
        return windows

    if protected_spans:
        p_s = max(f_s, min(sp.start_sec for sp in protected_spans))
        p_e = min(f_e, max(sp.end_sec for sp in protected_spans))
    else:
        # Default core protects middle 65% (context lead-in + core + reaction tail)
        span = f_e - f_s
        p_s = f_s + span * 0.15
        p_e = f_e - span * 0.12

    if p_e - p_s < min_block_sec:
        need_pad = (min_block_sec - (p_e - p_s)) * 0.5
        p_s = max(f_s, p_s - need_pad)
        p_e = min(f_e, p_e + need_pad)
        if p_e - p_s < min_block_sec:
            p_s = max(f_s, min(p_s, f_e - min_block_sec))
            p_e = min(f_e, max(p_e, p_s + min_block_sec))

    t_s, t_e = snap_interval_to_safe_boundaries(p_s, p_e, atoms, shot_cuts, duration_sec)
    t_s = max(f_s, t_s)
    t_e = min(f_e, max(t_s + 0.8, t_e))

    m_s, m_e = snap_interval_to_safe_boundaries(
        (f_s + t_s) * 0.5,
        (f_e + t_e) * 0.5,
        atoms,
        shot_cuts,
        duration_sec,
    )
    m_s = max(f_s, min(t_s, m_s))
    m_e = min(f_e, max(t_e, m_e))

    for cand in (CandidateWindow(m_s, m_e, "medium"), CandidateWindow(t_s, t_e, "tight")):
        if cand.duration_sec >= min(min_block_sec * 0.9, full_win.duration_sec) and all(
            abs(cand.duration_sec - w.duration_sec) >= 2.5 for w in windows
        ):
            windows.append(cand)
    return windows


def _compute_dependency_closure(
    chapters: list[MacroChapter],
    max_dep_dur_sec: float | None = None,
) -> dict[int, set[int]]:
    """Compute cycle-safe transitive dependency closure, capping runaway linear chains so endings stay feasible."""
    valid_map = {ch.chapter_id: ch for ch in chapters if ch.role not in JUNK_ROLES}
    min_win_by_id = {
        cid: min((w.duration_sec for w in ch.candidate_windows), default=ch.duration_sec)
        for cid, ch in valid_map.items()
    }
    closure: dict[int, set[int]] = {}
    for cid, ch in valid_map.items():
        visited: set[int] = set()
        stack = [d for d in ch.depends_on if d in valid_map and d != cid]
        while stack:
            cur = stack.pop()
            if cur in visited or cur == cid:
                continue
            visited.add(cur)
            for nxt in valid_map[cur].depends_on:
                if nxt in valid_map and nxt not in visited and nxt != cid:
                    stack.append(nxt)

        if max_dep_dur_sec is not None and visited:
            chain_dur = min_win_by_id[cid] + sum(min_win_by_id[d] for d in visited)
            if len(visited) > 2 or chain_dur > max_dep_dur_sec:
                # Prevent runaway k -> k-1 -> ... -> 1 LLM chains from starving later acts:
                # keep at most earliest setup anchor + highest-scoring direct dependency within budget.
                kept_deps: list[int] = []
                setup_deps = sorted(
                    [d for d in visited if valid_map[d].role == "setup" or valid_map[d].start_sec < ch.start_sec * 0.35],
                    key=lambda d: valid_map[d].start_sec,
                )
                if setup_deps:
                    kept_deps.append(setup_deps[0])
                direct_candidates = sorted(
                    [d for d in ch.depends_on if d in valid_map and d != cid and d not in kept_deps],
                    key=lambda d: valid_map[d].score,
                    reverse=True,
                )
                for dc in direct_candidates:
                    if len(kept_deps) >= 2:
                        break
                    kept_deps.append(dc)
                pruned: set[int] = set()
                used_d = min_win_by_id[cid]
                for d in kept_deps:
                    if used_d + min_win_by_id[d] <= max_dep_dur_sec:
                        pruned.add(d)
                        used_d += min_win_by_id[d]
                visited = pruned

        closure[cid] = visited
    return closure


def solve_long_block_plan(
    chapters: list[MacroChapter],
    total_src_dur: float,
    keep_percent: float,
    final_speed: float = 1.0,
    is_multi_source: bool = False,
    source_count: int = 1,
    title: str = "",
    mode_label: str = "single_speech",
) -> SelectionPlan:
    """Exact Branch-and-Bound solver enforcing long continuous blocks, dependency closure, and capped bridging."""
    d_src = max(1.0, float(total_src_dur or 1.0))
    pct = max(5.0, min(95.0, float(keep_percent or 50.0)))
    spd = max(0.5, min(2.0, float(final_speed or 1.0)))

    # Desired output duration = D_src * (pct / 100); pre-speed source footage needed = min(0.96*D_src, desired_out * spd)
    desired_out_sec = d_src * (pct / 100.0)
    target_src_sec = min(d_src * 0.96, desired_out_sec * spd)

    limits = compute_long_block_limits(
        total_src_dur=d_src,
        target_src_dur=target_src_sec,
        is_multi_source=is_multi_source,
        source_count=source_count,
    )
    max_segs = int(limits["max_segments"])
    min_blk = float(limits["min_block_sec"])
    bridge_gap = float(limits["max_bridge_gap_sec"])

    # Separate junk ranges (so bridging NEVER bridges across an ad/intro/outro!)
    junk_by_src: dict[int, list[tuple[float, float]]] = {}
    valid_chapters: list[MacroChapter] = []
    for ch in sorted(chapters, key=lambda c: (c.source_index, c.start_sec, c.end_sec)):
        if ch.role in JUNK_ROLES or ch.duration_sec < 0.8:
            junk_by_src.setdefault(ch.source_index, []).append((ch.start_sec, ch.end_sec))
        else:
            if not ch.candidate_windows:
                ch.candidate_windows = [CandidateWindow(ch.start_sec, ch.end_sec, "full")]
            valid_chapters.append(ch)

    warnings: list[str] = []
    if not valid_chapters:
        # Emergency fallback: keep middle continuous block of video
        s0 = round(d_src * max(0.0, (1.0 - pct / 100.0) * 0.35), 3)
        e0 = round(min(d_src, s0 + target_src_sec), 3)
        out_d = round((e0 - s0) / spd, 3)
        blk = SelectedBlock(1, 1, "V1", "", s0, e0, 0.0, out_d, spd, "core_scene", "Nội dung chính", [1])
        return SelectionPlan(
            mode=mode_label,
            total_source_dur_sec=round(d_src, 3),
            keep_percent=pct,
            target_src_dur_sec=round(target_src_sec, 3),
            actual_src_dur_sec=round(e0 - s0, 3),
            final_speed=spd,
            est_output_dur_sec=out_d,
            max_segments_ceiling=max_segs,
            min_block_sec=min_blk,
            blocks=[blk],
            warnings=["Fallback continuous block used (no valid chapters returned)."],
            title=title,
        )

    dep_budget_cap = None if is_multi_source else (target_src_sec * 0.78)
    dep_closure = _compute_dependency_closure(valid_chapters, max_dep_dur_sec=dep_budget_cap)

    # Bound candidate chapter count to <= 15 using stratified 3-act selection so early heatmap peaks NEVER starve the ending!
    if len(valid_chapters) > 15:
        early_pool = sorted([c for c in valid_chapters if c.start_sec < d_src * 0.33], key=lambda c: c.score, reverse=True)
        mid_pool = sorted([c for c in valid_chapters if d_src * 0.33 <= c.start_sec < d_src * 0.70], key=lambda c: c.score, reverse=True)
        late_pool = sorted([c for c in valid_chapters if c.start_sec >= d_src * 0.70 or c.end_sec >= d_src * 0.75], key=lambda c: c.score, reverse=True)

        keep_ids: set[int] = set()
        for pool, quota in ((early_pool, 3), (mid_pool, 4), (late_pool, 4)):
            for ch in pool[:quota]:
                if len(keep_ids) < 15:
                    keep_ids.add(ch.chapter_id)
                    for dep_id in dep_closure.get(ch.chapter_id, set()):
                        if len(keep_ids) < 15:
                            keep_ids.add(dep_id)

        for ch in sorted(valid_chapters, key=lambda c: c.score, reverse=True):
            if len(keep_ids) >= 15:
                break
            if ch.chapter_id not in keep_ids:
                keep_ids.add(ch.chapter_id)
                for dep_id in dep_closure.get(ch.chapter_id, set()):
                    if len(keep_ids) < 15:
                        keep_ids.add(dep_id)

        valid_chapters = [ch for ch in valid_chapters if ch.chapter_id in keep_ids]
        valid_chapters.sort(key=lambda c: (c.source_index, c.start_sec))
        dep_closure = _compute_dependency_closure(valid_chapters, max_dep_dur_sec=dep_budget_cap)

    has_setup_avail = any(c.role == "setup" or c.start_sec < d_src * 0.35 for c in valid_chapters)
    has_climax_avail = any(c.role in ("climax_scene", "core_scene") and (d_src * 0.25 <= (c.start_sec + c.end_sec) * 0.5 <= d_src * 0.80) for c in valid_chapters)
    has_res_avail = any(c.role == "resolution" or c.end_sec >= d_src * 0.72 for c in valid_chapters)
    enforce_three_acts = (not is_multi_source) and d_src >= 240.0 and max_segs >= 3 and has_setup_avail and has_res_avail
    max_single_merged_sec = (target_src_sec * 0.68) if enforce_three_acts else (d_src * 1.0)

    def _has_junk_between(src_idx: int, a_end: float, b_start: float) -> bool:
        for js, je in junk_by_src.get(src_idx, []):
            if min(b_start, je) - max(a_end, js) > 0.25:
                return True
        return False

    def _merge_chosen(chosen_items: list[tuple[MacroChapter, CandidateWindow]]) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for ch, win in chosen_items:
            if merged and merged[-1]["source_index"] == ch.source_index:
                prev = merged[-1]
                gap = win.start_sec - prev["src_end"]
                merged_len = max(prev["src_end"], win.end_sec) - prev["src_start"]
                if (
                    gap <= bridge_gap
                    and merged_len <= max_single_merged_sec
                    and not _has_junk_between(ch.source_index, prev["src_end"], win.start_sec)
                ):
                    prev["src_end"] = max(prev["src_end"], win.end_sec)
                    prev["chapter_ids"].append(ch.chapter_id)
                    prev["roles"].add(ch.role)
                    prev["weighted_score"] += ch.score * win.duration_sec
                    if ch.summary and ch.summary not in prev["summary"]:
                        prev["summary"] = f"{prev['summary']} | {ch.summary}".strip(" |")
                    continue
            merged.append({
                "source_index": ch.source_index,
                "source_id": ch.source_id,
                "source_video": ch.source_video,
                "src_start": win.start_sec,
                "src_end": win.end_sec,
                "chapter_ids": [ch.chapter_id],
                "roles": {ch.role},
                "weighted_score": ch.score * win.duration_sec,
                "summary": ch.summary,
            })
        return merged

    best_obj = -1e18
    best_merged: list[dict[str, Any]] = []
    n_ch = len(valid_chapters)

    # Precompute remaining maximum duration suffix for fast pruning
    rem_max_dur = [0.0] * (n_ch + 1)
    for i in range(n_ch - 1, -1, -1):
        w_max = max(w.duration_sec for w in valid_chapters[i].candidate_windows)
        rem_max_dur[i] = rem_max_dur[i + 1] + w_max + bridge_gap

    chosen_stack: list[tuple[MacroChapter, CandidateWindow]] = []
    chosen_ids: set[int] = set()
    used_sources_count: dict[int, int] = {}

    def _dfs(idx: int, cur_raw_dur: float) -> None:
        nonlocal best_obj, best_merged

        # Prune if way over target (> 1.45x target + 25s)
        if cur_raw_dur > target_src_sec * 1.45 + 25.0:
            return
        # Prune if even taking everything left cannot reach 35% of best reasonable coverage when best already exists
        if best_merged and (cur_raw_dur + rem_max_dur[idx]) < target_src_sec * 0.40:
            return

        if idx == n_ch:
            if not chosen_stack:
                return
            # Verify transitive dependency closure
            for ch_item, _ in chosen_stack:
                if not dep_closure.get(ch_item.chapter_id, set()).issubset(chosen_ids):
                    return
            merged = _merge_chosen(chosen_stack)
            if len(merged) > max_segs:
                return
            actual_dur = sum(m["src_end"] - m["src_start"] for m in merged)
            if actual_dur <= 0.5:
                return

            # Enforce Opening + Middle + Ending coverage on multi-act story videos (>= 4 min)
            # so a long episode NEVER stops halfway before the ending/resolution!
            if enforce_three_acts:
                has_open_blk = any(("setup" in m["roles"]) or (m["src_start"] < d_src * 0.35) for m in merged)
                has_end_blk = any(("resolution" in m["roles"]) or (m["src_end"] >= d_src * 0.72) for m in merged)
                if not (has_open_blk and has_end_blk):
                    return
                if any((m["src_end"] - m["src_start"]) > max_single_merged_sec * 1.12 for m in merged):
                    return

            # Normalized utility (0..1 scale) + Spine bonus - Cut penalty - Duration deviation penalty
            norm_util = sum(m["weighted_score"] for m in merged) / (10.0 * max(10.0, target_src_sec))
            all_roles = set().union(*(m["roles"] for m in merged))
            spine_bonus = 0.0
            if has_setup_avail and "setup" in all_roles:
                spine_bonus += 0.18
            if has_climax_avail and "climax_scene" in all_roles:
                spine_bonus += 0.25
            if has_res_avail and "resolution" in all_roles:
                spine_bonus += 0.18

            # Penalize short blocks below min_blk (softly if single block, strictly if multiple blocks)
            short_pen = 0.0
            if len(merged) > 1:
                for m in merged:
                    md = m["src_end"] - m["src_start"]
                    if md < min_blk * 0.85:
                        short_pen += 0.35 * ((min_blk - md) / max(1.0, min_blk))

            num_cuts = max(0, len(merged) - 1)
            cut_pen = 0.09 * num_cuts
            rel_err = abs(actual_dur - target_src_sec) / max(10.0, target_src_sec)
            dur_pen = 1.45 * rel_err + (0.85 * (rel_err - 0.12) if rel_err > 0.12 else 0.0)

            obj = norm_util + spine_bonus - cut_pen - short_pen - dur_pen
            if obj > best_obj:
                best_obj = obj
                best_merged = merged
            return

        ch = valid_chapters[idx]
        # Branch 1: Include chapter (if multi-source per-clip ceiling allows)
        if not (is_multi_source and used_sources_count.get(ch.source_index, 0) >= 1):
            # Only consider including if its dependencies BEFORE idx are already in chosen_ids
            deps_before_ok = all(
                (d not in { valid_chapters[k].chapter_id for k in range(idx) }) or (d in chosen_ids)
                for d in dep_closure.get(ch.chapter_id, set())
            )
            if deps_before_ok:
                chosen_ids.add(ch.chapter_id)
                used_sources_count[ch.source_index] = used_sources_count.get(ch.source_index, 0) + 1
                for win in ch.candidate_windows:
                    chosen_stack.append((ch, win))
                    _dfs(idx + 1, cur_raw_dur + win.duration_sec)
                    chosen_stack.pop()
                used_sources_count[ch.source_index] -= 1
                chosen_ids.remove(ch.chapter_id)

        # Branch 2: Skip chapter
        _dfs(idx + 1, cur_raw_dur)

    _dfs(0, 0.0)

    if not best_merged:
        # Fallback: pick single highest-scoring chapter
        top_ch = max(valid_chapters, key=lambda c: c.score * c.duration_sec)
        w0 = top_ch.candidate_windows[0]
        best_merged = [{
            "source_index": top_ch.source_index,
            "source_id": top_ch.source_id,
            "source_video": top_ch.source_video,
            "src_start": w0.start_sec,
            "src_end": w0.end_sec,
            "chapter_ids": [top_ch.chapter_id],
            "roles": {top_ch.role},
            "summary": top_ch.summary,
        }]
        warnings.append("Chế độ giữ mảng dài không tìm được tổ hợp đa mảng khớp chặt; đã chọn mảng tinh hoa tốt nhất.")

    blocks: list[SelectedBlock] = []
    cursor_out = 0.0
    actual_src_total = 0.0
    role_priority = ("climax_scene", "resolution", "setup", "core_scene")

    for b_idx, m in enumerate(best_merged, start=1):
        s_s = round(float(m["src_start"]), 3)
        s_e = round(float(m["src_end"]), 3)
        s_dur = max(0.2, s_e - s_s)
        o_dur = round(s_dur / spd, 3)
        dom_role = next((r for r in role_priority if r in m["roles"]), "core_scene")
        blocks.append(
            SelectedBlock(
                block_index=b_idx,
                source_index=int(m["source_index"]),
                source_id=str(m["source_id"]),
                source_video=str(m["source_video"]),
                src_start=s_s,
                src_end=s_e,
                out_start=round(cursor_out, 3),
                out_end=round(cursor_out + o_dur, 3),
                speed=spd,
                role=dom_role,
                summary=str(m["summary"])[:240],
                chapter_ids=list(m["chapter_ids"]),
            )
        )
        cursor_out += o_dur
        actual_src_total += s_dur

    rel_diff = abs(actual_src_total - target_src_sec) / max(1.0, target_src_sec)
    if rel_diff > 0.15:
        warnings.append(
            f"Để bảo toàn trọn câu & mảng dài không băm nhỏ, thời lượng gốc giữ lại là {actual_src_total:.1f}s (mục tiêu {target_src_sec:.1f}s, lệch {rel_diff*100:.0f}%)."
        )

    return SelectionPlan(
        mode=mode_label,
        total_source_dur_sec=round(d_src, 3),
        keep_percent=pct,
        target_src_dur_sec=round(target_src_sec, 3),
        actual_src_dur_sec=round(actual_src_total, 3),
        final_speed=spd,
        est_output_dur_sec=round(cursor_out, 3),
        max_segments_ceiling=max_segs,
        min_block_sec=min_blk,
        blocks=blocks,
        warnings=warnings,
        title=title,
    )


def map_subtitles_to_condensed_timeline(
    cues_by_source: dict[int, list[dict[str, Any]]],
    blocks: list[SelectedBlock],
    real_block_out_durs: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Map source cues onto the condensed output timeline via `t_new = P_i + (t_src - a_i) / s_i`.

    Updates `P_i` using actual probed clip durations (`real_block_out_durs`) when available so
    subtitle timestamps never drift across block boundaries!
    """
    mapped: list[dict[str, Any]] = []
    p_cursor = 0.0

    for blk in blocks:
        src_cues = cues_by_source.get(blk.source_index) or []
        a_i = blk.src_start
        b_i = blk.src_end
        s_i = max(0.25, float(blk.speed or 1.0))
        b_out_dur = (
            float(real_block_out_durs[blk.block_index])
            if (real_block_out_durs and blk.block_index in real_block_out_durs)
            else blk.out_duration_sec
        )

        for c in src_cues:
            try:
                cs = float(c.get("start") or 0.0)
                ce = float(c.get("end") or cs)
            except Exception:
                continue
            txt = re.sub(r"\s+", " ", str(c.get("text") or "")).strip()
            if not txt or ce <= a_i + 0.04 or cs >= b_i - 0.04:
                continue
            # Intersect cue with [a_i, b_i]
            clip_s = max(a_i, cs)
            clip_e = min(b_i, ce)
            if clip_e - clip_s < 0.12:
                continue
            new_s = p_cursor + (clip_s - a_i) / s_i
            new_e = min(p_cursor + b_out_dur, p_cursor + (clip_e - a_i) / s_i)
            if new_e - new_s < 0.12:
                continue
            mapped.append({
                "start": round(new_s, 3),
                "end": round(new_e, 3),
                "text": txt,
                "block_index": blk.block_index,
            })

        p_cursor = round(p_cursor + b_out_dur, 3)

    return mapped


class SmartCondensePlanner:
    """AI + Deterministic Planner for Long-Block Smart Condensation (1-Link & Multi-Link)."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def translate_mapped_cues(
        self,
        mapped_cues: list[dict[str, Any]],
        target_language: str,
        job_dir: str | Path,
    ) -> list[dict[str, Any]]:
        """Contextual batch translation of kept subtitle cues when `subtitle_mode == 'translate'`."""
        if not mapped_cues:
            return []
        out_cues = copy.deepcopy(mapped_cues)
        batch_size = 45
        sys_p = (
            "Bạn là Biên dịch viên Phụ đề Video chuyên nghiệp. Dịch danh sách câu thoại sang ngôn ngữ đích "
            "ngắn gọn, tự nhiên, đúng ngữ cảnh nói chuyện đời thực, dễ đọc trên màn hình video. "
            "GIỮ NGUYÊN số lượng phần tử và `idx`. Chỉ trả về JSON hợp lệ."
        )
        for start_i in range(0, len(out_cues), batch_size):
            chunk = out_cues[start_i : start_i + batch_size]
            payload = [{"idx": i, "text": c["text"]} for i, c in enumerate(chunk)]
            usr_p = (
                f"NGÔN NGỮ ĐÍCH: {target_language}\n"
                f"DANH SÁCH CÂU CẦN DỊCH:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
                'TRẢ VỀ JSON: {"items": [{"idx": 0, "text": "bản dịch ngắn gọn tự nhiên"}]}'
            )
            try:
                res = self.llm.ask_json(sys_p, usr_p, job_dir=str(job_dir), prefer_tier="low")
                items = res.get("items") if isinstance(res, dict) else None
                if isinstance(items, list):
                    by_idx = {int(x["idx"]): str(x["text"]).strip() for x in items if isinstance(x, dict) and "idx" in x and str(x.get("text") or "").strip()}
                    for i, c in enumerate(chunk):
                        if i in by_idx:
                            c["text"] = by_idx[i]
            except Exception as exc:
                logger.warning("⚠️ Dịch lô phụ đề %d lỗi (%s), giữ nguyên câu gốc.", start_i, exc)
        return out_cues

    @staticmethod
    def _heatmap_bonus(start_sec: float, end_sec: float, heatmap: list[dict[str, Any]]) -> float:
        if not heatmap or end_sec <= start_sec:
            return 0.0
        vals: list[float] = []
        for m in heatmap:
            ms = float(m.get("start") or 0.0)
            me = float(m.get("end") or ms)
            if min(end_sec, me) > max(start_sec, ms):
                vals.append(float(m.get("score") or 0.0))
        return round((sum(vals) / len(vals)) * 1.6, 2) if vals else 0.0

    def proofread_mapped_cues(
        self,
        mapped_cues: list[dict[str, Any]],
        source_title: str,
        context_summary: str,
        job_dir: str | Path,
    ) -> list[dict[str, Any]]:
        """Fix phonetic Whisper ASR errors on proper nouns & key plot terms without paraphrasing or changing cue count."""
        if not mapped_cues:
            return []
        out_cues = copy.deepcopy(mapped_cues)
        batch_size = 55
        sys_p = (
            "Bạn là Biên tập viên Hiệu đính Chính tả Phụ đề chuyên nghiệp.\n"
            "NHIỆM VỤ: Sửa các lỗi nhận dạng âm thanh (ASR) nghe nhầm tên riêng nhân vật, địa danh, hoặc từ khóa đồng âm sai nghĩa / ngược nghĩa logic "
            "(ví dụ tên nhân vật/địa danh bị phiên âm sai kiểu 'Qua đa ta cho mi', hoặc từ nối logic bị nghe trật âm như 'thay vì' -> 'theo diện', "
            "'vụ án' -> 'dụ án', 'khí gas' -> 'khí gà', 'viết ra' -> 'giết ra', 'cố ý' -> 'cuối') dựa trên TIÊU ĐỀ, TÓM TẮT NGỮ CẢNH và MẠCH CÂU LIỀN KỀ.\n"
            "⚠️ QUY TẮC CỨNG: Chỉ sửa khi từ gốc thực sự là lỗi phát âm/chính tả ASR làm sai tên hoặc sai nghĩa ngữ cảnh; "
            "GIỮ NGUYÊN 100% giọng điệu tự nhiên của người nói, KHÔNG tự ý xóa câu cảm ơn/chào hỏi thật, KHÔNG viết lại câu, KHÔNG đổi số lượng phần tử `idx`. "
            "Chỉ trả về JSON hợp lệ."
        )
        for start_i in range(0, len(out_cues), batch_size):
            chunk = out_cues[start_i : start_i + batch_size]
            payload = [{"idx": i, "text": c["text"]} for i, c in enumerate(chunk)]
            usr_p = (
                f"TIÊU ĐỀ VIDEO: {source_title}\n"
                f"TÓM TẮT NGỮ CẢNH & NHÂN VẬT: {context_summary[:700]}\n"
                f"DANH SÁCH PHỤ ĐỀ CẦN RÀ LỖI NGHE NHẦM:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
                'TRẢ VỀ JSON (chỉ cần liệt kê các `idx` có lỗi cần sửa, hoặc trả đủ): {"fixes": [{"idx": 0, "text": "câu đã sửa đúng chính tả & tên riêng"}]}'
            )
            try:
                res = self.llm.ask_json(sys_p, usr_p, job_dir=str(job_dir), prefer_tier="low")
                items = (res.get("fixes") or res.get("items")) if isinstance(res, dict) else None
                if isinstance(items, list):
                    for x in items:
                        if isinstance(x, dict) and "idx" in x and str(x.get("text") or "").strip():
                            k = int(x["idx"])
                            if 0 <= k < len(chunk):
                                chunk[k]["text"] = re.sub(r"\s+", " ", str(x["text"])).strip()
            except Exception as exc:
                logger.warning("⚠️ Hiệu đính phụ đề lô %d bỏ qua (%s).", start_i, exc)
        return out_cues

    @staticmethod
    def _build_editorial_qc_dossier(
        resolved_segs: list[dict[str, Any]],
        timeline_atoms: list[dict[str, Any]],
        dur: float,
        target_src_sec: float,
    ) -> tuple[str, float, list[str]]:
        """Build a detailed boundary + omitted-gap audit dossier for the Pass 2 AI Editorial Critic."""
        actual_src = round(sum(s["src_end"] - s["src_start"] for s in resolved_segs), 2)
        delta = round(actual_src - target_src_sec, 2)
        rel_err = abs(delta) / max(1.0, target_src_sec)

        lines: list[str] = [
            f"- Tổng độ dài nguồn: {dur:.1f}s ({_fmt_mmss(dur)})",
            f"- Thời lượng nguồn MỤC TIÊU cần giữ: {target_src_sec:.1f}s ({_fmt_mmss(target_src_sec)})",
            f"- Thời lượng nguồn ĐANG GIỮ thực tế: {actual_src:.1f}s ({_fmt_mmss(actual_src)}) → Lệch: {delta:+.1f}s ({rel_err*100:.1f}%)",
            f"- Tổng số đoạn cắt hiện tại: {len(resolved_segs)} đoạn",
            "",
            "CHI TIẾT TỪNG ĐOẠN ĐANG GIỮ (kiểm tra kỹ câu ĐẦU, câu CUỐI và câu NGAY TRƯỚC ĐÓ bị cắt):",
        ]
        auto_flags: list[str] = []

        for idx, seg in enumerate(resolved_segs, start=1):
            si, ei = seg["start_idx"], seg["end_idx"]
            s_dur = seg["src_end"] - seg["src_start"]
            first_txt = timeline_atoms[si - 1]["text"][:110]
            last_txt = timeline_atoms[ei - 1]["text"][:110]
            prev_txt = timeline_atoms[si - 2]["text"][:100] if si >= 2 else "(Đầu video)"
            lines.append(
                f"  #{idx:02d} [{timeline_atoms[si-1]['atom_id']}..{timeline_atoms[ei-1]['atom_id']} | "
                f"{_fmt_mmss(seg['src_start'])}→{_fmt_mmss(seg['src_end'])} | dài {s_dur:.1f}s | {seg['role']}]\n"
                f"      • Ngay trước đó (đã cắt): {prev_txt}\n"
                f"      • Mở đoạn: {first_txt}\n"
                f"      • Kết đoạn: {last_txt}"
            )
            if idx >= 2 and seg.get("role") != "hook_flash" and resolved_segs[idx - 2].get("role") != "hook_flash":
                micro_gap = seg["src_start"] - resolved_segs[idx - 2]["src_end"]
                if 0.8 <= micro_gap < 7.5 and seg["start_idx"] > resolved_segs[idx - 2]["end_idx"] + 1:
                    auto_flags.append(
                        f"Khe cắt nhỏ {micro_gap:.1f}s trước đoạn #{idx} có nguy cơ làm vụn nhịp kể — hãy nối liền nếu câu bị bỏ là câu dẫn/phản ứng hay, hoặc chỉ cắt bỏ nguyên mảng cảnh phụ >= 12s."
                    )

        # Omitted gaps >= 5.0s (lowered from 12.0s so 5-11s state-change actions & causal setup beats are ALWAYS audited!)
        lines.append("\nCÁC KHOẢNG ĐANG BỊ CẮT BỎ (>= 5.0s — kiểm tra xem có cắt mất hành động đổi trạng thái nhân vật, cầu nối nhân quả setup→payoff hay MÀN KẾT CỤC cuối video không):")
        prev_e_idx = 0
        prev_e_sec = 0.0
        for seg in resolved_segs:
            gap_sec = seg["src_start"] - prev_e_sec
            if gap_sec >= 5.0 and seg["start_idx"] > prev_e_idx + 1:
                g_atoms = timeline_atoms[prev_e_idx : seg["start_idx"] - 1]
                sample = " / ".join(
                    f"{a['atom_id']}:{a['text'][:70]}"
                    for a in (g_atoms[:2] + (g_atoms[-2:] if len(g_atoms) > 2 else []))
                )
                lines.append(
                    f"  ✂️ Bỏ [{g_atoms[0]['atom_id']}..{g_atoms[-1]['atom_id']} | {_fmt_mmss(prev_e_sec)}→{_fmt_mmss(seg['src_start'])} | {gap_sec:.1f}s]: {sample}"
                )
            prev_e_idx = seg["end_idx"]
            prev_e_sec = seg["src_end"]

        tail_gap = dur - prev_e_sec
        if tail_gap >= 8.0 and prev_e_idx < len(timeline_atoms):
            t_atoms = timeline_atoms[prev_e_idx:]
            speech_tail = [a for a in t_atoms if a["kind"] == "speech"]
            sample_tail = "\n      ".join(
                f"{a['atom_id']} [{_fmt_mmss(a['start'])}-{_fmt_mmss(a['end'])}] {a['text'][:95]}"
                for a in speech_tail[:18]
            )
            lines.append(
                f"  ⚠️ [ĐOẠN ĐUÔI CUỐI VIDEO ĐANG BỊ BỎ: {t_atoms[0]['atom_id']}..{t_atoms[-1]['atom_id']} | "
                f"{_fmt_mmss(prev_e_sec)}→{_fmt_mmss(dur)} | {tail_gap:.1f}s]:\n      "
                + (sample_tail if sample_tail else "(Chỉ có hình ảnh/nhạc không lời)")
            )
            if len(speech_tail) >= 4:
                auto_flags.append(
                    f"Đoạn đuôi cuối video ({_fmt_mmss(prev_e_sec)}→{_fmt_mmss(dur)}) còn {len(speech_tail)} lượt thoại đang bị bỏ — BẮT BUỘC kiểm tra xem màn giải quyết/bắt hung thủ/kết quả thật sự có nằm ở đây không (chỉ bỏ nhạc ED & giới thiệu tập sau)!"
                )

        if rel_err > 0.11:
            if delta > 0:
                auto_flags.append(
                    f"Tổng thời lượng đang DƯ {delta:.1f}s so với mục tiêu {target_src_sec:.1f}s — hãy gọt bớt các câu thoại lặp/kém quan trọng."
                )
            else:
                auto_flags.append(
                    f"Tổng thời lượng đang THIẾU {abs(delta):.1f}s so với mục tiêu {target_src_sec:.1f}s — hãy giữ thêm các phân cảnh diễn biến/phản ứng đắt giá."
                )

        return "\n".join(lines), actual_src, auto_flags

    def plan_single_video(
        self,
        job_dir: str | Path,
        source_url_or_path: str,
        source_video: str,
        source_title: str,
        duration_sec: float,
        shot_catalog: dict[str, Any],
        srt_cues: list[dict[str, Any]],
        keep_percent: float = 50.0,
        final_speed: float = 1.0,
        max_quality_ai: bool = False,
        run_index: int = 1,
        variant_history: list[dict[str, Any]] | None = None,
    ) -> SelectionPlan:
        """AI-Driven Autonomous Editorial Cut Director (`a_0001..a_NNNN` atom-addressed, ZERO rigid segment-count/length handcuffs)."""
        job_path = Path(job_dir)
        dur = max(5.0, float(duration_sec or shot_catalog.get("duration_sec") or 5.0))
        pct = max(5.0, min(95.0, float(keep_percent or 50.0)))
        spd = max(0.5, min(2.0, float(final_speed or 1.0)))

        desired_out_sec = dur * (pct / 100.0)
        target_src_sec = min(dur * 0.96, desired_out_sec * spd)

        atoms = build_utterance_atoms(srt_cues, dur)
        speech_cov = sum(a["end"] - a["start"] for a in atoms) / dur if atoms else 0.0
        has_speech = len(atoms) >= 6 and speech_cov >= 0.12
        mode_label = "single_speech" if has_speech else "single_visual"

        heatmap: list[dict[str, Any]] = []
        if str(source_url_or_path).startswith(("http://", "https://")):
            try:
                from core.youtube_heatmap import get_youtube_heatmap
                heatmap = get_youtube_heatmap(source_url_or_path) or []
            except Exception:
                heatmap = []

        shots_all = [s for s in (shot_catalog.get("shots") or []) if isinstance(s, dict)]
        timeline_atoms = build_editorial_timeline_atoms(atoms, shots_all, dur, heatmap=heatmap)
        sheets_dir = str(shot_catalog.get("sheets_dir") or "")
        gen_title = source_title
        warnings: list[str] = []

        shot_cut_pts = sorted(
            {
                float(s.get(k) or 0.0)
                for s in shots_all
                for k in ("start", "end")
                if 0.1 < float(s.get(k) or 0.0) < dur - 0.1
            }
        )

        def _fmt_atom_line(a: dict[str, Any]) -> str:
            d_a = a["safe_out"] - a["safe_in"]
            hm_tag = " 🔥" if a.get("heatmap", 0.0) >= 0.72 else ""
            n_sc = sum(1 for sc in shot_cut_pts if a["safe_in"] + 0.15 < sc < a["safe_out"] - 0.15)
            act_tag = f" 🎬×{n_sc}" if n_sc >= 2 else ""
            return f"{a['atom_id']} [{_fmt_mmss(a['safe_in'])}-{_fmt_mmss(a['safe_out'])} | {d_a:.1f}s]{hm_tag}{act_tag} {a['text'][:135]}"

        sys_director = (
            "Bạn là Đạo Diễn Dựng Phim Chuyên Nghiệp (AI Video Editor) làm nhiệm vụ cắt gọt thu gọn video gốc.\n"
            "BẠN TOÀN QUYẾT ĐỊNH số lượng nhát cắt và độ dài từng đoạn dựa 100% vào NỘI DUNG & CẢM XÚC của video "
            "(KHÔNG bị giới hạn số đoạn tối đa/tối thiểu, KHÔNG bị ép độ dài cố định mỗi đoạn!).\n\n"
            "5 NGUYÊN TẮC NGHỀ DỰNG PHIM PHỔ QUÁT BẮT BUỘC:\n"
            "1. ĐỦ MỞ ĐẦU – DIỄN BIẾN – CAO TRÀO – KẾT CỤC TRỌN VẸN: Khán giả chưa từng xem bản gốc phải hiểu 100% nội dung từ lúc đặt vấn đề, các bước ngoặt chính, tới **màn giải quyết / kết quả cuối cùng**. Tuyệt đối KHÔNG dừng cụt ở câu treo lửng lơ!\n"
            "2. GỌT SẠCH PHẦN THỪA Ở ĐẦU, CUỐI VÀ CẢ Ở GIỮA: Cắt bỏ nhạc OP/ED, giới thiệu tập tiếp theo, thẻ quảng cáo, cảnh chuyển quảng cáo giữa tập (eyecatch), câu nói vấp/lặp ý trong podcast/vlog, và những đoạn đi lại/tán gẫu câu giờ không phục vụ mạch chính.\n"
            "3. BẢO TOÀN BẰNG CHỨNG TỐI THIỂU CHO ĐỔI TRẠNG THÁI & NHÂN QUẢ (`keep(payoff) => covered(setup)`): "
            "Không giữ cảnh di chuyển thừa thãi, NHƯNG: (a) nếu qua một khe ngắn mà nhân vật đổi hẳn trạng thái vật lý hoặc tạo pha quyết định (ví dụ tỉnh → ngất/ngủ, ra đòn/ghi điểm, mở vật thể then chốt — kể cả khi chỉ là `[KHOẢNG KHÔNG THOẠI / HÀNH ĐỘNG]` ít chữ), hãy giữ nhịp hành động ngắn đó; "
            "(b) nếu phần kết/giải thích phía sau nhắc trực tiếp tới một hành động thực địa đã làm trước đó ('khi kiểm tra...', 'nhờ lấy thứ đó...'), hãy giữ cầu nối tối thiểu cho thấy hành động đó đã diễn ra.\n"
            "4. ƯU TIÊN MẢNG DÀI LIỀN MẠCH (35s–90s/CHƯƠNG) — CẤM NHẢY CÓC VỤN & CẤM RỈA LỖ NHỎ: "
            "Hãy giữ LIỀN MẠCH trọn vẹn từng phân cảnh hay thành ít chương dài (khoảng 8–15 chương mượt mà cho video 15–45 phút, mỗi chương 35s–90s — hệ thống hậu kỳ sẽ tự chẻ êm `< 20s` không sụt tiếng và không mất khung hình!). "
            "Khi cần rút gọn thời lượng, hãy mạnh dạn CẮT BỎ NGUYÊN MẢNG cảnh phụ / thao tác lặp / đoạn đệm dài `>= 15–20s`; TUYỆT ĐỐI KHÔNG cắt nhảy cóc 25–30 mẩu ngắn 15–20s rời rạc và KHÔNG khoét lỗ nhỏ 3s–12s ở giữa cùng một cảnh đang cuốn!\n"
            "5. MỐI NỐI TỰ HIỂU & SẠCH PREVIEW CUỐI TẬP (`Zero Orphan Context & Zero Preview Leak`): Câu đầu mỗi đoạn (`start_atom`) phải rõ chủ ngữ/ngữ cảnh; câu cuối (`end_atom`) phải khép trọn câu. Với Anime/Phim bộ, CẮT DỨT KHOÁT ngay tại câu kết thúc câu chuyện chính (như cảnh hoàng hôn kết tập), TUYỆT ĐỐI KHÔNG lấy đoạn ngoại truyện/nhân vật lạ của phần Giới thiệu tập sau nằm ngay trước câu 'Tập tiếp theo'!\n"
            "6. CẮT THEO BEAT GIÁ TRỊ MỚI & CHỐNG DỒN CỤC (PHỔ QUÁT MỌI THỂ LOẠI): Mỗi đoạn giữ lại PHẢI đóng góp 1 bước tiến mới (bối cảnh, trở ngại, bước ngoặt, cao trào hoặc kết quả) — CẤM ôm nguyên 70%–85% liên tục của bất kỳ vùng 2–6 phút nào (đặc biệt là đoạn cuối!) chỉ vì lười cắt phần chờ đợi/giải thích lặp/phản ứng trùng ý. Hãy bảo vệ trọn vẹn khoảnh khắc đỉnh cảm xúc nhất, nhưng gọt gọn phần râu ria xung quanh để toàn bộ video cô đặc, hấp dẫn và không bị đánh lỗi tái sử dụng nguyên đoạn!\n"
            "Chỉ trả về JSON hợp lệ dùng đúng mã `a_XXXX` trong danh sách."
        )

        strat, variant_prompt_block = _build_condense_variant_prompt_block(run_index, variant_history)
        if variant_prompt_block:
            logger.info(
                "🎭 [Thu Gọn Gốc — Biến Thể #%d] Chiến lược kịch bản: %s (tránh trùng %d bản cũ)",
                int(run_index or 1),
                strat["name"],
                len(variant_history or []),
            )

        raw_segments: list[dict[str, Any]] = []
        tier_choice = "high" if max_quality_ai else "medium"

        # PASS 0 — Full-Video Story Breakdown & Edit Blueprint (understand the ENTIRE video first,
        # divide into natural story acts by meaning, and plan what to keep vs trim BEFORE picking any cut!)
        blueprint_block = ""
        if len(timeline_atoms) <= 720 and dur >= 150.0:
            timeline_txt_full = "\n".join(_fmt_atom_line(a) for a in timeline_atoms)
            sys_bp = (
                "Bạn là Tổng Đạo Diễn Biên Tập Phim Ngắn.\n"
                "TRƯỚC KHI CẮT BẤT KỲ ĐOẠN NÀO, hãy đọc TRỌN VẸN toàn bộ video từ đầu đến cuối (chú ý cả nhãn `🎬×N` báo hiệu cảnh hành động chuyển góc máy dồn dập) để hiểu sâu câu chuyện, "
                "tự xác định thể loại, tự chọn kiểu mở đầu hợp nhất (`opening_style`: `'flash_forward'` nếu nhá 1 cảnh sốc 6–12s ở giữa/cuối lên đầu sẽ cuốn mà KHÔNG làm lộ kết cục, hoặc `'cold_open'` nếu cần giấu cú lật thì vào thẳng diễn biến chính hấp dẫn nhất, bỏ phần chào hỏi đầu video), "
                "tự chia video thành 3–6 Hồi/Chặng câu chuyện TỰ NHIÊN theo đúng diễn biến thật (KHÔNG chia cứng cơ học!), và lên Ý TƯỞNG DỰNG sao cho:\n"
                "1. Người xem chưa xem bản gốc vẫn HIỂU 100% mạch nhân–quả và THẨM TRỌN cảm xúc (đặc biệt ở các đỉnh cảm xúc/cao trào).\n"
                "2. Phân bổ ngân sách thời lượng (`keep_budget_sec`) hợp lý giữa các Hồi theo giá trị nội dung — "
                "KHÔNG bỏ rỗng phần đầu/giữa rồi bê nguyên xi cả Hồi cuối, mà gọt sạch phần chuẩn bị, chờ đợi, giải thích lặp & phản ứng trùng ý trong TỪNG Hồi.\n"
                "Chỉ trả về JSON hợp lệ."
            )
            usr_bp = (
                f"TIÊU ĐỀ GỐC: {source_title}\n"
                f"ĐỘ DÀI GỐC: {_fmt_mmss(dur)} ({dur:.0f}s) | NGÂN SÁCH NGUỒN CẦN GIỮ TỔNG: **{target_src_sec:.0f}s** ({pct:.0f}%)\n"
                f"{variant_prompt_block}\n"
                f"TOÀN BỘ TIMELINE VIDEO ({len(timeline_atoms)} đơn vị):\n{timeline_txt_full}\n\n"
                "Hãy trả về JSON Dàn Ý Dựng:\n"
                "{\n"
                '  "video_genre": "Thể loại video",\n'
                '  "opening_style": "flash_forward | cold_open",\n'
                '  "core_story": "1-2 câu tóm tắt cốt lõi câu chuyện & đỉnh cảm xúc chính",\n'
                '  "editorial_concept": "Ý tưởng dựng tổng thể (mở bằng gì, dẫn thế nào để cuốn & dễ hiểu)",\n'
                '  "story_acts": [\n'
                '    {\n'
                '      "act_name": "Tên Hồi tự nhiên",\n'
                '      "from_atom": "a_0001",\n'
                '      "to_atom": "a_0045",\n'
                '      "keep_budget_sec": 65,\n'
                '      "must_keep_beats": "Các tình tiết/câu thoại linh hồn bắt buộc giữ",\n'
                '      "cut_targets": "Các đoạn dài dòng/chờ đợi/nói lặp phải gọt bỏ trong Hồi này"\n'
                "    }\n"
                "  ]\n"
                "}"
            )
            try:
                bp_res = self.llm.ask_json(
                    sys_bp,
                    usr_bp,
                    job_dir=str(job_path),
                    sheets_dir=(sheets_dir if not has_speech else ""),
                    prefer_tier=("medium" if max_quality_ai else "low"),
                )
                if isinstance(bp_res, dict) and isinstance(bp_res.get("story_acts"), list) and bp_res["story_acts"]:
                    atomic_write_json(job_path / "edit_blueprint.json", bp_res)
                    acts_summary = " → ".join(
                        f"{a.get('act_name', 'Hồi')} (~{a.get('keep_budget_sec', '?')}s)"
                        for a in bp_res["story_acts"][:6]
                        if isinstance(a, dict)
                    )
                    logger.info(
                        "🧭 [Pass 0 — Dàn Ý Dựng] %s | %d Hồi: %s",
                        str(bp_res.get("video_genre") or "Video")[:40],
                        len(bp_res["story_acts"]),
                        acts_summary[:220],
                    )
                    blueprint_block = (
                        "\n🧭 DÀN Ý DỰNG ĐÃ PHÂN TÍCH TRỌN VẸN VIDEO (BẮT BUỘC CẮT BÁM SÁT TỪNG HỒI & NGÂN SÁCH DƯỚI ĐÂY):\n"
                        + json.dumps(bp_res, ensure_ascii=False)
                        + "\n"
                    )
            except Exception as bp_exc:
                logger.warning("⚠️ Pass 0 Dàn Ý Dựng bỏ qua (%s), chuyển thẳng sang Pass 1.", bp_exc)

        # Full-timeline single-vision pass for videos up to 720 atoms (~45-55 minutes of video!);
        # overlapping act-chunked pass only for ultra-long feature films (>720 atoms).
        if len(timeline_atoms) <= 720:
            timeline_txt = "\n".join(_fmt_atom_line(a) for a in timeline_atoms)
            usr_p1 = (
                f"TIÊU ĐỀ VIDEO GỐC: {source_title}\n"
                f"TỔNG ĐỘ DÀI GỐC: {dur:.1f}s ({_fmt_mmss(dur)}) | TỐC ĐỘ XUẤT: {spd:.2f}x | MỤC TIÊU RÚT GỌN CÒN: {pct:.0f}%\n"
                f"🎯 TỔNG THỜI LƯỢNG NGUỒN CẦN GIỮ LẠI (`sum(end - start)`): **{target_src_sec:.1f} giây** (~{_fmt_mmss(target_src_sec)} nguồn → xuất ra ~{_fmt_mmss(desired_out_sec)} thành phẩm).\n"
                f"{variant_prompt_block}{blueprint_block}\n"
                f"TOÀN BỘ TIMELINE TỪ ĐẦU ĐẾN CUỐI VIDEO ({len(timeline_atoms)} đơn vị `a_0001..{timeline_atoms[-1]['atom_id']}`):\n"
                f"{timeline_txt}\n\n"
                "Hãy chọn danh sách các đoạn giữ lại (`segments`) sao cho tổng thời lượng nguồn giữ lại xấp xỉ "
                f"**{target_src_sec:.1f}s** (±8%), giữ liền khối các cảnh đinh (chỉ bỏ nguyên mảng cảnh phụ >= 12s, cấm rỉa vụn câu lẻ 3-6s!), gọt sạch phần rườm rà/OP/ED/preview, và BẮT BUỘC giữ trọn màn kết án/giải quyết cuối cùng!\n"
                + (
                    "⚡ LƯU Ý FLASH-FORWARD BẮT BUỘC: Đoạn đầu tiên `segments[0]` PHẢI có `\"role\": \"hook_flash\"` (dài ~7–13s, nhặt 1 khoảnh khắc kịch tính/cao trào nhất ở giữa hoặc gần cuối video nhưng không lộ kết cục), sau đó từ `segments[1]` trở đi mới chạy theo thứ tự thời gian từ đầu!\n"
                    if strat.get("key") == "flash_forward_hook"
                    else ""
                )
                + "TRẢ VỀ JSON:\n"
                "{\n"
                '  "condensed_title": "Tiêu đề hấp dẫn cho bản rút gọn",\n'
                '  "segments": [\n'
                '    {"start_atom": "a_0005", "end_atom": "a_0018", "role": "hook_flash | setup | core_scene | climax_scene | resolution", "summary": "Tóm tắt ngắn ý chính đoạn này"}\n'
                "  ]\n"
                "}"
            )
            try:
                res1 = self.llm.ask_json(
                    sys_director,
                    usr_p1,
                    job_dir=str(job_path),
                    sheets_dir=(sheets_dir if not has_speech else ""),
                    prefer_tier=tier_choice,
                )
                if isinstance(res1, dict):
                    if str(res1.get("condensed_title") or "").strip():
                        gen_title = str(res1["condensed_title"]).strip()
                    raw_segments = [x for x in (res1.get("segments") or []) if isinstance(x, dict)]
            except Exception as exc:
                logger.warning("⚠️ AI Cut Director Pass 1 lỗi (%s), chuyển sang chia cảnh dự phòng.", exc)
        else:
            # Ultra-long video (>720 atoms, e.g. >55 min movie): overlapping 500-atom acts with proportional budget
            chunk_sz = 500
            overlap_atoms = 30
            pos = 0
            w_num = 1
            while pos < len(timeline_atoms):
                end_pos = min(len(timeline_atoms), pos + chunk_sz)
                sub_atoms = timeline_atoms[pos:end_pos]
                sub_dur = sub_atoms[-1]["safe_out"] - sub_atoms[0]["safe_in"]
                sub_target = target_src_sec * (sub_dur / dur)
                usr_chunk = (
                    f"TIÊU ĐỀ GỐC: {source_title} (Hồi {w_num}: {sub_atoms[0]['atom_id']}..{sub_atoms[-1]['atom_id']})\n"
                    f"NGÂN SÁCH GIỮ CHO VÙNG NÀY: ~{sub_target:.1f}s / {sub_dur:.1f}s\n\n"
                    + "\n".join(_fmt_atom_line(a) for a in sub_atoms)
                    + '\n\nTRẢ VỀ JSON: {"condensed_title": "...", "segments": [{"start_atom": "...", "end_atom": "...", "role": "core_scene", "summary": "..."}]}'
                )
                try:
                    rc = self.llm.ask_json(
                        sys_director,
                        usr_chunk,
                        job_dir=str(job_path),
                        sheets_dir=(sheets_dir if (w_num == 1 and not has_speech) else ""),
                        prefer_tier=tier_choice,
                    )
                    if isinstance(rc, dict):
                        if w_num == 1 and str(rc.get("condensed_title") or "").strip():
                            gen_title = str(rc["condensed_title"]).strip()
                        raw_segments.extend([x for x in (rc.get("segments") or []) if isinstance(x, dict)])
                except Exception as exc:
                    logger.warning("⚠️ AI Cut Director Hồi %d lỗi (%s).", w_num, exc)
                if end_pos >= len(timeline_atoms):
                    break
                pos = end_pos - overlap_atoms
                w_num += 1

        # Preserve leading Flash-Forward hook segment at position #0 whenever chosen by Blueprint/Director
        def _extract_leading_flash_hook(seg_items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            if not seg_items:
                return [], seg_items
            first_role = str(seg_items[0].get("role") or "").strip().lower()
            is_explicit_hook = first_role in ("hook_flash", "flash_forward", "hook")
            is_temporal_flash = False
            if not is_explicit_hook and len(seg_items) >= 2:
                fh_probe = resolve_ai_atom_segments([seg_items[0]], timeline_atoms, dur, target_src_budget=None)
                s2_probe = resolve_ai_atom_segments([seg_items[1]], timeline_atoms, dur, target_src_budget=None)
                if fh_probe and s2_probe:
                    fh_d = fh_probe[0]["src_end"] - fh_probe[0]["src_start"]
                    if fh_probe[0]["src_start"] >= 35.0 and fh_d <= 22.0 and fh_probe[0]["src_start"] > s2_probe[0]["src_start"] + 20.0:
                        is_temporal_flash = True
            if is_explicit_hook or is_temporal_flash:
                fh = resolve_ai_atom_segments([seg_items[0]], timeline_atoms, dur, target_src_budget=None)
                if fh:
                    fh[0]["role"] = "hook_flash"
                    return fh[:1], seg_items[1:]
            return [], seg_items

        flash_hook_resolved, body_raw_segments = _extract_leading_flash_hook(raw_segments)

        resolved = resolve_ai_atom_segments(
            body_raw_segments,
            timeline_atoms,
            dur,
            target_src_budget=max(5.0, target_src_sec - sum(x["src_end"] - x["src_start"] for x in flash_hook_resolved)),
        )
        if flash_hook_resolved:
            resolved = flash_hook_resolved + resolved

        # Pre-Critic Cleanup (DO NOT split <=20s yet so Critic sees clean narrative chapters without 18s sub-chunks!)
        if resolved:
            resolved = trim_tail_episode_preview(
                resolved,
                timeline_atoms,
                duration_sec=dur,
                shot_catalog=shot_catalog,
            )

        # Pass 2: Always-on AI Editorial Critic & Refiner (audits the ACTUAL <=20s cut timeline!)
        if resolved:
            for refine_round in range(1, 3):
                dossier_txt, cur_src_dur, auto_flags = self._build_editorial_qc_dossier(
                    resolved, timeline_atoms, dur, target_src_sec
                )
                # On round 2, only run if duration is still off by > 14% or critical tail flag remains
                rel_err_now = abs(cur_src_dur - target_src_sec) / max(1.0, target_src_sec)
                if refine_round == 2 and rel_err_now <= 0.14:
                    break

                sys_critic = (
                    "Bạn là Tổng Biên Tập Kiểm Định Bản Dựng (Senior Story & Continuity Critic).\n"
                    "Hãy đọc HỒ SƠ KIỂM ĐỊNH BẢN CẮT NHÁP và tự sửa lại danh sách `segments` (`start_atom` → `end_atom`) nếu phát hiện BẤT KỲ lỗi nào sau đây:\n"
                    "1. THIẾU KẾT CỤC CUỐI VIDEO: Kiểm tra kỹ `[ĐOẠN ĐUÔI CUỐI VIDEO ĐANG BỊ BỎ]` — nếu màn giải quyết xung đột, vạch trần thủ đoạn, bắt thủ phạm hoặc kết quả thực sự đang bị bỏ sót thì BẮT BUỘC giữ lại (nhưng TUYỆT ĐỐI KHÔNG lấy nhạc Ending, credit hay preview tập sau!).\n"
                    "2. ĐỨT NHÂN QUẢ (`keep(payoff) => covered(setup)`) HOẶC NHẢY TRẠNG THÁI Ở CÁC KHE CẮT `>= 5.0s`: "
                    "Đọc mục `CÁC KHOẢNG ĐANG BỊ CẮT BỎ (>= 5.0s)` đối chiếu với các đoạn giữ phía sau: "
                    "(a) Nếu qua một khe cắt mà nhân vật bỗng đổi trạng thái đột ngột (ví dụ đang tỉnh táo bỗng đã gục ngủ/ngất, hoặc bỗng xuất hiện kết quả pha bóng/đòn đánh mà mất pha ra đòn ngắn ở giữa), hãy khôi phục atom hành động nối đó; "
                    "(b) Nếu ở phần giải thích cuối video nhân vật nhắc tới một việc đã làm trước đó ('khi kiểm tra...', 'lúc ra ngoài xem...'), hãy khôi phục cầu nối ngắn nhất chứng minh việc đó đã diễn ra (NHƯNG KHÔNG khôi phục câu nói vấp, lặp ý hay cảnh đi lại vô nghĩa!).\n"
                    "3. HẪNG NGỮ CẢNH / DÍNH TỪ MỞ CÂU Ở MỐI NỐI: Kiểm tra từng đoạn `#1..#K` xem `Mở đoạn` có bắt đầu bằng câu đáp lửng/đại từ mồ côi không, hoặc `Kết đoạn` có bị thừa từ mở lời câu sau ('Ơ,', 'À,') không.\n"
                    "4. GIỮ LIỀN KHỐI CẢNH ĐINH & SẠCH PREVIEW TẬP SAU: Hàn liền mọi khe cắt vụn `< 7.5s` nếu câu bị bỏ là câu dẫn/phản ứng cảm xúc (chỉ cắt bỏ nguyên mảng cảnh phụ/dài dòng `>= 12s`). Nếu đoạn đầu tiên đang là `hook_flash` (Flash-Forward mở màn), BẮT BUỘC giữ nguyên nó ở vị trí đầu tiên `segments[0]`. Kiểm tra đoạn cuối cùng để gọt sạch mọi cảnh ngoại truyện Giới thiệu tập sau!\n"
                    "5. CÂN BẰNG THỜI LƯỢNG: Giữ tổng thời lượng về sát `target_src_sec` (±10%) bằng cách gọt thoại lặp/bảng liệt kê phụ trước tiên — KHÔNG BAO GIỜ cắt đứt chuỗi cao trào quyết định hoặc đoạn kết để ép giây!\n"
                    'Nếu bản dựng đã hoàn hảo cả 5 tiêu chí trên và lệch thời lượng <= 10%, trả về `{"approved": true, "segments": []}`. Ngược lại trả về `{"approved": false, "notes": "tóm tắt chỗ vừa tinh chỉnh", "segments": [{"start_atom": "a_...", "end_atom": "a_...", "role": "...", "summary": "..."}]}` đầy đủ từ đầu đến cuối!'
                )
                flags_blob = ("\nCẢNH BÁO TỰ ĐỘNG CẦN XỬ LÝ NGAY:\n- " + "\n- ".join(auto_flags)) if auto_flags else ""
                timeline_compact = "\n".join(_fmt_atom_line(a) for a in timeline_atoms) if len(timeline_atoms) <= 720 else ""
                usr_critic = (
                    f"{dossier_txt}\n{flags_blob}\n\n"
                    + (f"BẢNG TRA CỨU TOÀN BỘ MÃ ATOM (`a_0001..{timeline_atoms[-1]['atom_id']}`):\n{timeline_compact}\n\n" if timeline_compact else "")
                    + "TRẢ VỀ JSON HỢP LỆ DUY NHẤT (`approved` + `segments` đầy đủ nếu cần chỉnh sửa):"
                )
                try:
                    crit_res = self.llm.ask_json(
                        sys_critic,
                        usr_critic,
                        job_dir=str(job_path),
                        prefer_tier=tier_choice,
                    )
                    if isinstance(crit_res, dict):
                        if bool(crit_res.get("approved")) and not auto_flags:
                            logger.info("✅ [AI Biên Tập Kiểm Định] Bản cắt đạt chuẩn 100%% ở vòng %d (%d đoạn, %.1fs).", refine_round, len(resolved), cur_src_dur)
                            break
                        rev_list = [x for x in (crit_res.get("segments") or []) if isinstance(x, dict)]
                        if rev_list:
                            crit_fh, crit_body = _extract_leading_flash_hook(rev_list)
                            active_fh = crit_fh or flash_hook_resolved
                            cand_resolved = resolve_ai_atom_segments(
                                crit_body,
                                timeline_atoms,
                                dur,
                                target_src_budget=max(5.0, target_src_sec - sum(x["src_end"] - x["src_start"] for x in active_fh)),
                            )
                            if cand_resolved:
                                flash_hook_resolved = active_fh
                                resolved = (active_fh + cand_resolved) if active_fh else cand_resolved
                                note_s = str(crit_res.get("notes") or "").strip()
                                logger.info(
                                    "✨ [AI Biên Tập Tinh Chỉnh Vòng %d] Cập nhật → %d đoạn (%.1fs nguồn): %s",
                                    refine_round,
                                    len(resolved),
                                    sum(s["src_end"] - s["src_start"] for s in resolved),
                                    note_s[:140],
                                )
                        elif bool(crit_res.get("approved")):
                            break
                except Exception as exc:
                    logger.warning("⚠️ AI Editorial Critic vòng %d bỏ qua (%s).", refine_round, exc)
                    break

        if resolved:
            resolved = trim_tail_episode_preview(
                resolved,
                timeline_atoms,
                duration_sec=dur,
                shot_catalog=shot_catalog,
            )
            resolved = enforce_anti_strike_breathing_gaps(
                resolved,
                timeline_atoms,
                duration_sec=dur,
                shot_catalog=shot_catalog,
                target_chunk_src_sec=19.0,
                max_chunk_src_sec=20.0,
                min_skip_gap_sec=2.8,
                max_skip_gap_sec=4.5,
                min_subblock_src_sec=11.0,
                run_index=run_index,
            )
            resolved = apply_safe_final_tail_pad(
                resolved,
                timeline_atoms,
                duration_sec=dur,
                final_speed=spd,
                target_out_tail_sec=0.45,
                target_src_budget=target_src_sec,
            )

        # Emergency fallback only if LLM completely failed to return any valid segment
        if not resolved:
            s0 = round(dur * max(0.0, (1.0 - pct / 100.0) * 0.25), 3)
            e0 = round(min(dur, s0 + target_src_sec), 3)
            resolved = [{
                "start_idx": 1,
                "end_idx": len(timeline_atoms),
                "src_start": s0,
                "src_end": e0,
                "role": "core_scene",
                "summary": "Nội dung thu gọn dự phòng",
            }]
            warnings.append("AI không trả về phân đoạn hợp lệ; đã dùng đoạn liên tục dự phòng.")

        blocks: list[SelectedBlock] = []
        cursor_out = 0.0
        actual_src_total = 0.0
        for b_idx, seg in enumerate(resolved, start=1):
            s_s = round(float(seg["src_start"]), 3)
            s_e = round(float(seg["src_end"]), 3)
            s_dur = max(0.3, s_e - s_s)
            o_dur = round(s_dur / spd, 3)
            blocks.append(
                SelectedBlock(
                    block_index=b_idx,
                    source_index=1,
                    source_id="V1",
                    source_video=source_video,
                    src_start=s_s,
                    src_end=s_e,
                    out_start=round(cursor_out, 3),
                    out_end=round(cursor_out + o_dur, 3),
                    speed=spd,
                    role=str(seg.get("role") or "core_scene"),
                    summary=str(seg.get("summary") or "")[:240],
                    chapter_ids=[int(seg["start_idx"]), int(seg["end_idx"])],
                )
            )
            cursor_out += o_dur
            actual_src_total += s_dur

        rel_diff = abs(actual_src_total - target_src_sec) / max(1.0, target_src_sec)
        if rel_diff > 0.15:
            warnings.append(
                f"Để giữ trọn mạch câu chuyện & kết cục tự nhiên, thời lượng gốc giữ lại là {actual_src_total:.1f}s (mục tiêu {target_src_sec:.1f}s, lệch {rel_diff*100:.0f}%)."
            )

        plan = SelectionPlan(
            mode=mode_label,
            total_source_dur_sec=round(dur, 3),
            keep_percent=pct,
            target_src_dur_sec=round(target_src_sec, 3),
            actual_src_dur_sec=round(actual_src_total, 3),
            final_speed=spd,
            est_output_dur_sec=round(cursor_out, 3),
            max_segments_ceiling=len(blocks),
            min_block_sec=round(min((b.src_duration_sec for b in blocks), default=0.0), 2),
            blocks=blocks,
            warnings=warnings,
            title=gen_title,
        )
        atomic_write_json(job_path / "condense_plan.json", plan.to_dict())
        return plan

    def plan_multi_videos(
        self,
        job_dir: str | Path,
        kept_items: list[dict[str, Any]],
        merged_catalog: dict[str, Any],
        packed_sheets_dir: str | Path,
        cues_by_source: dict[int, list[dict[str, Any]]],
        keep_percent: float = 50.0,
        final_speed: float = 1.0,
        max_quality_ai: bool = False,
    ) -> SelectionPlan:
        """Select AT MOST ONE continuous best block per source video across `V1..Vn`."""
        job_path = Path(job_dir)
        n_src = len(kept_items)
        total_dur = sum(float(it["media"]["duration_sec"]) for it in kept_items)

        meta_lines = []
        for idx, it in enumerate(kept_items, start=1):
            md = it["media"]
            d_i = float(md["duration_sec"])
            cues_i = cues_by_source.get(idx) or []
            sample_txt = " ".join(c["text"] for c in cues_i[:12])[:180]
            meta_lines.append(
                f"- V{idx} (dài {d_i:.1f}s): title='{md['title'][:70]}'"
                + (f" | thoại='{sample_txt}'" if sample_txt else "")
            )

        sys_p = (
            "Bạn là Đạo Diễn Tuyển Tập Video Gốc (Multi-Clip Smart Condenser — GIỮ NGUYÊN TIẾNG GỐC, CÓ HOOK MỞ ĐẦU!).\n"
            "1. **ĐOẠN HOOK MỞ ĐẦU (`opening_hook` — BẮT BUỘC):** Chọn ĐÚNG 1 khoảnh khắc sốc / kịch tính / gây tò mò nhất (dài **4.0–7.0 giây**) "
            "từ **`V1`** (ưu tiên đoạn cao trào giữa–cuối của `V1`, tránh trùng đúng 3 giây đầu tiên của `V1`) để đẩy lên làm **Hook Flash-Forward ngay giây `00:00`** khóa chân người xem & khác hẳn các tool ghép xuôi thông thường!\n"
            "2. **TUYỂN TẬP CHÍNH (`picks`):** Với MỖI video `V1..Vn`, chọn **ĐÚNG 1 ĐOẠN LIỀN MẠCH DUY NHẤT (`best_start` → `best_end`)** chứa trọn phần hấp dẫn nhất + phản ứng/kết quả (cắt bỏ đoạn chờ/chào hỏi/quảng cáo rườm rà ở đầu/cuối, ưu tiên gọn sắc ≤ 18s/clip nếu clip dài), và chấm `score` (1–10).\n"
            "Chỉ trả về JSON hợp lệ."
        )
        usr_p = (
            f"DANH SÁCH {n_src} VIDEO NGUỒN (Tổng {total_dur:.1f}s | Tỷ lệ giữ mong muốn: {keep_percent:.0f}%):\n"
            + "\n".join(meta_lines)
            + "\n\nTRẢ VỀ JSON:\n"
            "{\n"
            '  "condensed_title": "Tiêu đề hấp dẫn cho bản tổng hợp",\n'
            '  "opening_hook": {"video": "V1", "hook_start": 10.0, "hook_end": 15.0, "summary": "Khoảnh khắc sốc mở đầu 4-7s"},\n'
            '  "picks": [\n'
            '    {"video": "V1", "best_start": 0.0, "best_end": 18.0, "protected_start": 2.0, "protected_end": 17.0, "score": 9.0, "summary": "Khoảnh khắc đắt nhất V1"}\n'
            "  ]\n"
            "}"
        )

        picks_by_vk: dict[str, dict[str, Any]] = {}
        ai_opening_hook: dict[str, Any] = {}
        gen_title = kept_items[0]["media"]["title"]
        try:
            res = self.llm.ask_json(
                sys_p,
                usr_p,
                job_dir=str(job_path),
                sheets_dir=str(packed_sheets_dir),
                prefer_tier=("high" if max_quality_ai else "medium"),
            )
            if isinstance(res, dict):
                if str(res.get("condensed_title") or "").strip():
                    gen_title = str(res["condensed_title"]).strip()
                if isinstance(res.get("opening_hook"), dict):
                    ai_opening_hook = res["opening_hook"]
                for p in res.get("picks") or []:
                    if isinstance(p, dict) and p.get("video"):
                        picks_by_vk[str(p["video"]).strip().upper()] = p
        except Exception as exc:
            logger.warning("⚠️ Multi-Condense AI lỗi (%s), dùng chọn tự động đoạn giữa/đỉnh.", exc)

        chapters: list[MacroChapter] = []
        target_ratio = max(0.15, min(0.95, (keep_percent / 100.0) * max(1.0, final_speed)))
        for idx, it in enumerate(kept_items, start=1):
            vk = f"V{idx}"
            md = it["media"]
            d_i = max(2.0, float(md["duration_sec"]))
            atoms_i = build_utterance_atoms(cues_by_source.get(idx) or [], d_i, source_id=vk)
            cat_i = it.get("catalog") or it.get("cat") or {}
            cuts_i = [
                float(s["start"]) for s in (cat_i.get("shots") or []) if isinstance(s, dict)
            ] + [
                float(s["end"]) for s in (cat_i.get("shots") or []) if isinstance(s, dict)
            ]
            pk = picks_by_vk.get(vk) or {}
            want_i = max(4.0, min(d_i, d_i * target_ratio))
            if pk:
                bs = max(0.0, min(d_i, float(pk.get("best_start") or 0.0)))
                be = max(bs + 1.5, min(d_i, float(pk.get("best_end") or d_i)))
                ps = max(bs, min(be, float(pk.get("protected_start") or bs)))
                pe = max(ps + 1.0, min(be, float(pk.get("protected_end") or be)))
                sc = max(1.0, min(10.0, float(pk.get("score") or 7.5)))
                summ = str(pk.get("summary") or md["title"][:60])
            else:
                # Default single unbroken block biased toward action/reaction core
                bs = round(max(0.0, (d_i - want_i) * 0.35), 3)
                be = round(min(d_i, bs + want_i), 3)
                ps, pe = bs, be
                sc = 8.5 if idx == 1 else 7.5
                summ = md["title"][:60]

            prot = [ProtectedSpan(ps, pe, "clip_highlight")]
            wins = generate_chapter_trim_windows(
                0.0 if bs <= 2.0 else bs,
                d_i if be >= d_i - 2.0 else be,
                prot,
                atoms_i,
                cuts_i,
                d_i,
                min_block_sec=min(d_i, max(3.5, want_i * 0.7)),
            )
            chapters.append(
                MacroChapter(
                    chapter_id=idx,
                    source_index=idx,
                    source_id=vk,
                    source_video=str(md["source_video"]),
                    start_sec=wins[0].start_sec,
                    end_sec=wins[0].end_sec,
                    role="climax_scene" if idx == 1 else "core_scene",
                    score=sc,
                    summary=summ,
                    protected_spans=prot,
                    candidate_windows=wins,
                    depends_on=[],
                )
            )

        plan = solve_long_block_plan(
            chapters=chapters,
            total_src_dur=total_dur,
            keep_percent=keep_percent,
            final_speed=final_speed,
            is_multi_source=True,
            source_count=n_src,
            title=gen_title,
            mode_label="multi_condense",
        )

        # Prepend Flash-Forward Opening Hook (4.0-7.0s) from V1 (or AI-chosen clip) at 00:00!
        if plan.blocks and kept_items:
            hook_idx = 1
            if ai_opening_hook.get("video"):
                m_vk = re.search(r"(\d+)", str(ai_opening_hook.get("video")))
                if m_vk:
                    cand_i = int(m_vk.group(1))
                    if 1 <= cand_i <= len(kept_items):
                        hook_idx = cand_i
            hk_item = kept_items[hook_idx - 1]
            hk_md = hk_item["media"]
            hk_dur = max(2.0, float(hk_md.get("duration_sec") or 2.0))
            if hk_dur >= 10.0:
                raw_hs = ai_opening_hook.get("hook_start")
                raw_he = ai_opening_hook.get("hook_end")
                if raw_hs is not None and raw_he is not None:
                    hs = max(0.0, min(hk_dur - 3.5, float(raw_hs)))
                    he = max(hs + 3.5, min(hk_dur, float(raw_he)))
                    if he - hs > 7.5:
                        he = min(hk_dur, hs + 6.0)
                else:
                    # Deterministic fallback: pick 5.0s peak slice around 60% of V1
                    hs = round(min(hk_dur - 5.0, max(2.5, hk_dur * 0.58)), 3)
                    he = round(min(hk_dur, hs + 5.0), 3)
                # Avoid exact duplicate with the very start of block 0 if from same video
                b0 = plan.blocks[0]
                if not (b0.source_index == hook_idx and abs(b0.src_start - hs) < 2.0):
                    hook_blk = SelectedBlock(
                        block_index=0,
                        source_index=hook_idx,
                        source_id=f"V{hook_idx}",
                        source_video=str(hk_md["source_video"]),
                        src_start=round(hs, 3),
                        src_end=round(he, 3),
                        role="hook_flash",
                        summary=str(ai_opening_hook.get("summary") or f"Hook mở đầu từ V{hook_idx}"),
                    )
                    plan.blocks.insert(0, hook_blk)
                    for b_i, blk in enumerate(plan.blocks, start=1):
                        blk.block_index = b_i
                    plan.kept_src_sec = round(sum(max(0.0, b.src_end - b.src_start) for b in plan.blocks), 3)
                    plan.est_out_sec = round(plan.kept_src_sec / max(0.5, float(final_speed or 1.0)), 3)
                    logger.info(
                        "🔥 [Multi-Condense Hook] Đã chèn đoạn Hook Flash-Forward lên 00:00: V%d [%.1fs→%.1fs] (%.1fs)",
                        hook_idx,
                        hs,
                        he,
                        he - hs,
                    )

        atomic_write_json(job_path / "condense_plan.json", plan.to_dict())
        return plan
