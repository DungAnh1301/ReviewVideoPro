"""Unified Narrative Policy & 3-Gate Validators (`P0-3`) for ReviewVideo Pro.

Single source of truth mapping `mode -> NarrativePolicy` across all 3 modes:
- `chronological` (1-link With-Sub movie/story review)
- `non_linear` (1-link No-Sub visual highlight)
- `multi_compilation` (Multi-link TikTok / YouTube Shorts compilation)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

_LANG_WPS: dict[str, float] = {
    "vi": 4.0,
    "en": 2.75,
    "ja": 4.5,
    "ko": 3.8,
}

_STOP_WORDS_COMMON: frozenset[str] = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "being", "that", "this",
    "it", "its", "he", "she", "they", "we", "you", "his", "her", "their", "our", "your",
    "there", "here", "then", "now", "when", "while", "into", "onto", "over", "under",
    "và", "của", "là", "có", "trong", "cho", "với", "một", "những", "các", "được",
    "đang", "đã", "sẽ", "không", "này", "đó", "khi", "thì", "mà", "nhưng", "lại",
})

COMPILATION_MICRO_ANGLES: tuple[str, ...] = (
    "contrast_with_prev",
    "location_difficulty",
    "expression_shift",
    "tool_or_technique",
    "quick_payoff",
    "observer_reaction",
    "unexpected_speed",
)


@dataclass(frozen=True)
class NarrativePolicy:
    mode: str
    allow_flash_forward_hook: bool
    require_chronological_body: bool
    strict_source_isolation: bool
    hero_source_weight: float
    preserve_strong_opening: bool
    max_setup_word_ratio: float
    min_climax_word_ratio: float
    max_reaction_future_sec: float
    require_payoff_ending: bool
    rotate_micro_angles: bool


_POLICIES: dict[str, NarrativePolicy] = {
    "chronological": NarrativePolicy(
        mode="chronological",
        allow_flash_forward_hook=True,
        require_chronological_body=True,
        strict_source_isolation=True,
        hero_source_weight=1.0,
        preserve_strong_opening=False,
        max_setup_word_ratio=0.40,
        min_climax_word_ratio=0.45,
        max_reaction_future_sec=12.0,
        require_payoff_ending=True,
        rotate_micro_angles=False,
    ),
    "non_linear": NarrativePolicy(
        mode="non_linear",
        allow_flash_forward_hook=True,
        require_chronological_body=False,
        strict_source_isolation=True,
        hero_source_weight=1.0,
        preserve_strong_opening=True,
        max_setup_word_ratio=0.30,
        min_climax_word_ratio=0.55,
        max_reaction_future_sec=9999.0,
        require_payoff_ending=True,
        rotate_micro_angles=False,
    ),
    "multi_compilation": NarrativePolicy(
        mode="multi_compilation",
        allow_flash_forward_hook=True,
        require_chronological_body=True,
        strict_source_isolation=True,
        hero_source_weight=1.5,
        preserve_strong_opening=True,
        max_setup_word_ratio=0.25,
        min_climax_word_ratio=0.60,
        max_reaction_future_sec=9999.0,
        require_payoff_ending=True,
        rotate_micro_angles=True,
    ),
}


def get_narrative_policy(mode: str) -> NarrativePolicy:
    key = (mode or "chronological").strip().lower()
    return _POLICIES.get(key, _POLICIES["chronological"])


def check_chronological_causality(
    planned_beats: list[dict[str, Any]],
    policy: NarrativePolicy,
    hook_beat_count: int = 1,
) -> list[str]:
    """Detect `CHRONO_BACKWARD_JUMP` or `REACTION_FROM_FUTURE` across ALL sources & segments."""
    if not policy.require_chronological_body:
        return []
    errs: list[str] = []
    last_end_by_src: dict[str, float] = {}
    for idx, b in enumerate(planned_beats, start=1):
        if idx <= hook_beat_count:
            continue
        shots = b.get("planned_shots") or []
        if not shots:
            continue
        for s_idx, s in enumerate(shots):
            if not isinstance(s, dict):
                continue
            cur_src = str(s.get("source_id") or s.get("source_video") or "V1")
            try:
                cur_start = float(s.get("src_start") or 0.0)
                cur_end = float(s.get("src_end") or cur_start)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(cur_start) and math.isfinite(cur_end)):
                continue
            prev_end = last_end_by_src.get(cur_src)
            if prev_end is not None and cur_start < prev_end - 2.0:
                errs.append(
                    f"CHRONO_BACKWARD_JUMP:beat={b.get('beat_id', idx)}:src={cur_src}:cur={cur_start:.1f}s<prev={prev_end:.1f}s"
                )
            if s_idx > 0:
                prev_s = shots[s_idx - 1]
                prev_s_src = str(prev_s.get("source_id") or prev_s.get("source_video") or "V1")
                if prev_s_src == cur_src:
                    jump = cur_start - float(prev_s.get("src_end") or 0.0)
                    if jump > policy.max_reaction_future_sec:
                        errs.append(f"REACTION_FROM_FUTURE:beat={b.get('beat_id', idx)}:jump={jump:.1f}s")
            if prev_end is None or cur_end > prev_end:
                last_end_by_src[cur_src] = cur_end
    return errs


def _union_intervals_duration(intervals: list[tuple[float, float]]) -> float:
    """Compute exact non-overlapping union duration of finite [start, end] intervals."""
    clean: list[tuple[float, float]] = []
    for s, e in intervals:
        try:
            fs, fe = float(s), float(e)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fs) and math.isfinite(fe) and fe > fs and fs >= 0.0:
            clean.append((fs, fe))
    if not clean:
        return 0.0
    clean.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = [[clean[0][0], clean[0][1]]]
    for s, e in clean[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return round(sum(m[1] - m[0] for m in merged), 3)


def allocate_compilation_budgets(
    shot_groups: list[dict[str, Any]],
    shot_catalog: dict[str, Any],
    user_target_sec: float,
    language: str = "en",
    unusable_shot_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Deterministic Per-Source Visual Allocator for `multi_compilation` (Video #2 Sol R5 contract).

    Computes `U_k` strictly from the union of non-overlapping usable shots inside valid `shot_groups`
    (NEVER raw file duration!). Returns per-source `max_out_sec` (ceiling, NOT quota), `beat_range`,
    `max_words`, and `effective_target_sec <= user_target_sec`.
    """
    unusable = unusable_shot_ids or set()
    shot_map = {
        str(s["shot_id"]): s
        for s in (shot_catalog.get("shots") or [])
        if isinstance(s, dict) and s.get("shot_id") and s.get("usable", True) and str(s["shot_id"]) not in unusable
    }
    intervals_by_vk: dict[str, list[tuple[float, float]]] = {}
    for g in shot_groups or []:
        if not isinstance(g, dict) or g.get("is_junk_or_promo"):
            continue
        for sid in (g.get("shot_ids") or []):
            sid_s = str(sid)
            sh = shot_map.get(sid_s)
            if not sh:
                continue
            vk = sid_s.split("_")[0] if "_" in sid_s else "V1"
            intervals_by_vk.setdefault(vk, []).append((float(sh.get("start") or 0.0), float(sh.get("end") or 0.0)))

    def _vk_sort(k: str) -> tuple[int, str]:
        return (int(k[1:]) if k.startswith("V") and k[1:].isdigit() else 999, k)

    wps = _LANG_WPS.get((language or "en").strip().lower()[:2], 2.75)
    per_source: dict[str, dict[str, Any]] = {}
    for vk in sorted(intervals_by_vk.keys(), key=_vk_sort):
        u_k = _union_intervals_duration(intervals_by_vk[vk])
        if u_k < 2.0:
            per_source[vk] = {
                "usable_sec": u_k,
                "max_out_sec": 0.0,
                "beat_range": [0, 0],
                "max_words": 0,
            }
            continue
        is_hero = (vk == "V1")
        if is_hero:
            cap_k = 34.0
            alpha = 0.80
            b_range = [2, 4] if u_k >= 18.0 else [1, 2]
        elif u_k < 20.0:
            cap_k = 13.0
            alpha = 0.78
            b_range = [1, 2]
        elif u_k < 45.0:
            cap_k = 22.0
            alpha = 0.75
            b_range = [1, 2]
        else:
            cap_k = 28.0
            alpha = 0.72
            b_range = [2, 3]
        max_out = round(min(u_k * alpha, cap_k), 2)
        per_source[vk] = {
            "usable_sec": round(u_k, 2),
            "max_out_sec": max_out,
            "beat_range": b_range,
            "max_words": max(6, int(round(max_out * wps))),
        }

    total_feasible = round(sum(v["max_out_sec"] for v in per_source.values()), 2)
    if user_target_sec is None:
        user_cap = 60.0
    else:
        try:
            user_cap = float(user_target_sec)
            if not math.isfinite(user_cap) or user_cap < 0.0:
                user_cap = 0.0
        except (TypeError, ValueError):
            user_cap = 0.0

    effective_target = round(min(user_cap, total_feasible), 2) if (total_feasible > 0 and user_cap > 0) else 0.0

    if effective_target == 0.0:
        for info in per_source.values():
            info["max_out_sec"] = 0.0
            info["max_words"] = 0
            info["beat_range"] = [0, 0]
    elif total_feasible > effective_target and total_feasible > 0:
        ratio = effective_target / total_feasible
        for info in per_source.values():
            orig = info["max_out_sec"]
            if orig > 0:
                scaled = math.floor(min(orig, orig * ratio) * 100.0) / 100.0
                info["max_out_sec"] = scaled
                info["max_words"] = int(math.floor(scaled * wps)) if scaled > 0 else 0
                if scaled < 1.5:
                    info["beat_range"] = [0, 0]
                elif scaled < 9.0:
                    info["beat_range"] = [1, 1]
                elif scaled < 16.0:
                    info["beat_range"] = [1, 2]

    return {
        "effective_target_sec": effective_target,
        "total_usable_sec": round(sum(v["usable_sec"] for v in per_source.values()), 2),
        "total_max_words": sum(v["max_words"] for v in per_source.values()),
        "per_source": per_source,
    }


_OFF_TOPIC_COMPILATION_RE = re.compile(
    r"\b(?:aftercare|healing\s+instructions?|speaker\s+discussing|presenter\s+points|talking[\s\-]+head|"
    r"q\s*&\s*a|youtube\s+award|silver\s+(?:play|award)|decorated\s+cakes?|\d+k\s+followers?|"
    r"instagram\s+cake|reception\s+desk|coworkers?\s+gesturing)\b",
    re.IGNORECASE,
)
_GRAPHIC_HOOK_RE = re.compile(
    r"\b(?:needle\s+(?:pierc|enter|through|inside|stick|stuck)|cannula|hollow\s+needle|"
    r"blood|bleeding|syringe|scalpel|kim\s+đâm|kim\s+xuyên)\b",
    re.IGNORECASE,
)


def filter_compilation_groups_and_hooks(
    shot_groups: list[dict[str, Any]],
    best_hook_shot_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filter out off-topic lecture/follower-cake clips in compilations and keep raw needle close-ups out of 0:00 Hook."""
    groups = [dict(g) for g in (shot_groups or []) if isinstance(g, dict)]
    if not groups:
        return groups, list(best_hook_shot_ids or [])

    on_topic: list[dict[str, Any]] = []
    graphic_sids: set[str] = set()
    off_topic_sids: set[str] = set()

    for g in groups:
        blob = " ".join(
            str(g.get(k) or "")
            for k in ("summary", "description", "visual_description", "action", "notes", "visual_role")
        )
        sids = [str(s) for s in (g.get("shot_ids") or []) if s]
        if _GRAPHIC_HOOK_RE.search(blob):
            graphic_sids.update(sids)
        if _OFF_TOPIC_COMPILATION_RE.search(blob):
            off_topic_sids.update(sids)
        else:
            on_topic.append(g)

    kept_groups = on_topic if len(on_topic) >= 4 else groups
    raw_hooks = [str(s) for s in (best_hook_shot_ids or []) if s]
    safe_hooks = [s for s in raw_hooks if s not in graphic_sids and s not in off_topic_sids]
    if not safe_hooks:
        # Pick clean reaction/setup shots from kept_groups that don't match graphic needle keywords
        for g in kept_groups:
            for sid in (g.get("shot_ids") or []):
                sid_s = str(sid)
                if sid_s and sid_s not in graphic_sids and sid_s not in safe_hooks:
                    safe_hooks.append(sid_s)
                if len(safe_hooks) >= 4:
                    break
            if len(safe_hooks) >= 4:
                break
    return kept_groups, (safe_hooks or raw_hooks)


def sanitize_groups_against_forbidden(
    shot_groups: list[dict[str, Any]],
    shot_catalog: dict[str, Any] | None = None,
    unusable_shot_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Prune unusable/outro/black shots out of every shot_group and recompute clean bounds & clean_duration_sec."""
    unusable = set(str(x) for x in (unusable_shot_ids or set()) if x)
    raw_shots = (shot_catalog or {}).get("shots") or []
    shot_map: dict[str, dict[str, Any]] = {}
    hard_forbidden_ids: set[str] = set(unusable)
    for s in raw_shots:
        if not isinstance(s, dict) or not s.get("shot_id"):
            continue
        sid = str(s["shot_id"])
        shot_map[sid] = s
        u_reason = str(s.get("unusable_reason") or "").strip().lower()
        if (not s.get("usable", True)) and u_reason != "too_short":
            hard_forbidden_ids.add(sid)

    cleaned_groups: list[dict[str, Any]] = []
    for g in shot_groups or []:
        if not isinstance(g, dict) or g.get("is_junk_or_promo"):
            continue
        orig_sids = [str(sid) for sid in (g.get("shot_ids") or []) if str(sid)]
        kept_sids = [sid for sid in orig_sids if sid not in hard_forbidden_ids and (not shot_map or sid in shot_map)]
        if orig_sids and not kept_sids:
            continue
        ng = dict(g)
        if kept_sids and shot_map:
            ng["shot_ids"] = kept_sids
            starts = [float(shot_map[sid].get("clean_start", shot_map[sid].get("start", 0.0))) for sid in kept_sids]
            ends = [float(shot_map[sid].get("clean_end", shot_map[sid].get("end", 0.0))) for sid in kept_sids]
            ng["start"] = round(min(starts), 2)
            ng["end"] = round(max(ends), 2)
            ng["clean_duration_sec"] = _union_intervals_duration(list(zip(starts, ends)))
        else:
            gs = float(ng.get("start") or 0.0)
            ge = float(ng.get("end") or gs)
            ng["clean_duration_sec"] = round(max(0.0, ge - gs), 2)
        cleaned_groups.append(ng)
    return cleaned_groups


def allocate_single_nosub_budget(
    shot_groups: list[dict[str, Any]],
    user_target_sec: float,
    language: str = "en",
    min_va: int = 6,
    shot_catalog: dict[str, Any] | None = None,
    unusable_shot_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Deterministic Good-Footage Budget Allocator for 1-link No-Sub (`non_linear`).

    Prunes hard-forbidden/unusable shots (`S086` SUBSCRIBE, black, static) out of groups first,
    drops occluded/junk/low-appeal groups (`va <= 4` or `visual_role == 'occluded'`), computes exact
    non-overlapping union `U_good`, and caps `effective_target_sec = min(user_target_sec, U_good * 0.82)`.
    """
    sanitized_groups = sanitize_groups_against_forbidden(
        shot_groups=shot_groups,
        shot_catalog=shot_catalog,
        unusable_shot_ids=unusable_shot_ids,
    )
    good_groups: list[dict[str, Any]] = []
    good_intervals: list[tuple[float, float]] = []
    for g in sanitized_groups:
        v_role = str(g.get("visual_role") or "").strip().lower()
        if v_role == "occluded":
            continue
        raw_va = g.get("visual_appeal")
        try:
            va = int(raw_va) if raw_va is not None else 5
        except (TypeError, ValueError):
            va = 5
        if va <= 4:
            continue
        if va >= min_va or v_role == "before_setup":
            good_groups.append(g)
            s = float(g.get("start") or 0.0)
            e = float(g.get("end") or s)
            if e > s:
                good_intervals.append((s, e))

    u_good = _union_intervals_duration(good_intervals)
    user_cap = max(10.0, float(user_target_sec or 60.0))
    wps = _LANG_WPS.get((language or "en").strip().lower()[:2], 2.75)

    if u_good <= 0.0:
        return {
            "usable_good_sec": 0.0,
            "effective_target_sec": 0.0,
            "max_words": 0,
            "beat_range": [0, 0],
            "filtered_groups": [],
            "insufficient_footage": True,
        }

    eff_sec = round(min(user_cap, u_good * 0.78), 2)
    max_words = max(18, int(round(eff_sec * wps)))
    est_beats = max(4, min(28, int(round(eff_sec / 8.5))))
    return {
        "usable_good_sec": round(u_good, 2),
        "effective_target_sec": eff_sec,
        "max_words": max_words,
        "beat_range": [max(3, est_beats - 3), min(32, est_beats + 4)],
        "filtered_groups": good_groups,
        "insufficient_footage": False,
    }


def check_repeated_beats(
    beats: list[dict[str, Any]],
    jaccard_threshold: float = 0.65,
    filler_repeat_threshold: int = 3,
) -> list[str]:
    """Detect consecutive beat repetition AND normalized filler 3-gram/4-gram repetition (>= 3 times)."""
    errs: list[str] = []
    prev_tokens: set[str] = set()
    prev_new_info = ""
    ngram_counts: Counter[str] = Counter()

    for idx, b in enumerate(beats, start=1):
        if not isinstance(b, dict):
            continue
        nar_raw = str(b.get("narration") or "").strip().lower()
        nar_clean = re.sub(r"[^\w\s]", " ", nar_raw, flags=re.UNICODE)
        words = [w for w in nar_clean.split() if w]
        new_info = str(b.get("new_info") or "").strip().lower()
        tokens = {w for w in words if len(w) >= 3}

        if idx > 1:
            if new_info and prev_new_info and new_info == prev_new_info:
                errs.append(f"REPEATED_STATE_WITHOUT_INFORMATION:beat={b.get('beat_id', idx)}:same_new_info")
            elif tokens and prev_tokens:
                inter = len(tokens & prev_tokens)
                union = max(1, len(tokens | prev_tokens))
                if (inter / union) >= jaccard_threshold:
                    errs.append(f"REPEATED_STATE_WITHOUT_INFORMATION:beat={b.get('beat_id', idx)}:jaccard={inter/union:.2f}")

        # Collect content-bearing 3-grams (skip pure stopword phrases like "in the middle of")
        seen_in_beat: set[str] = set()
        for n in (3,):
            for i in range(0, max(0, len(words) - n + 1)):
                gram_words = words[i : i + n]
                content_words = [w for w in gram_words if w not in _STOP_WORDS_COMMON and len(w) >= 3]
                if len(content_words) < 2:
                    continue
                gram = " ".join(gram_words)
                if gram not in seen_in_beat:
                    ngram_counts[gram] += 1
                    seen_in_beat.add(gram)

        prev_tokens = tokens
        prev_new_info = new_info

    for phrase, cnt in ngram_counts.most_common(5):
        if cnt >= filler_repeat_threshold:
            errs.append(f"REPEATED_FILLER_PHRASE:phrase='{phrase}':count={cnt}")
    return errs


def assign_compilation_micro_angles(source_count: int) -> list[str]:
    """Return a non-repeating rotation of micro_angles for V2..Vn in multi_compilation mode."""
    if source_count <= 1:
        return []
    angles: list[str] = []
    for i in range(source_count - 1):
        angles.append(COMPILATION_MICRO_ANGLES[i % len(COMPILATION_MICRO_ANGLES)])
    return angles
