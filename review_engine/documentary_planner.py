"""Mini-Documentary / Commentary 50/50 Hybrid Planner ("Phóng Sự Xen Kẽ").

Alternates tightly between:
  - `soundbite` (🔊 Original Audio + synced original video, 4–13s each, ~50% total):
      Punchy real-speech quotes, emotional reactions, or iconic real-world sound moments
      snapped to complete sentence boundaries.
  - `narrator` (🎙️ AI/Custom Voiceover + rapid 2–4s non-linear B-Roll Atomic Shots, 6–12s each, ~50% total):
      Engaging human documentary commentary that frames context, asks curiosity questions,
      and cuts rapidly across multiple distinct camera angles/moments (breaking both audio
      and visual fingerprints for transformative Fair Use).
"""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Any

from core.config_manager import atomic_write_json
from review_engine.llm_client import LLMClient

logger = logging.getLogger("DocumentaryPlanner")


def _fmt_ts(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def _snap_soundbite_to_cues(
    start_sec: float,
    end_sec: float,
    cues: list[dict[str, Any]],
    total_dur: float,
    min_sec: float = 4.0,
    max_sec: float = 13.0,
) -> tuple[float, float, str]:
    """Snap `[start_sec, end_sec]` cleanly to complete transcript cues without slicing mid-word."""
    s0 = max(0.0, min(total_dur - 1.0, float(start_sec)))
    s1 = max(s0 + min_sec, min(total_dur, float(end_sec)))
    if s1 - s0 > max_sec:
        s1 = s0 + max_sec

    if not cues:
        return round(s0, 3), round(s1, 3), ""

    # Collect cues overlapping the requested window
    overlapping = [
        c for c in cues
        if float(c.get("end") or 0.0) > s0 + 0.2 and float(c.get("start") or 0.0) < s1 - 0.2
    ]
    if not overlapping:
        return round(s0, 3), round(s1, 3), ""

    snapped_s = max(0.0, float(overlapping[0].get("start") or s0) - 0.12)
    # Strictly enforce max_sec even when the very first SRT cue itself exceeds max_sec
    first_end = float(overlapping[0].get("end") or s1) + 0.15
    snapped_e = min(snapped_s + max_sec, first_end)
    picked_texts = [str(overlapping[0].get("text") or "").strip()]

    if first_end - snapped_s <= max_sec:
        for c in overlapping[1:]:
            ce = float(c.get("end") or 0.0) + 0.15
            if ce - snapped_s <= max_sec:
                snapped_e = ce
                picked_texts.append(str(c.get("text") or "").strip())
            else:
                break

    # Ensure minimum duration if a single short cue was selected
    if snapped_e - snapped_s < min_sec:
        snapped_e = min(total_dur, snapped_s + min_sec)
    snapped_e = min(total_dur, snapped_s + max_sec, snapped_e)
    return round(snapped_s, 3), round(snapped_e, 3), " ".join(t for t in picked_texts if t).strip()


def _norm_shot_id(val: Any) -> str:
    s = str(val or "").strip().upper()
    if not s:
        return ""
    if s.isdigit():
        return f"S{int(s):03d}"
    return s


def _pick_broll_shots(
    preferred_ids: list[str],
    shot_catalog: dict[str, Any] | list[dict[str, Any]],
    avoid_ranges: list[tuple[float, float]],
    used_counts: dict[str, int],
    target_sec: float,
    rng: random.Random,
    story_anchor_sec: float = 0.0,
    story_ceiling_sec: float = 0.0,
    total_src_dur: float = 0.0,
) -> list[dict[str, Any]]:
    """Select rapid B-Roll Atomic Shots (2.0–3.8s each) locked to the chronological story window (zero climax spoilers)."""
    shots_list = shot_catalog.get("shots", []) if isinstance(shot_catalog, dict) else (shot_catalog or [])
    valid_by_id = {
        _norm_shot_id(s.get("shot_id")): s
        for s in shots_list
        if _norm_shot_id(s.get("shot_id")) and s.get("usable", True) and float(s.get("duration") or 0.0) >= 1.5
    }
    if not valid_by_id:
        valid_by_id = {
            _norm_shot_id(s.get("shot_id")): s
            for s in shots_list
            if _norm_shot_id(s.get("shot_id")) and float(s.get("duration") or 0.0) >= 1.0
        }

    def _shot_bounds(shot: dict[str, Any]) -> tuple[float, float]:
        ss = float(shot.get("clean_start") if shot.get("clean_start") is not None else (shot.get("start") or 0.0))
        se = float(shot.get("clean_end") if shot.get("clean_end") is not None else (shot.get("end") or 0.0))
        return ss, se

    def _overlaps_avoid(shot: dict[str, Any]) -> bool:
        ss, se = _shot_bounds(shot)
        for a0, a1 in avoid_ranges:
            if min(se, a1) - max(ss, a0) > 1.2:
                return True
        return False

    # Anti-Spoiler Ceiling: while narrating early/mid acts, never pull auto-fill B-Roll from past `story_ceiling_sec`
    eff_ceiling = story_ceiling_sec if story_ceiling_sec > 0.0 else total_src_dur
    win_radius = max(25.0, total_src_dur * 0.18) if total_src_dur > 0 else 60.0

    def _spoils_future(shot: dict[str, Any]) -> bool:
        if eff_ceiling <= 0.0 or total_src_dur <= 30.0:
            return False
        ss, _ = _shot_bounds(shot)
        return ss > eff_ceiling

    chosen: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    acc_dur = 0.0
    need_dur = max(4.5, float(target_sec) * 1.20)

    # 1) Honor AI-selected shot_ids first (if usable, non-overlapping, and non-spoiling)
    for raw_sid in preferred_ids:
        sid = _norm_shot_id(raw_sid)
        s = valid_by_id.get(sid)
        if not s or sid in seen_local:
            continue
        if (_overlaps_avoid(s) or _spoils_future(s)) and len(valid_by_id) > 8:
            continue
        chosen.append(s)
        seen_local.add(sid)
        used_counts[sid] = used_counts.get(sid, 0) + 1
        ss, se = _shot_bounds(s)
        acc_dur += min(20.0, max(1.5, se - ss))
        if acc_dur >= need_dur:
            break

    # 2) Fill remaining B-Roll budget strictly preferring the local chronological story neighborhood (natural scene lengths, max 20s/scene)!
    if acc_dur < need_dur:
        pool = [
            s for sid, s in valid_by_id.items()
            if sid not in seen_local and not _overlaps_avoid(s) and not _spoils_future(s)
        ]
        if len(pool) < 1:
            pool = [
                s for sid, s in valid_by_id.items()
                if sid not in seen_local and not _overlaps_avoid(s)
            ]
        if not pool:
            pool = [s for sid, s in valid_by_id.items() if sid not in seen_local]

        def _rank_key(shot: dict[str, Any]) -> tuple[int, int, float, float]:
            sid = _norm_shot_id(shot.get("shot_id"))
            ss, _ = _shot_bounds(shot)
            dist = abs(ss - story_anchor_sec) if story_anchor_sec > 0 else 0.0
            outside_local = 0 if dist <= win_radius else 1
            return (used_counts.get(sid, 0), outside_local, round(dist / max(1.0, win_radius), 2), rng.random())

        pool.sort(key=_rank_key)
        for s in pool:
            sid = _norm_shot_id(s.get("shot_id"))
            chosen.append(s)
            seen_local.add(sid)
            used_counts[sid] = used_counts.get(sid, 0) + 1
            ss, se = _shot_bounds(s)
            acc_dur += min(20.0, max(1.5, se - ss))
            if acc_dur >= need_dur:
                break

    return chosen


class DocumentaryPlanner:
    """Plans a 50/50 Mini-Documentary alternating Narrator VO + B-Roll with Original Soundbites."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(
        self,
        comprehension: dict[str, Any],
        shot_catalog: list[dict[str, Any]],
        transcript_cues: list[dict[str, Any]],
        total_src_dur: float,
        target_duration_sec: float,
        target_language: str = "English",
        narration_ratio: float = 0.50,
        job_dir: Path | None = None,
        run_index: int = 1,
    ) -> dict[str, Any]:
        """Generate & validate an alternating Ping-Pong documentary script + visual plan."""
        rng = random.Random(f"doc5050_{int(total_src_dur)}_{run_index}")
        eff_target = max(45.0, min(total_src_dur * 0.85, float(target_duration_sec or 150.0)))
        narr_ratio = max(0.35, min(0.65, float(narration_ratio or 0.50)))
        target_narr_sec = eff_target * narr_ratio
        target_sb_sec = eff_target * (1.0 - narr_ratio)

        # Calm chapter-paced rhythm: ~40-50s per (Narrator + Soundbite) chapter!
        # A 3-minute (180s) video has ONLY 3-4 clean switches instead of 18-24 dizzying micro-cuts:
        #   - Opening Cold Open Soundbite: 4-7s
        #   - Each Narrator chapter: ~18-32s (~48-85 words) with smooth 3.0-4.8s B-Roll shots
        #   - Each Soundbite chapter: ~12-20s (capped <= 20s for safety & complete scene flow)
        num_pairs = max(2, min(7, int(round(eff_target / 44.0))))
        words_per_sec = 2.55 if "english" in target_language.lower() else 3.1
        words_per_narr = max(35, min(85, int(round((target_narr_sec / num_pairs) * words_per_sec))))

        # Compact digest of story + transcript + usable shots for the AI Director
        groups = comprehension.get("shot_groups") or []
        group_lines = []
        for g in groups[:35]:
            sids = g.get("shot_ids") or []
            s_range = f"{_fmt_ts(float(g.get('start') or 0))}–{_fmt_ts(float(g.get('end') or 0))}"
            desc = str(g.get("summary") or g.get("visual_summary") or g.get("description") or "").strip()[:140]
            group_lines.append(f"[{s_range}] shots={sids[:6]} | {desc}")

        cue_lines = []
        step = max(1, len(transcript_cues) // 65)
        for c in transcript_cues[::step][:70]:
            t0 = float(c.get("start") or 0.0)
            t1 = float(c.get("end") or 0.0)
            txt = str(c.get("text") or "").strip()[:110]
            if txt:
                cue_lines.append(f"{t0:.1f}-{t1:.1f}s: {txt}")

        # Extract genre, archetype & tone from Pass 0.5 + Pass 1 so Documentary 50/50 adapts to the true content type!
        prof = comprehension.get("content_profile") if isinstance(comprehension.get("content_profile"), dict) else {}
        sb = comprehension.get("story_bible") if isinstance(comprehension.get("story_bible"), dict) else {}
        det_genre = str(prof.get("detected_genre") or "General").strip()
        sub_genre = str(prof.get("sub_genre") or "").strip()
        story_arch = str(sb.get("story_archetype") or prof.get("story_archetype") or "storytelling_doc").strip().lower()
        rec_tone = str(prof.get("recommended_tone") or "engaging, natural, insightful").strip()
        humor_ok = bool(prof.get("humor_allowed", True))
        core_premise = str(
            sb.get("core_premise")
            or prof.get("core_premise")
            or comprehension.get("story_summary")
            or comprehension.get("summary")
            or ""
        ).strip()[:600]
        curiosity_q = str(sb.get("central_curiosity_question") or "").strip()[:240]

        arch_style_map = {
            "action_drama": (
                "ARCHETYPE = REAL-LIFE ACTION / DRAMA (Explore With Us / High-Stakes Situational Doc): "
                "Frame real tension, motives, and turning points right before each real soundbite hits; let the original confrontation/action speak for itself."
            ),
            "explainer_guide": (
                "ARCHETYPE = INVESTIGATIVE EXPLAINER (Johnny Harris / Veritasium style): "
                "Lead with the central curiosity question, unpack the surprising mechanism or insight clearly, and use original soundbites as concrete proof—never force fake interpersonal drama."
            ),
            "commentary_review": (
                "ARCHETYPE = CREATOR COMMENTARY / CASE STUDY (SunnyV2 / Witty Analyst style): "
                "Deliver sharp perspective, irony, and human observation grounded directly in the real clips and quotes."
            ),
            "storytelling_doc": (
                "ARCHETYPE = CHARACTER & JOURNEY DOCUMENTARY (MagnatesMedia / Human Story style): "
                "Follow the human arc, emotional stakes, and craft/transformation smoothly across chapters."
            ),
        }
        arch_directive = arch_style_map.get(story_arch, arch_style_map["storytelling_doc"])
        tone_directive = (
            f"TONE & HUMOR GATE: Match `{rec_tone}` (Genre: `{det_genre}{' / ' + sub_genre if sub_genre else ''}`). "
            + (
                "Light observational wit grounded strictly in visible/audible facts is welcome—NEVER invent fictional off-screen stories."
                if humor_ok
                else "STRICT SERIOUS TONE (`humor_allowed=false`): Do NOT use jokes, sarcasm, or playful banter; keep respectful, gripping documentary gravity."
            )
        )

        sys_prompt = (
            "You are an elite YouTube Mini-Documentary & Storytelling Director.\n"
            f"- {arch_directive}\n"
            f"- {tone_directive}\n"
            "Your job is to build a CALM, COHESIVE 50/50 DOCUMENTARY SCRIPT with FEWER, LONGER CHAPTERS (NEVER choppy back-and-forth every 8 seconds!):\n"
            "  1) `soundbite` (ORIGINAL AUDIO + synced video, 12–20 seconds each — except the 4–7s Cold Open Hook): "
            "let the viewer stay inside each real moment long enough to feel the emotion, dialogue, or action naturally.\n"
            "  2) `narrator` (VOICEOVER + smooth B-Roll, 18–32 seconds each): unhurried, engaging human documentary "
            "storytelling that builds full context, explains the stakes, and smoothly bridges into the next real scene.\n\n"
            "STRICT RULES:\n"
            f"- Language for narrator lines: **{target_language}**.\n"
            f"- Build ONLY {num_pairs * 2} blocks total ({num_pairs} chapters: 1 short 4–7s Cold Open `soundbite` FIRST, then "
            "`narrator` (20-30s) -> `soundbite` (12-20s) -> `narrator` (20-30s) -> `soundbite` (12-20s)... ending on the real payoff).\n"
            f"- Each `narrator` block should be ~{words_per_narr} words (calm, natural, entertaining human storytelling; "
            "NO robotic 'In this video', NO AI clichés like 'Not just X, it is Y' or em-dashes, and NEVER repeat what the soundbite just said).\n"
            "- For every `narrator` block, choose matching natural `broll_shot_ids` from the shot list that fit the CURRENT chapter of the story (let each natural scene play cleanly up to 20s max — NO artificial rapid chopping; NEVER spoil the final ending early, and do NOT duplicate the adjacent soundbite).\n"
            "- Every body `soundbite` block MUST stay between 10s and 20.0s (`src_end - src_start <= 20.0`) so scenes feel complete without running overly long.\n"
            "- Return ONLY valid JSON."
        )

        usr_prompt = (
            f"VIDEO DURATION: {total_src_dur:.1f}s | TARGET OUTPUT: ~{eff_target:.0f}s "
            f"(~{target_narr_sec:.0f}s narrator + ~{target_sb_sec:.0f}s original soundbites)\n"
            f"CONTENT PROFILE: genre={det_genre} | archetype={story_arch} | tone={rec_tone} | humor_allowed={humor_ok}\n"
            + (f"CENTRAL CURIOSITY QUESTION: {curiosity_q}\n" if curiosity_q else "")
            + f"STORY PREMISE: {core_premise}\n\n"
            "VISUAL SCENE GROUPS:\n" + "\n".join(group_lines[:30]) + "\n\n"
            "ORIGINAL TRANSCRIPT HIGHLIGHTS (with timestamps in seconds):\n"
            + ("\n".join(cue_lines[:65]) if cue_lines else "(Mostly visual/action audio — pick dramatic sound/action moments from scene groups)")
            + "\n\nOUTPUT JSON SCHEMA:\n"
            "{\n"
            '  "title_hint": "short curiosity question about the story?",\n'
            '  "blocks": [\n'
            '    {"type": "soundbite", "src_start": 42.0, "src_end": 48.0, "reason": "cold open hook"},\n'
            '    {"type": "narrator", "narration": "...", "broll_shot_ids": ["S001", "S004", "S007"]},\n'
            '    {"type": "soundbite", "src_start": 10.0, "src_end": 20.0, "reason": "setup quote"}\n'
            "  ]\n"
            "}"
        )

        raw_blocks: list[dict[str, Any]] = []
        title_hint = ""
        try:
            raw = self.llm.ask_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                job_dir=str(job_dir or "."),
                prefer_tier="high",
            )
            if isinstance(raw, dict):
                title_hint = str(raw.get("title_hint") or "").strip()
                if isinstance(raw.get("blocks"), list):
                    raw_blocks = [b for b in raw["blocks"] if isinstance(b, dict)]
        except Exception as exc:
            logger.warning("⚠️ [DocumentaryPlanner] AI tạo kịch bản phóng sự gặp lỗi (%s) — dùng bố cục dự phòng thông minh.", exc)

        # Validate, snap soundbites to exact sentences, enforce strict alternation & fill rapid B-Roll shots
        validated_blocks = self._finalize_blocks(
            raw_blocks=raw_blocks,
            shot_catalog=shot_catalog,
            transcript_cues=transcript_cues,
            total_src_dur=total_src_dur,
            num_pairs=num_pairs,
            target_language=target_language,
            rng=rng,
        )

        sb_sec = sum(float(b["src_end"] - b["src_start"]) for b in validated_blocks if b["type"] == "soundbite")
        narr_cnt = sum(1 for b in validated_blocks if b["type"] == "narrator")
        sb_cnt = sum(1 for b in validated_blocks if b["type"] == "soundbite")

        plan_obj = {
            "mode": "documentary_50_50",
            "title_hint": title_hint,
            "target_duration_sec": round(eff_target, 2),
            "narration_ratio": narr_ratio,
            "soundbite_count": sb_cnt,
            "narrator_count": narr_cnt,
            "estimated_soundbite_sec": round(sb_sec, 2),
            "blocks": validated_blocks,
        }
        if job_dir:
            atomic_write_json(Path(job_dir) / f"documentary_plan_v{run_index}.json", plan_obj)

        logger.info(
            "🎬 [Phóng Sự 50/50] Đã dựng kịch bản xen kẽ: %d đoạn Tiếng Gốc (%.1fs) ↔ %d đoạn Giọng Dẫn + B-Roll cắt nhanh.",
            sb_cnt,
            sb_sec,
            narr_cnt,
        )
        return plan_obj

    def _finalize_blocks(
        self,
        raw_blocks: list[dict[str, Any]],
        shot_catalog: dict[str, Any] | list[dict[str, Any]],
        transcript_cues: list[dict[str, Any]],
        total_src_dur: float,
        num_pairs: int,
        target_language: str,
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        """Enforce strict alternation, 4–12.5s soundbite cap, and chronologically-locked rapid B-Roll shots."""
        used_shot_counts: dict[str, int] = {}
        sb_ranges: list[tuple[float, float]] = []
        cleaned: list[dict[str, Any]] = []

        # Deterministic fallback if AI returned too few blocks
        if len(raw_blocks) < 4:
            is_vi = "viet" in (target_language or "").lower()
            fb_lines = (
                [
                    "Nhưng mọi chuyện chưa dừng lại ở đó, hãy nhìn kỹ chi tiết ngay tiếp theo.",
                    "Khoảnh khắc này mới thực sự cho thấy độ khó của thử thách mà họ đang đối mặt.",
                    "Và đây chính là bước ngoặt quyết định kết quả của toàn bộ quá trình.",
                ]
                if is_vi
                else [
                    "Watch closely what happens next, because this detail changes the entire situation.",
                    "Most people would call it quits right here, yet look at how they push through.",
                    "And right here is the exact turning point everyone was waiting to see.",
                ]
            )
            step = max(12.0, (total_src_dur - 12.0) / max(1, num_pairs))
            raw_blocks = []
            for k in range(num_pairs):
                s0 = min(total_src_dur - 8.0, max(0.0, k * step + 2.0))
                raw_blocks.append({"type": "soundbite", "src_start": s0, "src_end": min(total_src_dur, s0 + 8.0), "reason": f"moment_{k+1}"})
                raw_blocks.append({
                    "type": "narrator",
                    "narration": fb_lines[k % len(fb_lines)],
                    "broll_shot_ids": [],
                })

        # Pass 1: Normalize types & snap soundbites
        for idx, b in enumerate(raw_blocks):
            btype = str(b.get("type") or "").strip().lower()
            if btype in ("soundbite", "original", "clip", "source"):
                is_hook = len(cleaned) == 0
                min_s = 4.0 if is_hook else 10.0
                max_s = 7.5 if is_hook else 20.0
                s0, s1, sb_txt = _snap_soundbite_to_cues(
                    float(b.get("src_start") or 0.0),
                    float(b.get("src_end") or 0.0),
                    transcript_cues,
                    total_src_dur,
                    min_sec=min_s,
                    max_sec=max_s,
                )
                # Prevent two consecutive soundbites without narrator break
                if cleaned and cleaned[-1]["type"] == "soundbite":
                    continue
                sb_ranges.append((s0, s1))
                cleaned.append({
                    "idx": len(cleaned) + 1,
                    "type": "soundbite",
                    "role": "hook_flash" if is_hook else "soundbite",
                    "src_start": s0,
                    "src_end": s1,
                    "duration_sec": round(s1 - s0, 3),
                    "transcript_text": sb_txt,
                    "reason": str(b.get("reason") or "").strip(),
                })
            else:
                narr = re.sub(r"\s+", " ", str(b.get("narration") or b.get("text") or "").strip())
                if not narr:
                    continue
                # Merge consecutive narrator blocks instead of having 2 narrator blocks back-to-back
                if cleaned and cleaned[-1]["type"] == "narrator":
                    cleaned[-1]["narration"] = (cleaned[-1]["narration"] + " " + narr).strip()
                    continue
                pref_ids = []
                for x in (b.get("broll_shot_ids") or b.get("shot_ids") or []):
                    ns = _norm_shot_id(x)
                    if ns:
                        pref_ids.append(ns)
                cleaned.append({
                    "idx": len(cleaned) + 1,
                    "type": "narrator",
                    "role": "narrator",
                    "narration": narr,
                    "pref_shot_ids": pref_ids,
                })

        # Pass 2: Assign fast-cut B-Roll shots locked to the local story window (no late climax spoilers!)
        n_total = max(1, len(cleaned))
        for i, b in enumerate(cleaned):
            if b["type"] != "narrator":
                continue
            avoid: list[tuple[float, float]] = []
            prev_sb_end = 0.0
            next_sb_start = 0.0
            next_sb_end = 0.0
            # Note: block 0 may be a flash-forward cold open from late in the video, so only use block 0
            # as chronological anchor if i > 1 or block 0 is actually from the first 35% of the video!
            if i > 0 and cleaned[i - 1]["type"] == "soundbite":
                p_s, p_e = float(cleaned[i - 1]["src_start"]), float(cleaned[i - 1]["src_end"])
                avoid.append((p_s, p_e))
                if i > 1 or p_e <= total_src_dur * 0.35:
                    prev_sb_end = p_e
            if i + 1 < len(cleaned) and cleaned[i + 1]["type"] == "soundbite":
                n_s, n_e = float(cleaned[i + 1]["src_start"]), float(cleaned[i + 1]["src_end"])
                avoid.append((n_s, n_e))
                next_sb_start = n_s
                next_sb_end = n_e

            prog_frac = (i + 1) / float(n_total)
            anchor_sec = next_sb_start if next_sb_start > 0 else (prev_sb_end if prev_sb_end > 0 else prog_frac * total_src_dur)
            # Strict anti-spoiler ceiling: early/mid narrator blocks cannot pull shots from the final 18% climax!
            raw_ceil = max(prev_sb_end, next_sb_end, prog_frac * total_src_dur) + total_src_dur * 0.08
            if prog_frac < 0.78:
                ceiling_sec = min(total_src_dur * 0.82, max(total_src_dur * 0.22, raw_ceil))
            else:
                ceiling_sec = total_src_dur

            est_sec = max(5.0, len(b["narration"].split()) / 2.5)
            shots = _pick_broll_shots(
                preferred_ids=b.pop("pref_shot_ids", []),
                shot_catalog=shot_catalog,
                avoid_ranges=avoid,
                used_counts=used_shot_counts,
                target_sec=est_sec,
                rng=rng,
                story_anchor_sec=anchor_sec,
                story_ceiling_sec=ceiling_sec,
                total_src_dur=total_src_dur,
            )
            b["broll_shots"] = [
                {
                    "shot_id": _norm_shot_id(s.get("shot_id")),
                    "start": round(float(s.get("clean_start") if s.get("clean_start") is not None else s["start"]), 3),
                    "end": round(float(s.get("clean_end") if s.get("clean_end") is not None else s["end"]), 3),
                    "duration": round(
                        max(
                            0.5,
                            float(s.get("clean_end") if s.get("clean_end") is not None else s["end"])
                            - float(s.get("clean_start") if s.get("clean_start") is not None else s["start"]),
                        ),
                        3,
                    ),
                }
                for s in shots
            ]

        return cleaned
