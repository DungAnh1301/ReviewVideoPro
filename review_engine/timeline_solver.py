"""Deterministic pure-Python Timeline Solver (`P0-2`) for ReviewVideo Pro.

Implements the IDE + ChatGPT Sol Round 3 & Round 5 Consensus:
- Uses `min_video_speed` (>= 0.83x) directly (no vague percentage gaps).
- Builds strictly contiguous source spans (NEVER bridges across scene gaps or different source videos).
- Priority 1: ONE continuous unbroken clip covering `required_evidence` at 1.0x (or soft speed-fit >= 0.83x).
- Priority 2: Up to 2 separate `source_range` segments from the SAME semantic `shot_group` in causal order
  (NEVER `min(start)..max(end)` across an intervening shot!).
- Priority 3: Explicitly flagged `fallback_same_src` (strictly locked to same `(source_id, source_hash)`)
  or structured `INSUFFICIENT_VALID_FOOTAGE` with exact `shortfall_sec`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from review_engine.contracts import infer_source_id, make_source_hash


@dataclass(frozen=True)
class SolvePolicy:
    min_video_speed: float = 0.83
    max_video_speed: float = 1.18
    max_segments_per_beat: int = 2
    max_gap_merge_sec: float = 0.15
    edge_trim_sec: float = 0.04
    allow_same_src_extension: bool = True
    min_segment_sec: float = 0.90
    max_fallback_jump_sec: float = 45.0


@dataclass(frozen=True)
class ContiguousSpan:
    source_id: str
    source_hash: str
    source_path: str
    start_sec: float
    end_sec: float
    shot_ids: tuple[str, ...]

    @property
    def duration_sec(self) -> float:
        return max(0.0, round(self.end_sec - self.start_sec, 3))


@dataclass(frozen=True)
class SolvedSegment:
    shot_id: str
    source_id: str
    source_hash: str
    source_path: str
    src_start: float
    src_end: float
    out_duration: float
    speed: float
    match_level: str  # exact | same_group | fallback_same_src
    covered_shot_ids: tuple[str, ...] = ()


def _compute_covered_shot_ids(
    span_shot_ids: tuple[str, ...],
    win_s: float,
    win_e: float,
    shot_lookup: dict[str, dict[str, Any]],
) -> tuple[str, ...]:
    """Return all shot_ids inside `span_shot_ids` meaningfully covered by trimmed [win_s, win_e]."""
    covered: list[str] = []
    for sid in span_shot_ids:
        sh = shot_lookup.get(sid)
        if not sh:
            continue
        sh_s = float(sh.get("start") or 0.0)
        sh_e = float(sh.get("end") or sh_s)
        sh_d = max(0.01, sh_e - sh_s)
        ov = max(0.0, min(win_e, sh_e) - max(win_s, sh_s))
        if ov >= 0.2 or (ov / sh_d) >= 0.4:
            covered.append(sid)
    return tuple(covered)


@dataclass(frozen=True)
class BeatSolveResult:
    feasible: bool
    segments: tuple[SolvedSegment, ...]
    error_code: str = ""
    shortfall_sec: float = 0.0
    needs_local_trim: bool = False


def build_contiguous_spans(
    shots: list[dict[str, Any]],
    max_gap_sec: float = 0.15,
    edge_trim_sec: float = 0.04,
) -> list[ContiguousSpan]:
    """Merge strictly adjacent shots from the EXACT SAME (source_id, source_hash) into contiguous spans."""
    if not shots:
        return []

    by_src: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for s in shots:
        if not isinstance(s, dict) or not s.get("shot_id"):
            continue
        sid = str(s["shot_id"])
        src_path = str(s.get("source_video") or "")
        src_id = infer_source_id(sid, fallback="V1")
        src_hash = make_source_hash(src_path)
        by_src.setdefault((src_id, src_hash, src_path), []).append(s)

    spans: list[ContiguousSpan] = []
    for (src_id, src_hash, src_path), grp in by_src.items():
        grp_sorted = sorted(grp, key=lambda x: (float(x.get("start") or 0.0), float(x.get("end") or 0.0)))
        cur_s = float(grp_sorted[0].get("start") or 0.0) + edge_trim_sec
        cur_e = max(cur_s, float(grp_sorted[0].get("end") or 0.0) - edge_trim_sec)
        cur_ids = [str(grp_sorted[0]["shot_id"])]

        for nxt in grp_sorted[1:]:
            ns = float(nxt.get("start") or 0.0)
            ne = float(nxt.get("end") or 0.0)
            gap = ns - (cur_e + edge_trim_sec)
            if gap <= max_gap_sec:
                cur_e = max(cur_e, ne - edge_trim_sec)
                cur_ids.append(str(nxt["shot_id"]))
            else:
                if cur_e - cur_s >= 0.25:
                    spans.append(ContiguousSpan(src_id, src_hash, src_path, round(cur_s, 3), round(cur_e, 3), tuple(cur_ids)))
                cur_s = ns + edge_trim_sec
                cur_e = max(cur_s, ne - edge_trim_sec)
                cur_ids = [str(nxt["shot_id"])]

        if cur_e - cur_s >= 0.25:
            spans.append(ContiguousSpan(src_id, src_hash, src_path, round(cur_s, 3), round(cur_e, 3), tuple(cur_ids)))

    return spans


def _subtract_used(
    start_sec: float,
    end_sec: float,
    used_ranges: list[tuple[float, float]],
    min_piece: float = 0.4,
) -> list[tuple[float, float]]:
    """Return unused sub-intervals of [start_sec, end_sec] with length >= min_piece."""
    segs = [(start_sec, end_sec)]
    for us, ue in used_ranges:
        nxt: list[tuple[float, float]] = []
        for s, e in segs:
            if e <= us + 0.02 or s >= ue - 0.02:
                nxt.append((s, e))
            else:
                if s < us - 0.02:
                    nxt.append((s, us))
                if e > ue + 0.02:
                    nxt.append((ue, e))
        segs = nxt
    return [(round(s, 3), round(e, 3)) for s, e in segs if (e - s) >= min_piece]


def _pick_window_covering_core(
    span_s: float,
    span_e: float,
    core_s: float,
    core_e: float,
    need_dur: float,
    used_ranges: list[tuple[float, float]],
    min_piece: float = 0.90,
) -> tuple[float, float] | None:
    """Pick an unused window inside [span_s, span_e] that covers [core_s, core_e] as much as possible.

    Anti-stutter contract: prefers pieces >= `min_piece` (default 0.90s); only relaxes to 0.40s
    if the entire span itself is shorter than `min_piece`.
    """
    free_pieces = _subtract_used(span_s, span_e, used_ranges, min_piece=min_piece)
    if not free_pieces and (span_e - span_s) < min_piece:
        free_pieces = _subtract_used(span_s, span_e, used_ranges, min_piece=0.4)
    if not free_pieces:
        return None

    # Prefer the free piece overlapping [core_s, core_e] the most, then the longest piece
    def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
        return max(0.0, min(a1, b1) - max(a0, b0))

    best_piece = max(
        free_pieces,
        key=lambda p: (_overlap(p[0], p[1], core_s, core_e), p[1] - p[0]),
    )
    ps, pe = best_piece
    avail = pe - ps
    if avail <= need_dur + 0.02:
        return (round(ps, 3), round(pe, 3))

    # Center window so [core_s, core_e] sits cleanly inside [win_s, win_e]
    win_s = max(ps, min(core_s, pe - need_dur))
    win_e = min(pe, win_s + need_dur)
    if core_e > win_e:
        shift = min(core_e - win_e, pe - win_e)
        win_s = max(ps, win_s + shift)
        win_e = min(pe, win_s + need_dur)
    return (round(win_s, 3), round(win_e, 3))


def solve_beat_clips(
    assigned_shot_ids: list[str],
    same_group_shots: list[dict[str, Any]],
    same_src_shots: list[dict[str, Any]],
    need_dur: float,
    used_intervals_by_src: dict[tuple[str, str], list[tuple[float, float]]],
    policy: SolvePolicy | None = None,
    min_src_start_sec: float | None = None,
    reserved_shot_ids: set[str] | None = None,
    reserved_intervals_by_src: dict[tuple[str, str], list[tuple[float, float]]] | None = None,
) -> BeatSolveResult:
    """Solve visual clips for a single Beat with strict evidence coverage, source isolation, forward monotonicity, and future-beat reservation."""
    pol = policy or SolvePolicy()
    need_dur = max(0.4, float(need_dur or 0.4))
    assigned_set = set(str(s) for s in (assigned_shot_ids or []) if str(s).strip())
    min_src_needed = round(need_dur * pol.min_video_speed, 3)
    min_floor = float(min_src_start_sec) if min_src_start_sec is not None else None
    protected_sids = (set(reserved_shot_ids or ()) - assigned_set)

    def _clamp_span(sp: ContiguousSpan) -> tuple[float, float] | None:
        eff_s = sp.start_sec if min_floor is None else max(sp.start_sec, min_floor)
        if sp.end_sec - eff_s < 0.4:
            return None
        return (round(eff_s, 3), round(sp.end_sec, 3))

    # Build unified lookup across both same_src_shots and same_group_shots so core_sid can NEVER KeyError
    shot_lookup: dict[str, dict[str, Any]] = {}
    for s in list(same_group_shots or []) + list(same_src_shots or []):
        if isinstance(s, dict) and s.get("shot_id"):
            shot_lookup[str(s["shot_id"])] = s
    core_sid = next((sid for sid in (assigned_shot_ids or []) if sid in shot_lookup), "")
    if not core_sid and same_group_shots:
        cand = str(same_group_shots[0].get("shot_id") or "")
        if cand in shot_lookup:
            core_sid = cand
    if not core_sid and same_src_shots:
        cand = str(same_src_shots[0].get("shot_id") or "")
        if cand in shot_lookup:
            core_sid = cand
    if not core_sid or core_sid not in shot_lookup:
        return BeatSolveResult(False, (), error_code="INSUFFICIENT_VALID_FOOTAGE", shortfall_sec=need_dur, needs_local_trim=True)

    core_sh = shot_lookup[core_sid]
    core_s = float(core_sh.get("start") or 0.0) + pol.edge_trim_sec
    core_e = max(core_s + 0.2, float(core_sh.get("end") or 0.0) - pol.edge_trim_sec)
    target_src_path = str(core_sh.get("source_video") or "")
    target_src_id = infer_source_id(core_sid, fallback="V1")
    target_src_hash = make_source_hash(target_src_path)
    src_key = (target_src_id, target_src_hash)
    used_ranges = list(used_intervals_by_src.get(src_key) or [])
    if reserved_intervals_by_src:
        used_ranges.extend(reserved_intervals_by_src.get(src_key) or [])

    # Lock pool strictly to the EXACT SAME (source_id, source_hash) and protect future beats' reserved shots
    locked_group = [
        s for s in (same_group_shots or [])
        if infer_source_id(str(s.get("shot_id") or ""), fallback="V1") == target_src_id
        and make_source_hash(str(s.get("source_video") or "")) == target_src_hash
        and str(s.get("shot_id") or "") not in protected_sids
    ]
    if core_sh not in locked_group:
        locked_group = [core_sh] + locked_group

    group_spans = build_contiguous_spans(locked_group, max_gap_sec=pol.max_gap_merge_sec, edge_trim_sec=pol.edge_trim_sec)

    # --- PRIORITY 1: Single contiguous span covering core_sid ---
    core_spans = [sp for sp in group_spans if core_sid in sp.shot_ids]
    other_group_spans = [sp for sp in group_spans if core_sid not in sp.shot_ids]

    for sp in core_spans:
        clamped = _clamp_span(sp)
        if clamped is None:
            continue
        eff_s, eff_e = clamped
        eff_core_s = max(core_s, eff_s)
        eff_core_e = max(eff_core_s, min(core_e, eff_e))
        win = _pick_window_covering_core(eff_s, eff_e, eff_core_s, eff_core_e, need_dur, used_ranges, min_piece=pol.min_segment_sec)
        if win is None:
            continue
        w_dur = round(win[1] - win[0], 3)
        if w_dur >= min_src_needed:
            spd = round(max(pol.min_video_speed, min(pol.max_video_speed, w_dur / need_dur)), 3)
            if 1.0 <= spd <= 1.03:
                spd = 1.0
            cov = _compute_covered_shot_ids(sp.shot_ids, win[0], win[1], shot_lookup)
            # Sol CRITICAL #3 fix: never fall back to full span for 'exact' label if trimmed window missed assigned shots
            ml = "exact" if (set(cov) & assigned_set) else "same_group"
            seg = SolvedSegment(
                shot_id=cov[0] if (cov and core_sid not in cov) else core_sid,
                source_id=sp.source_id,
                source_hash=sp.source_hash,
                source_path=sp.source_path,
                src_start=win[0],
                src_end=win[1],
                out_duration=round(need_dur, 3),
                speed=spd,
                match_level=ml,
                covered_shot_ids=cov,
            )
            return BeatSolveResult(True, (seg,))

    # --- PRIORITY 2: Up to 2 separate segments from the EXACT SAME shot_group (causal order, NEVER bridging gap!) ---
    if pol.max_segments_per_beat >= 2 and core_spans:
        sp1 = core_spans[0]
        clamped1 = _clamp_span(sp1)
        win1 = None
        if clamped1 is not None:
            eff1_s, eff1_e = clamped1
            win1 = _pick_window_covering_core(
                eff1_s, eff1_e, max(core_s, eff1_s), max(max(core_s, eff1_s), min(core_e, eff1_e)), need_dur, used_ranges, min_piece=pol.min_segment_sec
            )
        if win1 is not None:
            d1 = round(win1[1] - win1[0], 3)
            rem_need = max(0.4, round(need_dur - d1, 3))
            # Prefer forward span inside same_group
            cand_sp2 = sorted(
                other_group_spans,
                key=lambda s: (0 if s.start_sec >= win1[1] else 1, abs(s.start_sec - win1[1])),
            )
            for sp2 in cand_sp2:
                clamped2 = _clamp_span(sp2)
                if clamped2 is None:
                    continue
                eff2_s, eff2_e = clamped2
                win2 = _pick_window_covering_core(
                    eff2_s, eff2_e, eff2_s, eff2_e, rem_need, used_ranges + [win1], min_piece=pol.min_segment_sec
                )
                if win2 is None:
                    continue
                d2 = round(win2[1] - win2[0], 3)
                if d1 + d2 >= min_src_needed:
                    total_src = d1 + d2
                    spd = round(max(pol.min_video_speed, min(pol.max_video_speed, total_src / need_dur)), 3)
                    if 1.0 <= spd <= 1.03:
                        spd = 1.0
                    out1 = round(d1 / spd, 3)
                    out2 = round(max(0.2, need_dur - out1), 3)
                    cov1 = _compute_covered_shot_ids(sp1.shot_ids, win1[0], win1[1], shot_lookup)
                    cov2 = _compute_covered_shot_ids(sp2.shot_ids, win2[0], win2[1], shot_lookup)
                    seg1_sid = cov1[0] if (cov1 and core_sid not in cov1) else core_sid
                    seg2_sid = cov2[0] if cov2 else sp2.shot_ids[0]
                    # Anti-duplicate / anti-overlap guard across segments of the same beat
                    if seg1_sid == seg2_sid or (min(win1[1], win2[1]) - max(win1[0], win2[0]) > 0.05):
                        continue
                    seg1 = SolvedSegment(
                        shot_id=seg1_sid,
                        source_id=sp1.source_id,
                        source_hash=sp1.source_hash,
                        source_path=sp1.source_path,
                        src_start=win1[0],
                        src_end=win1[1],
                        out_duration=out1,
                        speed=spd,
                        match_level="exact" if (set(cov1) & assigned_set) else "same_group",
                        covered_shot_ids=cov1,
                    )
                    seg2 = SolvedSegment(
                        shot_id=seg2_sid,
                        source_id=sp2.source_id,
                        source_hash=sp2.source_hash,
                        source_path=sp2.source_path,
                        src_start=win2[0],
                        src_end=win2[1],
                        out_duration=out2,
                        speed=spd,
                        match_level="exact" if (set(cov2) & assigned_set) else "same_group",
                        covered_shot_ids=cov2,
                    )
                    segs_ordered = (seg1, seg2) if seg1.src_start <= seg2.src_start else (seg2, seg1)
                    return BeatSolveResult(True, segs_ordered)

    # --- PRIORITY 3: Explicitly flagged same-source extension (NEVER crosses to another source video or steals reserved ending shots!) ---
    if pol.allow_same_src_extension:
        locked_src = [
            s for s in (same_src_shots or [])
            if infer_source_id(str(s.get("shot_id") or ""), fallback="V1") == target_src_id
            and make_source_hash(str(s.get("source_video") or "")) == target_src_hash
            and str(s.get("shot_id") or "") not in protected_sids
        ]
        src_spans = build_contiguous_spans(locked_src, max_gap_sec=pol.max_gap_merge_sec, edge_trim_sec=pol.edge_trim_sec)
        for sp in sorted(src_spans, key=lambda x: (0 if core_sid in x.shot_ids else 1, abs(x.start_sec - core_s))):
            # Video #3 regression guard: NEVER let Priority 3 fallback teleport +200s into the future!
            if core_sid not in sp.shot_ids and abs(sp.start_sec - core_s) > pol.max_fallback_jump_sec:
                continue
            clamped = _clamp_span(sp)
            if clamped is None:
                continue
            eff_s, eff_e = clamped
            eff_core_s = max(core_s, eff_s)
            eff_core_e = max(eff_core_s, min(core_e, eff_e))
            win = _pick_window_covering_core(eff_s, eff_e, eff_core_s, eff_core_e, need_dur, used_ranges, min_piece=pol.min_segment_sec)
            if win is None:
                continue
            w_dur = round(win[1] - win[0], 3)
            if w_dur >= min_src_needed:
                spd = round(max(pol.min_video_speed, min(pol.max_video_speed, w_dur / need_dur)), 3)
                if 1.0 <= spd <= 1.03:
                    spd = 1.0
                cov = _compute_covered_shot_ids(sp.shot_ids, win[0], win[1], shot_lookup)
                seg = SolvedSegment(
                    shot_id=core_sid if (core_sid in (cov or sp.shot_ids)) else (cov[0] if cov else sp.shot_ids[0]),
                    source_id=sp.source_id,
                    source_hash=sp.source_hash,
                    source_path=sp.source_path,
                    src_start=win[0],
                    src_end=win[1],
                    out_duration=round(need_dur, 3),
                    speed=spd,
                    match_level="fallback_same_src",
                    covered_shot_ids=cov,
                )
                return BeatSolveResult(True, (seg,), needs_local_trim=True)

    best_avail = max((sp.duration_sec for sp in group_spans), default=0.0)
    return BeatSolveResult(
        feasible=False,
        segments=(),
        error_code="INSUFFICIENT_VALID_FOOTAGE",
        shortfall_sec=round(max(0.0, min_src_needed - best_avail), 3),
        needs_local_trim=True,
    )
