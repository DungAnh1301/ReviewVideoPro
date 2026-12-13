"""Deterministic pure-Python Timeline Solver (`v1.3`) for ReviewVideo Pro.

Key guarantees:
- `ValidMediaDomain`: Hard-subtracts all forbidden intervals (`unusable_shot_ids`, `outro_cta`, `black`, `static`,
  and internal `black_dip_intervals`) with safety guard bands so ZERO frames of `SUBSCRIBE`/ads can ever leak.
- Distinguishes `artificial_split` sub-shots (smooth continuous camera takes) from `hard_cut` boundaries,
  allowing natural voice-driven continuous windows without artificial 5-second box walls.
- Surplus-aware reservation & anti-leapfrog ceiling prevent Beat `k` from jumping over Beat `k+1` and
  triggering domino cursor starvation.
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
    preserve_assigned_order: bool = False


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


@dataclass(frozen=True)
class ValidMediaDomain:
    """Single source of truth for playable vs forbidden intervals on a source video."""

    source_path: str
    raw_duration_sec: float
    forbidden_intervals: tuple[tuple[float, float], ...]
    clean_spans: tuple[tuple[float, float], ...]

    @property
    def usable_max_end(self) -> float:
        return self.clean_spans[-1][1] if self.clean_spans else 0.0

    @property
    def usable_min_start(self) -> float:
        return self.clean_spans[0][0] if self.clean_spans else 0.0

    def overlaps_forbidden(self, start_sec: float, end_sec: float, tol: float = 0.005) -> bool:
        for fs, fe in self.forbidden_intervals:
            if start_sec < fe - tol and end_sec > fs + tol:
                return True
        return False

    def clip_interval(self, start_sec: float, end_sec: float, min_len: float = 0.25) -> list[tuple[float, float]]:
        """Intersect [start_sec, end_sec] strictly with `clean_spans` (0.000s forbidden overlap)."""
        if end_sec <= start_sec:
            return []
        out: list[tuple[float, float]] = []
        for cs, ce in self.clean_spans:
            s = max(start_sec, cs)
            e = min(end_sec, ce)
            if e - s >= min_len:
                out.append((round(s, 3), round(e, 3)))
        return out


def _merge_intervals(intervals: list[tuple[float, float]], merge_tol: float = 0.02) -> list[tuple[float, float]]:
    valid = [(float(s), float(e)) for s, e in intervals if float(e) > float(s)]
    if not valid:
        return []
    valid.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = [[valid[0][0], valid[0][1]]]
    for s, e in valid[1:]:
        if s <= merged[-1][1] + merge_tol:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(m[0], 3), round(m[1], 3)) for m in merged]


def build_valid_media_domains(
    raw_catalog_shots: list[dict[str, Any]],
    unusable_shot_ids: set[str] | None = None,
    guard_band_sec: float = 0.06,
    edge_trim_sec: float = 0.04,
) -> dict[str, ValidMediaDomain]:
    """Build strict `ValidMediaDomain` per `source_video` from catalog shots + Vision `unusable_shot_ids`.

    IMPORTANT:
    - `unusable_reason == 'too_short'` (<1.2s natural camera cuts) is NOT a forbidden junk range; it is simply
      excluded as a standalone shot pick while keeping the timeline continuous across smooth shots.
    - True junk (`unusable_shot_ids`, `outro_cta`, `black`, `static`, and internal `black_dip_intervals`)
      is hard-forbidden with `guard_band_sec` padding so not a single forbidden frame can ever render.
    """
    unusable = set(str(x) for x in (unusable_shot_ids or set()) if x)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for sh in raw_catalog_shots or []:
        if not isinstance(sh, dict):
            continue
        sv = str(sh.get("source_video") or "")
        by_src.setdefault(sv, []).append(sh)

    domains: dict[str, ValidMediaDomain] = {}
    for sv, s_list in by_src.items():
        min_s = min((float(x.get("start") or 0.0) for x in s_list), default=0.0)
        max_e = max((float(x.get("end") or 0.0) for x in s_list), default=0.0)
        forb_raw: list[tuple[float, float]] = []
        for x in s_list:
            sid = str(x.get("shot_id") or "")
            xs = float(x.get("start") or 0.0)
            xe = float(x.get("end") or xs)
            u_reason = str(x.get("unusable_reason") or "").strip().lower()
            is_hard_junk = (sid in unusable) or ((not x.get("usable", True)) and u_reason != "too_short")
            if is_hard_junk and xe > xs:
                forb_raw.append((max(0.0, xs - guard_band_sec), min(max_e, xe + guard_band_sec)))
            else:
                cs = float(x.get("clean_start", xs))
                ce = float(x.get("clean_end", xe))
                if cs > xs + 0.08:
                    forb_raw.append((xs, cs))
                if ce < xe - 0.08:
                    forb_raw.append((ce, xe))
                for dip in x.get("black_dip_intervals") or []:
                    if isinstance(dip, (list, tuple)) and len(dip) >= 2 and float(dip[1]) > float(dip[0]):
                        forb_raw.append((max(0.0, float(dip[0]) - 0.04), min(max_e, float(dip[1]) + 0.04)))

        merged_forb = _merge_intervals(forb_raw, merge_tol=0.04)
        lo = min_s + min(edge_trim_sec, max(0.0, (max_e - min_s) * 0.1))
        hi = max(lo, max_e - edge_trim_sec)
        clean = _subtract_used(lo, hi, merged_forb, min_piece=0.30)
        domains[sv] = ValidMediaDomain(
            source_path=sv,
            raw_duration_sec=round(max_e, 3),
            forbidden_intervals=tuple(merged_forb),
            clean_spans=tuple(clean),
        )
    return domains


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
    domain_by_src: dict[str, ValidMediaDomain] | None = None,
) -> list[ContiguousSpan]:
    """Merge strictly adjacent shots from the EXACT SAME (source_id, source_hash) into clean contiguous spans."""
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

    raw_spans: list[ContiguousSpan] = []
    for (src_id, src_hash, src_path), grp in by_src.items():
        grp_sorted = sorted(grp, key=lambda x: (float(x.get("start") or 0.0), float(x.get("end") or 0.0)))
        s0 = float(grp_sorted[0].get("clean_start", grp_sorted[0].get("start") or 0.0))
        e0 = float(grp_sorted[0].get("clean_end", grp_sorted[0].get("end") or 0.0))
        cur_s = s0 + edge_trim_sec
        cur_e = max(cur_s, e0 - edge_trim_sec)
        cur_ids = [str(grp_sorted[0]["shot_id"])]

        for nxt in grp_sorted[1:]:
            ns_raw = float(nxt.get("start") or 0.0)
            ns = float(nxt.get("clean_start", ns_raw))
            ne = float(nxt.get("clean_end", nxt.get("end") or 0.0))
            gap = ns - (cur_e + edge_trim_sec)
            # Allow seamless merge across artificial_split or tiny natural micro-cut (<1.25s) if no forbidden range sits in between!
            eff_max_gap = max_gap_sec
            if domain_by_src and src_path in domain_by_src and gap <= 1.25:
                if not domain_by_src[src_path].overlaps_forbidden(cur_e, ns):
                    eff_max_gap = max(eff_max_gap, 1.25)
            if gap <= eff_max_gap:
                cur_e = max(cur_e, ne - edge_trim_sec)
                cur_ids.append(str(nxt["shot_id"]))
            else:
                if cur_e - cur_s >= 0.25:
                    raw_spans.append(ContiguousSpan(src_id, src_hash, src_path, round(cur_s, 3), round(cur_e, 3), tuple(cur_ids)))
                cur_s = ns + edge_trim_sec
                cur_e = max(cur_s, ne - edge_trim_sec)
                cur_ids = [str(nxt["shot_id"])]

        if cur_e - cur_s >= 0.25:
            raw_spans.append(ContiguousSpan(src_id, src_hash, src_path, round(cur_s, 3), round(cur_e, 3), tuple(cur_ids)))

    if not domain_by_src:
        return raw_spans

    # Clip every span strictly against ValidMediaDomain (splits around internal black dips & excludes forbidden slates)
    shot_lookup = {str(s["shot_id"]): s for s in shots if isinstance(s, dict) and s.get("shot_id")}
    clean_out: list[ContiguousSpan] = []
    for sp in raw_spans:
        dom = domain_by_src.get(sp.source_path)
        if dom is None:
            clean_out.append(sp)
            continue
        for cs, ce in dom.clip_interval(sp.start_sec, sp.end_sec, min_len=0.25):
            cov = _compute_covered_shot_ids(sp.shot_ids, cs, ce, shot_lookup) or sp.shot_ids
            clean_out.append(ContiguousSpan(sp.source_id, sp.source_hash, sp.source_path, cs, ce, cov))
    return clean_out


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
    peak_zone: str = "middle",
) -> tuple[float, float] | None:
    """Pick an unused window inside [span_s, span_e] that covers [core_s, core_e] (and its peak_zone) as much as possible."""
    free_pieces = _subtract_used(span_s, span_e, used_ranges, min_piece=min_piece)
    if not free_pieces and (span_e - span_s) < min_piece:
        free_pieces = _subtract_used(span_s, span_e, used_ranges, min_piece=0.4)
    if not free_pieces:
        return None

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

    c_lo = max(ps, min(pe, core_s))
    c_hi = max(c_lo, min(pe, core_e))
    core_len = c_hi - c_lo
    pz = (peak_zone or "middle").strip().lower()
    if core_len > need_dur + 0.25:
        if pz == "early":
            ideal_s = c_lo
        elif pz == "late":
            ideal_s = c_hi - need_dur
        else:
            ideal_s = (c_lo + c_hi - need_dur) * 0.5
        win_s = max(ps, min(pe - need_dur, ideal_s))
        win_e = min(pe, win_s + need_dur)
        return (round(win_s, 3), round(win_e, 3))

    mid_c = (c_lo + c_hi) * 0.5
    win_s = max(ps, min(pe - need_dur, mid_c - need_dur * 0.5))
    if win_s > c_lo:
        win_s = max(ps, c_lo)
    win_e = min(pe, win_s + need_dur)
    if c_hi > win_e:
        shift = min(c_hi - win_e, pe - win_e)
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
    domain_by_src: dict[str, ValidMediaDomain] | None = None,
    max_forward_ceiling_sec: float | None = None,
) -> BeatSolveResult:
    """Solve visual clips for a Beat with continuous voice-driven elasticity, strict ValidMediaDomain, and anti-leapfrog guard."""
    pol = policy or SolvePolicy()
    need_dur = max(0.4, float(need_dur or 0.4))
    assigned_set = set(str(s) for s in (assigned_shot_ids or []) if str(s).strip())
    min_src_needed = round(need_dur * pol.min_video_speed, 3)
    min_floor = float(min_src_start_sec) if min_src_start_sec is not None else None
    max_ceil = float(max_forward_ceiling_sec) if max_forward_ceiling_sec is not None else None
    protected_sids = (set(reserved_shot_ids or ()) - assigned_set)

    def _clamp_span(sp: ContiguousSpan, apply_ceil: bool = False) -> tuple[float, float] | None:
        eff_s = sp.start_sec if min_floor is None else max(sp.start_sec, min_floor)
        eff_e = sp.end_sec if (not apply_ceil or max_ceil is None) else min(sp.end_sec, max_ceil)
        if eff_e - eff_s < 0.4:
            return None
        return (round(eff_s, 3), round(eff_e, 3))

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
    # Anchor [core_s, core_e] spans all contiguous assigned_shot_ids so multi-shot AI beats play seamlessly!
    assigned_objs = [shot_lookup[sid] for sid in (assigned_shot_ids or []) if sid in shot_lookup]
    core_s = float(core_sh.get("clean_start", core_sh.get("start") or 0.0)) + pol.edge_trim_sec
    if len(assigned_objs) > 1 and not pol.preserve_assigned_order:
        a_sorted = sorted(assigned_objs, key=lambda x: float(x.get("start") or 0.0))
        contig_end = float(a_sorted[0].get("clean_end", a_sorted[0].get("end") or 0.0))
        for nxt_a in a_sorted[1:]:
            ns_a = float(nxt_a.get("clean_start", nxt_a.get("start") or 0.0))
            if ns_a <= contig_end + 1.35:
                contig_end = max(contig_end, float(nxt_a.get("clean_end", nxt_a.get("end") or 0.0)))
            else:
                break
        core_s = float(a_sorted[0].get("clean_start", a_sorted[0].get("start") or 0.0)) + pol.edge_trim_sec
        core_e = max(core_s + 0.2, contig_end - pol.edge_trim_sec)
    else:
        core_e = max(core_s + 0.2, float(core_sh.get("clean_end", core_sh.get("end") or 0.0)) - pol.edge_trim_sec)

    raw_pz = str(core_sh.get("peak_zone") or "").strip().lower()
    if raw_pz in ("early", "middle", "late"):
        core_pz = raw_pz
    elif str(core_sh.get("visual_role") or "").strip().lower() in ("reaction",):
        core_pz = "late"
    else:
        core_pz = "middle"

    target_src_path = str(core_sh.get("source_video") or "")
    target_src_id = infer_source_id(core_sid, fallback="V1")
    target_src_hash = make_source_hash(target_src_path)
    src_key = (target_src_id, target_src_hash)
    used_ranges = list(used_intervals_by_src.get(src_key) or [])
    if reserved_intervals_by_src:
        used_ranges.extend(reserved_intervals_by_src.get(src_key) or [])

    locked_group = [
        s for s in (same_group_shots or [])
        if infer_source_id(str(s.get("shot_id") or ""), fallback="V1") == target_src_id
        and make_source_hash(str(s.get("source_video") or "")) == target_src_hash
        and str(s.get("shot_id") or "") not in protected_sids
    ]
    if core_sh not in locked_group:
        locked_group = [core_sh] + locked_group

    group_spans = build_contiguous_spans(
        locked_group, max_gap_sec=pol.max_gap_merge_sec, edge_trim_sec=pol.edge_trim_sec, domain_by_src=domain_by_src
    )

    # --- PRIORITY 1: Single contiguous span covering core_sid inside group ---
    core_spans = [sp for sp in group_spans if core_sid in sp.shot_ids]
    other_group_spans = [sp for sp in group_spans if core_sid not in sp.shot_ids]

    if not (pol.preserve_assigned_order and len(assigned_objs) >= 2):
        for sp in core_spans:
            clamped = _clamp_span(sp)
            if clamped is None:
                continue
            eff_s, eff_e = clamped
            eff_core_s = max(core_s, eff_s)
            eff_core_e = max(eff_core_s, min(core_e, eff_e))
            win = _pick_window_covering_core(
                eff_s, eff_e, eff_core_s, eff_core_e, need_dur, used_ranges, min_piece=pol.min_segment_sec, peak_zone=core_pz
            )
            if win is None:
                continue
            w_dur = round(win[1] - win[0], 3)
            if w_dur >= min_src_needed:
                spd = round(max(pol.min_video_speed, min(pol.max_video_speed, w_dur / need_dur)), 3)
                if 1.0 <= spd <= 1.03:
                    spd = 1.0
                cov = _compute_covered_shot_ids(sp.shot_ids, win[0], win[1], shot_lookup)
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

    locked_src = [
        s for s in (same_src_shots or [])
        if infer_source_id(str(s.get("shot_id") or ""), fallback="V1") == target_src_id
        and make_source_hash(str(s.get("source_video") or "")) == target_src_hash
        and str(s.get("shot_id") or "") not in protected_sids
    ]
    src_spans = (
        build_contiguous_spans(locked_src, max_gap_sec=pol.max_gap_merge_sec, edge_trim_sec=pol.edge_trim_sec, domain_by_src=domain_by_src)
        if pol.allow_same_src_extension
        else []
    )

    # --- PRIORITY 1.5: Continuous Unbroken Extension Covering core_sid Across Adjacent Same-Source Shots ---
    # Respects `max_ceil` so local extension never leapfrogs over a distant later chapter!
    if not (pol.preserve_assigned_order and len(assigned_objs) >= 2):
        for sp in src_spans:
            if core_sid not in sp.shot_ids:
                continue
            clamped = _clamp_span(sp, apply_ceil=True)
            if clamped is None:
                continue
            eff_s, eff_e = clamped
            eff_core_s = max(core_s, eff_s)
            eff_core_e = max(eff_core_s, min(core_e, eff_e))
            win = _pick_window_covering_core(
                eff_s, eff_e, eff_core_s, eff_core_e, need_dur, used_ranges, min_piece=pol.min_segment_sec, peak_zone=core_pz
            )
            if win is None:
                continue
            w_dur = round(win[1] - win[0], 3)
            if w_dur >= min_src_needed:
                spd = round(max(pol.min_video_speed, min(pol.max_video_speed, w_dur / need_dur)), 3)
                if 1.0 <= spd <= 1.03:
                    spd = 1.0
                cov = _compute_covered_shot_ids(sp.shot_ids, win[0], win[1], shot_lookup)
                ml = "exact" if (set(cov) & assigned_set) else "fallback_same_src"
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

    # --- PRIORITY 2: Up to 2 separate segments from the EXACT SAME shot_group (or assigned Hook contrast pair) ---
    if pol.max_segments_per_beat >= 2 and core_spans:
        sp1 = core_spans[0]
        clamped1 = _clamp_span(sp1)
        win1 = None
        if clamped1 is not None:
            eff1_s, eff1_e = clamped1
            # When preserve_assigned_order is True (e.g., contrast Hook ["S065", "S044"]), split budget ~50/50 across the 2 slots!
            slot1_budget = round(need_dur * 0.52, 3) if (pol.preserve_assigned_order and len(assigned_objs) >= 2) else need_dur
            win1 = _pick_window_covering_core(
                eff1_s, eff1_e, max(core_s, eff1_s), max(max(core_s, eff1_s), min(core_e, eff1_e)), slot1_budget, used_ranges, min_piece=pol.min_segment_sec
            )
        if win1 is not None:
            d1 = round(win1[1] - win1[0], 3)
            rem_need = max(0.4, round(need_dur - d1, 3))
            second_sid = str(assigned_objs[1]["shot_id"]) if len(assigned_objs) >= 2 else ""
            cand_sp2 = sorted(
                other_group_spans or [s for s in src_spans if second_sid and second_sid in s.shot_ids and s != sp1],
                key=lambda s: (
                    0 if (second_sid and second_sid in s.shot_ids) else 1,
                    0 if s.start_sec >= win1[1] else 1,
                    abs(s.start_sec - win1[1]),
                ),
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
                    if pol.preserve_assigned_order:
                        segs_ordered = (seg1, seg2)
                    else:
                        segs_ordered = (seg1, seg2) if seg1.src_start <= seg2.src_start else (seg2, seg1)
                    return BeatSolveResult(True, segs_ordered)

    # --- PRIORITY 3: Bounded Same-Source Extension (STRICTLY below `max_ceil` so it NEVER leapfrogs future chapters!) ---
    if pol.allow_same_src_extension and src_spans:
        ref_anchor = max(core_s, min_floor) if min_floor is not None else core_s
        ordered_src_spans = sorted(
            src_spans,
            key=lambda x: (
                0 if core_sid in x.shot_ids else 1,
                0 if x.end_sec >= ref_anchor else 1,
                abs(max(x.start_sec, ref_anchor) - ref_anchor),
            ),
        )
        for sp in ordered_src_spans:
            clamped = _clamp_span(sp, apply_ceil=True)
            if clamped is None:
                continue
            eff_s, eff_e = clamped
            if core_sid not in sp.shot_ids and abs(eff_s - ref_anchor) > pol.max_fallback_jump_sec:
                continue
            eff_core_s = max(core_s, eff_s)
            eff_core_e = max(eff_core_s, min(core_e, eff_e))
            win = _pick_window_covering_core(
                eff_s, eff_e, eff_core_s, eff_core_e, need_dur, used_ranges, min_piece=pol.min_segment_sec, peak_zone=core_pz
            )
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

        # --- PRIORITY 3B: Up to 2 forward contiguous spans within `max_ceil` & `max_fallback_jump_sec` ---
        if pol.max_segments_per_beat >= 2:
            valid_clamped = []
            for sp in ordered_src_spans:
                cl = _clamp_span(sp, apply_ceil=True)
                if cl is None:
                    continue
                if core_sid not in sp.shot_ids and abs(cl[0] - ref_anchor) > pol.max_fallback_jump_sec:
                    continue
                valid_clamped.append((sp, cl[0], cl[1]))
            for idx_a, (sp_a, sa, ea) in enumerate(valid_clamped):
                win_a = _pick_window_covering_core(
                    sa, ea, max(core_s, sa), max(max(core_s, sa), min(core_e, ea)), need_dur, used_ranges, min_piece=pol.min_segment_sec, peak_zone=core_pz
                )
                if win_a is None:
                    continue
                da = round(win_a[1] - win_a[0], 3)
                rem_a = max(0.4, round(need_dur - da, 3))
                for sp_b, sb, eb in valid_clamped[idx_a + 1 :]:
                    if sb < win_a[1] - 0.05:
                        continue
                    win_b = _pick_window_covering_core(
                        sb, eb, sb, eb, rem_a, used_ranges + [win_a], min_piece=pol.min_segment_sec
                    )
                    if win_b is None:
                        continue
                    db = round(win_b[1] - win_b[0], 3)
                    if da + db >= min_src_needed:
                        tot = da + db
                        spd = round(max(pol.min_video_speed, min(pol.max_video_speed, tot / need_dur)), 3)
                        if 1.0 <= spd <= 1.03:
                            spd = 1.0
                        out_a = round(da / spd, 3)
                        out_b = round(max(0.2, need_dur - out_a), 3)
                        cov_a = _compute_covered_shot_ids(sp_a.shot_ids, win_a[0], win_a[1], shot_lookup)
                        cov_b = _compute_covered_shot_ids(sp_b.shot_ids, win_b[0], win_b[1], shot_lookup)
                        sid_a = cov_a[0] if cov_a else sp_a.shot_ids[0]
                        sid_b = cov_b[0] if cov_b else sp_b.shot_ids[0]
                        if sid_a == sid_b or (min(win_a[1], win_b[1]) - max(win_a[0], win_b[0]) > 0.05):
                            continue
                        seg_a = SolvedSegment(
                            shot_id=sid_a,
                            source_id=sp_a.source_id,
                            source_hash=sp_a.source_hash,
                            source_path=sp_a.source_path,
                            src_start=win_a[0],
                            src_end=win_a[1],
                            out_duration=out_a,
                            speed=spd,
                            match_level="exact" if (set(cov_a) & assigned_set) else "fallback_same_src",
                            covered_shot_ids=cov_a,
                        )
                        seg_b = SolvedSegment(
                            shot_id=sid_b,
                            source_id=sp_b.source_id,
                            source_hash=sp_b.source_hash,
                            source_path=sp_b.source_path,
                            src_start=win_b[0],
                            src_end=win_b[1],
                            out_duration=out_b,
                            speed=spd,
                            match_level="exact" if (set(cov_b) & assigned_set) else "fallback_same_src",
                            covered_shot_ids=cov_b,
                        )
                        return BeatSolveResult(True, (seg_a, seg_b), needs_local_trim=True)

    best_avail = max((sp.duration_sec for sp in group_spans), default=0.0)
    return BeatSolveResult(
        feasible=False,
        segments=(),
        error_code="INSUFFICIENT_VALID_FOOTAGE",
        shortfall_sec=round(max(0.0, min_src_needed - best_avail), 3),
        needs_local_trim=True,
    )
