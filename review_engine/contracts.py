"""Immutable data contracts & ownership guards for ReviewVideo Pro (`review_engine`).

Implements the agreed Round 1–5 Architecture Blueprint + ChatGPT Sol P0-1 Review Fixes:
- Strict positive-int beat_id validation (rejects bool/float/<=0/duplicates).
- Per-shot frozen source identity (`ShotEvidenceRef`) inside deeply immutable `FrozenVisualPlan`.
- Atomic all-or-nothing transactional `apply_narration_patches` with draft↔plan revision anti-replay guard.
- Pass 3B is strictly narration-only (ZERO bypass path when `frozen_plan` is missing).
"""

from __future__ import annotations

import copy
import hashlib
import re
import uuid
from dataclasses import dataclass
from typing import Any


# Hard Anti-Meta-Leakage Guard (Neon + Sol Consensus):
# Rejects internal prompt/pipeline phrases that must NEVER be spoken aloud to viewers.
_META_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsupplied\s+(?:visuals?|description|footage|frames?|shots?|transcript|subtitles?)\b", re.I),
    re.compile(r"\bprovided\s+(?:visuals?|description|footage|frames?|shots?|transcript|subtitles?)\b", re.I),
    re.compile(r"\b(?:the\s+)?subtitles?\s+(?:we\s+have|provided|supplied|available)\b", re.I),
    re.compile(r"\b(?:the\s+)?transcript\s+(?:we\s+have|provided|supplied|does\s+not)\b", re.I),
    re.compile(r"\b(?:in\s+the\s+)?(?:shot_groups?|visual_summary|story_meaning|system\s+prompt)\b", re.I),
    re.compile(r"\bgap\s+in\s+the\s+supplied\b", re.I),
    re.compile(r"(?:hình\s+ảnh|mô\s+tả|phụ\s+đề|dữ\s+liệu)\s+(?:được\s+cung\s+cấp|hiện\s+có|nguồn\s+cung\s+cấp)", re.I),
)


_LAWYER_HEDGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:doesn['’]t|does\s+not|don['’]t|do\s+not)\s+establish\b", re.I),
    re.compile(r"\bno\s+confirmation\s+here\b", re.I),
    re.compile(r"\b(?:cannot|can['’]t)\s+be\s+confirmed\b", re.I),
    re.compile(r"\bisn['’]t\s+clear\s+enough\s+to\s+establish\b", re.I),
    re.compile(r"\bcrucial\s+physical\s+sequence\s+unexplained\b", re.I),
    re.compile(r"\bremains?\s+unsettled\b", re.I),
    re.compile(r"\bstill\s+no\s+agreement\b", re.I),
    re.compile(r"\bhis\s+objection\s+remains\b", re.I),
    re.compile(r"\bthe\s+practitioner\b", re.I),
    re.compile(r"\bguiding\s+the\s+instrument\b", re.I),
    re.compile(r"\blower\s+thoracic\s+region\b", re.I),
    re.compile(r"\bsubjective\s+relief\b", re.I),
    re.compile(r"\bmore\s+mixed\s+than\s+appearances\s+suggest\b", re.I),
    re.compile(r"(?:không\s+đủ\s+cơ\s+sở\s+xác\s+nhận|không\s+chứng\s+minh\s+được\s+tình\s+trạng)", re.I),
)


def find_lawyer_hedges(text: str) -> list[str]:
    """Detect stiff courtroom/auditor disclaimer phrases so Pass 3B rewrites them into natural human speech."""
    if not text:
        return []
    hits: list[str] = []
    for pat in _LAWYER_HEDGE_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0).strip()
            if val and val not in hits:
                hits.append(val)
    return hits


_TRAILER_CLICHE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcoming\s+up\s*:", re.I),
    re.compile(r"\b(?:is|was)\s+(?:only|just)\s+the\s+trailer\b", re.I),
    re.compile(r"\b(?:we\s+need\s+to|let['’]s|time\s+to)\s+rewind(?:\s+a\s+little)?\b", re.I),
    re.compile(r"\bbelieve\s+it\s+or\s+not,\s+this\s+started\b", re.I),
    re.compile(r"(?:đây\s+mới\s+chỉ\s+là\s+màn\s+dạo\s+đầu|cần\s+tua\s+ngược\s+lại\s+một\s+chút)", re.I),
)

_VERBAL_TIC_WORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("apparently", re.compile(r"\bapparently\b", re.I)),
    ("officially", re.compile(r"\bofficially\b", re.I)),
    ("literally", re.compile(r"\bliterally\b", re.I)),
)

_OFFICE_MODE_METAPHOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:economy|airplane|silent|battery)\s+mode\b", re.I),
    re.compile(r"\bcustomer\s+(?:service|feedback|satisfaction(?:\s+survey)?)\b", re.I),
    re.compile(r"\b(?:drama|expression|facial-expression)\s+(?:budget|department)\b", re.I),
    re.compile(r"\b(?:service\s+desk|prevention\s+committee|selection\s+menu|work\s+schedule)\b", re.I),
)


def find_trailer_cliches(text: str) -> list[str]:
    """Detect staller TV-presenter trailer lines ('Coming up:', 'is only the trailer', 'need to rewind')."""
    if not text:
        return []
    hits: list[str] = []
    for pat in _TRAILER_CLICHE_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0).strip()
            if val and val not in hits:
                hits.append(val)
    return hits


def find_verbal_tics(beats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect overused AI verbal tics ('apparently' >1x) and repetitive corporate/phone-mode metaphors (>2x total)."""
    issues: list[dict[str, Any]] = []
    if not beats:
        return issues

    # 1. Trailer clichés on any beat (especially B01/B02)
    for idx, b in enumerate(beats, start=1):
        if not isinstance(b, dict):
            continue
        bid = b.get("beat_id", idx)
        txt = str(b.get("narration") or "")
        tc = find_trailer_cliches(txt)
        if tc:
            issues.append({"beat_id": bid, "type": "trailer_cliche", "matches": tc})

    # 2. Overused filler adverbs (allow at most 1 across entire script)
    for word_label, pat in _VERBAL_TIC_WORDS:
        hit_bids: list[Any] = []
        for idx, b in enumerate(beats, start=1):
            if not isinstance(b, dict):
                continue
            txt = str(b.get("narration") or "")
            if pat.search(txt):
                hit_bids.append(b.get("beat_id", idx))
        if len(hit_bids) > 1:
            for extra_bid in hit_bids[1:]:
                issues.append({"beat_id": extra_bid, "type": "overused_tic", "matches": [word_label]})

    # 3. Overused office / phone-mode joke template (allow at most 2 across entire script)
    metaphor_hits: list[tuple[Any, str]] = []
    for idx, b in enumerate(beats, start=1):
        if not isinstance(b, dict):
            continue
        txt = str(b.get("narration") or "")
        for mpat in _OFFICE_MODE_METAPHOR_PATTERNS:
            for m in mpat.finditer(txt):
                metaphor_hits.append((b.get("beat_id", idx), m.group(0).strip()))
    if len(metaphor_hits) > 2:
        for extra_bid, phrase in metaphor_hits[2:]:
            issues.append({"beat_id": extra_bid, "type": "repetitive_office_metaphor", "matches": [phrase]})

    return issues


def find_meta_leakage(text: str) -> list[str]:
    """Return all matched meta-process leakage phrases found in a narration string."""
    if not text:
        return []
    hits: list[str] = []
    for pat in _META_LEAK_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0).strip()
            if val and val not in hits:
                hits.append(val)
    return hits


def strip_meta_leakage_sentences(text: str) -> str:
    """Remove any sentence/clause containing meta-process leakage as a last-resort sanitizer."""
    if not text or not find_meta_leakage(text):
        return text
    # Split into sentences while keeping punctuation
    sents = re.split(r"(?<=[.!?…])\s+", text.strip())
    kept = [s.strip() for s in sents if s.strip() and not find_meta_leakage(s)]
    if kept:
        return " ".join(kept).strip()
    # If all sentences leaked, strip just the offending clauses/phrases cleanly
    cleaned = text
    for pat in _META_LEAK_PATTERNS:
        cleaned = pat.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-—")
    return cleaned

FORBIDDEN_PATCH_FIELDS = frozenset({
    "shot_ids",
    "source_range",
    "source_video",
    "source_id",
    "visual_focus",
    "original_insert",
    "planned_shots",
})

ALLOWED_PATCH_FIELDS = frozenset({
    "beat_id",
    "narration",
    "plan_id",
    "base_revision",
    "reason",
})


def parse_strict_positive_int(val: Any) -> int | None:
    """Parse a strict ASCII positive integer (> 0), rejecting bool, float, unicode superscripts, and invalid strings."""
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    if isinstance(val, str):
        s = val.strip()
        if s and s.isascii() and s.isdigit():
            try:
                n = int(s)
                return n if n > 0 else None
            except ValueError:
                return None
    return None


def make_source_hash(source_path: str) -> str:
    """Return a stable 8-char hex hash of the normalized source video path."""
    norm = (source_path or "").strip().replace("\\", "/").lower()
    if not norm:
        return "00000000"
    return hashlib.md5(norm.encode("utf-8")).hexdigest()[:8]


def infer_source_id(shot_id: str, fallback: str = "V1") -> str:
    """Extract stable source_id prefix (e.g. 'V1' from 'V1_S004', else fallback)."""
    sid = str(shot_id or "").strip()
    if "_" in sid:
        prefix = sid.split("_", 1)[0]
        if prefix.upper().startswith("V") and prefix[1:].isdigit():
            return prefix.upper()
    return fallback


@dataclass(frozen=True)
class ShotEvidenceRef:
    shot_id: str
    source_id: str
    source_hash: str


@dataclass(frozen=True)
class SourceRange:
    source_id: str
    source_hash: str
    shot_id: str
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, round(self.end_sec - self.start_sec, 3))


@dataclass(frozen=True)
class HookLock:
    required_shot_ids: tuple[str, ...]
    optional_shot_ids: tuple[str, ...] = ()
    hook_beat_ids: tuple[int, ...] = (1,)
    event_label: str = ""
    invalid_requested_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrozenBeatVisual:
    beat_id: int
    section: str
    shot_refs: tuple[ShotEvidenceRef, ...]
    required_evidence_ids: tuple[str, ...]
    visual_focus: str

    @property
    def shot_ids(self) -> tuple[str, ...]:
        return tuple(r.shot_id for r in self.shot_refs)

    @property
    def source_ids(self) -> tuple[str, ...]:
        out: list[str] = []
        for r in self.shot_refs:
            if r.source_id not in out:
                out.append(r.source_id)
        return tuple(out)


@dataclass(frozen=True)
class FrozenVisualPlan:
    plan_id: str
    revision: int
    narrative_mode: str
    hook_lock: HookLock | None
    beats: tuple[FrozenBeatVisual, ...]

    def beat_map(self) -> dict[int, FrozenBeatVisual]:
        return {b.beat_id: b for b in self.beats}


@dataclass(frozen=True)
class NarrationPatch:
    beat_id: int
    narration: str
    plan_id: str = ""
    base_revision: int | None = None
    reason: str = ""


@dataclass(frozen=True)
class ResolvedClip:
    source_id: str
    source_hash: str
    source_path: str
    shot_id: str
    src_start: float
    src_end: float
    out_duration: float
    speed: float
    match_level: str
    mirror: bool = False
    zoom: float = 1.0


@dataclass(frozen=True)
class ResolvedTimelinePlan:
    plan_id: str
    revision: int
    narrative_mode: str
    clips: tuple[ResolvedClip, ...]


def build_hook_lock(
    editorial_plan: dict[str, Any] | None,
    comprehension: dict[str, Any] | None = None,
    valid_shot_ids: set[str] | None = None,
) -> HookLock | None:
    """Build an immutable HookLock from Pass 2's chosen hook_shot_ids.

    Distinguishes 'no hook requested' vs 'Pass 2 requested invalid shot_ids' (records `invalid_requested_ids`
    instead of silently falling back to Pass 1!).
    """
    ep = editorial_plan or {}
    prof = (comprehension or {}).get("content_profile") or {}

    raw_ep_hooks = [str(s or "").strip() for s in (ep.get("hook_shot_ids") or []) if str(s or "").strip()]
    req: list[str] = []
    invalid_req: list[str] = []
    for s in raw_ep_hooks:
        if valid_shot_ids is not None and s not in valid_shot_ids:
            if s not in invalid_req:
                invalid_req.append(s)
        elif s not in req:
            req.append(s)

    opt: list[str] = []
    for sid in (prof.get("best_hook_shot_ids") or []):
        s = str(sid or "").strip()
        if s and (valid_shot_ids is None or s in valid_shot_ids) and s not in req and s not in opt:
            opt.append(s)

    # Only fall back to Pass 1 best_hook_shot_ids if Pass 2 did NOT specify any hook_shot_ids at all
    if not raw_ep_hooks and not req and opt:
        req = opt[:2]
        opt = opt[2:]

    if not req and not invalid_req:
        return None

    sec0 = (ep.get("sections") or [{}])[0]
    ev_label = str(sec0.get("name") or "") if isinstance(sec0, dict) else ""
    return HookLock(
        required_shot_ids=tuple(req),
        optional_shot_ids=tuple(opt),
        hook_beat_ids=(1,),
        event_label=ev_label,
        invalid_requested_ids=tuple(invalid_req),
    )


def validate_hook_lock(beats: list[dict[str, Any]], hook_lock: HookLock | None) -> list[str]:
    """Check whether Hook beats satisfy HookLock (always flagging any invalid Pass 2 hook_shot_ids)."""
    if hook_lock is None:
        return []
    errs: list[str] = []
    if hook_lock.invalid_requested_ids:
        errs.append(f"INVALID_PASS2_HOOK_SHOTS:{list(hook_lock.invalid_requested_ids)}")
    if not hook_lock.required_shot_ids:
        return errs
    if not beats:
        errs.append("HOOK_NOT_RENDERED:empty_beats")
        return errs
    req_set = set(hook_lock.required_shot_ids)
    by_id: dict[int, dict[str, Any]] = {}
    for idx, b in enumerate(beats, start=1):
        if not isinstance(b, dict):
            continue
        raw_bid = b.get("beat_id")
        bid = idx if raw_bid is None else parse_strict_positive_int(raw_bid)
        if bid is not None and bid not in by_id:
            by_id[bid] = b
    hook_shots: set[str] = set()
    for bid in hook_lock.hook_beat_ids:
        b = by_id.get(bid)
        if b:
            for sid in (b.get("shot_ids") or []):
                hook_shots.add(str(sid))
    if not (hook_shots & req_set):
        errs.append(
            f"HOOK_NOT_RENDERED:beat_shots={sorted(hook_shots)}_missing_required={list(hook_lock.required_shot_ids)}"
        )
    return errs


def freeze_visual_plan(
    draft_script: dict[str, Any],
    editorial_plan: dict[str, Any] | None,
    shot_catalog: dict[str, Any] | None,
    narrative_mode: str,
    comprehension: dict[str, Any] | None = None,
    revision: int = 1,
) -> FrozenVisualPlan:
    """Freeze all beat visual assignments (per-shot source identity) into an immutable FrozenVisualPlan.

    Also stamps `plan_id` and `plan_revision` onto `draft_script` so `apply_narration_patches`
    can strictly verify draft↔plan identity and prevent patch replay.
    """
    shots_list = (shot_catalog or {}).get("shots") or []
    shot_map = {str(s.get("shot_id")): s for s in shots_list if isinstance(s, dict) and s.get("shot_id")}
    valid_ids = set(shot_map.keys()) if shot_map else None
    hook_lock = build_hook_lock(editorial_plan, comprehension, valid_shot_ids=valid_ids)

    seen_bids: set[int] = set()
    frozen_beats: list[FrozenBeatVisual] = []
    for idx, b in enumerate((draft_script or {}).get("beats") or [], start=1):
        if not isinstance(b, dict):
            continue
        raw_bid = b.get("beat_id")
        if raw_bid is None:
            bid = idx
            b["beat_id"] = bid
        else:
            parsed = parse_strict_positive_int(raw_bid)
            if parsed is None:
                raise ValueError(f"INVALID_DRAFT_BEAT_ID:index={idx}:val={raw_bid!r}")
            bid = parsed
        if bid in seen_bids:
            raise ValueError(f"DUPLICATE_DRAFT_BEAT_ID:{bid}")
        seen_bids.add(bid)

        refs: list[ShotEvidenceRef] = []
        for raw_s in (b.get("shot_ids") or []):
            s = str(raw_s or "").strip()
            if not s:
                continue
            sh = shot_map.get(s)
            if sh is None and valid_ids is not None:
                continue  # Ignore hallucinated shot_ids not in catalog
            src_path = str((sh or {}).get("source_video") or "")
            refs.append(
                ShotEvidenceRef(
                    shot_id=s,
                    source_id=infer_source_id(s, fallback="V1"),
                    source_hash=make_source_hash(src_path),
                )
            )
        sids = tuple(r.shot_id for r in refs)
        req_ev = (sids[0],) if sids else ()
        if hook_lock and bid in hook_lock.hook_beat_ids:
            matched_hook = tuple(s for s in sids if s in hook_lock.required_shot_ids)
            if matched_hook:
                req_ev = matched_hook
        frozen_beats.append(
            FrozenBeatVisual(
                beat_id=bid,
                section=str(b.get("section") or ""),
                shot_refs=tuple(refs),
                required_evidence_ids=req_ev,
                visual_focus=str(b.get("visual_focus") or ""),
            )
        )

    plan_id = str((draft_script or {}).get("plan_id") or uuid.uuid4().hex[:10])
    if isinstance(draft_script, dict):
        draft_script["plan_id"] = plan_id
        draft_script["plan_revision"] = int(revision)

    return FrozenVisualPlan(
        plan_id=plan_id,
        revision=int(revision),
        narrative_mode=str(narrative_mode or "chronological"),
        hook_lock=hook_lock,
        beats=tuple(frozen_beats),
    )


def apply_narration_patches(
    draft_script: dict[str, Any],
    frozen_plan: FrozenVisualPlan,
    raw_patches: list[dict[str, Any]],
    atomic: bool = True,
    drop_beat_ids: list[int] | None = None,
    min_total_words: int = 120,
) -> tuple[dict[str, Any], int, list[str]]:
    """Validate & apply Pass 3B narration-only patches transactionally on a copy of draft_script.

    Rules enforced in Python (never trusting LLM prompt compliance):
    1. Verifies draft_script matches `frozen_plan.plan_id` and `frozen_plan.revision` (blocks replay!).
    2. Rejects forbidden visual fields (`shot_ids`, `source_range`, `visual_focus`, etc.), unknown fields,
       invalid/non-positive/bool/float `beat_id`, unknown or duplicate `beat_id`, stale `base_revision`, empty narration.
    3. When `atomic=True` (default): all-or-nothing — if ANY patch in the batch is invalid,
       returns an unchanged deepcopy of `draft_script` with `applied=0` and full `errors`!
    4. Re-locks every beat's `shot_ids` and `visual_focus` from `frozen_plan`.
    """
    errors: list[str] = []
    out_unchanged = copy.deepcopy(draft_script)
    if not isinstance(raw_patches, list):
        return out_unchanged, 0, ["INVALID_PATCH_LIST"]

    # 1. Strictly require draft plan_id & plan_revision to match frozen_plan (anti-replay & cross-plan guard!)
    d_plan_id = str((draft_script or {}).get("plan_id") or "").strip()
    d_rev = (draft_script or {}).get("plan_revision")
    if not d_plan_id or d_plan_id != frozen_plan.plan_id:
        return out_unchanged, 0, [f"DRAFT_PLAN_ID_MISMATCH:got={d_plan_id!r}:want={frozen_plan.plan_id!r}"]
    parsed_d_rev = parse_strict_positive_int(d_rev)
    if parsed_d_rev != frozen_plan.revision:
        return out_unchanged, 0, [f"DRAFT_REVISION_MISMATCH:got={d_rev!r}:want={frozen_plan.revision}"]

    # 2. Verify draft beats structure & exact beat_id set matches frozen_plan before applying anything!
    frozen_by_id = frozen_plan.beat_map()
    draft_beats = (draft_script or {}).get("beats")
    if not isinstance(draft_beats, list):
        return out_unchanged, 0, ["INVALID_DRAFT_BEATS_LIST"]
    draft_bid_set: set[int] = set()
    for idx, b in enumerate(draft_beats, start=1):
        if not isinstance(b, dict):
            return out_unchanged, 0, [f"INVALID_DRAFT_BEAT_DICT:index={idx}"]
        bid_chk = parse_strict_positive_int(b.get("beat_id"))
        if bid_chk is None or bid_chk in draft_bid_set:
            return out_unchanged, 0, [f"CORRUPT_DRAFT_BEAT_ID:index={idx}:val={b.get('beat_id')!r}"]
        draft_bid_set.add(bid_chk)
    if draft_bid_set != set(frozen_by_id.keys()):
        return out_unchanged, 0, [
            f"DRAFT_BEAT_SET_MISMATCH:draft={sorted(draft_bid_set)}:frozen={sorted(frozen_by_id.keys())}"
        ]

    seen_bids: set[int] = set()
    valid_patches: list[NarrationPatch] = []

    for i, raw in enumerate(raw_patches):
        if not isinstance(raw, dict):
            errors.append(f"PATCH_{i}_NOT_DICT")
            continue

        bad_keys = sorted(set(raw.keys()) & FORBIDDEN_PATCH_FIELDS)
        if bad_keys:
            errors.append(f"FORBIDDEN_VISUAL_MUTATION:beat={raw.get('beat_id')}:keys={bad_keys}")
            continue

        extra_keys = sorted(set(raw.keys()) - ALLOWED_PATCH_FIELDS)
        if extra_keys:
            errors.append(f"UNKNOWN_PATCH_FIELDS:beat={raw.get('beat_id')}:keys={extra_keys}")
            continue

        bid = parse_strict_positive_int(raw.get("beat_id"))
        if bid is None:
            errors.append(f"INVALID_BEAT_ID:index={i}:val={raw.get('beat_id')!r}")
            continue

        if bid not in frozen_by_id:
            errors.append(f"UNKNOWN_BEAT_ID:{bid}")
            continue

        if bid in seen_bids:
            errors.append(f"DUPLICATE_PATCH_BEAT_ID:{bid}")
            continue

        p_plan_id = str(raw.get("plan_id") or "").strip()
        if p_plan_id and p_plan_id != frozen_plan.plan_id:
            errors.append(f"PLAN_ID_MISMATCH:beat={bid}:got={p_plan_id}:want={frozen_plan.plan_id}")
            continue

        base_rev = raw.get("base_revision")
        if base_rev is not None:
            parsed_rev = parse_strict_positive_int(base_rev)
            if parsed_rev != frozen_plan.revision:
                errors.append(f"STALE_REVISION:beat={bid}:got={base_rev}:want={frozen_plan.revision}")
                continue

        nar = str(raw.get("narration") or "").strip()
        if not nar:
            errors.append(f"EMPTY_NARRATION:beat={bid}")
            continue

        leaks = find_meta_leakage(nar)
        if leaks:
            errors.append(f"META_LEAKAGE_DETECTED:beat={bid}:matches={leaks[:3]}")
            continue

        seen_bids.add(bid)
        valid_patches.append(
            NarrationPatch(
                beat_id=bid,
                narration=nar,
                plan_id=frozen_plan.plan_id,
                base_revision=frozen_plan.revision,
                reason=str(raw.get("reason") or "").strip(),
            )
        )

    # All-or-nothing transactional check
    if atomic and errors:
        return out_unchanged, 0, errors

    out = copy.deepcopy(draft_script)
    beats_out = out.get("beats") if isinstance(out.get("beats"), list) else []
    by_id: dict[int, dict[str, Any]] = {}
    for idx, b in enumerate(beats_out, start=1):
        if not isinstance(b, dict):
            continue
        raw_bid = b.get("beat_id")
        bid = idx if raw_bid is None else parse_strict_positive_int(raw_bid)
        if bid is None or bid in by_id:
            return out_unchanged, 0, [f"CORRUPT_DRAFT_BEAT_IDS:index={idx}"]
        by_id[bid] = b

    applied = 0
    for patch in valid_patches:
        if patch.beat_id in by_id:
            by_id[patch.beat_id]["narration"] = patch.narration
            applied += 1

    # Belt-and-suspenders invariant: restore frozen visual fields on every beat
    for bid, fb in frozen_by_id.items():
        if bid in by_id:
            by_id[bid]["shot_ids"] = list(fb.shot_ids)
            by_id[bid]["visual_focus"] = fb.visual_focus

    # Controlled Pass 3B Beat Trimming (Backend Validator):
    # - NEVER drop Beat 1 (Hook) or the final Beat (Payoff/Reveal).
    # - Cap drops at <= 30% of beats.
    # - Refuse any drop that would push remaining spoken words below `min_total_words` (protects >=65s TikTok floor).
    # - Re-index surviving beats cleanly 1..N.
    dropped_count = 0
    if isinstance(drop_beat_ids, list) and drop_beat_ids and len(beats_out) >= 6:
        ordered_bids = [
            parse_strict_positive_int(b.get("beat_id")) or idx
            for idx, b in enumerate(beats_out, start=1)
            if isinstance(b, dict)
        ]
        first_bid = ordered_bids[0] if ordered_bids else 1
        last_bid = ordered_bids[-1] if ordered_bids else len(ordered_bids)
        max_drops = max(1, int(len(ordered_bids) * 0.30))
        valid_drops: set[int] = set()
        for raw_d in drop_beat_ids:
            dbid = parse_strict_positive_int(raw_d)
            if dbid is None or dbid not in by_id or dbid in (first_bid, last_bid):
                continue
            if len(valid_drops) >= max_drops:
                break
            valid_drops.add(dbid)
        if valid_drops:
            surviving = [
                b for idx, b in enumerate(beats_out, start=1)
                if isinstance(b, dict) and (parse_strict_positive_int(b.get("beat_id")) or idx) not in valid_drops
            ]
            rem_words = sum(len(str(b.get("narration") or "").split()) for b in surviving)
            if len(surviving) >= 5 and rem_words >= max(90, int(min_total_words or 120)):
                for new_idx, b in enumerate(surviving, start=1):
                    b["beat_id"] = new_idx
                out["beats"] = surviving
                dropped_count = len(valid_drops)

    out["plan_id"] = frozen_plan.plan_id
    out["plan_revision"] = frozen_plan.revision + (1 if (applied > 0 or dropped_count > 0) else 0)
    return out, applied + dropped_count, errors
