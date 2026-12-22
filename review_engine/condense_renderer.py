"""Renderer for Smart Condense Mode (`✂️ Thu Gọn Gốc — Giữ Tiếng Gốc, Không Thêm Giọng AI`).

Consumes an immutable `SelectionPlan` and produces:
- Clean long-block clips (`condense_block_XXX.mp4`) with original audio preserved, consonant-safe 25ms micro-fades,
  and per-source (NEVER per-subclip) loudness balancing so room tone never pumps across cuts.
- Exact time-mapped SRT & CapCut Captions (`original` | `translate` | `off`) via `t_new = P_i + (t_src - a_i) / eff_speed`.
- Optional `skip_master_mp4=True` fast path for instant CapCut PC multi-track export.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from core import hardware_manager
from core.config_manager import atomic_write_json
from core.voice_engine import VoiceEngine, _fmt_srt_time, probe_audio_duration
from review_engine.beat_locked_editor import CREATE_NO_WINDOW, BeatLockedEditor, _ffmpeg_escape_path, _run_ffmpeg
from review_engine.smart_condenser import (
    SelectedBlock,
    SelectionPlan,
    SmartCondensePlanner,
    enforce_subtitle_invariants,
    map_subtitles_to_condensed_timeline,
    merge_readable_subtitle_cues,
)

logger = logging.getLogger("CondenseRenderer")


def write_mapped_cues_srt(cues: list[dict[str, Any]], out_srt: Path, max_chars: int = 54) -> Path:
    """Write mapped `{start, end, text}` cues to a clean UTF-8 `.srt` file."""
    lines: list[str] = []
    idx = 1
    for c in cues:
        txt = re.sub(r"\s+", " ", str(c.get("text") or "")).strip()
        if not txt:
            continue
        s = max(0.0, float(c.get("start") or 0.0))
        e = max(s + 0.15, float(c.get("end") or (s + 1.0)))
        # Wrap gently into <= 2 balanced lines if long
        if len(txt) > max_chars and " " in txt:
            mid = len(txt) // 2
            sp_l = txt.rfind(" ", 0, mid + 8)
            sp_r = txt.find(" ", max(0, mid - 8))
            split_at = sp_l if sp_l > 8 else sp_r
            if split_at > 8:
                txt = txt[:split_at].strip() + "\n" + txt[split_at:].strip()
        lines.append(f"{idx}\n{_fmt_srt_time(s)} --> {_fmt_srt_time(e)}\n{txt}\n")
        idx += 1
    out_srt.write_text("\n".join(lines), encoding="utf-8")
    return out_srt


class CondenseRenderer:
    """Renders long original-audio blocks, maps subtitles, and packages MP4 + CapCut manifest."""

    def __init__(self, form: dict[str, Any], variant_index: int = 1, random_mirror: bool = False):
        self.form = form
        self.base_editor = BeatLockedEditor(form=form, variant_index=variant_index, random_mirror=random_mirror)
        self.hw = hardware_manager.get_hardware_profile()

    @staticmethod
    def _measure_source_gain_db(video_path: str, target_mean_db: float = -18.0) -> float:
        """Measure source mean volume once (for multi-source balancing ONLY — never per-subclip!)."""
        if not video_path or not os.path.isfile(video_path):
            return 0.0
        try:
            res = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-t", "45", "-i", video_path,
                    "-vn", "-af", "volumedetect", "-f", "null", "-",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="ignore",
                creationflags=CREATE_NO_WINDOW,
                timeout=20,
            )
            m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", res.stderr or "")
            if not m:
                return 0.0
            mean_db = float(m.group(1))
            if mean_db <= -70.0:
                return 0.0
            diff = target_mean_db - mean_db
            return round(max(-8.0, min(10.0, diff)), 2)
        except Exception:
            return 0.0

    @staticmethod
    def _has_persistent_corner_watermark(video_path: str) -> bool:
        """Detect static burned-in corner text/logos (e.g. POPS Anime / TV channel watermarks) across 5 frames."""
        if not video_path or not os.path.isfile(video_path):
            return False
        try:
            import cv2
            import numpy as np

            cap = cv2.VideoCapture(video_path)
            n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if n_f < 120:
                cap.release()
                return False
            rois_tl: list[Any] = []
            rois_tr: list[Any] = []
            for frac in (0.16, 0.32, 0.50, 0.68, 0.82):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(n_f * frac))
                ok, frm = cap.read()
                if not ok or frm is None:
                    continue
                gray = cv2.resize(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (640, 360))
                ed = cv2.Canny(gray, 80, 180)
                rois_tl.append((ed[8:58, 10:155] > 0).astype(np.float32))
                rois_tr.append((ed[8:58, 485:630] > 0).astype(np.float32))
            cap.release()
            if len(rois_tl) < 4:
                return False
            # Persistent watermark edges stay in the exact same pixel positions across >= 80% of sampled frames
            mean_tl = sum(rois_tl) / len(rois_tl)
            mean_tr = sum(rois_tr) / len(rois_tr)
            pers_tl = float((mean_tl >= 0.78).mean())
            pers_tr = float((mean_tr >= 0.78).mean())
            return pers_tl >= 0.018 or pers_tr >= 0.018
        except Exception:
            return False

    def _render_condense_block(
        self,
        blk: SelectedBlock,
        out_mp4: Path,
        mirror: bool = False,
        zoom: float = 1.0,
        source_gain_db: float = 0.0,
        fade_in: bool = True,
        fade_out: bool = True,
    ) -> None:
        """Render a single continuous block at 1.0x with embedded original audio (micro-fades ONLY at real jump cuts!)."""
        dur = max(0.5, blk.src_end - blk.src_start)
        vf = self.base_editor._build_canvas_filter(
            zoom=float(zoom or 1.0),
            mirror=mirror,
            speed=1.0,
            out_dur=dur,
        )
        fade_d = min(0.025, dur * 0.08)
        fade_out_st = max(0.0, dur - fade_d)
        af_parts = ["aresample=48000"]
        if abs(source_gain_db) >= 0.3:
            af_parts.append(f"volume={source_gain_db:.2f}dB")
        if fade_in:
            af_parts.append(f"afade=t=in:st=0:d={fade_d:.3f}")
        if fade_out:
            af_parts.append(f"afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}")
        af_parts.append("alimiter=limit=0.92:level=disabled")
        af_chain = ",".join(af_parts)

        uses_complex = ";" in vf
        cmd = ["ffmpeg", "-y", "-ss", f"{blk.src_start:.3f}", "-t", f"{dur:.3f}", "-i", blk.source_video]
        if uses_complex:
            fc = (
                f"[0:v]{vf}[vout];"
                f"[0:a]{af_chain}[aout]"
            )
            cmd += ["-filter_complex", fc, "-map", "[vout]", "-map", "[aout]"]
        else:
            cmd += ["-vf", vf, "-af", af_chain, "-map", "0:v:0", "-map", "0:a?"]

        cmd += self.base_editor._encoder_args() + [
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            "-shortest",
            str(out_mp4),
        ]
        try:
            _run_ffmpeg(cmd, label=f"condense_blk_{blk.block_index}")
        except Exception:
            # Fallback if source has NO audio stream at all (pure silent video): synthesize silent stereo track
            cmd_silent = [
                "ffmpeg", "-y",
                "-ss", f"{blk.src_start:.3f}", "-t", f"{dur:.3f}", "-i", blk.source_video,
                "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
            ]
            if uses_complex:
                cmd_silent += ["-filter_complex", f"[0:v]{vf}[vout]", "-map", "[vout]", "-map", "1:a:0"]
            else:
                cmd_silent += ["-vf", vf, "-map", "0:v:0", "-map", "1:a:0"]
            cmd_silent += self.base_editor._encoder_args() + [
                "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                "-shortest",
                str(out_mp4),
            ]
            _run_ffmpeg(cmd_silent, label=f"condense_blk_silent_{blk.block_index}")

    @staticmethod
    def _rescue_bgm_masked_cues_in_blocks(
        cues_by_source: dict[int, list[dict[str, Any]]],
        blocks: list[SelectedBlock],
        job_path: Path,
        model_size: str = "small",
        device: str = "auto",
        max_gaps_to_probe: int = 6,
    ) -> dict[int, list[dict[str, Any]]]:
        """Local Gap Rescue (M4): re-probe suspicious 3.2s–16.0s internal subtitle gaps inside kept speech blocks.

        Avoids lowering Whisper VAD globally (zero hallucinations on OP/ED/music videos) and NEVER deletes real speaker
        thank-you/outro lines via keywords — only fills genuine speech masked by loud climax BGM!
        """
        if not cues_by_source or not blocks:
            return cues_by_source

        updated: dict[int, list[dict[str, Any]]] = {k: copy.deepcopy(v) for k, v in cues_by_source.items()}
        candidate_gaps: list[tuple[float, int, str, float, float]] = []

        for blk in blocks:
            src_idx = blk.source_index
            src_cues = updated.get(src_idx) or []
            # Only probe sources that clearly contain dialogue (skip pure silent/music sources!)
            if len(src_cues) < 6 or not blk.source_video or not os.path.isfile(blk.source_video):
                continue
            in_blk = sorted(
                [
                    c for c in src_cues
                    if float(c.get("end") or 0.0) > blk.src_start + 0.05
                    and float(c.get("start") or 0.0) < blk.src_end - 0.05
                ],
                key=lambda x: float(x.get("start") or 0.0),
            )
            if len(in_blk) < 2:
                continue

            pts: list[tuple[float, float]] = []
            first_s = float(in_blk[0]["start"])
            if 3.2 <= first_s - blk.src_start <= 14.0:
                pts.append((blk.src_start, first_s))
            for i in range(len(in_blk) - 1):
                g0 = float(in_blk[i]["end"])
                g1 = float(in_blk[i + 1]["start"])
                if 3.2 <= (g1 - g0) <= 16.0:
                    pts.append((g0, g1))
            last_e = float(in_blk[-1]["end"])
            if 3.2 <= blk.src_end - last_e <= 14.0:
                pts.append((last_e, blk.src_end))

            # Prioritize climax/resolution blocks where loud BGM most commonly masks VAD
            role_prio = 2.0 if blk.role in ("climax_scene", "resolution") else 1.0
            for g0, g1 in pts:
                candidate_gaps.append((role_prio * (g1 - g0), src_idx, blk.source_video, g0, g1))

        if not candidate_gaps:
            return updated

        candidate_gaps.sort(key=lambda x: x[0], reverse=True)
        rescue_dir = job_path / "gap_rescue"
        rescue_dir.mkdir(parents=True, exist_ok=True)
        rescued_count = 0

        for idx_g, (_prio, src_idx, src_vid, g0, g1) in enumerate(candidate_gaps[:max_gaps_to_probe], start=1):
            pad_s = max(0.0, g0 - 0.15)
            dur_s = max(1.0, (g1 - pad_s) + 0.15)
            wav_slice = rescue_dir / f"gap_{idx_g:02d}.wav"
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", f"{pad_s:.3f}", "-t", f"{dur_s:.3f}", "-i", src_vid,
                        "-vn", "-ac", "1", "-ar", "16000", str(wav_slice),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    creationflags=CREATE_NO_WINDOW,
                    timeout=15,
                    check=True,
                )
                extra_cues = VoiceEngine.extract_word_aligned_cues(
                    wav_slice,
                    model_size=model_size,
                    device=device,
                    vad_parameters={
                        "threshold": 0.33,
                        "min_silence_duration_ms": 280,
                        "speech_pad_ms": 220,
                    },
                    max_no_speech_prob=0.72,
                )
                for ec in extra_cues:
                    abs_s = round(pad_s + float(ec["start"]), 3)
                    abs_e = round(pad_s + float(ec["end"]), 3)
                    # Keep strictly inside [g0 - 0.02, g1 + 0.02] so we never duplicate neighbor cues!
                    if abs_e <= g0 + 0.08 or abs_s >= g1 - 0.08:
                        continue
                    clip_s = max(round(g0 + 0.02, 3), abs_s)
                    clip_e = min(round(g1 - 0.02, 3), abs_e)
                    if clip_e - clip_s >= 0.18 and str(ec.get("text") or "").strip():
                        updated[src_idx].append({
                            "start": clip_s,
                            "end": clip_e,
                            "text": str(ec["text"]).strip(),
                        })
                        rescued_count += 1
            except Exception as exc:
                logger.debug("Local gap rescue skipped on %.1f-%.1fs (%s)", g0, g1, exc)
            finally:
                try:
                    if wav_slice.is_file():
                        wav_slice.unlink()
                except Exception:
                    pass

        if rescued_count > 0:
            for k in updated:
                updated[k].sort(key=lambda x: (float(x.get("start") or 0.0), float(x.get("end") or 0.0)))
            logger.info("🎧 [Local Gap Rescue] Đã khôi phục %d câu phụ đề bị nhạc nền lớn che khuất!", rescued_count)
        return updated

    def render_plan(
        self,
        plan: SelectionPlan,
        cues_by_source: dict[int, list[dict[str, Any]]],
        job_dir: str | Path,
        output_mp4: str | Path,
        shot_catalog: dict[str, Any] | None = None,
        subtitle_mode: str = "original",  # original | translate | off
        target_language: str = "en",
        planner: SmartCondensePlanner | None = None,
        final_speed: float = 1.0,
        final_volume_pct: float = 100.0,
        frame_transform: dict[str, Any] | None = None,
        skip_master_mp4: bool = False,
    ) -> dict[str, Any]:
        """Render SelectionPlan into CapCut multi-track segments + mapped subtitles + optional MP4."""
        job_path = Path(job_dir)
        seg_dir = job_path / "render_segments"
        seg_dir.mkdir(parents=True, exist_ok=True)
        out_mp4_path = Path(output_mp4)
        out_mp4_path.parent.mkdir(parents=True, exist_ok=True)

        if not plan.blocks:
            raise RuntimeError("SelectionPlan không có phân cảnh nào để xuất.")

        first_src = plan.blocks[0].source_video
        self.base_editor._resolve_native_canvas(first_src, shot_catalog=shot_catalog)

        eff_speed = max(0.5, min(2.0, float(final_speed or plan.final_speed or 1.0)))
        eff_vol_pct = max(10.0, min(1000.0, float(final_volume_pct if final_volume_pct is not None else 100.0)))
        has_speed = abs(eff_speed - 1.0) > 0.005
        has_vol = abs(eff_vol_pct - 100.0) > 0.5

        unique_sources = {b.source_video for b in plan.blocks if b.source_video}
        gain_by_src: dict[str, float] = {}
        if len(unique_sources) >= 2:
            for sv in unique_sources:
                gain_by_src[sv] = self._measure_source_gain_db(sv)

        concat_entries: list[Path] = []
        segment_manifest: list[dict[str, Any]] = []
        real_block_out_durs: dict[int, float] = {}
        speed_tagged_blocks: list[SelectedBlock] = []

        logger.info(
            "✂️ [Thu Gọn Gốc] Đang xuất %d mảng dài liền mạch (Tổng gốc giữ lại: %.1fs → Thành phẩm dự kiến: %.1fs)...",
            len(plan.blocks),
            plan.actual_src_dur_sec,
            plan.est_output_dur_sec,
        )

        watermark_veto_by_src: dict[str, bool] = {}
        if self.base_editor.random_mirror:
            for sv in unique_sources:
                has_wm = self._has_persistent_corner_watermark(sv)
                watermark_veto_by_src[sv] = has_wm
                if has_wm:
                    logger.info(
                        "🛡️ [Text/Logo Guard] Phát hiện logo chữ cố định ở góc video (%s) → Tự tắt lật gương, chuyển sang nhích nhẹ Zoom 104%% để không đảo ngược chữ!",
                        Path(sv).name,
                    )

        prev_blk: SelectedBlock | None = None
        prev_mirror: bool = False
        prev_zoom: float = 1.0
        prev_speed: float = eff_speed
        punch_in_toggle = False
        n_blks = len(plan.blocks)
        for b_i, blk in enumerate(plan.blocks):
            blk_mp4 = seg_dir / f"condense_block_{blk.block_index:03d}.mp4"
            wm_veto = watermark_veto_by_src.get(blk.source_video, False)
            next_blk = plan.blocks[b_i + 1] if (b_i + 1) < n_blks else None
            is_seamless_from_prev = bool(
                prev_blk is not None
                and prev_blk.source_video == blk.source_video
                and abs(blk.src_start - prev_blk.src_end) <= 0.08
            )
            is_seamless_to_next = bool(
                next_blk is not None
                and next_blk.source_video == blk.source_video
                and abs(next_blk.src_start - blk.src_end) <= 0.08
            )

            if is_seamless_from_prev:
                # Inside a continuous narrative arc (<20s seamless split): NEVER flip mirror or jump zoom mid-scene!
                blk_mirror = prev_mirror
                blk_zoom = prev_zoom
            else:
                want_mirror = bool(
                    self.base_editor.random_mirror
                    and (not wm_veto)
                    and (self.base_editor.rng.random() < 0.30)
                )
                seg_text_veto = (
                    BeatLockedEditor.segment_has_visible_text(blk.source_video, blk.src_start, blk.src_end)
                    if want_mirror
                    else False
                )
                blk_mirror = bool(want_mirror and not seg_text_veto)
                # Subtle 1.00x <-> 1.04x camera punch-in ONLY across real jump cuts (smooths jump cuts & breaks visual fingerprint!)
                if (
                    prev_blk is not None
                    and prev_blk.source_video == blk.source_video
                    and 0.5 <= (blk.src_start - prev_blk.src_end) <= 20.0
                ):
                    punch_in_toggle = not punch_in_toggle
                else:
                    punch_in_toggle = False
                blk_zoom = 1.04 if (punch_in_toggle or seg_text_veto or (wm_veto and self.base_editor.random_mirror and blk.block_index % 2 == 0)) else 1.0

            self._render_condense_block(
                blk=blk,
                out_mp4=blk_mp4,
                mirror=blk_mirror,
                zoom=blk_zoom,
                source_gain_db=gain_by_src.get(blk.source_video, 0.0),
                fade_in=not is_seamless_from_prev,
                fade_out=not is_seamless_to_next,
            )
            prev_blk = blk
            prev_mirror = blk_mirror
            prev_zoom = blk_zoom
            real_1x_dur = probe_audio_duration(blk_mp4) or blk.src_duration_sec
            # Smooth micro-speed drift (±2.5%) across seamless splits so voice NEVER lurches mid-sentence,
            # while real chapter jump cuts get full ±6% variation for Content-ID timing safety!
            spd_lo = max(0.85, eff_speed * 0.94)
            spd_hi = min(1.50, eff_speed * 1.06)
            if is_seamless_from_prev:
                drift = random.uniform(-0.025, 0.025)
                if abs(drift) < 0.01:
                    drift = 0.015 if prev_speed <= eff_speed else -0.015
                blk_speed = round(max(spd_lo, min(spd_hi, prev_speed + drift)), 2)
            else:
                blk_speed = round(max(spd_lo, min(spd_hi, eff_speed * random.uniform(0.94, 1.06))), 2)
            prev_speed = blk_speed
            real_out_dur = round(real_1x_dur / blk_speed, 3)
            real_block_out_durs[blk.block_index] = real_out_dur

            b_copy = copy.deepcopy(blk)
            b_copy.speed = blk_speed
            speed_tagged_blocks.append(b_copy)

            concat_entries.append(blk_mp4)
            segment_manifest.append({
                "kind": "condense",
                "role": str(getattr(blk, "role", "") or ""),
                "beat_index": blk.block_index,
                "video_path": str(blk_mp4),
                "audio_path": "",
                "has_embedded_audio": True,
                "duration_sec": round(real_1x_dur, 3),
                "playback_speed": blk_speed,
            })

        # Map subtitles accurately onto the condensed post-speed timeline!
        est_total_out = round(sum(real_block_out_durs.values()), 3)
        sub_mode = (subtitle_mode or "original").strip().lower()
        srt_path = job_path / "review.srt"
        mapped_cues: list[dict[str, Any]] = []
        if sub_mode != "off":
            rescued_cues_by_source = self._rescue_bgm_masked_cues_in_blocks(
                cues_by_source=cues_by_source,
                blocks=speed_tagged_blocks,
                job_path=job_path,
                model_size=str((planner.llm.cfg if planner and hasattr(planner, "llm") else {}).get("whisper_model", "small")),
                device=str((planner.llm.cfg if planner and hasattr(planner, "llm") else {}).get("whisper_device", "auto")),
            )
            raw_mapped = map_subtitles_to_condensed_timeline(
                cues_by_source=rescued_cues_by_source,
                blocks=speed_tagged_blocks,
                real_block_out_durs=real_block_out_durs,
            )
            mapped_cues = merge_readable_subtitle_cues(raw_mapped, total_out_dur_sec=est_total_out)
            if sub_mode == "original" and mapped_cues and planner is not None:
                ctx_sum = " | ".join(b.summary for b in plan.blocks if b.summary)[:650]
                logger.info("📝 [Thu Gọn Gốc] Đang rà soát & chuẩn hóa tên riêng / chính tả cho %d câu phụ đề...", len(mapped_cues))
                mapped_cues = planner.proofread_mapped_cues(
                    mapped_cues,
                    source_title=plan.title,
                    context_summary=ctx_sum,
                    job_dir=job_path,
                )
            elif sub_mode == "translate" and mapped_cues and planner is not None:
                logger.info("🌐 Đang dịch %d câu phụ đề sang ngôn ngữ đích (%s)...", len(mapped_cues), target_language)
                mapped_cues = planner.translate_mapped_cues(mapped_cues, target_language=target_language, job_dir=job_path)
            # Re-verify strict non-overlap & [0, est_total_out] invariants AFTER final AI edit!
            mapped_cues = enforce_subtitle_invariants(mapped_cues, total_out_dur_sec=est_total_out, epsilon_sec=0.02)
            write_mapped_cues_srt(mapped_cues, srt_path)
        else:
            srt_path.write_text("", encoding="utf-8")

        from studios.frame_studio import compute_base_fit, normalize_frame_transform

        ft = normalize_frame_transform(frame_transform)
        has_custom_frame = bool(isinstance(frame_transform, dict) and frame_transform) and (
            ft["canvas_w"] != self.base_editor.width
            or ft["canvas_h"] != self.base_editor.height
            or abs(ft["scale_x"] - 100.0) > 0.2
            or abs(ft["scale_y"] - 100.0) > 0.2
            or abs(ft["pos_x"]) > 0.5
            or abs(ft["pos_y"]) > 0.5
            or abs(ft["rotation"]) > 0.1
            or ft["flip_h"]
            or ft["flip_v"]
        )
        out_w = int(ft["canvas_w"]) if has_custom_frame else int(self.base_editor.width)
        out_h = int(ft["canvas_h"]) if has_custom_frame else int(self.base_editor.height)
        est_total_out = round(sum(real_block_out_durs.values()), 3)

        if skip_master_mp4:
            logger.info(
                "⚡ [Chế độ Nhanh CapCut PC] Đã bỏ qua bước render file MP4 tổng (%s) — chuyển thẳng sang đóng gói CapCut!",
                out_mp4_path.name,
            )
            qa_report = {
                "passed": True,
                "duration_sec": est_total_out,
                "block_count": len(plan.blocks),
                "skipped_master_mp4": True,
            }
        else:
            master_list = seg_dir / "condense_concat.txt"
            master_list.write_text(
                "\n".join(f"file '{str(p.resolve()).replace(chr(39), chr(39)*2)}'" for p in concat_entries),
                encoding="utf-8",
            )
            raw_master = job_path / "condense_raw.mp4"
            _run_ffmpeg(
                [
                    "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(master_list),
                    "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                    str(raw_master),
                ],
                label="concat_condense_master",
            )

            sub_cfg = self.form.get("subtitles") or {}
            ass_path = job_path / "review.ass"
            burn_subs = bool(sub_mode != "off" and mapped_cues and sub_cfg.get("burn_in", True))
            if burn_subs:
                self.base_editor._write_ass_from_srt(srt_path, ass_path)
            ass_filter = f"ass='{_ffmpeg_escape_path(ass_path)}'" if (burn_subs and ass_path.is_file()) else ""

            vf_pre: list[str] = []
            if has_speed:
                vf_pre.append(f"setpts=PTS/{eff_speed:.4f},fps={self.base_editor.fps}")
            vf_pre.extend(self.base_editor._build_color_and_mask_filters())

            v_graph_parts: list[str] = []
            v_map = "0:v:0"
            if has_custom_frame:
                cw, ch = int(ft["canvas_w"]), int(ft["canvas_h"])
                fit_w, fit_h = compute_base_fit(float(cw), float(ch), float(self.base_editor.width), float(self.base_editor.height))
                draw_w = max(2, int(round(fit_w * ft["scale_x"] / 100.0)) // 2 * 2)
                draw_h = max(2, int(round(fit_h * ft["scale_y"] / 100.0)) // 2 * 2)
                ox = int(round((cw - draw_w) / 2.0 + ft["pos_x"] / 2.0))
                oy = int(round((ch - draw_h) / 2.0 - ft["pos_y"] / 2.0))
                pre_chain = ",".join(vf_pre) if vf_pre else "null"
                fg_ops = [f"scale={draw_w}:{draw_h}"]
                if ft["flip_h"]:
                    fg_ops.append("hflip")
                if ft["flip_v"]:
                    fg_ops.append("vflip")
                if ft["bg_mode"] == "blur":
                    v_graph_parts.append(f"[0:v]{pre_chain},split=2[vbgsrc][vfgsrc]")
                    v_graph_parts.append(f"[vbgsrc]scale={cw}:{ch}:force_original_aspect_ratio=increase,crop={cw}:{ch},boxblur=20:2[vbg]")
                    v_graph_parts.append(f"[vfgsrc]{','.join(fg_ops)}[vfg]")
                else:
                    v_graph_parts.append(f"color=c=black:s={cw}x{ch}:r={self.base_editor.fps}[vbg]")
                    v_graph_parts.append(f"[0:v]{pre_chain},{','.join(fg_ops)}[vfg]")
                post_comp = f",{ass_filter}" if ass_filter else ""
                v_graph_parts.append(f"[vbg][vfg]overlay=x={ox}:y={oy}:shortest=1{post_comp},format=yuv420p[vout]")
                v_map = "[vout]"
            else:
                vf_all = list(vf_pre) + ([ass_filter] if ass_filter else [])
                if vf_all:
                    v_graph_parts.append(f"[0:v]{','.join(vf_all)}[vout]")
                    v_map = "[vout]"

            # Two-pass BS.1770 / EBU R128 linear audio mastering (-14.0 LUFS, True Peak <= -1.5 dBTP after AAC, natural LRA!)
            # Note: CapCut PC still receives the user's raw `final_volume_pct` (100%..1000%) in `export_to_capcut_draft`,
            # while the standalone MP4 master is normalized cleanly AT THE END so it never clips (+1.4 dBFS) or crushes LRA!
            master_audio_m4a = job_path / "condense_audio_post.m4a"
            pre_af: list[str] = ["aresample=48000"]
            if has_speed:
                pre_af.append(f"atempo={eff_speed:.4f}")
                pre_af.append("asetpts=N/SR/TB")
            if eff_vol_pct < 99.5:
                # Honor intentional attenuation (< 100%) linearly; boosts > 100% are handled cleanly by -14 LUFS target
                pre_af.append(f"volume={eff_vol_pct / 100.0:.3f}")

            ln_filter = "loudnorm=I=-14.0:TP=-1.8:LRA=14"
            try:
                meas_chain = ",".join(pre_af + [f"{ln_filter}:print_format=json"])
                m_res = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-i", str(raw_master), "-vn", "-af", meas_chain, "-f", "null", "-"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    creationflags=CREATE_NO_WINDOW,
                    timeout=120,
                )
                j_match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", m_res.stderr or "")
                if j_match:
                    ln_stats = json.loads(j_match.group(0))
                    ln_filter = (
                        f"loudnorm=I=-14.0:TP=-1.8:LRA=14:"
                        f"measured_I={ln_stats['input_i']}:"
                        f"measured_TP={ln_stats['input_tp']}:"
                        f"measured_LRA={ln_stats['input_lra']}:"
                        f"measured_thresh={ln_stats['input_thresh']}:"
                        f"offset={ln_stats['target_offset']}:linear=true"
                    )
            except Exception as exc:
                logger.debug("Two-pass loudnorm measure fallback (%s), using single-pass.", exc)

            af_post = list(pre_af) + [
                ln_filter,
                "aresample=48000",
                "alimiter=limit=0.81:level=disabled:attack=5:release=80",
            ]
            _run_ffmpeg(
                [
                    "ffmpeg", "-y", "-i", str(raw_master),
                    "-vn", "-af", ",".join(af_post),
                    "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                    str(master_audio_m4a),
                ],
                label="condense_master_audio",
            )

            cmd_final = ["ffmpeg", "-y", "-i", str(raw_master), "-i", str(master_audio_m4a)]
            if v_graph_parts:
                cmd_final += ["-filter_complex", ";".join(v_graph_parts), "-map", v_map, "-map", "1:a:0"]
            else:
                cmd_final += ["-map", "0:v:0", "-map", "1:a:0"]
            cmd_final += self.base_editor._encoder_args() + ["-c:a", "copy", "-movflags", "+faststart", str(out_mp4_path)]
            logger.info("🚀 Đang xuất video Thu Gọn thành phẩm (%s)...", out_mp4_path.name)
            _run_ffmpeg(cmd_final, label="condense_final_master")

            final_dur = probe_audio_duration(out_mp4_path) or est_total_out
            qa_report = {
                "passed": out_mp4_path.is_file() and final_dur > 1.0,
                "duration_sec": round(final_dur, 3),
                "block_count": len(plan.blocks),
                "skipped_master_mp4": False,
            }

        out_srt_sidecar = out_mp4_path.with_suffix(".srt")
        if sub_mode != "off" and srt_path.is_file() and mapped_cues:
            try:
                shutil.copy2(srt_path, out_srt_sidecar)
            except Exception:
                pass

        out_qa_json = out_mp4_path.with_name(f"{out_mp4_path.stem}_qa.json")
        atomic_write_json(
            out_qa_json,
            {
                "work_mode": "condense",
                "subtitle_mode": sub_mode,
                "output_mp4": "" if skip_master_mp4 else str(out_mp4_path),
                "selection_plan": plan.to_dict(),
                "qa": qa_report,
            },
        )

        return {
            "output_mp4": "" if skip_master_mp4 else str(out_mp4_path),
            "srt_path": str(out_srt_sidecar) if out_srt_sidecar.is_file() else (str(srt_path) if mapped_cues else ""),
            "mapped_cues": mapped_cues,
            "qa_json_path": str(out_qa_json),
            "duration_sec": qa_report["duration_sec"],
            "beat_count": len(plan.blocks),
            "encoder": self.hw.get("encoder", "libx264"),
            "final_speed": eff_speed,
            "final_volume_pct": eff_vol_pct,
            "canvas_width": out_w,
            "canvas_height": out_h,
            "frame_transform": ft,
            "qa_report": qa_report,
            "segment_manifest": segment_manifest,
        }
