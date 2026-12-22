"""End-to-End Automated Review Pipeline (Ingestion -> 3-Pass Brain -> Voice -> Beat-Locked Edit)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import core  # ensures sys.path
from core.config_manager import DATA_DIR, OUTPUT_DIR, TEMP_DIR, atomic_write_json, load_config
from core.downloader_processor import DownloaderProcessor
from core.local_source_processor import LocalSourceProcessor
from core.voice_engine import VoiceEngine, list_capcut_voices, probe_audio_duration, rank_capcut_voices_for_ai
from review_engine.beat_locked_editor import BeatLockedEditor
from review_engine.capcut_draft_exporter import (
    default_capcut_drafts_dir,
    export_to_capcut_draft,
    is_capcut_running,
)
from review_engine.form_manager import load_form
from review_engine.llm_client import LLMClient
from review_engine.shot_indexer import ShotIndexer
from review_engine.story_comprehension_engine import StoryComprehensionEngine, parse_srt_cues
from review_engine.title_hook_ai import (
    allocate_output_mp4_path,
    generate_clickbait_title,
    resolve_title_language,
    save_publish_copy_pack,
)
from review_engine.youtube_storyteller_ai import AdaptiveStorytellerAI

logger = logging.getLogger("ReviewPipeline")
_RUN_ALLOC_LOCK = threading.Lock()


_TOPIC_BUCKETS: list[tuple[str, tuple[str, ...]]] = [
    ("mma_combat", ("mma", "ufc", "boxing", "fight", "cage", "martial", "wrestling", "kickbox", "võ", "đấm", "đối kháng", "lồng sắt", "lfc")),
    ("sports", ("football", "soccer", "basketball", "nba", "tennis", "sport", "bóng đá", "thể thao", "highlight", "racing", "f1")),
    ("tattoo_art", ("tattoo", "xăm", "art", "painting", "drawing", "craft", "sculpture", "nghệ thuật", "vẽ", "thủ công")),
    ("movie_horror", ("horror", "thriller", "kinh dị", "ma", "zombie", "scary", "ghost")),
    ("movie_anime", ("anime", "manga", "hoạt hình", "conan", "cartoon", "animation")),
    ("movie_action", ("action", "movie", "film", "phim", "hành động", "sci-fi", "crime", "drama", "cinema")),
    ("diy_tech", ("diy", "build", "tech", "engineering", "car", "bike", "gadget", "chế tạo", "công nghệ", "xe")),
    ("food_cooking", ("food", "cook", "chef", "recipe", "ẩm thực", "nấu ăn", "mukbang", "street food")),
    ("travel_lifestyle", ("travel", "vlog", "lifestyle", "du lịch", "đời sống", "bali", "adventure")),
    ("animals_nature", ("animal", "wildlife", "nature", "dog", "cat", "động vật", "thiên nhiên")),
    ("comedy_challenge", ("comedy", "funny", "prank", "challenge", "mrbeast", "hài", "thử thách")),
]


def _normalize_topic_bucket(profile: dict[str, Any]) -> str:
    """Group similar genres into a consistent channel topic bucket so 1 topic keeps 1 signature voice."""
    blob = " ".join(
        str(profile.get(k) or "") for k in ("detected_genre", "sub_genre")
    ).lower()
    for bucket, keywords in _TOPIC_BUCKETS:
        if any(kw in blob for kw in keywords):
            return bucket
    raw = _slugify(str(profile.get("detected_genre") or "general").lower(), 28).lower()
    return raw or "general"


def _load_topic_voice_map() -> dict[str, Any]:
    fp = DATA_DIR / "topic_voice_map.json"
    if fp.is_file():
        try:
            import json
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _save_topic_voice_map(mapping: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(DATA_DIR / "topic_voice_map.json", mapping)


def _slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^\w\s-]", "", text or "video", flags=re.UNICODE).strip()
    s = re.sub(r"[-\s]+", "_", s)
    return (s[:max_len].strip("_") or "video")


import threading as _threading

_PROXY_ENCODE_SEM = _threading.Semaphore(1)  # Never run >1 proxy FFmpeg at once so CPU never hits 100%!


def _make_fast_proxy_360p(src_video: str, out_proxy: str) -> bool:
    import subprocess
    from core import hardware_manager

    # Below-Normal priority + no console window so Windows & GUI stay 100% smooth during proxy encode
    cflags = (0x08000000 | 0x00004000) if os.name == "nt" else 0
    hw = hardware_manager.get_hardware_profile() or {}
    v_enc = str(hw.get("encoder") or hw.get("video_encoder") or "libx264").strip()

    with _PROXY_ENCODE_SEM:
        if os.path.isfile(out_proxy) and os.path.getsize(out_proxy) > 50_000:
            return True
        if v_enc in ("h264_nvenc", "h264_qsv", "h264_amf"):
            if v_enc == "h264_nvenc":
                enc_args = ["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "30", "-pix_fmt", "yuv420p"]
            elif v_enc == "h264_qsv":
                enc_args = ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "28", "-pix_fmt", "yuv420p"]
            else:
                enc_args = ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "28", "-qp_p", "30", "-pix_fmt", "yuv420p"]
            cmd_gpu = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-hwaccel", "auto", "-i", src_video,
                "-vf", "scale=-2:360",
                *enc_args,
                "-an", "-movflags", "+faststart",
                out_proxy,
            ]
            res = subprocess.run(cmd_gpu, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=cflags, timeout=300)
            if res.returncode == 0 and os.path.isfile(out_proxy) and os.path.getsize(out_proxy) > 50_000:
                return True

        # Safe low-CPU fallback (capped to 2 threads so PC NEVER lags!)
        cmd_cpu = [
            "ffmpeg", "-y", "-i", src_video,
            "-vf", "scale=-2:360",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-threads", "2",
            "-an", "-movflags", "+faststart",
            out_proxy,
        ]
        res = subprocess.run(cmd_cpu, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=cflags, timeout=300)
        return res.returncode == 0 and os.path.isfile(out_proxy) and os.path.getsize(out_proxy) > 50_000


def _is_url(source: str) -> bool:
    return bool(re.match(r"^https?://", (source or "").strip(), re.IGNORECASE))


class ReviewPipeline:
    """Runs the complete automated review workflow from URL/local file to final MP4."""

    def __init__(self, ai_backend: str = ""):
        self.cfg = load_config()
        self.llm = LLMClient(backend=ai_backend or self.cfg.get("ai_backend", "agy"), allow_hot_switch=True)

    def prepare_source(self, source: str, job_dir: Path, skip_transcript: bool = False) -> dict[str, Any]:
        """Ingest either a YouTube/TikTok URL (HD + 360p proxy) or a local video file."""
        job_dir.mkdir(parents=True, exist_ok=True)
        src_mp4 = job_dir / "source_video.mp4"
        low_mp4 = job_dir / "source_video_low.mp4"
        srt_path = job_dir / "source.srt"
        title_file = job_dir / "meta_title.txt"

        if _is_url(source):
            dl_info: dict[str, Any] = {}
            if src_mp4.is_file() and src_mp4.stat().st_size > 100_000:
                logger.info("♻️ Tái sử dụng video nguồn đã tải sẵn: %s", src_mp4.name)
                video_path = str(src_mp4)
                proxy_path = str(low_mp4) if low_mp4.is_file() else ""
            else:
                logger.info("📥 Đang tải video nguồn HD từ URL...")
                dl_info = DownloaderProcessor.download_high_res_video(source, str(src_mp4)) or {}
                video_path = str(src_mp4)
                proxy_path = ""

            duration_hint = float(dl_info.get("duration") or DownloaderProcessor.probe_duration_sec(video_path) or 0.0)
            if not proxy_path or not os.path.isfile(proxy_path) or os.path.abspath(proxy_path) == os.path.abspath(video_path):
                if not low_mp4.is_file() or not DownloaderProcessor.low_res_is_usable(str(low_mp4), duration_hint):
                    got_direct_360 = False
                    # Step A: Try downloading native 360p directly first (zero render!) on non-TikTok URLs
                    if not DownloaderProcessor._is_tiktok_url(source):
                        try:
                            logger.info("⬇️ Đang thử tải thẳng bản 360p gốc (không cần render)...")
                            low_out = DownloaderProcessor.download_low_res_video(
                                url=source,
                                dest_path=str(low_mp4),
                                expected_duration=duration_hint,
                                source_video=None,  # don't invoke old CPU render fallback inside downloader
                            )
                            if low_out and os.path.isfile(low_out) and DownloaderProcessor.low_res_is_usable(low_out, duration_hint):
                                got_direct_360 = True
                                logger.info("✅ Đã tải thẳng bản 360p gốc thành công (0% CPU/GPU)!")
                        except Exception as low_exc:
                            logger.info("ℹ️ Không tải thẳng được 360p (%s) → Chuyển sang render proxy 360p bằng GPU...", str(low_exc)[:100])
                    # Step B: Fallback to ultra-fast GPU h264_nvenc proxy render
                    if not got_direct_360:
                        logger.info("⚡ Đang tạo proxy 360p bằng GPU (h264_nvenc)...")
                        _make_fast_proxy_360p(video_path, str(low_mp4))
                proxy_path = str(low_mp4) if low_mp4.is_file() else video_path

            title = str(dl_info.get("title") or "").strip()
            if title:
                try:
                    title_file.write_text(title, encoding="utf-8")
                except OSError:
                    pass
            elif title_file.is_file():
                try:
                    title = title_file.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    title = ""
            if not title:
                if skip_transcript:
                    title = source.rstrip("/").rsplit("/", 1)[-1][:60] or "Video"
                else:
                    title = "YouTube Review"
                    try:
                        meta = DownloaderProcessor.get_video_info(source) if hasattr(DownloaderProcessor, "get_video_info") else None
                        if isinstance(meta, dict) and meta.get("title"):
                            title = str(meta["title"]).strip()
                            title_file.write_text(title, encoding="utf-8")
                    except Exception:
                        pass
            duration = float(dl_info.get("duration") or DownloaderProcessor.probe_duration_sec(video_path) or probe_audio_duration(video_path))

            # Single-video mode: fetch YouTube transcript or run Whisper for Có Sub vs No Sub detection
            # Multi-link compilation: skip slow per-clip sub/Whisper (Vision Packed Sheets handles all clips directly!)
            if not skip_transcript:
                if not srt_path.is_file():
                    self._try_fetch_youtube_srt(source, srt_path)
                if not srt_path.is_file():
                    logger.info("🎙️ Không có phụ đề YouTube, chạy Whisper bóc lời thoại...")
                    VoiceEngine.transcribe_audio_to_srt(
                        video_path,
                        srt_path,
                        model_size=str(self.cfg.get("whisper_model", "small")),
                        device=str(self.cfg.get("whisper_device", "auto")),
                    )
            return {
                "source_video": video_path,
                "proxy_video": proxy_path if os.path.isfile(proxy_path) else video_path,
                "srt_path": str(srt_path) if srt_path.is_file() else "",
                "title": title,
                "duration_sec": duration,
            }

        # Local video file path
        logger.info("📂 Đang nạp file video local...")
        resolved = LocalSourceProcessor.resolve_source_file(source)
        title = Path(resolved).stem
        LocalSourceProcessor.ingest_to_source_mp4(resolved, str(src_mp4))
        duration = LocalSourceProcessor.probe_duration(str(src_mp4))

        # Build 360p proxy for fast AI storyboard + scene detection
        if not low_mp4.is_file():
            _make_fast_proxy_360p(str(src_mp4), str(low_mp4))
        proxy_path = str(low_mp4) if low_mp4.is_file() else str(src_mp4)

        # Find sidecar or embedded subtitle, else run Whisper
        if not srt_path.is_file():
            sidecar = LocalSourceProcessor._find_sidecar_sub(resolved) if hasattr(LocalSourceProcessor, "_find_sidecar_sub") else None
            if sidecar and os.path.isfile(sidecar):
                shutil.copy2(sidecar, srt_path)
            elif hasattr(LocalSourceProcessor, "_extract_embedded_sub"):
                try:
                    extracted = LocalSourceProcessor._extract_embedded_sub(resolved, str(srt_path))
                    if extracted and os.path.isfile(extracted) and str(extracted) != str(srt_path):
                        shutil.copy2(extracted, srt_path)
                except Exception:
                    pass

        if not srt_path.is_file():
            logger.info("🎙️ Không có phụ đề sẵn, chạy Whisper bóc lời thoại...")
            VoiceEngine.transcribe_audio_to_srt(
                str(src_mp4),
                srt_path,
                model_size=str(self.cfg.get("whisper_model", "small")),
                device=str(self.cfg.get("whisper_device", "auto")),
            )

        return {
            "source_video": str(src_mp4),
            "proxy_video": proxy_path,
            "srt_path": str(srt_path) if srt_path.is_file() else "",
            "title": title,
            "duration_sec": duration,
        }

    @staticmethod
    def _try_fetch_youtube_srt(url: str, out_srt: Path) -> bool:
        m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
        if not m:
            return False
        vid = m.group(1)
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            from core.voice_engine import _fmt_srt_time

            api = YouTubeTranscriptApi()
            transcript = api.fetch(vid, languages=["vi", "en"])
            lines = []
            for idx, item in enumerate(transcript, start=1):
                start = float(getattr(item, "start", item.get("start", 0.0) if isinstance(item, dict) else 0.0))
                dur = float(getattr(item, "duration", item.get("duration", 2.0) if isinstance(item, dict) else 2.0))
                txt = str(getattr(item, "text", item.get("text", "") if isinstance(item, dict) else "")).strip()
                if txt:
                    lines.append(f"{idx}\n{_fmt_srt_time(start)} --> {_fmt_srt_time(start + dur)}\n{txt}\n")
            if lines:
                out_srt.write_text("\n".join(lines), encoding="utf-8")
                return True
        except Exception:
            pass
        return False

    def make_job_dir(self, source: str, form_name: str) -> Path:
        h = hashlib.md5(f"{source}|{form_name}".encode("utf-8")).hexdigest()[:10]
        label = _slugify(Path(source).stem if not _is_url(source) else source.split("/")[-1], 24)
        return TEMP_DIR / f"{label}_{form_name}_{h}"

    def _load_variant_history(self, source_dir: Path) -> list[dict[str, Any]]:
        hist_file = source_dir / "variant_history.json"
        if hist_file.is_file():
            try:
                import json
                data = json.loads(hist_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []

    def _append_variant_history(
        self,
        source_dir: Path,
        run_index: int,
        editorial_plan: dict[str, Any],
        script: dict[str, Any],
    ) -> None:
        hist = self._load_variant_history(source_dir)
        beats = script.get("beats") or []
        used_sids = []
        for b in beats:
            for sid in (b.get("shot_ids") or []):
                if sid not in used_sids:
                    used_sids.append(sid)
        rec = {
            "run_index": run_index,
            "title": script.get("title") or "",
            "angle": editorial_plan.get("chosen_angle") or script.get("angle_summary") or "",
            "structure": editorial_plan.get("narrative_structure") or "",
            "opening": (beats[0].get("narration") if beats else "")[:140],
            "shot_ids": used_sids,
        }
        for extra_k in ("edit_strategy", "hook_range", "kept_ranges"):
            if editorial_plan.get(extra_k):
                rec[extra_k] = editorial_plan[extra_k]
        hist.append(rec)
        atomic_write_json(source_dir / "variant_history.json", hist)

    @staticmethod
    def _check_min_estimated_output(
        total_src_dur: float,
        duration_percent: float | None,
        target_duration_sec: float | None,
        final_speed: float = 1.0,
        min_final_sec: float = 60.0,
    ) -> float:
        """Early pre-AI guard right after download: stop immediately if estimated final video < 60s."""
        spd = max(0.5, min(2.0, float(final_speed or 1.0)))
        if duration_percent is not None and float(duration_percent) > 0:
            pct = max(3.0, min(85.0, float(duration_percent)))
            est_raw = float(total_src_dur or 0.0) * (pct / 100.0)
            formula_txt = f"nguồn {total_src_dur / 60.0:.1f} phút × {pct:.0f}% ÷ tốc độ {spd:.2f}x"
        else:
            est_raw = min(float(total_src_dur or 0.0), float(target_duration_sec or 180.0))
            formula_txt = f"mục tiêu {est_raw:.0f}s ÷ tốc độ {spd:.2f}x"

        est_final = est_raw / spd
        if est_final < float(min_final_sec):
            raise RuntimeError(
                f"Video thành phẩm ước tính KHÔNG ĐỦ 1 PHÚT (~{est_final:.0f}s < {int(min_final_sec)}s | {formula_txt}). "
                "Đã dừng ngay sau khi tải để không tốn token AI & thời gian render — hãy tăng % thời lượng hoặc thêm video!"
            )
        return est_final

    def run_brain_only(
        self,
        source: str,
        form_name: str = "basic_preview_16x9",
        target_duration_sec: float | None = None,
        duration_percent: float | None = None,
        angle_hint: str = "",
        mode: str = "auto",
        pacing_preset: str = "review",
        hook_placement: str = "start_and_middle",  # none | start_only | middle_only | start_and_middle
        hook_mode: str = "",
        hook_duration_sec: float = 5.0,
        original_audio_mode: str = "",
        max_original_inserts: int | None = None,
        country_locale: str = "en-US",
        auto_voice_by_ai: bool = True,
        unique_variant: bool = True,
        fast_brain: bool = False,
        force: bool = False,
        on_media_ready: Any = None,
        final_speed: float = 1.0,
        max_quality_ai: bool = False,
    ) -> dict[str, Any]:
        """Run Ingestion + ShotIndex (cached per source) -> Brain (Unique Variant or Reuse latest)."""
        form = load_form(form_name)
        source_dir = self.make_job_dir(source, form["name"])
        media = self.prepare_source(source, source_dir)
        if callable(on_media_ready):
            on_media_ready(media)

        # Resolve language from country_locale (e.g. en-US -> en, vi-VN -> vi)
        loc = (country_locale or "en-US").strip()
        lang = loc.split("-")[0].lower() if loc else str((form.get("voice") or {}).get("language") or "en")

        # Map simple 4-mode hook_placement -> internal hook_mode & original_audio_mode
        hp = (hook_placement or "start_and_middle").strip().lower()
        if not hook_mode:
            hook_mode = "original_cold_open" if hp in ("start_only", "start_and_middle") else "off"
        if not original_audio_mode:
            original_audio_mode = "smart_inserts" if hp in ("middle_only", "start_and_middle") else "off"

        content_cfg = form.get("content") or {}
        src_dur = float(media["duration_sec"] or 0.0)
        # Early pre-AI check right after download: stop before spending any AI tokens if estimated output < 60s!
        self._check_min_estimated_output(
            total_src_dur=src_dur,
            duration_percent=duration_percent,
            target_duration_sec=target_duration_sec or content_cfg.get("target_duration_sec"),
            final_speed=final_speed,
            min_final_sec=60.0,
        )
        spd_comp = max(1.0, float(final_speed or 1.0))
        if duration_percent is not None and float(duration_percent) > 0:
            pct = max(3.0, min(85.0, float(duration_percent)))
            final_goal = max(60.0, src_dur * (pct / 100.0))
            dur_target = final_goal * spd_comp
            logger.info(
                "⏱️ [Thời lượng ước lượng] Video gốc %.1f phút × %.0f%% → Thành phẩm mục tiêu ≈ %.1f phút (kịch bản 1.0x bù tốc độ %.2fx ≈ %.1f phút)",
                src_dur / 60.0,
                pct,
                final_goal / 60.0,
                spd_comp,
                dur_target / 60.0,
            )
        else:
            dur_target = float(target_duration_sec or content_cfg.get("target_duration_sec") or 180) * spd_comp
        eff_max_ins = int(max_original_inserts if max_original_inserts is not None else content_cfg.get("max_original_inserts", 3))

        # STEP 1 (Cached per source, 0 tokens): Atomic Shot Indexing + 5x5 (or 4x4 Full HD in Max Quality AI)
        shot_catalog = ShotIndexer.build_catalog(
            proxy_video_path=media["proxy_video"],
            duration_sec=media["duration_sec"],
            job_dir=source_dir,
            srt_path=media.get("srt_path") or "",
            max_quality_ai=max_quality_ai,
            force=force,
        )

        # STEP 2 (Cached per source, Pass 1): Visual Shot Tagging & Story Understanding
        comp_engine = StoryComprehensionEngine(llm=self.llm)
        comprehension = comp_engine.analyze(
            job_dir=source_dir,
            video_duration_sec=media["duration_sec"],
            shot_catalog=shot_catalog,
            srt_path=media.get("srt_path") or "",
            source_title=media["title"],
            language=lang,
            mode_override=mode,
            force=force,
        )

        history = self._load_variant_history(source_dir)
        last_idx = max((int(h.get("run_index") or 0) for h in history), default=0)

        if not unique_variant and last_idx >= 1:
            reuse_dir = source_dir / "runs" / f"run_{last_idx:02d}"
            sf = reuse_dir / "script_beats_v3.json"
            pf = reuse_dir / "editorial_plan_v3.json"
            if sf.is_file() and pf.is_file():
                import json
                logger.info("♻️ Tái sử dụng kịch bản phiên bản #%d.", last_idx)
                return {
                    "source_dir": str(source_dir),
                    "job_dir": str(reuse_dir),
                    "run_index": last_idx,
                    "prev_shot_ids": [],
                    "country_locale": loc,
                    "form": form,
                    "media": media,
                    "shot_catalog": shot_catalog,
                    "comprehension": comprehension,
                    "editorial_plan": json.loads(pf.read_text(encoding="utf-8")),
                    "script": json.loads(sf.read_text(encoding="utf-8")),
                }

        run_index = last_idx + 1
        run_dir = source_dir / "runs" / f"run_{run_index:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        srt_cues = parse_srt_cues(media["srt_path"]) if media.get("srt_path") else []
        avail_voices = rank_capcut_voices_for_ai(locale=loc) if auto_voice_by_ai else None

        story_ai = AdaptiveStorytellerAI(llm=self.llm)
        brain_out = story_ai.create_editorial_and_script(
            job_dir=run_dir,
            comprehension=comprehension,
            shot_catalog=shot_catalog,
            target_duration_sec=dur_target,
            language=lang,
            user_angle_hint=angle_hint,
            allow_original_inserts=bool(original_audio_mode != "off"),
            max_original_inserts=eff_max_ins,
            original_audio_mode=original_audio_mode,
            hook_mode=hook_mode,
            hook_duration_sec=hook_duration_sec,
            pacing_preset=pacing_preset,
            available_voices=avail_voices,
            srt_cues=srt_cues,
            fast_brain=fast_brain,
            max_quality_ai=max_quality_ai,
            variant_history=history,
            run_index=run_index,
            force=True,
        )

        self._append_variant_history(source_dir, run_index, brain_out["editorial_plan"], brain_out["script"])

        prev_shot_ids: list[str] = []
        for h in history[-2:]:
            prev_shot_ids.extend(h.get("shot_ids") or [])

        return {
            "source_dir": str(source_dir),
            "job_dir": str(run_dir),
            "run_index": run_index,
            "prev_titles": [str(h.get("title") or "") for h in history if h.get("title")],
            "prev_shot_ids": prev_shot_ids,
            "country_locale": loc,
            "form": form,
            "media": media,
            "shot_catalog": shot_catalog,
            "comprehension": comprehension,
            "editorial_plan": brain_out["editorial_plan"],
            "script": brain_out["script"],
        }

    def run_full(
        self,
        source: str,
        form_name: str = "basic_preview_16x9",
        voice_id: str = "",
        voice_provider: str = "capcut",
        voice_rate: float | None = None,
        target_duration_sec: float | None = None,
        duration_percent: float | None = None,
        angle_hint: str = "",
        mode: str = "auto",
        pacing_preset: str = "review",
        hook_placement: str = "start_and_middle",
        hook_mode: str = "",
        hook_duration_sec: float = 5.0,
        original_audio_mode: str = "",
        max_original_inserts: int | None = None,
        ambient_volume_db: float = -18.0,
        country_locale: str = "en-US",
        auto_voice_by_ai: bool = True,
        unique_variant: bool = True,
        output_mode: str = "render_form",         # render_form | capcut_draft
        capcut_export_style: str = "multi_track", # multi_track | single_video
        capcut_drafts_dir: str = "",
        skip_master_mp4: bool = False,
        final_speed: float = 1.0,
        final_volume_pct: float = 100.0,
        keep_original_audio: bool = False,
        original_audio_volume_pct: float = 15.0,
        frame_transform: dict[str, Any] | None = None,
        random_mirror: bool = False,
        on_media_ready: Any = None,
        title_style: str = "",
        title_custom_prompt: str = "",
        fast_brain: bool = False,
        max_quality_ai: bool = False,
        split_parts: int = 0,
        force: bool = False,
    ) -> dict[str, Any]:
        """Run full automated Shot-First pipeline with AI auto-voice selection & 4-mode Hook."""
        eff_frame_transform = dict(frame_transform) if isinstance(frame_transform, dict) else frame_transform

        def _media_hook(media_obj: dict[str, Any]) -> None:
            nonlocal eff_frame_transform
            if callable(on_media_ready):
                updated = on_media_ready(media_obj, eff_frame_transform)
                if isinstance(updated, dict):
                    eff_frame_transform = updated
                elif updated is None:
                    eff_frame_transform = None

        brain_res = self.run_brain_only(
            source=source,
            form_name=form_name,
            target_duration_sec=target_duration_sec,
            duration_percent=duration_percent,
            angle_hint=angle_hint,
            mode=mode,
            pacing_preset=pacing_preset,
            hook_placement=hook_placement,
            hook_mode=hook_mode,
            hook_duration_sec=hook_duration_sec,
            original_audio_mode=original_audio_mode,
            max_original_inserts=max_original_inserts,
            country_locale=country_locale,
            auto_voice_by_ai=auto_voice_by_ai,
            unique_variant=unique_variant,
            fast_brain=fast_brain,
            max_quality_ai=max_quality_ai,
            force=force,
            on_media_ready=_media_hook if callable(on_media_ready) else None,
            final_speed=final_speed,
        )
        form = brain_res["form"]
        run_dir = Path(brain_res["job_dir"])
        run_index = int(brain_res["run_index"])
        media = brain_res["media"]
        shot_catalog = brain_res["shot_catalog"]
        comprehension = brain_res["comprehension"]
        editorial_plan = brain_res["editorial_plan"]
        script = brain_res["script"]

        v_cfg = form.get("voice") or {}
        loc = brain_res.get("country_locale") or country_locale or "en-US"
        loc_voices = list_capcut_voices(locale=loc)
        valid_vids = {v["id"]: v for v in loc_voices}

        is_gsv = bool(
            ((str(voice_provider or "").strip().lower() == "gptsovits") or str(voice_id or "").startswith("gsv:"))
            and str(voice_id or "").strip().startswith("gsv:")
        )
        eff_voice = (voice_id or "").strip() if is_gsv else (voice_id or str(self.cfg.get("default_voice_id") or "").strip())
        if auto_voice_by_ai and not is_gsv:
            prof = comprehension.get("content_profile") or {}
            topic_bucket = _normalize_topic_bucket(prof)
            tv_key = f"{loc.lower()}__{topic_bucket}"
            tv_map = _load_topic_voice_map()
            locked_vid = str((tv_map.get(tv_key) or {}).get("voice_id") or "").strip() if isinstance(tv_map.get(tv_key), dict) else ""

            if locked_vid and locked_vid in valid_vids:
                eff_voice = locked_vid
                logger.info(
                    "🎙️ [Giọng Cố Định Theo Chủ Đề: %s] %s (%s) — giữ đồng nhất thương hiệu kênh",
                    topic_bucket,
                    valid_vids[locked_vid]["name"],
                    locked_vid,
                )
            else:
                ai_vid = str(editorial_plan.get("recommended_voice_id") or "").strip()
                ai_reason = str(editorial_plan.get("recommended_voice_reason") or "").strip()
                if ai_vid and ai_vid in valid_vids:
                    eff_voice = ai_vid
                    logger.info("🎙️ [AI Chọn & Khóa Giọng Cho Chủ Đề: %s] %s (%s) — Lý do: %s", topic_bucket, valid_vids[ai_vid]["name"], ai_vid, ai_reason)
                elif loc_voices:
                    eff_voice = loc_voices[0]["id"]
                    logger.info("🎙️ [Giọng CapCut mặc định %s | %s] %s", loc, topic_bucket, eff_voice)
                if eff_voice and eff_voice in valid_vids:
                    tv_map[tv_key] = {
                        "topic": topic_bucket,
                        "locale": loc,
                        "voice_id": eff_voice,
                        "voice_name": valid_vids[eff_voice]["name"],
                    }
                    _save_topic_voice_map(tv_map)

        if not eff_voice:
            eff_voice = (loc_voices[0]["id"] if loc_voices else str(v_cfg.get("voice_id") or "BV421_vivn_streaming"))

        eff_provider = "gptsovits" if is_gsv else ("capcut" if (voice_provider or "capcut").lower() == "capcut" else voice_provider)
        eff_rate = float(voice_rate if voice_rate is not None else v_cfg.get("rate", 1.05))
        gsv_url = str(self.cfg.get("gptsovits_api_url") or "").strip()

        if eff_provider == "gptsovits":
            logger.info("🧬 [Bản #%d] Đang lắp giọng Tự Train GPT-SoVITS (%s) theo từng Beat...", run_index, eff_voice)
        else:
            logger.info("🗣️ [Bản #%d] Đang lắp giọng đọc CapCut (%s) theo từng Beat...", run_index, eff_voice)
        voice_engine = VoiceEngine(voice_id=eff_voice, provider=eff_provider, rate=eff_rate, gptsovits_url=gsv_url)
        timed_beats = voice_engine.synthesize_beats(script["beats"], run_dir / "beats_audio")
        timed_beats = self._reconcile_overlong_beats_post_tts(
            timed_beats=timed_beats,
            script=script,
            voice_engine=voice_engine,
            run_dir=run_dir,
            form=form,
            run_index=run_index,
            shot_catalog=shot_catalog,
            shot_groups=comprehension.get("shot_groups") or [],
            unusable_shot_ids=(comprehension.get("content_profile") or {}).get("unusable_shot_ids"),
            avoid_shot_ids=brain_res.get("prev_shot_ids") or [],
            final_speed=final_speed,
            locale=loc,
        )
        atomic_write_json(run_dir / "script_beats_timed.json", timed_beats)

        eff_t_style = (title_style or "question_hook").strip().lower()
        eff_t_prompt = str(title_custom_prompt or "").strip()
        beats_list = script.get("beats") or []
        hook_ctx = " | ".join(
            s for s in [
                str(editorial_plan.get("best_hook_line") or "").strip(),
                str((editorial_plan.get("story_milestones") or {}).get("hook_question") or "").strip(),
                str(beats_list[0].get("narration") or "").strip() if beats_list else "",
            ]
            if s
        )
        body_ctx = " → ".join(
            str(b.get("narration") or "").strip()
            for b in beats_list[1:14]
            if str(b.get("narration") or "").strip()
        )
        final_title = generate_clickbait_title(
            llm=self.llm,
            job_dir=run_dir,
            source_title=str(media.get("title") or script.get("title") or "Video"),
            hook_context=hook_ctx,
            body_context=body_ctx or str(editorial_plan.get("chosen_angle") or ""),
            target_language=resolve_title_language("review", country_locale=loc),
            title_style=eff_t_style,
            custom_title_prompt=eff_t_prompt,
            prev_titles=brain_res.get("prev_titles") or [],
        )
        script["title"] = final_title
        video_out_dir, output_mp4 = allocate_output_mp4_path(OUTPUT_DIR, final_title, run_index=run_index)

        eff_skip_mp4 = bool(
            skip_master_mp4
            and (output_mode or "").lower() == "capcut_draft"
            and (capcut_export_style or "multi_track").lower() == "multi_track"
        )
        editor = BeatLockedEditor(form=form, variant_index=run_index, random_mirror=random_mirror)
        render_info = editor.render(
            source_video=media["source_video"],
            proxy_video=media["proxy_video"],
            beats=timed_beats,
            source_duration=media["duration_sec"],
            job_dir=run_dir,
            output_mp4=output_mp4,
            shot_catalog=shot_catalog,
            shot_groups=comprehension.get("shot_groups") or [],
            unusable_shot_ids=(comprehension.get("content_profile") or {}).get("unusable_shot_ids"),
            avoid_shot_ids=brain_res.get("prev_shot_ids") or [],
            cold_open_hook=script.get("cold_open_hook"),
            ambient_bed=(original_audio_mode == "ambient_bed"),
            ambient_volume_db=ambient_volume_db,
            final_speed=final_speed,
            final_volume_pct=final_volume_pct,
            keep_original_audio=keep_original_audio,
            original_audio_volume_pct=original_audio_volume_pct,
            frame_transform=eff_frame_transform,
            skip_master_mp4=eff_skip_mp4,
        )

        capcut_draft_path = ""
        if (output_mode or "").lower() == "capcut_draft":
            canvas = form.get("canvas") or {}
            drafts_root = capcut_drafts_dir or str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir())
            logger.info("🎯 Đang căn phụ đề khớp từng từ (GPU Whisper, 0 token AI)...")
            whisper_src = render_info.get("whisper_audio_path") or render_info.get("output_mp4") or ""
            word_cues = VoiceEngine.extract_word_aligned_cues(
                whisper_src,
                language=loc,
                model_size=str(self.cfg.get("whisper_model", "small")),
                device=str(self.cfg.get("whisper_device", "auto")),
            )
            if word_cues:
                atomic_write_json(run_dir / "word_captions.json", word_cues)
                logger.info("✅ Đã căn khớp từng từ: %d câu phụ đề chuẩn karaoke CapCut.", len(word_cues))
            logger.info("📦 Đang bắn dự án sang CapCut PC Draft (%s)...", capcut_export_style)
            part_markers = []
            if int(split_parts or 0) >= 2:
                from review_engine.part_splitter import plan_capcut_part_markers

                part_markers = plan_capcut_part_markers(
                    llm=self.llm,
                    job_dir=run_dir,
                    segment_manifest=render_info.get("segment_manifest") or [],
                    num_parts=int(split_parts),
                    playback_speed=final_speed,
                    target_language=resolve_title_language("review", country_locale=loc),
                    word_cues=word_cues,
                    video_title=final_title,
                )
            cc_proj_name = final_title if run_index <= 1 else f"{final_title} (v{run_index})"
            draft_dir = export_to_capcut_draft(
                project_name=cc_proj_name,
                drafts_root=drafts_root,
                canvas_width=int(render_info.get("canvas_width") or canvas.get("width", 1920)),
                canvas_height=int(render_info.get("canvas_height") or canvas.get("height", 1080)),
                fps=int(canvas.get("fps", 30)),
                mode=capcut_export_style,
                single_video_path=render_info["output_mp4"],
                segment_manifest=render_info.get("segment_manifest") or [],
                srt_path=render_info.get("srt_path") or "",
                word_cues=word_cues,
                language=loc,
                playback_speed=final_speed,
                audio_volume=float(final_volume_pct) / 100.0,
                frame_transform=eff_frame_transform,
                part_markers=part_markers,
            )
            capcut_draft_path = str(draft_dir)
            logger.info("✅ Đã tạo dự án CapCut PC tại: %s", capcut_draft_path)
            if is_capcut_running():
                logger.warning(
                    "⚠️ [Lưu ý CapCut PC] Phát hiện CapCut PC đang mở sẵn — hãy đóng hẳn và mở lại CapCut PC để thấy ngay dự án mới!"
                )

        copy_pack = save_publish_copy_pack(
            title=str(script.get("title") or final_title),
            video_out_dir=video_out_dir,
            job_dir=run_dir,
            capcut_draft_path=capcut_draft_path,
            work_mode="review",
            target_language=resolve_title_language("review", country_locale=loc),
        )

        return {
            **render_info,
            "run_index": run_index,
            "title": copy_pack["title"],
            "hashtags": copy_pack["hashtags"],
            "tiktok_caption": copy_pack["tiktok_caption"],
            "caption_txt_path": copy_pack["caption_txt_path"],
            "angle": script.get("angle_summary"),
            "narrative_mode": script.get("narrative_mode"),
            "form": form["name"],
            "voice_id": eff_voice,
            "country_locale": loc,
            "job_dir": str(run_dir),
            "capcut_draft_path": capcut_draft_path,
        }

    @staticmethod
    def _filter_multi_source_media(
        prepared_items: list[dict[str, Any]],
        min_total_sec: float = 60.0,
    ) -> list[dict[str, Any]]:
        """Auto-drop sources whose frame orientation (vertical vs horizontal) mismatches the majority.
        Tie-breaks by Link #1. Raises RuntimeError if remaining total duration < min_total_sec (60s).
        """
        if not prepared_items:
            raise RuntimeError("Không tải được video nào hợp lệ.")

        vert = [it for it in prepared_items if it.get("orientation") == "vertical"]
        horiz = [it for it in prepared_items if it.get("orientation") != "vertical"]

        if len(vert) > len(horiz):
            target_orient = "vertical"
        elif len(horiz) > len(vert):
            target_orient = "horizontal"
        else:
            # Tie (e.g. 1 vertical + 1 horizontal): follow Link #1
            target_orient = str(prepared_items[0].get("orientation") or "horizontal")

        orient_label = "dọc (Shorts 9:16)" if target_orient == "vertical" else "ngang (16:9)"
        kept: list[dict[str, Any]] = []
        dropped: list[dict[str, Any]] = []

        for it in prepared_items:
            if it.get("orientation") == target_orient:
                kept.append(it)
            else:
                dropped.append(it)
                other_lbl = "dọc" if it.get("orientation") == "vertical" else "ngang"
                title = str((it.get("media") or {}).get("title") or it.get("src") or "")[:55]
                logger.warning(
                    "⚠️ [Lọc lệch khung hình] Tự động loại bỏ Link #%d (%dx%d — khung %s, khác chuẩn %s): %s",
                    int(it.get("orig_idx") or 0),
                    int(it.get("width") or 0),
                    int(it.get("height") or 0),
                    other_lbl,
                    orient_label,
                    title,
                )

        total_dur = sum(float((it.get("media") or {}).get("duration_sec") or 0.0) for it in kept)
        if dropped:
            logger.info(
                "✅ [Đồng nhất khung hình %s] Giữ %d/%d video (tổng thời lượng %.0fs), đã loại %d video lệch khung.",
                orient_label,
                len(kept),
                len(prepared_items),
                total_dur,
                len(dropped),
            )

        if not kept or total_dur < float(min_total_sec):
            raise RuntimeError(
                f"Không đủ thời lượng để tổng hợp: sau khi lọc bỏ {len(dropped)} video lệch khung hình, "
                f"chỉ còn {len(kept)} video {orient_label} với tổng thời lượng {total_dur:.0f}s (< {int(min_total_sec)}s / 1 phút). "
                "Vui lòng bổ sung thêm link cùng khung hình!"
            )

        return kept

    def run_multi_source_full(
        self,
        sources: list[str],
        form_name: str = "basic_preview_16x9",
        voice_id: str = "",
        voice_provider: str = "capcut",
        voice_rate: float | None = None,
        target_duration_sec: float | None = None,
        duration_percent: float | None = None,
        angle_hint: str = "",
        pacing_preset: str = "review",
        hook_placement: str = "start_and_middle",
        hook_duration_sec: float = 5.0,
        ambient_volume_db: float = -18.0,
        country_locale: str = "en-US",
        auto_voice_by_ai: bool = True,
        unique_variant: bool = True,
        output_mode: str = "render_form",
        capcut_export_style: str = "multi_track",
        capcut_drafts_dir: str = "",
        skip_master_mp4: bool = False,
        final_speed: float = 1.0,
        final_volume_pct: float = 100.0,
        keep_original_audio: bool = False,
        original_audio_volume_pct: float = 15.0,
        frame_transform: dict[str, Any] | None = None,
        random_mirror: bool = False,
        on_media_ready: Any = None,
        title_style: str = "",
        title_custom_prompt: str = "",
        fast_brain: bool = False,
        max_quality_ai: bool = False,
        split_parts: int = 0,
        force: bool = False,
    ) -> dict[str, Any]:
        """Synthesize 2+ source videos into ONE cohesive, best-moments compilation review video."""
        clean_sources = [s.strip() for s in (sources or []) if s and s.strip()]
        if not clean_sources:
            raise ValueError("Danh sách link nguồn bị trống.")
        if len(clean_sources) == 1:
            return self.run_full(
                source=clean_sources[0],
                form_name=form_name,
                voice_id=voice_id,
                voice_provider=voice_provider,
                voice_rate=voice_rate,
                target_duration_sec=target_duration_sec,
                duration_percent=duration_percent,
                angle_hint=angle_hint,
                pacing_preset=pacing_preset,
                hook_placement=hook_placement,
                hook_duration_sec=hook_duration_sec,
                ambient_volume_db=ambient_volume_db,
                country_locale=country_locale,
                auto_voice_by_ai=auto_voice_by_ai,
                unique_variant=unique_variant,
                output_mode=output_mode,
                capcut_export_style=capcut_export_style,
                capcut_drafts_dir=capcut_drafts_dir,
                skip_master_mp4=skip_master_mp4,
                final_speed=final_speed,
                final_volume_pct=final_volume_pct,
                keep_original_audio=keep_original_audio,
                original_audio_volume_pct=original_audio_volume_pct,
                frame_transform=frame_transform,
                random_mirror=random_mirror,
                on_media_ready=on_media_ready,
                title_style=title_style,
                title_custom_prompt=title_custom_prompt,
                fast_brain=fast_brain,
                max_quality_ai=max_quality_ai,
                force=force,
            )

        form = load_form(form_name)
        loc = (country_locale or "en-US").strip()
        lang = loc.split("-")[0].lower() if loc else "en"
        hp = (hook_placement or "start_and_middle").strip().lower()
        hook_mode = "original_cold_open" if hp in ("start_only", "start_and_middle") else "off"
        original_audio_mode = "smart_inserts" if hp in ("middle_only", "start_and_middle") else "off"

        eff_frame_transform = dict(frame_transform) if isinstance(frame_transform, dict) else frame_transform

        from concurrent.futures import ThreadPoolExecutor, wait as _cf_wait

        all_tiktok = all("tiktok.com" in s.lower() for s in clean_sources)
        dl_workers = min(2 if all_tiktok else 4, len(clean_sources))
        logger.info("🎬 [GỘP %d VIDEO] Bước 1: Tải song song %d luồng & tạo proxy 360p một phát sạch luôn...", len(clean_sources), dl_workers)

        def _download_one(idx: int, src: str) -> tuple[int, dict[str, Any] | None, str]:
            logger.info("📥 [Tải %d/%d] %s", idx, len(clean_sources), src[:64])
            try:
                s_dir = self.make_job_dir(src, form["name"])
                media = self.prepare_source(src, s_dir, skip_transcript=True)
                w, h = BeatLockedEditor._probe_video_dimensions(media["source_video"])
                orient = "vertical" if (h > w and w > 0) else "horizontal"
                return idx, {
                    "orig_idx": idx,
                    "src": src,
                    "s_dir": s_dir,
                    "media": media,
                    "width": w,
                    "height": h,
                    "orientation": orient,
                }, ""
            except Exception as dl_exc:
                return idx, None, str(dl_exc)

        results_by_idx: dict[int, tuple[dict[str, Any] | None, str]] = {}
        stall_limit_sec = 110.0 if all_tiktok else 240.0
        pool = ThreadPoolExecutor(max_workers=dl_workers)
        fut_to_meta = {
            pool.submit(_download_one, idx, src): (idx, src)
            for idx, src in enumerate(clean_sources, start=1)
        }
        pending = set(fut_to_meta.keys())
        last_finish_ts = time.monotonic()
        try:
            while pending:
                done, pending = _cf_wait(pending, timeout=5.0)
                if done:
                    last_finish_ts = time.monotonic()
                    for fut in done:
                        idx_m, _ = fut_to_meta[fut]
                        try:
                            i_res, item_res, err_res = fut.result()
                            results_by_idx[i_res] = (item_res, err_res)
                        except Exception as fut_exc:
                            results_by_idx[idx_m] = (None, str(fut_exc))
                elif (time.monotonic() - last_finish_ts) >= stall_limit_sec:
                    for fut in list(pending):
                        idx_m, src_m = fut_to_meta[fut]
                        fut.cancel()
                        results_by_idx[idx_m] = (None, f"Treo mạng quá {int(stall_limit_sec)}s (đã tự cắt bỏ qua)")
                        logger.warning("⏱️ [Chống treo tải %d/%d] Đã tự bỏ qua link treo quá %ds: %s", idx_m, len(clean_sources), int(stall_limit_sec), src_m[:64])
                    break
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        prepared_items: list[dict[str, Any]] = []
        failed_sources: list[tuple[str, str]] = []
        for idx, src in enumerate(clean_sources, start=1):
            item_res, err_res = results_by_idx.get(idx, (None, "Lỗi không xác định"))
            if item_res is not None:
                prepared_items.append(item_res)
            else:
                if idx == 1:
                    raise RuntimeError(err_res)
                logger.warning("⚠️ [Bỏ qua link lỗi %d/%d] %s — Lý do: %s", idx, len(clean_sources), src[:64], err_res)
                failed_sources.append((src, err_res))

        if not prepared_items:
            raise RuntimeError(f"Không tải được video nào hợp lệ trong {len(clean_sources)} link đã chọn.")
        if failed_sources:
            logger.info("ℹ️ Tiếp tục tổng hợp %d/%d video hợp lệ (đã tự bỏ qua %d link lỗi).", len(prepared_items), len(clean_sources), len(failed_sources))

        # Auto-filter mismatched frame orientations (keep majority; tie-break by Link #1)
        kept_items = self._filter_multi_source_media(prepared_items, min_total_sec=60.0)

        # If filtering left only 1 valid video (>= 60s), cleanly run standard single-video pipeline (reusing cache!)
        if len(kept_items) == 1:
            logger.info("ℹ️ Sau khi lọc lệch khung hình còn đúng 1 video hợp lệ (≥ 60s) → Chuyển sang chế độ review 1 video.")
            return self.run_full(
                source=kept_items[0]["src"],
                form_name=form_name,
                voice_id=voice_id,
                voice_provider=voice_provider,
                voice_rate=voice_rate,
                target_duration_sec=target_duration_sec,
                duration_percent=duration_percent,
                angle_hint=angle_hint,
                pacing_preset=pacing_preset,
                hook_placement=hook_placement,
                hook_duration_sec=hook_duration_sec,
                ambient_volume_db=ambient_volume_db,
                country_locale=country_locale,
                auto_voice_by_ai=auto_voice_by_ai,
                unique_variant=unique_variant,
                output_mode=output_mode,
                capcut_export_style=capcut_export_style,
                capcut_drafts_dir=capcut_drafts_dir,
                skip_master_mp4=skip_master_mp4,
                final_speed=final_speed,
                final_volume_pct=final_volume_pct,
                frame_transform=eff_frame_transform,
                random_mirror=random_mirror,
                on_media_ready=on_media_ready,
                title_style=title_style,
                title_custom_prompt=title_custom_prompt,
                fast_brain=fast_brain,
                max_quality_ai=max_quality_ai,
                force=force,
            )

        clean_sources = [it["src"] for it in kept_items]
        est_src_total = sum(float((it.get("media") or {}).get("duration_sec") or 0.0) for it in kept_items)
        # Early pre-AI check right after download: stop immediately if estimated final output < 60s!
        self._check_min_estimated_output(
            total_src_dur=est_src_total,
            duration_percent=duration_percent,
            target_duration_sec=target_duration_sec,
            final_speed=final_speed,
            min_final_sec=60.0,
        )
        merged_shots: list[dict[str, Any]] = []
        merged_groups: list[dict[str, Any]] = []
        merged_hooks: list[str] = []
        merged_unusable: list[str] = []
        merged_chars: list[dict[str, Any]] = []
        source_summaries: list[dict[str, Any]] = []
        total_src_dur = 0.0
        first_media: dict[str, Any] = {}
        first_prof: dict[str, Any] = {}

        comp_engine = StoryComprehensionEngine(llm=self.llm)

        # Create dedicated merged job folder early so batch Pass 1 has a clean workspace
        combo_hash = hashlib.md5("|".join(clean_sources).encode("utf-8")).hexdigest()[:10]
        combo_dir = TEMP_DIR / f"combo_{len(clean_sources)}vids_{combo_hash}"
        combo_dir.mkdir(parents=True, exist_ok=True)

        # Step 2A: Build fast local ShotIndexes for all kept sources (0 AI tokens, multi_source_mode=True -> ~4.5s smooth shots, skip half-empty individual sheets!)
        source_meta_list: list[dict[str, Any]] = []
        for idx, item_pkg in enumerate(kept_items, start=1):
            s_dir = item_pkg["s_dir"]
            media = item_pkg["media"]
            if idx == 1:
                first_media = media
                if callable(on_media_ready):
                    updated = on_media_ready(media, eff_frame_transform)
                    if isinstance(updated, dict):
                        eff_frame_transform = updated
                    elif updated is None:
                        eff_frame_transform = None

            total_src_dur += float(media.get("duration_sec") or 0.0)
            cat = ShotIndexer.build_catalog(
                proxy_video_path=media["proxy_video"],
                duration_sec=media["duration_sec"],
                job_dir=s_dir,
                srt_path=media.get("srt_path") or "",
                multi_source_mode=True,
                skip_sheets=True,
                force=force,
            )
            item_pkg["catalog"] = cat
            prefix = f"V{idx}_"
            for sh in cat.get("shots") or []:
                ns_id = f"{prefix}{sh['shot_id']}"
                item = dict(sh)
                item["shot_id"] = ns_id
                item["source_video"] = media["source_video"]
                item["proxy_video"] = media["proxy_video"]
                item["source_index"] = idx
                merged_shots.append(item)
            source_meta_list.append({
                "order": idx,
                "title": media["title"],
                "duration_sec": float(media.get("duration_sec") or 0.0),
            })

        merged_catalog = {
            "schema_version": 5,
            "duration_sec": round(total_src_dur, 2),
            "detected_mode": "multi_compilation",
            "total_shots": len(merged_shots),
            "usable_shots": sum(1 for s in merged_shots if s.get("usable")),
            "shots": merged_shots,
        }

        # Step 2B: Pack ALL usable shots from V1..Vn into dense 5x5 (or 4x4 Full HD in Max Quality AI) sheets & run ONE single CLI Pass 1 call!
        packed_dir = combo_dir / ("packed_sheets_hq" if max_quality_ai else "packed_sheets")
        ShotIndexer.build_packed_multi_sheets(kept_items, packed_dir, max_total_shots=150, max_quality_ai=max_quality_ai)
        merged_comprehension = comp_engine.analyze_packed_multi(
            combo_dir=combo_dir,
            packed_sheets_dir=packed_dir,
            merged_catalog=merged_catalog,
            source_meta_list=source_meta_list,
            language=lang,
            force=force,
        )
        merged_prof = merged_comprehension.get("content_profile") or {}
        merged_groups = merged_comprehension.get("shot_groups") or []
        merged_unusable = list(merged_prof.get("unusable_shot_ids") or [])

        # Compute exact speed-compensated target duration so final MP4 matches the user's requested % AFTER final_speed!
        spd_comp = max(1.0, float(final_speed or 1.0))
        if duration_percent is not None and float(duration_percent) > 0:
            pct = max(3.0, min(85.0, float(duration_percent)))
            final_goal = max(60.0, min(900.0, total_src_dur * (pct / 100.0)))
            dur_target = final_goal * spd_comp
        else:
            final_goal = float(target_duration_sec or min(360.0, max(90.0, len(clean_sources) * 45.0)))
            dur_target = final_goal * spd_comp
        logger.info(
            "⏱️ [Tổng hợp %d video] Tổng nguồn %.1f phút → Thành phẩm mục tiêu ≈ %.1f phút (kịch bản 1.0x bù tốc độ %.2fx ≈ %.1f phút)",
            len(clean_sources),
            total_src_dur / 60.0,
            final_goal / 60.0,
            spd_comp,
            dur_target / 60.0,
        )

        history = self._load_variant_history(combo_dir)
        last_idx = max((int(h.get("run_index") or 0) for h in history), default=0)
        run_index = last_idx + 1 if unique_variant else max(1, last_idx)
        run_dir = combo_dir / "runs" / f"run_{run_index:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        available_voices = rank_capcut_voices_for_ai(locale=loc) if auto_voice_by_ai else []
        storyteller = AdaptiveStorytellerAI(llm=self.llm)
        story_res = storyteller.create_editorial_and_script(
            job_dir=run_dir,
            comprehension=merged_comprehension,
            shot_catalog=merged_catalog,
            target_duration_sec=dur_target,
            language=lang,
            allow_original_inserts=(original_audio_mode != "off"),
            max_original_inserts=min(4, len(clean_sources)),
            original_audio_mode=original_audio_mode,
            hook_mode=hook_mode,
            hook_duration_sec=hook_duration_sec,
            pacing_preset=pacing_preset,
            srt_cues=[],
            user_angle_hint=angle_hint,
            available_voices=available_voices,
            variant_history=history,
            run_index=run_index,
            fast_brain=fast_brain,
            max_quality_ai=max_quality_ai,
            force=True,
        )
        script = story_res["script"]
        editorial_plan = story_res["editorial_plan"]
        self._append_variant_history(combo_dir, run_index, editorial_plan, script)

        # Resolve 1 consistent CapCut voice locked by topic
        v_cfg = form.get("voice") or {}
        loc_voices = list_capcut_voices(locale=loc)
        valid_vids = {v["id"]: v for v in loc_voices}
        is_gsv_m = bool(
            ((str(voice_provider or "").strip().lower() == "gptsovits") or str(voice_id or "").startswith("gsv:"))
            and str(voice_id or "").strip().startswith("gsv:")
        )
        eff_voice = (voice_id or "").strip() if is_gsv_m else (voice_id or str(self.cfg.get("default_voice_id") or "").strip())
        if auto_voice_by_ai and not is_gsv_m:
            topic_bucket = _normalize_topic_bucket(merged_prof)
            tv_key = f"{loc.lower()}__{topic_bucket}"
            tv_map = _load_topic_voice_map()
            locked_vid = str((tv_map.get(tv_key) or {}).get("voice_id") or "").strip() if isinstance(tv_map.get(tv_key), dict) else ""
            if locked_vid and locked_vid in valid_vids:
                eff_voice = locked_vid
                logger.info("🎙️ [Giọng Cố Định Theo Chủ Đề: %s] %s (%s)", topic_bucket, valid_vids[locked_vid]["name"], locked_vid)
            else:
                ai_vid = str(editorial_plan.get("recommended_voice_id") or "").strip()
                if ai_vid and ai_vid in valid_vids:
                    eff_voice = ai_vid
                elif loc_voices:
                    eff_voice = loc_voices[0]["id"]
                if eff_voice and eff_voice in valid_vids:
                    tv_map[tv_key] = {"topic": topic_bucket, "locale": loc, "voice_id": eff_voice, "voice_name": valid_vids[eff_voice]["name"]}
                    _save_topic_voice_map(tv_map)
        if not eff_voice:
            eff_voice = loc_voices[0]["id"] if loc_voices else str(v_cfg.get("voice_id") or "BV421_vivn_streaming")

        eff_provider_m = "gptsovits" if is_gsv_m else "capcut"
        eff_rate = float(voice_rate if voice_rate is not None else v_cfg.get("rate", 1.0))
        gsv_url_m = str(self.cfg.get("gptsovits_api_url") or "").strip()
        if eff_provider_m == "gptsovits":
            logger.info("🧬 [Tổng hợp %d video | Bản #%d] Đang lắp giọng Tự Train GPT-SoVITS (%s)...", len(clean_sources), run_index, eff_voice)
        else:
            logger.info("🗣️ [Tổng hợp %d video | Bản #%d] Đang lắp giọng CapCut (%s)...", len(clean_sources), run_index, eff_voice)
        voice_engine = VoiceEngine(voice_id=eff_voice, provider=eff_provider_m, rate=eff_rate, gptsovits_url=gsv_url_m)
        timed_beats = voice_engine.synthesize_beats(script["beats"], run_dir / "beats_audio")
        timed_beats = self._reconcile_overlong_beats_post_tts(
            timed_beats=timed_beats,
            script=script,
            voice_engine=voice_engine,
            run_dir=run_dir,
            form=form,
            run_index=run_index,
            shot_catalog=merged_catalog,
            shot_groups=merged_groups,
            unusable_shot_ids=merged_unusable,
            avoid_shot_ids=[],
            final_speed=final_speed,
            locale=loc,
        )
        atomic_write_json(run_dir / "script_beats_timed.json", timed_beats)

        eff_t_style = (title_style or "question_hook").strip().lower()
        eff_t_prompt = str(title_custom_prompt or "").strip()
        beats_m = script.get("beats") or []
        hook_ctx_m = " | ".join(
            s for s in [
                str(editorial_plan.get("best_hook_line") or "").strip(),
                str(beats_m[0].get("narration") or "").strip() if beats_m else "",
            ]
            if s
        )
        body_ctx_m = " → ".join(
            str(b.get("narration") or "").strip()
            for b in beats_m[1:14]
            if str(b.get("narration") or "").strip()
        )
        final_title_m = generate_clickbait_title(
            llm=self.llm,
            job_dir=run_dir,
            source_title=str(first_media.get("title") or script.get("title") or f"Tổng hợp {len(clean_sources)} video"),
            hook_context=hook_ctx_m,
            body_context=body_ctx_m or str(editorial_plan.get("compilation_spine") or ""),
            target_language=resolve_title_language("review", country_locale=loc),
            title_style=eff_t_style,
            custom_title_prompt=eff_t_prompt,
            prev_titles=[str(h.get("title") or "") for h in history if h.get("title")],
        )
        script["title"] = final_title_m
        video_out_dir, output_mp4 = allocate_output_mp4_path(OUTPUT_DIR, final_title_m, run_index=run_index)

        prev_shots: list[str] = []
        for h in history[-2:]:
            prev_shots.extend(h.get("shot_ids") or [])

        eff_skip_mp4 = bool(
            skip_master_mp4
            and (output_mode or "").lower() == "capcut_draft"
            and (capcut_export_style or "multi_track").lower() == "multi_track"
        )
        editor = BeatLockedEditor(form=form, variant_index=run_index, random_mirror=random_mirror)
        render_info = editor.render(
            source_video=first_media["source_video"],
            proxy_video=first_media["proxy_video"],
            beats=timed_beats,
            source_duration=total_src_dur,
            job_dir=run_dir,
            output_mp4=output_mp4,
            shot_catalog=merged_catalog,
            shot_groups=merged_groups,
            unusable_shot_ids=merged_unusable,
            avoid_shot_ids=prev_shots,
            cold_open_hook=script.get("cold_open_hook"),
            ambient_bed=False,
            ambient_volume_db=ambient_volume_db,
            final_speed=final_speed,
            final_volume_pct=final_volume_pct,
            keep_original_audio=keep_original_audio,
            original_audio_volume_pct=original_audio_volume_pct,
            frame_transform=eff_frame_transform,
            skip_master_mp4=eff_skip_mp4,
        )

        capcut_draft_path = ""
        if (output_mode or "").lower() == "capcut_draft":
            canvas = form.get("canvas") or {}
            drafts_root = capcut_drafts_dir or str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir())
            logger.info("🎯 Đang căn phụ đề khớp từng từ (GPU Whisper, 0 token AI)...")
            whisper_src = render_info.get("whisper_audio_path") or render_info.get("output_mp4") or ""
            word_cues = VoiceEngine.extract_word_aligned_cues(
                whisper_src,
                language=loc,
                model_size=str(self.cfg.get("whisper_model", "small")),
                device=str(self.cfg.get("whisper_device", "auto")),
            )
            if word_cues:
                atomic_write_json(run_dir / "word_captions.json", word_cues)
            logger.info("📦 Đang bắn dự án tổng hợp sang CapCut PC Draft...")
            cc_proj_m = final_title_m if run_index <= 1 else f"{final_title_m} (v{run_index})"
            part_markers_m = []
            if int(split_parts or 0) >= 2:
                from review_engine.part_splitter import plan_capcut_part_markers

                part_markers_m = plan_capcut_part_markers(
                    llm=self.llm,
                    job_dir=run_dir,
                    segment_manifest=render_info.get("segment_manifest") or [],
                    num_parts=int(split_parts),
                    playback_speed=final_speed,
                    target_language=resolve_title_language("review", country_locale=loc),
                    word_cues=word_cues,
                    video_title=final_title_m,
                )
            draft_dir = export_to_capcut_draft(
                project_name=cc_proj_m,
                drafts_root=drafts_root,
                canvas_width=int(render_info.get("canvas_width") or canvas.get("width", 1920)),
                canvas_height=int(render_info.get("canvas_height") or canvas.get("height", 1080)),
                fps=int(canvas.get("fps", 30)),
                mode=capcut_export_style,
                single_video_path=render_info["output_mp4"],
                segment_manifest=render_info.get("segment_manifest") or [],
                srt_path=render_info.get("srt_path") or "",
                word_cues=word_cues,
                language=loc,
                playback_speed=final_speed,
                audio_volume=float(final_volume_pct) / 100.0,
                frame_transform=eff_frame_transform,
                part_markers=part_markers_m,
            )
            capcut_draft_path = str(draft_dir)
            logger.info("✅ Đã tạo dự án CapCut PC tại: %s", capcut_draft_path)
            if is_capcut_running():
                logger.warning(
                    "⚠️ [Lưu ý CapCut PC] Phát hiện CapCut PC đang mở sẵn — hãy đóng hẳn và mở lại CapCut PC để thấy ngay dự án mới!"
                )

        copy_pack_m = save_publish_copy_pack(
            title=str(script.get("title") or final_title_m),
            video_out_dir=video_out_dir,
            job_dir=run_dir,
            capcut_draft_path=capcut_draft_path,
            work_mode="review",
            target_language=resolve_title_language("review", country_locale=loc),
        )

        return {
            **render_info,
            "run_index": run_index,
            "title": copy_pack_m["title"],
            "hashtags": copy_pack_m["hashtags"],
            "tiktok_caption": copy_pack_m["tiktok_caption"],
            "caption_txt_path": copy_pack_m["caption_txt_path"],
            "angle": script.get("angle_summary"),
            "narrative_mode": "non_linear",
            "form": form["name"],
            "voice_id": eff_voice,
            "country_locale": loc,
            "job_dir": str(run_dir),
            "capcut_draft_path": capcut_draft_path,
        }

    def _reconcile_overlong_beats_post_tts(
        self,
        timed_beats: list[dict[str, Any]],
        script: dict[str, Any],
        voice_engine: VoiceEngine,
        run_dir: Path,
        form: dict[str, Any],
        run_index: int,
        shot_catalog: dict[str, Any] | None,
        shot_groups: list[dict[str, Any]],
        unusable_shot_ids: list[str] | None,
        avoid_shot_ids: list[str],
        final_speed: float,
        locale: str,
    ) -> list[dict[str, Any]]:
        """Dry-run timeline solver after TTS; if any Beat's WAV exceeds real clean scene capacity (speed < 0.72x),
        tighten ONLY those Beat narrations and re-synthesize their WAVs (cached beats take 0.00s).
        """
        if not shot_catalog or not shot_catalog.get("shots") or not timed_beats:
            return timed_beats
        try:
            probe_editor = BeatLockedEditor(form=form, variant_index=run_index, random_mirror=False)
            trial_plan = probe_editor.plan_timeline_from_catalog(
                beats=timed_beats,
                shot_catalog=shot_catalog,
                unusable_shot_ids=unusable_shot_ids,
                avoid_shot_ids=avoid_shot_ids,
                shot_groups=shot_groups,
                final_speed=final_speed,
            )
            overlong_reqs: list[dict[str, Any]] = []
            for tb, pb in zip(timed_beats, trial_plan):
                ps = pb.get("planned_shots") or []
                if not ps:
                    continue
                min_spd = min(float(x.get("speed") or 1.0) for x in ps)
                avail_src = sum(max(0.0, float(x["src_end"]) - float(x["src_start"])) for x in ps)
                a_dur = float(tb.get("audio_duration_sec") or 0.0)
                nar = str(tb.get("narration") or "").strip()
                words = nar.split()
                if min_spd < 0.72 and a_dur > 2.5 and len(words) >= 10 and avail_src >= 1.2:
                    ideal_audio_sec = max(2.0, avail_src / 0.88)
                    ratio = min(0.82, ideal_audio_sec / max(0.5, a_dur))
                    max_w = max(6, int(len(words) * ratio))
                    if max_w < len(words) - 1:
                        overlong_reqs.append({
                            "beat_id": int(tb.get("beat_id") or tb.get("beat_index") or 0),
                            "narration": nar,
                            "max_words": max_w,
                            "visual_focus": str(tb.get("visual_focus") or ""),
                        })
            if not overlong_reqs:
                return timed_beats

            lang = (locale or "en-US").split("-")[0].lower() or "en"
            logger.info("✂️ [Khớp Lời – Cảnh Thực Tế] Phát hiện %d Beat đọc hơi dài hơn cảnh thật → Tự gọt gọn & đọc lại...", len(overlong_reqs))
            rewrites = AdaptiveStorytellerAI(llm=self.llm).tighten_overlong_beats(
                job_dir=run_dir,
                overlong_items=overlong_reqs,
                language=lang,
            )
            if not rewrites:
                return timed_beats
            changed = 0
            for b in script.get("beats") or []:
                bid = int(b.get("beat_id") or 0)
                if bid in rewrites and rewrites[bid] != b.get("narration"):
                    b["narration"] = rewrites[bid]
                    changed += 1
            if changed <= 0:
                return timed_beats
            atomic_write_json(run_dir / "script_beats_v3.json", script)
            return voice_engine.synthesize_beats(script["beats"], run_dir / "beats_audio")
        except Exception as exc:
            logger.warning("⚠️ Bỏ qua bước cân chỉnh Beat vượt độ dài (%s).", exc)
            return timed_beats

    def _allocate_condense_run_dir(self, base_dir: Path, prefix: str = "condense") -> tuple[int, Path]:
        """Thread-safely reserve a unique `runs/{prefix}_XX` directory so parallel workers never overwrite `review.srt` or segments."""
        with _RUN_ALLOC_LOCK:
            history = self._load_variant_history(base_dir)
            max_hist = max((int(h.get("run_index") or 0) for h in history), default=0)
            runs_root = base_dir / "runs"
            runs_root.mkdir(parents=True, exist_ok=True)
            existing_nums = [0]
            for d in runs_root.iterdir():
                if d.is_dir() and d.name.startswith(f"{prefix}_"):
                    m = re.search(r"(\d+)$", d.name)
                    if m:
                        existing_nums.append(int(m.group(1)))
            run_index = max(max_hist, max(existing_nums)) + 1
            while True:
                run_dir = runs_root / f"{prefix}_{run_index:02d}"
                try:
                    run_dir.mkdir(parents=True, exist_ok=False)
                    return run_index, run_dir
                except FileExistsError:
                    run_index += 1
    def _load_or_extract_source_cues(self, media: dict[str, Any], source_dir: Path, language: str = "") -> list[dict[str, Any]]:
        """Load cached Whisper word-aligned cues with explicit config/content fingerprint (M5 cache safety)."""
        src_vid = str(media.get("source_video") or "")
        model_sz = str(self.cfg.get("whisper_model", "small"))
        lang_norm = (language or "").strip().lower()
        try:
            st = os.stat(src_vid) if src_vid and os.path.isfile(src_vid) else None
            src_sig = f"{st.st_size}:{int(st.st_mtime)}" if st else "missing"
        except Exception:
            src_sig = "unknown"

        expected_fp = {
            "schema": "word_cues_v2",
            "src_sig": src_sig,
            "model_size": model_sz,
            "language": lang_norm,
            "vad": "default_word_ts_7w_42c",
        }
        cache_cues = source_dir / "whisper_source_cues.json"
        if cache_cues.is_file():
            try:
                data = json.loads(cache_cues.read_text(encoding="utf-8"))
                if (
                    isinstance(data, dict)
                    and data.get("fingerprint") == expected_fp
                    and isinstance(data.get("cues"), list)
                ):
                    return data["cues"]
            except Exception:
                pass

        cues: list[dict[str, Any]] = []
        try:
            cues = VoiceEngine.extract_word_aligned_cues(
                src_vid,
                language=language or "",
                model_size=model_sz,
                device=str(self.cfg.get("whisper_device", "auto")),
            )
        except Exception as exc:
            logger.warning("⚠️ Whisper bóc lời gốc lỗi nhẹ (%s), dùng phụ đề SRT sẵn có.", exc)

        if not cues and media.get("srt_path"):
            cues = parse_srt_cues(media["srt_path"])

        if cues:
            atomic_write_json(cache_cues, {"fingerprint": expected_fp, "cues": cues})
        return cues

    def run_condense_full(
        self,
        source: str,
        form_name: str = "basic_preview_16x9",
        duration_percent: float = 50.0,
        subtitle_mode: str = "original",  # original | translate | off
        country_locale: str = "en-US",
        output_mode: str = "render_form",
        capcut_export_style: str = "multi_track",
        capcut_drafts_dir: str = "",
        skip_master_mp4: bool = False,
        final_speed: float = 1.0,
        final_volume_pct: float = 100.0,
        frame_transform: dict[str, Any] | None = None,
        random_mirror: bool = False,
        on_media_ready: Any = None,
        title_style: str = "",
        title_custom_prompt: str = "",
        max_quality_ai: bool = False,
        split_parts: int = 0,
        force: bool = False,
    ) -> dict[str, Any]:
        """Smart Condense 1-Link: Keep original audio & long coherent blocks without AI voiceover."""
        from review_engine.condense_renderer import CondenseRenderer
        from review_engine.smart_condenser import SmartCondensePlanner

        form = load_form(form_name)
        loc = (country_locale or "en-US").strip()
        lang = loc.split("-")[0].lower() if loc else "en"
        eff_frame_transform = dict(frame_transform) if isinstance(frame_transform, dict) else frame_transform

        source_dir = self.make_job_dir(source, form["name"])
        media = self.prepare_source(source, source_dir)
        if callable(on_media_ready):
            updated = on_media_ready(media, eff_frame_transform)
            if isinstance(updated, dict):
                eff_frame_transform = updated
            elif updated is None and frame_transform is not None:
                eff_frame_transform = None

        src_dur = float(media.get("duration_sec") or 0.0)
        pct = max(5.0, min(90.0, float(duration_percent or 50.0)))
        self._check_min_estimated_output(
            total_src_dur=src_dur,
            duration_percent=pct,
            target_duration_sec=None,
            final_speed=final_speed,
            min_final_sec=12.0,
        )

        shot_catalog = ShotIndexer.build_catalog(
            proxy_video_path=media["proxy_video"],
            duration_sec=src_dur,
            job_dir=source_dir,
            srt_path=media.get("srt_path") or "",
            max_quality_ai=max_quality_ai,
            force=force,
        )

        logger.info("🎙️ [Thu Gọn Gốc] Đang đo mốc câu & khoảng thở từ âm thanh gốc...")
        src_cues = self._load_or_extract_source_cues(media, source_dir, language="")

        run_index, run_dir = self._allocate_condense_run_dir(source_dir, prefix="condense")
        prev_cond_hist = self._load_variant_history(source_dir)

        planner = SmartCondensePlanner(llm=self.llm)
        logger.info("🧠 [Thu Gọn Gốc | Bản #%d] AI Đạo Diễn đang xem toàn bộ nội dung & tự quyết định từng nhát cắt tinh hoa (Giữ %.0f%%)...", run_index, pct)
        plan = planner.plan_single_video(
            job_dir=run_dir,
            source_url_or_path=source,
            source_video=media["source_video"],
            source_title=media["title"],
            duration_sec=src_dur,
            shot_catalog=shot_catalog,
            srt_cues=src_cues,
            keep_percent=pct,
            final_speed=final_speed,
            max_quality_ai=max_quality_ai,
            run_index=run_index,
            variant_history=prev_cond_hist,
        )
        for w_msg in plan.warnings:
            logger.warning("ℹ️ [Thu Gọn Gốc] %s", w_msg)

        eff_t_style = (title_style or "question_hook").strip().lower()
        eff_t_prompt = str(title_custom_prompt or "").strip()
        first_blk = plan.blocks[0] if plan.blocks else None
        open_dialogue = ""
        if first_blk and src_cues:
            open_dialogue = " ".join(
                str(c.get("text") or "").strip()
                for c in src_cues
                if float(c.get("end") or 0.0) > first_blk.src_start and float(c.get("start") or 0.0) < min(first_blk.src_end, first_blk.src_start + 35.0)
            )[:450]
        hook_ctx_c = f"{first_blk.summary if first_blk else ''} | Lời mở đầu: {open_dialogue}".strip(" |")
        body_ctx_c = " → ".join(
            f"[{b.role}] {b.summary}" for b in plan.blocks if b.summary
        )
        sample_lang_probe = f"{media.get('title', '')} {' '.join(str(c.get('text') or '') for c in (src_cues or [])[:45])}"
        final_cond_title = generate_clickbait_title(
            llm=self.llm,
            job_dir=run_dir,
            source_title=str(media.get("title") or plan.title or "Video"),
            hook_context=hook_ctx_c,
            body_context=body_ctx_c,
            target_language=resolve_title_language(
                "condense",
                country_locale=loc,
                subtitle_mode=subtitle_mode,
                sample_text=sample_lang_probe,
            ),
            title_style=eff_t_style,
            custom_title_prompt=eff_t_prompt,
            prev_titles=[str(h.get("title") or "") for h in prev_cond_hist if h.get("title")],
        )
        plan.title = final_cond_title
        atomic_write_json(run_dir / "condense_plan.json", plan.to_dict())

        video_out_dir, output_mp4 = allocate_output_mp4_path(OUTPUT_DIR, final_cond_title, run_index=run_index)

        eff_skip_mp4 = bool(
            skip_master_mp4
            and (output_mode or "").lower() == "capcut_draft"
            and (capcut_export_style or "multi_track").lower() == "multi_track"
        )
        renderer = CondenseRenderer(form=form, variant_index=run_index, random_mirror=random_mirror)
        render_info = renderer.render_plan(
            plan=plan,
            cues_by_source={1: src_cues},
            job_dir=run_dir,
            output_mp4=output_mp4,
            shot_catalog=shot_catalog,
            subtitle_mode=subtitle_mode,
            target_language=lang,
            planner=planner,
            final_speed=final_speed,
            final_volume_pct=final_volume_pct,
            frame_transform=eff_frame_transform,
            skip_master_mp4=eff_skip_mp4,
        )

        capcut_draft_path = ""
        if (output_mode or "").lower() == "capcut_draft":
            canvas = form.get("canvas") or {}
            drafts_root = capcut_drafts_dir or str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir())
            mapped_cues = render_info.get("mapped_cues") or []
            logger.info("📦 Đang bắn dự án Thu Gọn Gốc sang CapCut PC Draft (%d mảng dài)...", len(plan.blocks))
            cc_cond_name = final_cond_title if run_index <= 1 else f"{final_cond_title} (v{run_index})"
            part_markers_c = []
            if int(split_parts or 0) >= 2:
                from review_engine.part_splitter import plan_capcut_part_markers

                part_markers_c = plan_capcut_part_markers(
                    llm=self.llm,
                    job_dir=run_dir,
                    segment_manifest=render_info.get("segment_manifest") or [],
                    num_parts=int(split_parts),
                    playback_speed=final_speed,
                    target_language=resolve_title_language(
                        "condense",
                        country_locale=loc,
                        subtitle_mode=subtitle_mode,
                        sample_text=sample_lang_probe,
                    ),
                    word_cues=mapped_cues,
                    video_title=final_cond_title,
                )
            draft_dir = export_to_capcut_draft(
                project_name=cc_cond_name,
                drafts_root=drafts_root,
                canvas_width=int(render_info.get("canvas_width") or canvas.get("width", 1920)),
                canvas_height=int(render_info.get("canvas_height") or canvas.get("height", 1080)),
                fps=int(canvas.get("fps", 30)),
                mode=capcut_export_style,
                single_video_path=render_info["output_mp4"],
                segment_manifest=render_info.get("segment_manifest") or [],
                srt_path=render_info.get("srt_path") or "",
                word_cues=(mapped_cues if subtitle_mode != "off" else []),
                language=loc,
                playback_speed=final_speed,
                audio_volume=float(final_volume_pct) / 100.0,
                frame_transform=eff_frame_transform,
                part_markers=part_markers_c,
            )
            capcut_draft_path = str(draft_dir)
            logger.info("✅ Đã tạo dự án CapCut PC tại: %s", capcut_draft_path)
            if is_capcut_running():
                logger.warning(
                    "⚠️ [Lưu ý CapCut PC] Phát hiện CapCut PC đang mở sẵn — hãy đóng hẳn và mở lại CapCut PC để thấy ngay dự án mới!"
                )

        from review_engine.smart_condenser import _get_condense_variant_strategy

        _cond_strat = _get_condense_variant_strategy(run_index)
        _kept_ranges = [f"{int(b.src_start)}s-{int(b.src_end)}s" for b in (plan.blocks or [])[:12]]
        _hook_range = _kept_ranges[0] if _kept_ranges else ""
        self._append_variant_history(
            source_dir,
            run_index,
            {
                "chosen_angle": f"Smart Condense {pct:.0f}% — {_cond_strat['name']}",
                "edit_strategy": _cond_strat["name"],
                "hook_range": _hook_range,
                "kept_ranges": _kept_ranges,
            },
            {"title": plan.title, "beats": []},
        )

        copy_pack_c = save_publish_copy_pack(
            title=str(plan.title or final_cond_title),
            video_out_dir=video_out_dir,
            job_dir=run_dir,
            capcut_draft_path=capcut_draft_path,
            work_mode="condense",
            target_language=resolve_title_language(
                "condense",
                country_locale=loc,
                subtitle_mode=subtitle_mode,
                sample_text=sample_lang_probe,
            ),
        )

        return {
            **render_info,
            "run_index": run_index,
            "title": copy_pack_c["title"],
            "hashtags": copy_pack_c["hashtags"],
            "tiktok_caption": copy_pack_c["tiktok_caption"],
            "caption_txt_path": copy_pack_c["caption_txt_path"],
            "angle": f"Thu Gọn Gốc {pct:.0f}%",
            "narrative_mode": plan.mode,
            "form": form["name"],
            "voice_id": "Giữ Tiếng Gốc",
            "country_locale": loc,
            "job_dir": str(run_dir),
            "capcut_draft_path": capcut_draft_path,
        }

    def run_condense_multi(
        self,
        sources: list[str],
        form_name: str = "basic_preview_16x9",
        duration_percent: float = 50.0,
        subtitle_mode: str = "original",
        country_locale: str = "en-US",
        output_mode: str = "render_form",
        capcut_export_style: str = "multi_track",
        capcut_drafts_dir: str = "",
        skip_master_mp4: bool = False,
        final_speed: float = 1.0,
        final_volume_pct: float = 100.0,
        frame_transform: dict[str, Any] | None = None,
        random_mirror: bool = False,
        on_media_ready: Any = None,
        title_style: str = "",
        title_custom_prompt: str = "",
        max_quality_ai: bool = False,
        split_parts: int = 0,
        force: bool = False,
    ) -> dict[str, Any]:
        """Smart Condense Multi-Link: Pick <= 1 unbroken best block per source, preserving original audio."""
        from concurrent.futures import ThreadPoolExecutor
        from review_engine.condense_renderer import CondenseRenderer
        from review_engine.smart_condenser import SmartCondensePlanner

        clean_sources = [s.strip() for s in (sources or []) if s and s.strip()]
        if not clean_sources:
            raise ValueError("Danh sách link nguồn bị trống.")
        if len(clean_sources) == 1:
            return self.run_condense_full(
                source=clean_sources[0],
                form_name=form_name,
                duration_percent=duration_percent,
                subtitle_mode=subtitle_mode,
                country_locale=country_locale,
                output_mode=output_mode,
                capcut_export_style=capcut_export_style,
                capcut_drafts_dir=capcut_drafts_dir,
                skip_master_mp4=skip_master_mp4,
                final_speed=final_speed,
                final_volume_pct=final_volume_pct,
                frame_transform=frame_transform,
                random_mirror=random_mirror,
                on_media_ready=on_media_ready,
                title_style=title_style,
                title_custom_prompt=title_custom_prompt,
                max_quality_ai=max_quality_ai,
                force=force,
            )

        form = load_form(form_name)
        loc = (country_locale or "en-US").strip()
        lang = loc.split("-")[0].lower() if loc else "en"
        pct = max(5.0, min(90.0, float(duration_percent or 50.0)))
        eff_frame_transform = dict(frame_transform) if isinstance(frame_transform, dict) else frame_transform

        dl_workers = min(4, len(clean_sources))
        logger.info("🎬 [THU GỌN %d VIDEO GỐC] Đang tải song song %d luồng...", len(clean_sources), dl_workers)

        def _dl_one(idx: int, src: str) -> tuple[int, dict[str, Any] | None, str]:
            try:
                s_dir = self.make_job_dir(src, form["name"])
                media = self.prepare_source(src, s_dir, skip_transcript=True)
                w, h = BeatLockedEditor._probe_video_dimensions(media["source_video"])
                orient = "vertical" if (h > w and w > 0) else "horizontal"
                return idx, {
                    "orig_idx": idx,
                    "src": src,
                    "s_dir": s_dir,
                    "media": media,
                    "width": w,
                    "height": h,
                    "orientation": orient,
                }, ""
            except Exception as exc:
                return idx, None, str(exc)

        from concurrent.futures import wait as _cf_wait_c

        results_by_idx: dict[int, tuple[dict[str, Any] | None, str]] = {}
        all_tiktok_c = all("tiktok.com" in s.lower() for s in clean_sources)
        stall_limit_c = 75.0 if all_tiktok_c else 240.0
        pool_c = ThreadPoolExecutor(max_workers=dl_workers)
        fut_to_meta_c = {
            pool_c.submit(_dl_one, idx, src): (idx, src)
            for idx, src in enumerate(clean_sources, start=1)
        }
        pending_c = set(fut_to_meta_c.keys())
        last_finish_c = time.monotonic()
        try:
            while pending_c:
                done_c, pending_c = _cf_wait_c(pending_c, timeout=5.0)
                if done_c:
                    last_finish_c = time.monotonic()
                    for fut in done_c:
                        idx_m, _ = fut_to_meta_c[fut]
                        try:
                            i_res, pkg_res, err_s = fut.result()
                            results_by_idx[i_res] = (pkg_res, err_s)
                        except Exception as fut_exc:
                            results_by_idx[idx_m] = (None, str(fut_exc))
                elif (time.monotonic() - last_finish_c) >= stall_limit_c:
                    for fut in list(pending_c):
                        idx_m, src_m = fut_to_meta_c[fut]
                        fut.cancel()
                        results_by_idx[idx_m] = (None, f"Treo mạng quá {int(stall_limit_c)}s (đã tự cắt bỏ qua)")
                        logger.warning("⏱️ [Chống treo tải %d/%d] Đã tự bỏ qua link treo quá %ds: %s", idx_m, len(clean_sources), int(stall_limit_c), src_m[:64])
                    break
        finally:
            pool_c.shutdown(wait=False, cancel_futures=True)

        prepared_items: list[dict[str, Any]] = []
        for idx, src in enumerate(clean_sources, start=1):
            pkg_res, err_s = results_by_idx.get(idx, (None, "Lỗi không xác định"))
            if pkg_res is not None:
                prepared_items.append(pkg_res)
            elif idx == 1:
                raise RuntimeError(err_s)
            else:
                logger.warning("⚠️ [Bỏ qua link lỗi %d/%d] %s — %s", idx, len(clean_sources), src[:60], err_s)

        kept_items = self._filter_multi_source_media(prepared_items, min_total_sec=20.0)
        if len(kept_items) == 1:
            return self.run_condense_full(
                source=kept_items[0]["src"],
                form_name=form_name,
                duration_percent=pct,
                subtitle_mode=subtitle_mode,
                country_locale=country_locale,
                output_mode=output_mode,
                capcut_export_style=capcut_export_style,
                capcut_drafts_dir=capcut_drafts_dir,
                skip_master_mp4=skip_master_mp4,
                final_speed=final_speed,
                final_volume_pct=final_volume_pct,
                frame_transform=eff_frame_transform,
                random_mirror=random_mirror,
                on_media_ready=on_media_ready,
                title_style=title_style,
                title_custom_prompt=title_custom_prompt,
                max_quality_ai=max_quality_ai,
                force=force,
            )

        clean_kept_srcs = [it["src"] for it in kept_items]
        combo_hash = hashlib.md5("|".join(clean_kept_srcs).encode("utf-8")).hexdigest()[:10]
        combo_dir = TEMP_DIR / f"condense_combo_{len(clean_kept_srcs)}vids_{combo_hash}"
        combo_dir.mkdir(parents=True, exist_ok=True)

        merged_shots: list[dict[str, Any]] = []
        cues_by_source: dict[int, list[dict[str, Any]]] = {}
        total_src_dur = 0.0
        for idx, item_pkg in enumerate(kept_items, start=1):
            s_dir = item_pkg["s_dir"]
            media = item_pkg["media"]
            if idx == 1 and callable(on_media_ready):
                updated = on_media_ready(media, eff_frame_transform)
                if isinstance(updated, dict):
                    eff_frame_transform = updated
                elif updated is None and frame_transform is not None:
                    eff_frame_transform = None
            total_src_dur += float(media.get("duration_sec") or 0.0)
            cat = ShotIndexer.build_catalog(
                proxy_video_path=media["proxy_video"],
                duration_sec=media["duration_sec"],
                job_dir=s_dir,
                srt_path=media.get("srt_path") or "",
                multi_source_mode=True,
                skip_sheets=True,
                force=force,
            )
            item_pkg["catalog"] = cat
            for sh in cat.get("shots") or []:
                ns_item = dict(sh)
                ns_item["shot_id"] = f"V{idx}_{sh['shot_id']}"
                ns_item["source_video"] = media["source_video"]
                ns_item["proxy_video"] = media["proxy_video"]
                ns_item["source_index"] = idx
                merged_shots.append(ns_item)
            if subtitle_mode != "off":
                cues_by_source[idx] = self._load_or_extract_source_cues(media, s_dir, language="")

        merged_catalog = {
            "schema_version": 5,
            "duration_sec": round(total_src_dur, 2),
            "detected_mode": "multi_compilation",
            "shots": merged_shots,
        }
        packed_dir = combo_dir / ("packed_sheets_hq" if max_quality_ai else "packed_sheets")
        ShotIndexer.build_packed_multi_sheets(kept_items, packed_dir, max_total_shots=150, max_quality_ai=max_quality_ai)

        run_index, run_dir = self._allocate_condense_run_dir(combo_dir, prefix="condense")

        planner = SmartCondensePlanner(llm=self.llm)
        plan = planner.plan_multi_videos(
            job_dir=run_dir,
            kept_items=kept_items,
            merged_catalog=merged_catalog,
            packed_sheets_dir=packed_dir,
            cues_by_source=cues_by_source,
            keep_percent=pct,
            final_speed=final_speed,
            max_quality_ai=max_quality_ai,
        )

        eff_t_style_m = (title_style or "question_hook").strip().lower()
        eff_t_prompt_m = str(title_custom_prompt or "").strip()
        prev_mc_hist = self._load_variant_history(combo_dir)
        first_mc_blk = plan.blocks[0] if plan.blocks else None
        hook_ctx_mc = first_mc_blk.summary if first_mc_blk else ""
        body_ctx_mc = " → ".join(f"[{b.source_id}] {b.summary}" for b in plan.blocks if b.summary)
        first_cues = cues_by_source.get(1) or []
        sample_mc_probe = f"{kept_items[0]['media'].get('title', '')} {' '.join(str(c.get('text') or '') for c in first_cues[:40])}"
        final_mc_title = generate_clickbait_title(
            llm=self.llm,
            job_dir=run_dir,
            source_title=str(plan.title or kept_items[0]["media"].get("title") or f"Combo {len(kept_items)} Videos"),
            hook_context=hook_ctx_mc,
            body_context=body_ctx_mc,
            target_language=resolve_title_language(
                "condense",
                country_locale=loc,
                subtitle_mode=subtitle_mode,
                sample_text=sample_mc_probe,
            ),
            title_style=eff_t_style_m,
            custom_title_prompt=eff_t_prompt_m,
            prev_titles=[str(h.get("title") or "") for h in prev_mc_hist if h.get("title")],
        )
        plan.title = final_mc_title
        atomic_write_json(run_dir / "condense_plan.json", plan.to_dict())

        video_out_dir, output_mp4 = allocate_output_mp4_path(OUTPUT_DIR, final_mc_title, run_index=run_index)

        eff_skip_mp4 = bool(
            skip_master_mp4
            and (output_mode or "").lower() == "capcut_draft"
            and (capcut_export_style or "multi_track").lower() == "multi_track"
        )
        renderer = CondenseRenderer(form=form, variant_index=run_index, random_mirror=random_mirror)
        render_info = renderer.render_plan(
            plan=plan,
            cues_by_source=cues_by_source,
            job_dir=run_dir,
            output_mp4=output_mp4,
            shot_catalog=merged_catalog,
            subtitle_mode=subtitle_mode,
            target_language=lang,
            planner=planner,
            final_speed=final_speed,
            final_volume_pct=final_volume_pct,
            frame_transform=eff_frame_transform,
            skip_master_mp4=eff_skip_mp4,
        )

        capcut_draft_path = ""
        if (output_mode or "").lower() == "capcut_draft":
            canvas = form.get("canvas") or {}
            drafts_root = capcut_drafts_dir or str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir())
            mapped_cues = render_info.get("mapped_cues") or []
            cc_mc_name = final_mc_title if run_index <= 1 else f"{final_mc_title} (v{run_index})"
            part_markers_mc = []
            if int(split_parts or 0) >= 2:
                from review_engine.part_splitter import plan_capcut_part_markers

                part_markers_mc = plan_capcut_part_markers(
                    llm=self.llm,
                    job_dir=run_dir,
                    segment_manifest=render_info.get("segment_manifest") or [],
                    num_parts=int(split_parts),
                    playback_speed=final_speed,
                    target_language=resolve_title_language(
                        "condense",
                        country_locale=loc,
                        subtitle_mode=subtitle_mode,
                        sample_text=sample_mc_probe,
                    ),
                    word_cues=mapped_cues,
                    video_title=final_mc_title,
                )
            draft_dir = export_to_capcut_draft(
                project_name=cc_mc_name,
                drafts_root=drafts_root,
                canvas_width=int(render_info.get("canvas_width") or canvas.get("width", 1920)),
                canvas_height=int(render_info.get("canvas_height") or canvas.get("height", 1080)),
                fps=int(canvas.get("fps", 30)),
                mode=capcut_export_style,
                single_video_path=render_info["output_mp4"],
                segment_manifest=render_info.get("segment_manifest") or [],
                srt_path=render_info.get("srt_path") or "",
                word_cues=(mapped_cues if subtitle_mode != "off" else []),
                language=loc,
                playback_speed=final_speed,
                audio_volume=float(final_volume_pct) / 100.0,
                frame_transform=eff_frame_transform,
                part_markers=part_markers_mc,
            )
            capcut_draft_path = str(draft_dir)
            logger.info("✅ Đã tạo dự án CapCut PC tại: %s", capcut_draft_path)
            if is_capcut_running():
                logger.warning(
                    "⚠️ [Lưu ý CapCut PC] Phát hiện CapCut PC đang mở sẵn — hãy đóng hẳn và mở lại CapCut PC để thấy ngay dự án mới!"
                )

        self._append_variant_history(
            combo_dir,
            run_index,
            {"chosen_angle": f"Multi Condense {pct:.0f}%"},
            {"title": plan.title, "beats": []},
        )

        copy_pack_mc = save_publish_copy_pack(
            title=str(plan.title or final_mc_title),
            video_out_dir=video_out_dir,
            job_dir=run_dir,
            capcut_draft_path=capcut_draft_path,
            work_mode="condense",
            target_language=resolve_title_language(
                "condense",
                country_locale=loc,
                subtitle_mode=subtitle_mode,
                sample_text=sample_mc_probe,
            ),
        )

        return {
            **render_info,
            "run_index": run_index,
            "title": copy_pack_mc["title"],
            "hashtags": copy_pack_mc["hashtags"],
            "tiktok_caption": copy_pack_mc["tiktok_caption"],
            "caption_txt_path": copy_pack_mc["caption_txt_path"],
            "angle": f"Thu Gọn {len(kept_items)} Clip ({pct:.0f}%)",
            "narrative_mode": "multi_condense",
            "form": form["name"],
            "voice_id": "Giữ Tiếng Gốc",
            "country_locale": loc,
            "job_dir": str(run_dir),
            "capcut_draft_path": capcut_draft_path,
        }

    def run_documentary_full(
        self,
        source: str,
        form_name: str = "basic_preview_16x9",
        voice_id: str = "",
        voice_provider: str = "capcut",
        voice_rate: float | None = None,
        duration_percent: float = 25.0,
        country_locale: str = "en-US",
        auto_voice_by_ai: bool = True,
        output_mode: str = "capcut_draft",
        capcut_export_style: str = "multi_track",
        capcut_drafts_dir: str = "",
        skip_master_mp4: bool = True,
        final_speed: float = 1.15,
        final_volume_pct: float = 100.0,
        frame_transform: dict[str, Any] | None = None,
        random_mirror: bool = False,
        max_quality_ai: bool = False,
        split_parts: int = 0,
        narration_ratio: float = 0.50,
        on_media_ready: Any | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Chế độ 3 — Phóng Sự 50/50: Xen kẽ 50% Tiếng Gốc (4–12s) ↔ 50% Giọng Dẫn + B-Roll cắt nhanh (2–4s/góc)."""
        import random
        import subprocess
        from review_engine.documentary_planner import DocumentaryPlanner
        from review_engine.story_comprehension_engine import parse_srt_cues

        form = load_form(form_name)
        job_dir = self.make_job_dir(source, form["name"])
        media = self.prepare_source(source, job_dir)
        src_video = media["source_video"]
        src_dur = float(media["duration_sec"] or 60.0)

        eff_frame_transform = dict(frame_transform) if isinstance(frame_transform, dict) else frame_transform
        if callable(on_media_ready):
            try:
                updated_ft = on_media_ready(media, eff_frame_transform)
                if isinstance(updated_ft, dict):
                    eff_frame_transform = updated_ft
                elif updated_ft is None:
                    eff_frame_transform = None
            except Exception as cb_exc:
                logger.warning("Frame Studio callback error: %s", cb_exc)

        if random_mirror:
            from studios.frame_studio import normalize_frame_transform

            eff_frame_transform = normalize_frame_transform(eff_frame_transform)
            eff_frame_transform["flip_h"] = random.choice([True, False])

        loc = (country_locale or "en-US").strip()
        lang_short = loc.split("-")[0].lower() if loc else "en"
        lang_name = resolve_title_language("review", country_locale=loc)
        pct = max(8.0, min(80.0, float(duration_percent or 25.0)))
        eff_speed = max(0.75, min(2.0, float(final_speed or 1.15)))
        target_out_sec = max(45.0, min(src_dur * 0.85, src_dur * (pct / 100.0)))
        target_1x_sec = target_out_sec * eff_speed

        # 1. Index Atomic Shots + Story Comprehension (reuses cache!)
        shot_catalog = ShotIndexer.build_catalog(
            proxy_video_path=media["proxy_video"],
            duration_sec=media["duration_sec"],
            job_dir=job_dir,
            srt_path=media.get("srt_path") or "",
            max_quality_ai=max_quality_ai,
            force=force,
        )

        comp_engine = StoryComprehensionEngine(llm=self.llm)
        comprehension = comp_engine.analyze(
            job_dir=job_dir,
            video_duration_sec=media["duration_sec"],
            shot_catalog=shot_catalog,
            srt_path=media.get("srt_path") or "",
            source_title=str(media.get("title") or Path(src_video).stem),
            language=lang_short,
            force=force,
        )

        transcript_cues = parse_srt_cues(media["srt_path"]) if (media.get("srt_path") and Path(media["srt_path"]).is_file()) else []
        history = self._load_variant_history(job_dir)
        run_index = max((int(h.get("run_index") or 0) for h in history), default=0) + 1
        run_dir = job_dir / "runs" / f"doc_{run_index:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # 2. Plan 50/50 Ping-Pong Documentary timeline
        planner = DocumentaryPlanner(self.llm)
        doc_plan = planner.plan(
            comprehension=comprehension,
            shot_catalog=shot_catalog,
            transcript_cues=transcript_cues,
            total_src_dur=src_dur,
            target_duration_sec=target_1x_sec,
            target_language=lang_name,
            narration_ratio=narration_ratio,
            job_dir=run_dir,
            run_index=run_index,
        )
        blocks = doc_plan.get("blocks") or []
        if not blocks:
            raise RuntimeError("DocumentaryPlanner không tạo được block nào hợp lệ.")

        # 3. Resolve voice (CapCut or GPT-SoVITS custom trained voice)
        is_gsv = bool(
            ((str(voice_provider or "").strip().lower() == "gptsovits") or str(voice_id or "").startswith("gsv:"))
            and str(voice_id or "").strip().startswith("gsv:")
        )
        eff_voice = (voice_id or "").strip()
        if not is_gsv and not eff_voice:
            eff_voice = str(self.cfg.get("default_voice_id") or "").strip()
        if not is_gsv and (auto_voice_by_ai or not eff_voice):
            loc_voices = list_capcut_voices(locale=loc)
            if loc_voices:
                eff_voice = loc_voices[0]["id"]
        eff_provider = "gptsovits" if is_gsv else "capcut"
        eff_rate = float(voice_rate if voice_rate is not None else 1.0)
        gsv_url = str(self.cfg.get("gptsovits_api_url") or "").strip()

        logger.info("🎙️ [Phóng Sự 50/50] Đang tạo giọng dẫn (%s | %s) cho các đoạn bình luận...", eff_provider, eff_voice)
        ve = VoiceEngine(voice_id=eff_voice, provider=eff_provider, rate=eff_rate, gptsovits_url=gsv_url)

        narr_beats = [
            {"id": i, "narration": b["narration"]}
            for i, b in enumerate(blocks)
            if b["type"] == "narrator"
        ]
        narr_dir = run_dir / "narrator_audio"
        timed_narr_map: dict[int, tuple[str, float]] = {}
        if narr_beats:
            timed_narr = ve.synthesize_beats(narr_beats, narr_dir)
            for nb, tb in zip(narr_beats, timed_narr):
                timed_narr_map[nb["id"]] = (str(tb["audio_path"]), float(tb["voice_duration"]))

        # 4. Cut every block cleanly with Broadcast Audio Mastering (-16 LUFS) + Subtle -26dB Room-Tone Bed on B-Roll
        clips_dir = run_dir / "doc_clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        w_src, h_src = BeatLockedEditor._probe_video_dimensions(src_video)
        cw = w_src if w_src > 0 else 1920
        ch = h_src if h_src > 0 else 1080
        rng = random.Random(f"doc_spd_{run_index}_{len(blocks)}_{int(time.time())}")
        cnw = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        # Check once whether source video has an audio stream (protects silent sources from ffmpeg filter errors)
        probe_a = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_type", "-of", "default=noprint_wrappers=1:nokey=1",
                str(src_video),
            ],
            capture_output=True, text=True, timeout=10, creationflags=cnw,
        )
        src_has_audio = "audio" in (probe_a.stdout or "").lower()

        # Post-TTS 50/50 Duration Ratio Rebalance: if actual TTS total makes soundbites way too long/short,
        # gently scale soundbite target window (within 4.0s..12.5s) so real spoken ratio stays balanced!
        actual_narr_1x = sum(d for _, d in timed_narr_map.values())
        planned_sb_1x = sum(max(2.0, float(b["src_end"]) - float(b["src_start"])) for b in blocks if b["type"] == "soundbite")
        sb_scale = 1.0
        if actual_narr_1x > 5.0 and planned_sb_1x > 5.0:
            want_sb_1x = actual_narr_1x * ((1.0 - max(0.35, min(0.65, float(narration_ratio or 0.50)))) / max(0.35, float(narration_ratio or 0.50)))
            raw_ratio = want_sb_1x / planned_sb_1x
            if raw_ratio < 0.78 or raw_ratio > 1.25:
                sb_scale = max(0.72, min(1.30, raw_ratio))
                logger.info(
                    "⚖️ [Phóng Sự 50/50] Cân chỉnh thời lượng sau TTS: Narrator=%.1fs, Soundbite gốc=%.1fs → hệ số cân bằng=%.2fx",
                    actual_narr_1x,
                    planned_sb_1x,
                    sb_scale,
                )

        segment_manifest: list[dict[str, Any]] = []
        fallback_word_cues: list[dict[str, Any]] = []
        timeline_audio_parts: list[Path] = []
        cum_out_sec = 0.0

        for idx, b in enumerate(blocks):
            if b["type"] == "soundbite":
                s0 = float(b["src_start"])
                raw_d = max(2.0, float(b["src_end"]) - s0)
                is_hk = (b.get("role") == "hook_flash")
                scaled_d = max(4.0 if is_hk else 10.0, min(7.5 if is_hk else 20.0, raw_d * sb_scale))
                s1 = min(src_dur, s0 + scaled_d)
                dur = max(2.0, s1 - s0)
                out_clip = clips_dir / f"doc_{idx + 1:03d}_soundbite.mp4"
                fade_out_st = max(0.05, dur - 0.08)
                from review_engine.beat_locked_editor import _run_ffmpeg as _doc_run_ffmpeg
                from core import hardware_manager as _doc_hwm
                _doc_enc = str((_doc_hwm.get_hardware_profile() or {}).get("encoder") or "libx264").strip()
                if _doc_enc == "h264_nvenc":
                    _doc_vargs = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-r", "30", "-pix_fmt", "yuv420p"]
                elif _doc_enc == "h264_qsv":
                    _doc_vargs = ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "21", "-r", "30", "-pix_fmt", "yuv420p"]
                elif _doc_enc == "h264_amf":
                    _doc_vargs = ["-c:v", "h264_amf", "-quality", "balanced", "-r", "30", "-pix_fmt", "yuv420p"]
                else:
                    _doc_vargs = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "4", "-r", "30", "-pix_fmt", "yuv420p"]
                if src_has_audio:
                    sb_af = f"highpass=f=65,loudnorm=I=-16:TP=-1.5:LRA=11,afade=t=in:st=0:d=0.06,afade=t=out:st={fade_out_st:.3f}:d=0.08"
                    _doc_run_ffmpeg(
                        [
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-hwaccel", "auto", "-ss", f"{s0:.3f}", "-i", str(src_video), "-t", f"{dur:.3f}",
                            *_doc_vargs,
                            "-af", sb_af,
                            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
                            "-movflags", "+faststart", str(out_clip),
                        ],
                        label=f"doc_soundbite_{idx + 1}",
                    )
                else:
                    _doc_run_ffmpeg(
                        [
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-hwaccel", "auto", "-ss", f"{s0:.3f}", "-i", str(src_video), "-t", f"{dur:.3f}",
                            "-an", *_doc_vargs,
                            "-movflags", "+faststart", str(out_clip),
                        ],
                        label=f"doc_soundbite_{idx + 1}",
                    )
                # Per-clip random speed ±8% around user's config speed (e.g., 1.20x -> 1.10x..1.30x)
                clip_spd = round(max(0.75, min(2.0, eff_speed * rng.uniform(0.92, 1.08))), 3)
                real_d = probe_audio_duration(out_clip) or dur
                eff_d = real_d / clip_spd
                segment_manifest.append({
                    "kind": "soundbite",
                    "role": b.get("role", "soundbite"),
                    "video_path": str(out_clip),
                    "duration_sec": real_d,
                    "playback_speed": clip_spd,
                    "has_embedded_audio": bool(src_has_audio),
                    "text": str(b.get("transcript_text") or ""),
                })

                # Extract speed-adjusted WAV chunk for single-pass GPU Whisper word alignment
                tl_wav = clips_dir / f"tl_{idx + 1:03d}.wav"
                if src_has_audio:
                    at_f = f"atempo={clip_spd:.4f}," if abs(clip_spd - 1.0) > 0.01 else ""
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(out_clip), "-vn",
                            "-af", f"{at_f}aresample=16000",
                            "-ar", "16000", "-ac", "1", "-t", f"{eff_d:.4f}", str(tl_wav),
                        ],
                        check=True, timeout=60, creationflags=cnw,
                    )
                else:
                    subprocess.run(
                        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", f"{eff_d:.4f}", str(tl_wav)],
                        check=True, timeout=30, creationflags=cnw,
                    )
                timeline_audio_parts.append(tl_wav)

                matched_any = False
                for c in transcript_cues:
                    cs = float(c.get("start") or 0.0)
                    ce = float(c.get("end") or 0.0)
                    if ce > s0 + 0.1 and cs < s1 - 0.1:
                        ms = cum_out_sec + max(0.0, cs - s0) / clip_spd
                        me = cum_out_sec + min(dur, ce - s0) / clip_spd
                        if me > ms + 0.15 and str(c.get("text") or "").strip():
                            fallback_word_cues.append({"start": round(ms, 3), "end": round(me, 3), "text": str(c["text"]).strip()})
                            matched_any = True
                if not matched_any and b.get("transcript_text"):
                    fallback_word_cues.append({
                        "start": round(cum_out_sec + 0.1, 3),
                        "end": round(cum_out_sec + max(0.4, eff_d - 0.1), 3),
                        "text": str(b["transcript_text"]).strip(),
                    })
                cum_out_sec += eff_d
            else:
                a_info = timed_narr_map.get(idx)
                if not a_info:
                    continue
                a_path, a_dur = a_info
                broll_shots = b.get("broll_shots") or []
                if not broll_shots:
                    broll_shots = [{"start": 0.0, "end": min(src_dur, a_dur), "duration": min(src_dur, a_dur)}]

                # Play natural PySceneDetect scenes cleanly (up to max 20.0s per scene — NO artificial 3-6s chopping!)
                # Keep subtle -26dB low-passed ambient room-tone bed so transitions never drop into dead vacuum!
                sub_parts: list[Path] = []
                rem = a_dur
                s_idx = 0
                max_broll_iters = max(24, int(a_dur) + 6)
                while rem > 0.12 and s_idx < max_broll_iters:
                    sh = broll_shots[s_idx % len(broll_shots)]
                    sh_s = float(sh.get("start") or 0.0)
                    sh_d = max(1.0, float(sh.get("end") or (sh_s + 10.0)) - sh_s)
                    take = min(rem, min(20.0, sh_d))
                    # Absorb tiny <1.5s leftover into current natural scene if shot has headroom (still <= 20s)
                    if 0.12 < (rem - take) < 1.5 and sh_d >= rem and rem <= 20.0:
                        take = rem
                    part_p = clips_dir / f"doc_{idx + 1:03d}_broll_{s_idx + 1:02d}.mp4"
                    from review_engine.beat_locked_editor import _run_ffmpeg as _doc_run_ffmpeg2
                    from core import hardware_manager as _doc_hwm2
                    _doc_enc2 = str((_doc_hwm2.get_hardware_profile() or {}).get("encoder") or "libx264").strip()
                    if _doc_enc2 == "h264_nvenc":
                        _doc_vargs2 = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-r", "30", "-pix_fmt", "yuv420p"]
                    elif _doc_enc2 == "h264_qsv":
                        _doc_vargs2 = ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "21", "-r", "30", "-pix_fmt", "yuv420p"]
                    elif _doc_enc2 == "h264_amf":
                        _doc_vargs2 = ["-c:v", "h264_amf", "-quality", "balanced", "-r", "30", "-pix_fmt", "yuv420p"]
                    else:
                        _doc_vargs2 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "4", "-r", "30", "-pix_fmt", "yuv420p"]
                    if src_has_audio:
                        amb_fade_out = max(0.05, take - 0.08)
                        amb_af = f"highpass=f=80,lowpass=f=3200,volume=0.05,afade=t=in:st=0:d=0.06,afade=t=out:st={amb_fade_out:.3f}:d=0.08"
                        _doc_run_ffmpeg2(
                            [
                                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                                "-hwaccel", "auto", "-ss", f"{sh_s:.3f}", "-i", str(src_video), "-t", f"{take:.3f}",
                                *_doc_vargs2,
                                "-af", amb_af,
                                "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
                                str(part_p),
                            ],
                            label=f"doc_broll_{idx + 1}_{s_idx + 1}",
                        )
                    else:
                        _doc_run_ffmpeg2(
                            [
                                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                                "-hwaccel", "auto", "-ss", f"{sh_s:.3f}", "-i", str(src_video), "-t", f"{take:.3f}",
                                "-an", *_doc_vargs2,
                                str(part_p),
                            ],
                            label=f"doc_broll_{idx + 1}_{s_idx + 1}",
                        )
                    sub_parts.append(part_p)
                    rem -= take
                    s_idx += 1

                broll_mp4 = clips_dir / f"doc_{idx + 1:03d}_narrator_broll.mp4"
                if len(sub_parts) == 1:
                    shutil.copy2(sub_parts[0], broll_mp4)
                else:
                    lst = clips_dir / f"doc_{idx + 1:03d}_concat.txt"
                    lst.write_text("\n".join(f"file '{str(p.resolve()).replace(chr(39), chr(39)*2)}'" for p in sub_parts), encoding="utf-8")
                    subprocess.run(
                        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(broll_mp4)],
                        check=True, timeout=90, creationflags=cnw,
                    )

                narr_spd = round(max(0.75, min(2.0, eff_speed * rng.uniform(0.92, 1.08))), 3)
                eff_d = a_dur / narr_spd
                segment_manifest.append({
                    "kind": "narrator",
                    "role": "narrator",
                    "video_path": str(broll_mp4),
                    "audio_path": a_path,
                    "duration_sec": a_dur,
                    "playback_speed": narr_spd,
                    "has_embedded_audio": bool(src_has_audio),
                    "embedded_audio_volume": 1.0,
                    "narration": b["narration"],
                })

                # Speed-adjusted clean narrator WAV chunk for single-pass GPU Whisper word alignment
                tl_wav = clips_dir / f"tl_{idx + 1:03d}.wav"
                at_f = f"atempo={narr_spd:.4f}," if abs(narr_spd - 1.0) > 0.01 else ""
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(a_path), "-vn",
                        "-af", f"{at_f}aresample=16000",
                        "-ar", "16000", "-ac", "1", "-t", f"{eff_d:.4f}", str(tl_wav),
                    ],
                    check=True, timeout=60, creationflags=cnw,
                )
                timeline_audio_parts.append(tl_wav)

                fallback_word_cues.append({
                    "start": round(cum_out_sec + 0.05, 3),
                    "end": round(cum_out_sec + max(0.4, eff_d - 0.05), 3),
                    "text": b["narration"],
                })
                cum_out_sec += eff_d

        # 4B. Single-pass GPU Whisper Word-Level Alignment across the full Ping-Pong timeline (0 AI tokens!)
        word_cues = fallback_word_cues
        if timeline_audio_parts:
            try:
                tl_concat_txt = clips_dir / "tl_audio_concat.txt"
                tl_concat_txt.write_text(
                    "\n".join(f"file '{str(p.resolve()).replace(chr(39), chr(39)*2)}'" for p in timeline_audio_parts),
                    encoding="utf-8",
                )
                tl_master_wav = run_dir / "doc_timeline_speech_16k.wav"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-f", "concat", "-safe", "0", "-i", str(tl_concat_txt),
                        "-c:a", "pcm_s16le", str(tl_master_wav),
                    ],
                    check=True, timeout=90, creationflags=cnw,
                )
                logger.info("🎯 [Phóng Sự 50/50] Đang căn phụ đề khớp từng từ (GPU Whisper, 0 token AI)...")
                aligned = VoiceEngine.extract_word_aligned_cues(
                    tl_master_wav,
                    language=loc,
                    max_words_per_cue=7,
                    max_chars_per_cue=42,
                )
                if aligned:
                    word_cues = aligned
            except Exception as w_exc:
                logger.warning("⚠️ [Phóng Sự 50/50] Whisper word-align gặp lỗi (%s) — dùng phụ đề dự phòng.", w_exc)

        # 5. Generate Curiosity-Question Title & Hashtags + Part Markers + Export CapCut PC Draft
        hook_ctx = str(doc_plan.get("title_hint") or (blocks[0].get("transcript_text") if blocks else "") or "").strip()
        body_ctx = " → ".join(
            str(b.get("narration") or b.get("transcript_text") or "").strip()
            for b in blocks[:12]
            if str(b.get("narration") or b.get("transcript_text") or "").strip()
        )[:900]
        final_title = generate_clickbait_title(
            llm=self.llm,
            job_dir=run_dir,
            source_title=str(media.get("title") or Path(src_video).stem),
            hook_context=hook_ctx,
            body_context=body_ctx,
            target_language=lang_name,
            title_style="question_hook",
            custom_title_prompt=str(self.cfg.get("title_custom_prompt") or ""),
            prev_titles=[str(h.get("title") or "") for h in history if h.get("title")],
        )
        video_out_dir, output_mp4 = allocate_output_mp4_path(OUTPUT_DIR, final_title, run_index=run_index)
        cc_name = final_title if run_index <= 1 else f"{final_title} (v{run_index})"

        part_markers_d = []
        if int(split_parts or 0) >= 2:
            from review_engine.part_splitter import plan_capcut_part_markers

            part_markers_d = plan_capcut_part_markers(
                llm=self.llm,
                job_dir=run_dir,
                segment_manifest=segment_manifest,
                num_parts=int(split_parts),
                playback_speed=eff_speed,
                target_language=lang_name,
                word_cues=word_cues,
                video_title=final_title,
            )

        drafts_root = capcut_drafts_dir or str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir())
        draft_dir = export_to_capcut_draft(
            project_name=cc_name,
            drafts_root=drafts_root,
            canvas_width=cw,
            canvas_height=ch,
            fps=30,
            mode="multi_track",
            segment_manifest=segment_manifest,
            word_cues=word_cues,
            language=loc,
            playback_speed=eff_speed,
            audio_volume=float(final_volume_pct) / 100.0,
            frame_transform=eff_frame_transform,
            part_markers=part_markers_d,
        )
        capcut_draft_path = str(draft_dir)
        logger.info("✅ [Phóng Sự 50/50] Đã tạo dự án CapCut PC tại: %s", capcut_draft_path)

        self._append_variant_history(
            job_dir,
            run_index,
            {"chosen_angle": f"Documentary 50/50 ({pct:.0f}%)"},
            {"title": final_title, "beats": []},
        )
        copy_pack_d = save_publish_copy_pack(
            title=final_title,
            video_out_dir=video_out_dir,
            job_dir=run_dir,
            capcut_draft_path=capcut_draft_path,
            work_mode="review",
            target_language=lang_name,
        )

        return {
            "output_mp4": str(output_mp4) if Path(output_mp4).is_file() else "",
            "run_index": run_index,
            "title": copy_pack_d["title"],
            "hashtags": copy_pack_d["hashtags"],
            "tiktok_caption": copy_pack_d["tiktok_caption"],
            "caption_txt_path": copy_pack_d["caption_txt_path"],
            "angle": f"Phóng Sự 50/50 ({doc_plan['soundbite_count']} Gốc ↔ {doc_plan['narrator_count']} Dẫn)",
            "narrative_mode": "documentary_50_50",
            "form": form["name"],
            "voice_id": eff_voice,
            "country_locale": loc,
            "job_dir": str(run_dir),
            "capcut_draft_path": capcut_draft_path,
            "segment_manifest": segment_manifest,
        }
