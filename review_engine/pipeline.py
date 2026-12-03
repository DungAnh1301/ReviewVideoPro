"""End-to-End Automated Review Pipeline (Ingestion -> 3-Pass Brain -> Voice -> Beat-Locked Edit)."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any

import core  # ensures sys.path
from core.config_manager import DATA_DIR, OUTPUT_DIR, TEMP_DIR, atomic_write_json, load_config
from core.downloader_processor import DownloaderProcessor
from core.local_source_processor import LocalSourceProcessor
from core.voice_engine import VoiceEngine, list_capcut_voices, probe_audio_duration, rank_capcut_voices_for_ai
from review_engine.beat_locked_editor import BeatLockedEditor
from review_engine.capcut_draft_exporter import default_capcut_drafts_dir, export_to_capcut_draft
from review_engine.form_manager import load_form
from review_engine.llm_client import LLMClient
from review_engine.shot_indexer import ShotIndexer
from review_engine.story_comprehension_engine import StoryComprehensionEngine, parse_srt_cues
from review_engine.youtube_storyteller_ai import AdaptiveStorytellerAI

logger = logging.getLogger("ReviewPipeline")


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
    v_enc = str(hw.get("video_encoder") or "libx264").strip()

    with _PROXY_ENCODE_SEM:
        if os.path.isfile(out_proxy) and os.path.getsize(out_proxy) > 50_000:
            return True
        if v_enc == "h264_nvenc":
            cmd_gpu = [
                "ffmpeg", "-y", "-hwaccel", "auto", "-i", src_video,
                "-vf", "scale=-2:360",
                "-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "30",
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
        self.llm = LLMClient(backend=ai_backend or self.cfg.get("ai_backend", "agy"))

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
        hist.append({
            "run_index": run_index,
            "title": script.get("title") or "",
            "angle": editorial_plan.get("chosen_angle") or script.get("angle_summary") or "",
            "structure": editorial_plan.get("narrative_structure") or "",
            "opening": (beats[0].get("narration") if beats else "")[:140],
            "shot_ids": used_sids,
        })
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
        final_speed: float = 1.0,
        final_volume_pct: float = 100.0,
        frame_transform: dict[str, Any] | None = None,
        random_mirror: bool = False,
        on_media_ready: Any = None,
        fast_brain: bool = False,
        max_quality_ai: bool = False,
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

        eff_voice = voice_id
        if auto_voice_by_ai:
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

        eff_provider = "capcut" if (voice_provider or "capcut").lower() == "capcut" else voice_provider
        eff_rate = float(voice_rate if voice_rate is not None else v_cfg.get("rate", 1.05))

        logger.info("🗣️ [Bản #%d] Đang lắp giọng đọc CapCut (%s) theo từng Beat...", run_index, eff_voice)
        voice_engine = VoiceEngine(voice_id=eff_voice, provider=eff_provider, rate=eff_rate)
        timed_beats = voice_engine.synthesize_beats(script["beats"], run_dir / "beats_audio")
        atomic_write_json(run_dir / "script_beats_timed.json", timed_beats)

        title_slug = _slugify(script.get("title") or media["title"], 56)
        video_out_dir = OUTPUT_DIR / title_slug
        video_out_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{title_slug}_v{run_index}.mp4"
        output_mp4 = video_out_dir / out_name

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
            frame_transform=eff_frame_transform,
        )

        capcut_draft_path = ""
        if (output_mode or "").lower() == "capcut_draft":
            canvas = form.get("canvas") or {}
            drafts_root = capcut_drafts_dir or str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir())
            logger.info("🎯 Đang căn phụ đề khớp từng từ (GPU Whisper, 0 token AI)...")
            word_cues = VoiceEngine.extract_word_aligned_cues(
                render_info["output_mp4"],
                language=loc,
                model_size=str(self.cfg.get("whisper_model", "small")),
                device=str(self.cfg.get("whisper_device", "auto")),
            )
            if word_cues:
                atomic_write_json(run_dir / "word_captions.json", word_cues)
                logger.info("✅ Đã căn khớp từng từ: %d câu phụ đề chuẩn karaoke CapCut.", len(word_cues))
            logger.info("📦 Đang bắn dự án sang CapCut PC Draft (%s)...", capcut_export_style)
            draft_dir = export_to_capcut_draft(
                project_name=f"{script.get('title') or media['title']}_v{run_index}",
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
            )
            capcut_draft_path = str(draft_dir)
            logger.info("✅ Đã tạo dự án CapCut PC tại: %s", capcut_draft_path)

        return {
            **render_info,
            "run_index": run_index,
            "title": script.get("title"),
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
        final_speed: float = 1.0,
        final_volume_pct: float = 100.0,
        frame_transform: dict[str, Any] | None = None,
        random_mirror: bool = False,
        on_media_ready: Any = None,
        fast_brain: bool = False,
        max_quality_ai: bool = False,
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
                final_speed=final_speed,
                final_volume_pct=final_volume_pct,
                frame_transform=frame_transform,
                on_media_ready=on_media_ready,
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

        from concurrent.futures import ThreadPoolExecutor

        dl_workers = min(4, len(clean_sources))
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
        with ThreadPoolExecutor(max_workers=dl_workers) as pool:
            futs = [pool.submit(_download_one, idx, src) for idx, src in enumerate(clean_sources, start=1)]
            for fut in futs:
                i_res, item_res, err_res = fut.result()
                results_by_idx[i_res] = (item_res, err_res)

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
                final_speed=final_speed,
                final_volume_pct=final_volume_pct,
                frame_transform=eff_frame_transform,
                random_mirror=random_mirror,
                on_media_ready=on_media_ready,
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
        eff_voice = voice_id
        if auto_voice_by_ai:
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

        eff_rate = float(voice_rate if voice_rate is not None else v_cfg.get("rate", 1.0))
        logger.info("🗣️ [Tổng hợp %d video | Bản #%d] Đang lắp giọng CapCut (%s)...", len(clean_sources), run_index, eff_voice)
        voice_engine = VoiceEngine(voice_id=eff_voice, provider="capcut", rate=eff_rate)
        timed_beats = voice_engine.synthesize_beats(script["beats"], run_dir / "beats_audio")
        atomic_write_json(run_dir / "script_beats_timed.json", timed_beats)

        title_slug = _slugify(script.get("title") or f"Tong_Hop_{len(clean_sources)}_Video", 56)
        video_out_dir = OUTPUT_DIR / title_slug
        video_out_dir.mkdir(parents=True, exist_ok=True)
        output_mp4 = video_out_dir / f"{title_slug}_v{run_index}.mp4"

        prev_shots: list[str] = []
        for h in history[-2:]:
            prev_shots.extend(h.get("shot_ids") or [])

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
            frame_transform=eff_frame_transform,
        )

        capcut_draft_path = ""
        if (output_mode or "").lower() == "capcut_draft":
            canvas = form.get("canvas") or {}
            drafts_root = capcut_drafts_dir or str(self.cfg.get("capcut_drafts_dir") or default_capcut_drafts_dir())
            logger.info("🎯 Đang căn phụ đề khớp từng từ (GPU Whisper, 0 token AI)...")
            word_cues = VoiceEngine.extract_word_aligned_cues(
                render_info["output_mp4"],
                language=loc,
                model_size=str(self.cfg.get("whisper_model", "small")),
                device=str(self.cfg.get("whisper_device", "auto")),
            )
            if word_cues:
                atomic_write_json(run_dir / "word_captions.json", word_cues)
            logger.info("📦 Đang bắn dự án tổng hợp sang CapCut PC Draft...")
            draft_dir = export_to_capcut_draft(
                project_name=f"{script.get('title') or title_slug}_v{run_index}",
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
            )
            capcut_draft_path = str(draft_dir)
            logger.info("✅ Đã tạo dự án CapCut PC tại: %s", capcut_draft_path)

        return {
            **render_info,
            "run_index": run_index,
            "title": script.get("title"),
            "angle": script.get("angle_summary"),
            "narrative_mode": "non_linear",
            "form": form["name"],
            "voice_id": eff_voice,
            "country_locale": loc,
            "job_dir": str(run_dir),
            "capcut_draft_path": capcut_draft_path,
        }
