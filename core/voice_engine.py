"""Voice selection, per-beat TTS synthesis, Whisper CUDA transcription & exact SRT/ASS sync."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import core  # ensures sys.path includes core/ and vendor/capcut_tts/

logger = logging.getLogger("VoiceEngine")
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

ROOT_DIR = Path(__file__).resolve().parent.parent
CAPCUT_VOICE_JSON = ROOT_DIR / "vendor" / "capcut_tts" / "Voice.json"

POPULAR_EDGE_VOICES = [
    {"id": "vi-VN-NamMinhNeural", "name": "Nam Minh (VN - Nam trầm ấm)", "locale": "vi-VN", "gender": "Male", "provider": "edge"},
    {"id": "vi-VN-HoaiMyNeural", "name": "Hoài My (VN - Nữ tự nhiên)", "locale": "vi-VN", "gender": "Female", "provider": "edge"},
    {"id": "en-US-AndrewMultilingualNeural", "name": "Andrew Multilingual (US - Male)", "locale": "en-US", "gender": "Male", "provider": "edge"},
    {"id": "en-US-AvaMultilingualNeural", "name": "Ava Multilingual (US - Female)", "locale": "en-US", "gender": "Female", "provider": "edge"},
    {"id": "en-US-GuyNeural", "name": "Guy (US - Storytelling Male)", "locale": "en-US", "gender": "Male", "provider": "edge"},
    {"id": "en-US-JennyNeural", "name": "Jenny (US - Female)", "locale": "en-US", "gender": "Female", "provider": "edge"},
]


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )


def probe_audio_duration(audio_path: str | Path) -> float:
    """Measure exact audio duration in seconds via ffprobe."""
    p = str(audio_path)
    if not os.path.isfile(p):
        return 0.0
    try:
        res = _run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                p,
            ],
            check=False,
        )
        val = (res.stdout or "").strip()
        return float(val) if val else 0.0
    except Exception:
        return 0.0


def ensure_cuda_dlls() -> None:
    """Register nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL directories on Windows for faster-whisper."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    candidates: list[Path] = []
    for base in sys.path:
        if not base:
            continue
        sp = Path(base)
        for sub in (
            sp / "nvidia" / "cublas" / "bin",
            sp / "nvidia" / "cudnn" / "bin",
            sp / "nvidia" / "cuda_runtime" / "bin",
        ):
            if sub.is_dir():
                candidates.append(sub)
    for d in candidates:
        try:
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass


def sanitize_text_for_tts(text: str) -> str:
    """Clean markdown, stage directions, and symbols so TTS reads naturally."""
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"\[[^\]]*\]", " ", s)  # remove [SFX], [pause], etc.
    s = re.sub(r"\*+([^*]+)\*+", r"\1", s)
    s = s.replace("“", '"').replace("”", '"').replace("—", ", ").replace("–", ", ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def list_capcut_voices(search: str = "", locale: str = "") -> list[dict[str, Any]]:
    """Load available CapCut TTS voices from vendor/capcut_tts/Voice.json (with exact lang/locale filter)."""
    voices: list[dict[str, Any]] = []
    if not CAPCUT_VOICE_JSON.is_file():
        return voices
    try:
        raw = json.loads(CAPCUT_VOICE_JSON.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("voices", []) if isinstance(raw, dict) else []
        q = (search or "").strip().lower()
        loc_filter = (locale or "").strip().lower()
        for item in items:
            if not isinstance(item, dict):
                continue
            vid = str(item.get("voice_type") or item.get("speaker") or item.get("id") or "").strip()
            name = str(item.get("display_name") or item.get("name") or vid).strip()
            lang_full = str(item.get("lang") or item.get("locale") or item.get("language") or "").strip()
            lan_short = str(item.get("lan") or (lang_full.split("-")[0] if lang_full else "")).strip()
            gender = str(item.get("gender") or "").strip()
            if not vid:
                continue
            if loc_filter and loc_filter not in (lang_full.lower(), lan_short.lower()):
                continue
            blob = f"{vid} {name} {lang_full} {lan_short} {gender}".lower()
            if q and q not in blob:
                continue
            voices.append({
                "id": vid,
                "name": name,
                "locale": lang_full,
                "lan": lan_short,
                "gender": gender,
                "provider": "capcut",
            })
    except Exception as exc:
        logger.warning("Không đọc được Voice.json của CapCut: %s", exc)
    return voices


_NOVELTY_VOICE_KEYWORDS = (
    "robot", "demon", "vibrato", "bluetooth", "méo", "oogie",
    "chipmunk", "monster", "ghost", "squeak", "alien",
)


def rank_capcut_voices_for_ai(locale: str = "en-US") -> list[dict[str, Any]]:
    """Universal multi-market voice filter & ranker for ALL countries in Voice.json.

    Automatically filters out novelty/gimmick voices and ranks next-gen studio CapCut voices
    (bigtts / DiT / ICL / Neural) first for any market (US, JP, DE, FR, ES, BR, TH, ID, CN, VN...).
    """
    raw = list_capcut_voices(locale=locale)
    if not raw:
        return []

    scored: list[tuple[int, dict[str, Any]]] = []
    for v in raw:
        vid = v["id"].lower()
        name = v["name"].lower()
        blob = f"{vid} {name}"
        if any(bad in blob for bad in _NOVELTY_VOICE_KEYWORDS):
            continue
        if any(k in vid for k in ("bigtts", "dit_", "icl_")):
            tier, score = "studio_pro", 3
        elif "neural" in vid:
            tier, score = "neural", 2
        else:
            tier, score = "standard", 1
        item = dict(v)
        item["tier"] = tier
        scored.append((score, item))

    if not scored:
        return raw
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored]


def list_edge_voices(search: str = "", online: bool = False) -> list[dict[str, Any]]:
    """List Edge-TTS voices (fast curated list by default, or full online list)."""
    q = (search or "").strip().lower()
    if online:
        try:
            import edge_tts

            async def _fetch():
                return await edge_tts.list_voices()

            raw = asyncio.run(_fetch())
            out = []
            for v in raw:
                vid = v.get("ShortName", "")
                locale = v.get("Locale", "")
                gender = v.get("Gender", "")
                friendly = v.get("FriendlyName", vid)
                blob = f"{vid} {locale} {gender} {friendly}".lower()
                if q and q not in blob:
                    continue
                out.append({
                    "id": vid,
                    "name": friendly,
                    "locale": locale,
                    "gender": gender,
                    "provider": "edge",
                })
            return out
        except Exception as exc:
            logger.warning("Không lấy được danh sách Edge-TTS online (%s), dùng danh sách mặc định.", exc)

    out = []
    for v in POPULAR_EDGE_VOICES:
        blob = f"{v['id']} {v['name']} {v['locale']} {v['gender']}".lower()
        if not q or q in blob:
            out.append(dict(v))
    return out


def list_all_voices(provider: str = "all", search: str = "", online_edge: bool = False) -> list[dict[str, Any]]:
    p = (provider or "all").strip().lower()
    res: list[dict[str, Any]] = []
    if p in ("all", "edge"):
        res.extend(list_edge_voices(search=search, online=online_edge))
    if p in ("all", "capcut"):
        res.extend(list_capcut_voices(search=search))
    return res


def detect_provider_for_voice(voice_id: str, explicit_provider: str = "") -> str:
    if explicit_provider and explicit_provider.lower() in ("edge", "capcut", "gptsovits"):
        return explicit_provider.lower()
    vid = (voice_id or "").strip()
    if vid.startswith("gsv:"):
        return "gptsovits"
    if "Neural" in vid or re.match(r"^[a-z]{2}-[A-Z]{2}-", vid):
        return "edge"
    if any(k in vid for k in ("_streaming", "_vivn", "_bigtts", "multi_", "vi_female", "vi_male")) or vid.startswith("BV"):
        return "capcut"
    return "edge"


class VoiceEngine:
    """Synthesizes per-beat narration audio and provides Whisper fallback transcription."""

    def __init__(
        self,
        voice_id: str = "vi-VN-NamMinhNeural",
        provider: str = "",
        rate: float = 1.0,
        gptsovits_url: str = "",
    ):
        self.voice_id = voice_id or "vi-VN-NamMinhNeural"
        self.provider = detect_provider_for_voice(self.voice_id, provider)
        self.rate = max(0.6, min(1.8, float(rate or 1.0)))
        self.gptsovits_url = (gptsovits_url or "").strip()

    def _synthesize_gptsovits(self, text: str, out_wav: Path, beat_label: str = "") -> None:
        from core.gptsovits_voices import DEFAULT_GPTSOVITS_URL, synthesize_with_gptsovits

        synthesize_with_gptsovits(
            voice_id=self.voice_id,
            text=text,
            out_audio_path=out_wav,
            api_url=self.gptsovits_url or DEFAULT_GPTSOVITS_URL,
            speed=self.rate,
            beat_label=beat_label,
        )

    def _synthesize_edge(self, text: str, out_mp3: Path) -> None:
        import edge_tts

        pct = int(round((self.rate - 1.0) * 100))
        rate_str = f"+{pct}%" if pct >= 0 else f"{pct}%"

        async def _gen():
            comm = edge_tts.Communicate(text=text, voice=self.voice_id, rate=rate_str)
            await comm.save(str(out_mp3))

        asyncio.run(_gen())

    def _synthesize_capcut(self, text: str, out_mp3: Path, beat_label: str = "") -> None:
        """Battle-tested CapCut TTS flow with auto-reconnect, DNS/network backoff & fresh session rotation."""
        import time
        import requests
        from capcut_tts_api import CapCutClient

        tag = f" {beat_label}" if beat_label else ""
        max_attempts = 8
        backoff_schedule = [3.0, 5.0, 8.0, 12.0, 15.0, 20.0, 25.0]
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            from core import cancel_manager
            cancel_manager.check_cancelled()
            # Create a fresh client/session on each attempt to clear stale sockets & DNS cache
            client = CapCutClient()
            try:
                # Call without custom rate (matches original tool; avoids server errors on US/bigtts voices)
                create_res = client.create_tts_task(texts=text, voice=self.voice_id)
                tasks = (create_res.get("data") or {}).get("tasks") or []
                if not tasks or not tasks[0].get("id"):
                    err_code = create_res.get("ret") or create_res.get("code") or ""
                    err_msg = create_res.get("errmsg") or create_res.get("message") or str(create_res)[:160]
                    raise RuntimeError(f"Server CapCut không tạo task (code={err_code}): {err_msg}")

                task_id = tasks[0]["id"]
                token = tasks[0]["token"]

                speech_url = ""
                poll_start = time.monotonic()
                warned_slow = False
                for _poll in range(36):
                    time.sleep(1.25)
                    try:
                        q_res = client.query_tts_task(task_id=task_id, token=token)
                    except Exception as q_exc:
                        logger.warning("⚠️ [CapCut TTS]%s Lỗi query (lần %d/%d): %s", tag, attempt, max_attempts, str(q_exc)[:120])
                        time.sleep(2.0)
                        continue
                    q_tasks = (q_res.get("data") or {}).get("tasks") or []
                    if not q_tasks:
                        continue
                    qt = q_tasks[0]
                    st = str(qt.get("status") or "").lower()
                    if st in ("succeed", "success"):
                        payload_raw = qt.get("payload") or ""
                        if payload_raw:
                            try:
                                payload = json.loads(payload_raw) if isinstance(payload_raw, str) else payload_raw
                                subs = payload.get("audio_subtitles") or []
                                if subs and isinstance(subs[0], dict):
                                    speech_url = str(subs[0].get("speech_url") or subs[0].get("audio_url") or "")
                            except Exception:
                                pass
                        if not speech_url:
                            speech_url = str(q_res.get("speech_url") or "")
                        break
                    if st in ("failed", "error"):
                        raise RuntimeError(f"Server báo failed: {qt.get('err_msg') or st}")

                if speech_url:
                    # Dedicated 4-attempt download retry with fresh connection
                    dl_err: Exception | None = None
                    for _dl in range(1, 5):
                        try:
                            r = requests.get(speech_url, timeout=(10, 30))
                            if r.status_code == 200 and len(r.content) > 1000:
                                out_mp3.write_bytes(r.content)
                                return
                            dl_err = RuntimeError(f"HTTP {r.status_code}, size={len(r.content)}")
                        except Exception as exc_dl:
                            dl_err = exc_dl
                        time.sleep(2.0 * _dl)
                    raise RuntimeError(f"Tải file audio từ CDN CapCut thất bại: {dl_err}")

                raise RuntimeError(f"Hết thời gian chờ server CapCut trả audio (~45s) cho voice '{self.voice_id}'.")

            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                is_net = any(
                    k in err_str.lower()
                    for k in ("nameresolution", "getaddrinfo", "connection", "timeout", "timed out", "ssl", "max retries", "reset")
                )
                if attempt < max_attempts:
                    wait_sec = backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)]
                    kind = "lỗi mạng/DNS" if is_net else "lỗi server"
                    logger.warning(
                        "🔄 [CapCut TTS]%s Gặp %s (lần %d/%d) → Tự xoay vòng chạy lại sau %.0fs... (%s)",
                        tag,
                        kind,
                        attempt,
                        max_attempts,
                        wait_sec,
                        err_str[:160],
                    )
                    time.sleep(wait_sec)
                else:
                    logger.error(
                        "❌ [CapCut TTS]%s Thất bại sau %d/%d vòng thử: %s",
                        tag,
                        attempt,
                        max_attempts,
                        err_str[:220],
                    )
            finally:
                try:
                    if getattr(client, "session", None):
                        client.session.close()
                except Exception:
                    pass

        raise last_err or RuntimeError(f"CapCut TTS thất bại sau {max_attempts} lần thử ({self.voice_id}).")

    def synthesize_text(self, text: str, out_wav: str | Path, beat_label: str = "") -> float:
        """Synthesize a single beat text to 48kHz stereo WAV and return exact duration in seconds."""
        cleaned = sanitize_text_for_tts(text)
        out_path = Path(out_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cleaned:
            # Generate 0.3s silence if empty
            _run([
                "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                "-t", "0.3", str(out_path),
            ])
            return 0.3

        raw_media = out_path.with_suffix(".raw.wav" if self.provider == "gptsovits" else ".raw.mp3")
        try:
            if self.provider == "gptsovits":
                self._synthesize_gptsovits(cleaned, raw_media, beat_label=beat_label)
            elif self.provider == "capcut":
                self._synthesize_capcut(cleaned, raw_media, beat_label=beat_label)
            else:
                self._synthesize_edge(cleaned, raw_media)

            # Trim BOTH leading and trailing dead silence tightly for snappy YouTube pacing
            af_parts = [
                "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-40dB",
                "areverse",
                "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-40dB",
                "areverse",
            ]
            if self.provider == "capcut" and abs(self.rate - 1.0) > 0.02:
                af_parts.append(f"atempo={max(0.5, min(2.0, self.rate)):.3f}")
            af_parts.append("apad=pad_dur=0.04")
            _run([
                "ffmpeg", "-y", "-i", str(raw_media),
                "-af", ",".join(af_parts),
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(out_path),
            ])
        finally:
            if raw_media.is_file():
                try:
                    raw_media.unlink()
                except OSError:
                    pass

        dur = probe_audio_duration(out_path)
        if dur <= 0.05:
            raise RuntimeError(f"Audio sinh ra bị rỗng/lỗi: {out_path}")
        return dur

    def synthesize_beats(self, beats: list[dict[str, Any]], beats_dir: str | Path) -> list[dict[str, Any]]:
        """Render TTS for every beat with live progress & automatic multi-round retry sweep."""
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor, as_completed

        out_dir = Path(beats_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        total = len(beats)
        done_lock = threading.Lock()
        done_count = 0

        def _synth_one(idx: int, beat: dict[str, Any]) -> tuple[int, str, float]:
            nonlocal done_count
            narration = str(beat.get("narration") or "").strip()
            wav_path = out_dir / f"beat_{idx:03d}.wav"
            meta_path = out_dir / f"beat_{idx:03d}.txt"
            sig = f"{self.provider}|{self.voice_id}|{self.rate}|{narration}"
            cached_ok = (
                wav_path.is_file()
                and meta_path.is_file()
                and meta_path.read_text(encoding="utf-8") == sig
                and probe_audio_duration(wav_path) > 0.1
            )
            if cached_ok:
                dur = probe_audio_duration(wav_path)
            else:
                dur = self.synthesize_text(narration, wav_path, beat_label=f"Beat {idx}/{total}")
                meta_path.write_text(sig, encoding="utf-8")

            with done_lock:
                done_count += 1
            return idx, str(wav_path), dur

        indexed = list(enumerate(beats, start=1))
        dur_map: dict[int, tuple[str, float]] = {}
        failed_items: list[tuple[int, dict[str, Any], Exception]] = []

        # Round 1: Parallel synthesis (1 worker for local GPU GPT-SoVITS, 2 for CapCut QPS safety, 3 for Edge)
        workers = 1 if self.provider == "gptsovits" else (2 if self.provider == "capcut" else 3)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {pool.submit(_synth_one, idx, beat): (idx, beat) for idx, beat in indexed}
            for fut in as_completed(fut_map):
                idx, beat = fut_map[fut]
                try:
                    r_idx, wpath, dur = fut.result()
                    dur_map[r_idx] = (wpath, dur)
                except Exception as exc:
                    failed_items.append((idx, beat, exc))
                    logger.warning("⚠️ [TTS] Beat #%d/%d tạm lỗi ở vòng 1, đưa vào hàng chờ xoay lại: %s", idx, total, str(exc)[:140])

        # Round 2 & 3: Dedicated sequential retry sweep for any beats that failed due to transient network/DNS drops
        for sweep in (2, 3):
            if not failed_items:
                break
            logger.warning(
                "🔄 [TTS] Vòng xoay cứu lỗi #%d: Đang chạy lại %d Beat bị ngắt mạng (chờ 6s ổn định đường truyền)...",
                sweep,
                len(failed_items),
            )
            time.sleep(6.0)
            still_failed: list[tuple[int, dict[str, Any], Exception]] = []
            for idx, beat, _prev_err in failed_items:
                try:
                    r_idx, wpath, dur = _synth_one(idx, beat)
                    dur_map[r_idx] = (wpath, dur)
                except Exception as exc:
                    still_failed.append((idx, beat, exc))
            failed_items = still_failed

        if failed_items:
            first_idx, _, first_err = failed_items[0]
            raise RuntimeError(
                f"TTS thất bại ở {len(failed_items)}/{total} Beat (ví dụ Beat #{first_idx}) sau 3 vòng xoay tự động: {first_err}"
            )
        cursor = 0.0
        enriched: list[dict[str, Any]] = []

        for idx, beat in indexed:
            item = dict(beat)
            wav_path_str, dur = dur_map[idx]
            item["beat_index"] = idx
            item["audio_path"] = wav_path_str
            item["audio_duration_sec"] = round(dur, 3)
            item["timeline_start"] = round(cursor, 3)
            item["timeline_end"] = round(cursor + dur, 3)
            cursor += dur

            # Account for optional original dialogue insert right after this beat
            insert = item.get("original_insert") or {}
            if isinstance(insert, dict) and insert.get("enabled"):
                i_start = float(insert.get("start") or 0.0)
                i_end = float(insert.get("end") or 0.0)
                i_dur = max(0.0, min(6.0, i_end - i_start))
                if i_dur >= 1.2:
                    item["insert_timeline_start"] = round(cursor, 3)
                    item["insert_timeline_end"] = round(cursor + i_dur, 3)
                    item["insert_duration_sec"] = round(i_dur, 3)
                    cursor += i_dur
                else:
                    item["original_insert"] = {"enabled": False}

            enriched.append(item)

        return enriched

    @staticmethod
    def transcribe_audio_to_srt(
        audio_or_video_path: str | Path,
        out_srt_path: str | Path,
        model_size: str = "small",
        device: str = "auto",
    ) -> str:
        """Transcribe media to SRT using faster-whisper with CUDA DLL fix and CPU fallback."""
        ensure_cuda_dlls()
        from faster_whisper import WhisperModel

        src = str(audio_or_video_path)
        out_srt = Path(out_srt_path)
        out_srt.parent.mkdir(parents=True, exist_ok=True)

        # Pre-check that the input actually has an audio stream (prevents PyAV 'tuple index out of range' on video-only files)
        try:
            chk = _run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "a:0",
                    "-show_entries", "stream=codec_type", "-of", "default=noprint_wrappers=1:nokey=1",
                    src,
                ],
                check=False,
            )
            if not (chk.stdout or "").strip():
                logger.warning("⚠️ Video không có track âm thanh (%s) → Bỏ qua Whisper, chuyển chế độ video không lời.", Path(src).name)
                out_srt.write_text("", encoding="utf-8")
                return str(out_srt)
        except Exception:
            pass

        dev = device
        compute = "float16"
        if dev == "auto":
            try:
                model = WhisperModel(model_size, device="cuda", compute_type="float16")
            except Exception:
                logger.info("Whisper CUDA không khả dụng, chuyển sang CPU int8.")
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
        else:
            compute = "float16" if dev == "cuda" else "int8"
            model = WhisperModel(model_size, device=dev, compute_type=compute)

        try:
            segments, _info = model.transcribe(src, vad_filter=True)
            lines: list[str] = []
            for idx, seg in enumerate(segments, start=1):
                text = (seg.text or "").strip()
                if not text:
                    continue
                lines.append(f"{idx}\n{_fmt_srt_time(seg.start)} --> {_fmt_srt_time(seg.end)}\n{text}\n")
        except Exception as exc:
            logger.warning("⚠️ Whisper không bóc được lời thoại (%s) → Chuyển sang chế độ đọc hình thuần.", exc)
            lines = []
        out_srt.write_text("\n".join(lines), encoding="utf-8")
        return str(out_srt)

    @staticmethod
    def extract_word_aligned_cues(
        audio_or_video_path: str | Path,
        language: str = "",
        model_size: str = "small",
        device: str = "auto",
        max_words_per_cue: int = 7,
        max_chars_per_cue: int = 42,
        vad_parameters: dict[str, Any] | None = None,
        max_no_speech_prob: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run local GPU faster-whisper (word_timestamps=True, 0 AI tokens) for exact word-synced CapCut captions."""
        ensure_cuda_dlls()
        from faster_whisper import WhisperModel

        src = str(audio_or_video_path)
        if not os.path.isfile(src):
            return []

        dev = device
        if dev == "auto":
            try:
                model = WhisperModel(model_size, device="cuda", compute_type="float16")
            except Exception:
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
        else:
            model = WhisperModel(model_size, device=dev, compute_type=("float16" if dev == "cuda" else "int8"))

        lang_arg = (language or "").strip().split("-")[0].lower() or None
        raw_words: list[dict[str, Any]] = []
        try:
            transcribe_kwargs: dict[str, Any] = {
                "language": lang_arg,
                "vad_filter": True,
                "word_timestamps": True,
            }
            if vad_parameters:
                transcribe_kwargs["vad_parameters"] = dict(vad_parameters)
            segments, _info = model.transcribe(src, **transcribe_kwargs)
            for seg in segments:
                if max_no_speech_prob is not None:
                    nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                    c_ratio = float(getattr(seg, "compression_ratio", 1.0) or 1.0)
                    if nsp > max_no_speech_prob or c_ratio > 2.4:
                        continue
                for w in getattr(seg, "words", None) or []:
                    wt = (getattr(w, "word", "") or "").strip()
                    if not wt:
                        continue
                    ws = max(0.0, float(getattr(w, "start", 0.0) or 0.0))
                    we = max(ws + 0.04, float(getattr(w, "end", ws + 0.08) or ws + 0.08))
                    raw_words.append({"start": ws, "end": we, "text": wt})
        except Exception as exc:
            logger.warning("⚠️ Whisper word-alignment gặp lỗi (%s) → dùng timing phụ đề mặc định.", exc)
            return []

        if not raw_words:
            return []

        # Group words into clean, punchy CapCut caption cues with exact real per-word millisecond timings
        cues: list[dict[str, Any]] = []
        buf: list[dict[str, Any]] = []

        def _flush() -> None:
            if not buf:
                return
            c_start = buf[0]["start"]
            c_end = max(c_start + 0.2, buf[-1]["end"])
            full_text = " ".join(x["text"] for x in buf)
            w_starts: list[int] = []
            w_ends: list[int] = []
            w_texts: list[str] = []
            frag_words: list[dict[str, Any]] = []
            for i, w in enumerate(buf):
                rs = max(0, int(round((w["start"] - c_start) * 1000)))
                re_ = max(rs + 30, int(round((w["end"] - c_start) * 1000)))
                w_starts.append(rs)
                w_ends.append(re_)
                w_texts.append(w["text"])
                frag_words.append({"start_time": rs, "end_time": re_, "text": w["text"]})
                if i < len(buf) - 1:
                    w_starts.append(re_)
                    w_ends.append(re_)
                    w_texts.append(" ")
                    frag_words.append({"start_time": re_, "end_time": re_, "text": " "})
            cues.append({
                "start": round(c_start, 3),
                "end": round(c_end, 3),
                "text": full_text,
                "words": {"start_time": w_starts, "end_time": w_ends, "text": w_texts},
                "frag_words": frag_words,
            })
            buf.clear()

        for w in raw_words:
            if buf:
                gap = w["start"] - buf[-1]["end"]
                cur_chars = sum(len(x["text"]) + 1 for x in buf)
                prev_end_punct = buf[-1]["text"][-1:] in (".", "!", "?", "。", "！", "？")
                if gap >= 0.35 or prev_end_punct or len(buf) >= max_words_per_cue or (cur_chars + len(w["text"])) > max_chars_per_cue:
                    _flush()
            buf.append(w)
        _flush()
        return cues


def _fmt_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    h = ms_total // 3600000
    m = (ms_total % 3600000) // 60000
    s = (ms_total % 60000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_beats_srt(beats: list[dict[str, Any]], out_srt_path: str | Path, max_chars: int = 58) -> str:
    """Generate clean, accurately timed SRT directly from rendered beat durations."""
    cues: list[str] = []
    idx = 1
    for b in beats:
        text = sanitize_text_for_tts(str(b.get("narration") or ""))
        if not text:
            continue
        t0 = float(b.get("timeline_start") or 0.0)
        t1 = float(b.get("timeline_end") or t0 + 0.5)
        dur = max(0.2, t1 - t0)

        # Split beat text into readable subtitle chunks proportionally by character count
        sentences = [s.strip() for s in re.split(r"(?<=[.!?;,])\s+", text) if s.strip()]
        chunks: list[str] = []
        buf = ""
        for s in sentences:
            if not buf:
                buf = s
            elif len(buf) + 1 + len(s) <= max_chars:
                buf = f"{buf} {s}"
            else:
                chunks.append(buf)
                buf = s
        if buf:
            chunks.append(buf)

        # Further split any oversized chunk by word boundary
        final_chunks: list[str] = []
        for c in chunks:
            if len(c) <= max_chars * 1.4:
                final_chunks.append(c)
            else:
                words = c.split()
                cur = ""
                for w in words:
                    if not cur:
                        cur = w
                    elif len(cur) + 1 + len(w) <= max_chars:
                        cur = f"{cur} {w}"
                    else:
                        final_chunks.append(cur)
                        cur = w
                if cur:
                    final_chunks.append(cur)

        total_chars = max(1, sum(len(c) for c in final_chunks))
        cur_t = t0
        for c in final_chunks:
            share = dur * (len(c) / total_chars)
            end_t = min(t1, cur_t + max(0.25, share))
            cues.append(f"{idx}\n{_fmt_srt_time(cur_t)} --> {_fmt_srt_time(end_t)}\n{c}\n")
            idx += 1
            cur_t = end_t

    out = Path(out_srt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(cues), encoding="utf-8")
    return str(out)
