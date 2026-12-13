"""Automated 1-Click GPT-SoVITS Voice Trainer & Local API Server Manager.

Turns a single audio/video file (or YouTube URL) into a ready-to-use ReviewVideo Pro
GPT-SoVITS Voice Pack + shareable Google Drive `.zip` in 6 automatic steps:
  1. Extract/download clean 32 kHz mono WAV audio.
  2. Slice into 3–10 s speech segments via ffmpeg silencedetect.
  3. Transcribe every slice with local GPU Faster-Whisper → build `.list` dataset
     AND automatically pick the cleanest 5–8 s clip as `ref.wav` + `prompt_text`.
  4. Run GPT-SoVITS dataset formatting (1-get-text, 2-get-hubert-wav32k, 3-get-semantic).
  5. Run GPT-SoVITS fine-tuning (SoVITS s2_train + GPT s1_train) on local RTX GPU.
  6. Package `.ckpt` + `.pth` + `ref.wav` + `voice.json` directly into
     `data/gptsovits_voices/<voice_id>/` AND export `<voice_id>.zip` for Google Drive.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from core.gptsovits_voices import (
    DEFAULT_GPTSOVITS_URL,
    VOICES_ROOT,
    _slugify_voice_id,
    normalize_gptsovits_url,
    save_gptsovits_voice_pack,
    test_gptsovits_connection,
)

logger = logging.getLogger("GPTSoVITSTrainer")

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_SERVER_PROC: subprocess.Popen | None = None


def find_gptsovits_python(gptsovits_dir: str | Path) -> Path | None:
    """Locate the bundled Python interpreter inside a GPT-SoVITS Windows release folder."""
    root = Path(gptsovits_dir)
    if not root.is_dir():
        return None
    for cand in (
        root / "runtime" / "python.exe",
        root / "venv" / "Scripts" / "python.exe",
        root / ".venv" / "Scripts" / "python.exe",
        root / "python" / "python.exe",
    ):
        if cand.is_file():
            return cand
    sys_py = shutil.which("python")
    return Path(sys_py) if sys_py else None


def is_valid_gptsovits_dir(gptsovits_dir: str | Path) -> tuple[bool, str]:
    root = Path(gptsovits_dir) if gptsovits_dir else Path("")
    if not str(gptsovits_dir).strip() or not root.is_dir():
        return False, "Chưa chọn thư mục GPT-SoVITS hợp lệ."
    if not (root / "api_v2.py").is_file():
        return False, f"Không thấy file api_v2.py trong {root} — hãy chọn đúng thư mục giải nén GPT-SoVITS."
    py = find_gptsovits_python(root)
    if not py:
        return False, "Không tìm thấy runtime/python.exe bên trong thư mục GPT-SoVITS."
    return True, f"Hợp lệ ({py.name})"


def start_local_gptsovits_server(
    gptsovits_dir: str | Path,
    api_url: str = DEFAULT_GPTSOVITS_URL,
    wait_sec: float = 25.0,
) -> tuple[bool, str]:
    """Start `api_v2.py` in the background if not already running and wait until ready."""
    global _SERVER_PROC
    ok, msg = test_gptsovits_connection(api_url)
    if ok:
        return True, msg

    valid, vmsg = is_valid_gptsovits_dir(gptsovits_dir)
    if not valid:
        return False, vmsg

    root = Path(gptsovits_dir)
    py = find_gptsovits_python(root)
    assert py is not None

    # Extract port from api_url (default 9880)
    m_port = re.search(r":(\d{2,5})(?:/|$)", normalize_gptsovits_url(api_url))
    port = m_port.group(1) if m_port else "9880"

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    log_path = root / "reviewvideo_api_v2.log"
    log_f = open(log_path, "w", encoding="utf-8", errors="ignore")
    try:
        _SERVER_PROC = subprocess.Popen(
            [str(py), "api_v2.py", "-a", "0.0.0.0", "-p", str(port)],
            cwd=str(root),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception as exc:
        log_f.close()
        return False, f"Không khởi chạy được api_v2.py: {exc}"

    deadline = time.monotonic() + max(5.0, float(wait_sec))
    while time.monotonic() < deadline:
        if _SERVER_PROC.poll() is not None:
            log_f.close()
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-400:]
            except Exception:
                pass
            return False, f"api_v2.py tự tắt sớm (exit={_SERVER_PROC.returncode}). Log:\n{tail}"
        ok, msg = test_gptsovits_connection(api_url)
        if ok:
            return True, f"Đã tự bật GPT-SoVITS Server tại {normalize_gptsovits_url(api_url)}"
        time.sleep(1.0)

    return False, f"Đợi {int(wait_sec)}s nhưng GPT-SoVITS Server chưa mở cổng {port} (xem log: {log_path})."


def stop_local_gptsovits_server() -> bool:
    global _SERVER_PROC
    if _SERVER_PROC is not None and _SERVER_PROC.poll() is None:
        try:
            _SERVER_PROC.terminate()
            _SERVER_PROC.wait(timeout=5)
        except Exception:
            try:
                _SERVER_PROC.kill()
            except Exception:
                pass
        _SERVER_PROC = None
        return True
    _SERVER_PROC = None
    return False


def transcribe_reference_audio(audio_path: str | Path, language: str = "en") -> str:
    """Auto-transcribe a short 3–10s `ref.wav` using local Faster-Whisper (no manual typing!)."""
    p = Path(audio_path)
    if not p.is_file():
        return ""
    try:
        from core.voice_engine import ensure_cuda_dlls
        from faster_whisper import WhisperModel

        ensure_cuda_dlls()
        try:
            model = WhisperModel("small", device="cuda", compute_type="float16")
        except Exception:
            model = WhisperModel("small", device="cpu", compute_type="int8")
        lang_code = (language or "en").split("-")[0].lower()
        segs, _ = model.transcribe(str(p), language=lang_code, vad_filter=True)
        txt = " ".join((s.text or "").strip() for s in segs).strip()
        return re.sub(r"\s+", " ", txt)
    except Exception as exc:
        logger.warning("Không tự nhận diện được câu mẫu ref.wav (%s)", exc)
        return ""


def _slice_audio_ffmpeg(raw_wav: Path, out_dir: Path, min_sec: float = 3.0, max_sec: float = 9.5) -> list[Path]:
    """Slice a clean 32kHz mono WAV into 3–9.5s utterances using ffmpeg silencedetect."""
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(raw_wav),
        ],
        capture_output=True, text=True, timeout=15, creationflags=CREATE_NO_WINDOW,
    )
    total_dur = float((probe.stdout or "0").strip().splitlines()[0] or 0.0)
    if total_dur < 3.0:
        raise RuntimeError(f"File âm thanh mẫu quá ngắn ({total_dur:.1f}s) — cần ít nhất 30s–3 phút giọng sạch.")

    det = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-i", str(raw_wav),
            "-af", "silencedetect=noise=-34dB:d=0.35",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="ignore",
        timeout=120, creationflags=CREATE_NO_WINDOW,
    )
    sil_mids: list[float] = []
    cur_start: float | None = None
    for line in (det.stderr or "").splitlines():
        ms = re.search(r"silence_start:\s*([0-9.]+)", line)
        me = re.search(r"silence_end:\s*([0-9.]+)", line)
        if ms:
            cur_start = float(ms.group(1))
        elif me and cur_start is not None:
            sil_mids.append((cur_start + float(me.group(1))) * 0.5)
            cur_start = None

    # Build segments between 3.0s and 9.5s
    cuts = [0.0]
    for m in sil_mids:
        if m - cuts[-1] >= min_sec:
            if m - cuts[-1] <= max_sec:
                cuts.append(m)
            else:
                # Subdivide long continuous stretch evenly
                cur = cuts[-1]
                while m - cur > max_sec:
                    cur += 7.0
                    cuts.append(cur)
                if m - cuts[-1] >= min_sec:
                    cuts.append(m)
    if total_dur - cuts[-1] >= min_sec:
        cur = cuts[-1]
        while total_dur - cur > max_sec:
            cur += 7.0
            cuts.append(cur)
        if total_dur - cuts[-1] >= min_sec:
            cuts.append(total_dur)

    if len(cuts) < 2:
        # Fallback fixed 6s chunks
        cuts = [float(t) for t in range(0, int(total_dur), 6)]
        if total_dur - cuts[-1] >= 2.5:
            cuts.append(total_dur)

    slices: list[Path] = []
    for idx in range(len(cuts) - 1):
        s0, s1 = cuts[idx], cuts[idx + 1]
        dur = s1 - s0
        if dur < 2.2 or dur > 11.0:
            continue
        dst = out_dir / f"utt_{idx + 1:04d}.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{s0:.3f}", "-i", str(raw_wav), "-t", f"{dur:.3f}",
                "-ar", "32000", "-ac", "1", "-c:a", "pcm_s16le", str(dst),
            ],
            check=True, timeout=30, creationflags=CREATE_NO_WINDOW,
        )
        slices.append(dst)
    if not slices:
        raise RuntimeError("Không cắt được đoạn giọng nào hợp lệ (kiểm tra lại file âm thanh có tiếng nói không).")
    return slices


def _run_gsv_step(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    log_cb: Callable[[str], None],
    step_name: str,
) -> None:
    log_cb(f"⚙️ [{step_name}] Đang chạy: {' '.join(Path(c).name if i == 0 else c for i, c in enumerate(cmd[:3]))}...")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        creationflags=CREATE_NO_WINDOW,
    )
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        ln = raw_line.strip()
        if not ln:
            continue
        tail_lines.append(ln)
        if len(tail_lines) > 25:
            tail_lines.pop(0)
        if any(k in ln.lower() for k in ("epoch", "step", "saving", "error", "traceback", "done", "finish", "loss")):
            log_cb(f"   {ln[:160]}")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Bước '{step_name}' lỗi (exit={rc}):\n" + "\n".join(tail_lines[-8:]))


def _find_latest_weight(gsv_root: Path, globs: list[str], exp_name: str) -> Path | None:
    cands: list[Path] = []
    for g in globs:
        for p in gsv_root.glob(g):
            if p.is_file() and exp_name.lower() in p.name.lower():
                cands.append(p)
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def train_gptsovits_voice_one_click(
    voice_name: str,
    source_input: str,
    gptsovits_dir: str | Path,
    language: str = "en",
    sovits_epochs: int = 8,
    gpt_epochs: int = 15,
    batch_size: int = 4,
    progress_cb: Callable[[int, str], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the full 6-step GPT-SoVITS voice training pipeline and export a ready Voice Pack + Drive `.zip`."""
    def _log(msg: str):
        logger.info(msg)
        if log_cb:
            log_cb(msg)

    def _prog(pct: int, msg: str):
        _log(f"[{pct}%] {msg}")
        if progress_cb:
            progress_cb(pct, msg)

    valid, vmsg = is_valid_gptsovits_dir(gptsovits_dir)
    if not valid:
        raise RuntimeError(vmsg)

    gsv_root = Path(gptsovits_dir).resolve()
    py = find_gptsovits_python(gsv_root)
    assert py is not None

    exp_name = _slugify_voice_id(voice_name)
    lang = (language or "en").strip().lower()
    lang_upper = {"en": "EN", "zh": "ZH", "ja": "JA", "ko": "KO"}.get(lang, "EN")

    work_dir = Path(VOICES_ROOT).parent / "_gsv_train_work" / exp_name
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # STEP 1: Acquire & normalize source audio to 32kHz mono WAV
    _prog(5, "Bước 1/6: Chuẩn hóa âm thanh mẫu (32kHz mono WAV)...")
    src_str = (source_input or "").strip()
    if not src_str:
        raise RuntimeError("Chưa chọn file âm thanh/video hoặc dán link YouTube mẫu!")

    raw_src_file: Path
    if src_str.lower().startswith(("http://", "https://")):
        _log("📥 Đang tải âm thanh từ link video nguồn...")
        dl_out = work_dir / "source_dl.mp4"
        from core.downloader_processor import DownloaderProcessor
        DownloaderProcessor.download_high_res(src_str, str(dl_out), log_callback=_log)
        raw_src_file = dl_out
    else:
        raw_src_file = Path(src_str)
        if not raw_src_file.is_file():
            raise FileNotFoundError(f"Không tìm thấy file nguồn: {raw_src_file}")

    clean_wav = work_dir / "clean_32k.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_src_file),
            "-vn", "-ar", "32000", "-ac", "1",
            "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a", "pcm_s16le", str(clean_wav),
        ],
        check=True, timeout=180, creationflags=CREATE_NO_WINDOW,
    )

    # STEP 2: Slice audio into 3–9.5s utterances
    _prog(15, "Bước 2/6: Cắt giọng mẫu thành các câu ngắn 3–9 giây...")
    slices_dir = work_dir / "slices"
    slices = _slice_audio_ffmpeg(clean_wav, slices_dir)
    _log(f"✂️ Đã cắt được {len(slices)} đoạn giọng sạch.")

    # STEP 3: Auto-transcribe with local GPU Faster-Whisper & pick best ref.wav
    _prog(25, f"Bước 3/6: Chạy Faster-Whisper nhận diện chữ cho {len(slices)} đoạn & chọn ref.wav chuẩn...")
    from core.voice_engine import ensure_cuda_dlls
    from faster_whisper import WhisperModel

    ensure_cuda_dlls()
    try:
        wmodel = WhisperModel("small", device="cuda", compute_type="float16")
    except Exception:
        wmodel = WhisperModel("small", device="cpu", compute_type="int8")

    list_lines: list[str] = []
    best_ref: tuple[float, Path, str] | None = None
    for idx, sl in enumerate(slices, 1):
        segs, _ = wmodel.transcribe(str(sl), language=lang, vad_filter=True)
        txt = re.sub(r"\s+", " ", " ".join((s.text or "").strip() for s in segs)).strip()
        if len(txt) < 8:
            continue
        list_lines.append(f"{sl.resolve()}|{exp_name}|{lang_upper}|{txt}")
        # Pick cleanest 5.0–7.5s clip with good word count as ref.wav
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(sl)],
            capture_output=True, text=True, timeout=10, creationflags=CREATE_NO_WINDOW,
        )
        d_s = float((pr.stdout or "0").strip().splitlines()[0] or 0.0)
        score = -abs(d_s - 6.0) + min(len(txt.split()), 22) * 0.05
        if 4.0 <= d_s <= 8.5 and (best_ref is None or score > best_ref[0]):
            best_ref = (score, sl, txt)

    del wmodel
    if len(list_lines) < 3:
        raise RuntimeError(f"Chỉ nhận diện được {len(list_lines)} câu có lời nói rõ — hãy dùng file giọng sạch dài 2–10 phút.")

    if best_ref is None:
        first_parts = list_lines[0].split("|", 3)
        best_ref = (0.0, Path(first_parts[0]), first_parts[3])

    list_file = work_dir / f"{exp_name}.list"
    list_file.write_text("\n".join(list_lines) + "\n", encoding="utf-8")
    _log(f"📝 Đã tạo dataset {len(list_lines)} câu | Chọn mẫu ref: {best_ref[1].name} ('{best_ref[2][:60]}...')")

    # STEP 4: GPT-SoVITS 1A Dataset Formatting (1-get-text, 2-get-hubert-wav32k, 3-get-semantic)
    _prog(40, "Bước 4/6: Đóng gói dữ liệu huấn luyện GPT-SoVITS (1A Formatting)...")
    exp_dir = gsv_root / "logs" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Locate pretrained models inside GPT-SoVITS folder
    bert_dir = gsv_root / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large"
    cnhubert_dir = gsv_root / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base"
    s2g_cands = list((gsv_root / "GPT_SoVITS" / "pretrained_models").rglob("*s2G*.pth"))
    s2d_cands = list((gsv_root / "GPT_SoVITS" / "pretrained_models").rglob("*s2D*.pth"))
    s1_cands = list((gsv_root / "GPT_SoVITS" / "pretrained_models").rglob("*s1*.ckpt"))
    if not s2g_cands or not s1_cands:
        raise RuntimeError(
            f"Thiếu pretrained models trong {gsv_root / 'GPT_SoVITS' / 'pretrained_models'} — hãy dùng gói GPT-SoVITS Windows đóng gói sẵn!"
        )
    s2g_path = sorted(s2g_cands, key=lambda p: ("v2" not in str(p).lower(), len(str(p))))[0]
    s2d_path = sorted(s2d_cands, key=lambda p: ("v2" not in str(p).lower(), len(str(p))))[0] if s2d_cands else s2g_path
    s1_path = sorted(s1_cands, key=lambda p: ("v2" not in str(p).lower(), len(str(p))))[0]

    env = os.environ.copy()
    env.update({
        "PYTHONUTF8": "1",
        "inp_text": str(list_file),
        "inp_wav_dir": str(slices_dir),
        "exp_name": exp_name,
        "opt_dir": str(exp_dir),
        "bert_pretrained_dir": str(bert_dir),
        "cnhubert_base_dir": str(cnhubert_dir),
        "pretrained_s2G": str(s2g_path),
        "s2config_path": str(gsv_root / "GPT_SoVITS" / "configs" / "s2.json"),
        "is_half": "True",
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
        "CUDA_VISIBLE_DEVICES": "0",
        "version": "v2",
    })

    prep_dir = gsv_root / "GPT_SoVITS" / "prepare_datasets"
    _run_gsv_step([str(py), str(prep_dir / "1-get-text.py")], gsv_root, env, _log, "1A-Text")
    # Merge part-0 output files that GPT-SoVITS scripts expect
    for base_f in ("2-name2text", "6-name2semantic"):
        p0 = exp_dir / f"{base_f}-0.txt"
        if p0.is_file():
            shutil.copy2(p0, exp_dir / f"{base_f}.txt")
    _run_gsv_step([str(py), str(prep_dir / "2-get-hubert-wav32k.py")], gsv_root, env, _log, "1A-HuBERT")
    _run_gsv_step([str(py), str(prep_dir / "3-get-semantic.py")], gsv_root, env, _log, "1A-Semantic")
    sem0 = exp_dir / "6-name2semantic-0.tsv"
    if sem0.is_file():
        shutil.copy2(sem0, exp_dir / "6-name2semantic.tsv")

    # STEP 5A: Fine-tune SoVITS
    _prog(60, f"Bước 5/6: Đang train SoVITS ({sovits_epochs} epochs) trên GPU...")
    s2_cfg_src = gsv_root / "GPT_SoVITS" / "configs" / "s2.json"
    s2_cfg = json.loads(s2_cfg_src.read_text(encoding="utf-8"))
    s2_cfg["train"]["batch_size"] = max(1, int(batch_size))
    s2_cfg["train"]["epochs"] = max(1, int(sovits_epochs))
    s2_cfg["train"]["save_every_epoch"] = max(1, int(sovits_epochs))
    s2_cfg["train"]["if_save_latest"] = True
    s2_cfg["train"]["if_save_every_weights"] = True
    s2_cfg["train"]["pretrained_s2G"] = str(s2g_path)
    s2_cfg["train"]["pretrained_s2D"] = str(s2d_path)
    s2_cfg["train"]["gpu_numbers"] = "0"
    s2_cfg["data"]["exp_dir"] = str(exp_dir)
    s2_cfg["s2_ckpt_dir"] = str(exp_dir)
    s2_cfg["content_module"] = "cnhubert"
    s2_cfg["save_weight_dir"] = str(gsv_root / "SoVITS_weights_v2")
    s2_cfg["name"] = exp_name
    s2_cfg["version"] = "v2"
    (gsv_root / "SoVITS_weights_v2").mkdir(parents=True, exist_ok=True)
    tmp_s2_json = work_dir / "s2_train_cfg.json"
    tmp_s2_json.write_text(json.dumps(s2_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    _run_gsv_step([str(py), str(gsv_root / "GPT_SoVITS" / "s2_train.py"), "--config", str(tmp_s2_json)], gsv_root, env, _log, "Train SoVITS")

    # STEP 5B: Fine-tune GPT
    _prog(78, f"Bước 5/6: Đang train GPT ({gpt_epochs} epochs) trên GPU...")
    import yaml

    s1_cfg_src = gsv_root / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"
    if not s1_cfg_src.is_file():
        s1_cfg_src = gsv_root / "GPT_SoVITS" / "configs" / "s1longer.yaml"
    s1_cfg = yaml.safe_load(s1_cfg_src.read_text(encoding="utf-8"))
    s1_cfg["train"]["batch_size"] = max(1, int(batch_size))
    s1_cfg["train"]["epochs"] = max(1, int(gpt_epochs))
    s1_cfg["train"]["save_every_n_epoch"] = max(1, int(gpt_epochs))
    s1_cfg["train"]["if_save_latest"] = True
    s1_cfg["train"]["if_save_every_weights"] = True
    s1_cfg["train"]["exp_name"] = exp_name
    s1_cfg["train"]["half_weights_save_dir"] = str(gsv_root / "GPT_weights_v2")
    s1_cfg["pretrained_s1"] = str(s1_path)
    s1_cfg["train_semantic_path"] = str(exp_dir / "6-name2semantic.tsv")
    s1_cfg["train_phoneme_path"] = str(exp_dir / "2-name2text.txt")
    s1_cfg["output_dir"] = str(exp_dir / "logs_s1")
    (gsv_root / "GPT_weights_v2").mkdir(parents=True, exist_ok=True)
    tmp_s1_yaml = work_dir / "s1_train_cfg.yaml"
    tmp_s1_yaml.write_text(yaml.safe_dump(s1_cfg, allow_unicode=True), encoding="utf-8")
    _run_gsv_step([str(py), str(gsv_root / "GPT_SoVITS" / "s1_train.py"), "--config_file", str(tmp_s1_yaml)], gsv_root, env, _log, "Train GPT")

    # STEP 6: Collect weights + ref.wav → install into ReviewVideo Pro & export ready Drive `.zip`
    _prog(94, "Bước 6/6: Đóng gói giọng vào ReviewVideo Pro & xuất sẵn file .zip để up Google Drive...")
    gpt_w = _find_latest_weight(gsv_root, ["GPT_weights_v2/*.ckpt", "GPT_weights*/*.ckpt"], exp_name)
    sov_w = _find_latest_weight(gsv_root, ["SoVITS_weights_v2/*.pth", "SoVITS_weights*/*.pth"], exp_name)
    if not gpt_w or not sov_w:
        raise RuntimeError(f"Train xong nhưng không tìm thấy file weights mới (GPT={gpt_w}, SoVITS={sov_w}).")

    stage_dir = work_dir / "pack_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gpt_w, stage_dir / gpt_w.name)
    shutil.copy2(sov_w, stage_dir / sov_w.name)
    shutil.copy2(best_ref[1], stage_dir / "ref.wav")

    pack = save_gptsovits_voice_pack(
        name=voice_name.strip(),
        language=lang,
        prompt_text=best_ref[2],
        prompt_lang=lang,
        folder_path=stage_dir,
        voice_id=exp_name,
    )

    # Also build a clean shareable `.zip` right inside `data/gptsovits_voices/<exp_name>.zip` for Google Drive!
    pack_dir = Path(pack["pack_dir"])
    drive_zip = VOICES_ROOT / f"{exp_name}.zip"
    with zipfile.ZipFile(drive_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in (gpt_w.name, sov_w.name, "ref.wav", "voice.json"):
            fp = pack_dir / fn
            if fp.is_file():
                zf.write(fp, fn)

    shutil.rmtree(work_dir, ignore_errors=True)
    _prog(100, f"✅ Hoàn tất! Giọng '{pack['name']}' đã sẵn sàng dùng ngay & đã xuất sẵn file {drive_zip.name} để up Google Drive.")
    return {"pack": pack, "drive_zip": str(drive_zip)}
