"""GPT-SoVITS Custom Voice Pack Manager & Local/LAN API Client.

Allows users to train a voice ONCE (on PC RTX GPU or Colab), upload the trained
Voice Pack (`.zip` containing `.ckpt`, `.pth`, and a 3–10s `ref.wav` sample)
to Google Drive, and select that voice directly in ReviewVideo Pro just like a
CapCut voice:

- First time a voice is selected on any PC: automatically downloads & extracts
  the Voice Pack from Google Drive into `data/gptsovits_voices/<voice_id>/`.
- Subsequent renders: loads directly from local cache and calls GPT-SoVITS
  `api_v2.py` (`http://127.0.0.1:9880` on the local GPU PC, or LAN/Tailscale
  URL for secondary PCs) to synthesize `.wav`/`.mp3` with zero QPS limits and
  zero AI audio watermarks.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import zipfile
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger("GPTSoVITS")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOICES_ROOT = PROJECT_ROOT / "data" / "gptsovits_voices"
DEFAULT_GPTSOVITS_URL = "http://127.0.0.1:9880"

_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
_MODEL_SWITCH_LOCK = threading.Lock()
_ACTIVE_LOADED_KEY: dict[str, str] = {}  # api_url -> "gpt|sovits"


def _slugify_voice_id(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_")
    return s[:48] or "custom_voice"


def ensure_voices_root() -> Path:
    VOICES_ROOT.mkdir(parents=True, exist_ok=True)
    return VOICES_ROOT


def normalize_gptsovits_url(url: str) -> str:
    u = (url or DEFAULT_GPTSOVITS_URL).strip().rstrip("/")
    if not u:
        return DEFAULT_GPTSOVITS_URL
    if not u.startswith("http://") and not u.startswith("https://"):
        u = f"http://{u}"
    return u


def _extract_gdrive_file_id(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    for pat in (
        r"drive\.google\.com/file/d/([a-zA-Z0-9_-]{15,})",
        r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]{15,})",
        r"drive\.google\.com/uc\?[^#]*\bid=([a-zA-Z0-9_-]{15,})",
        r"drive\.usercontent\.google\.com/download\?[^#]*\bid=([a-zA-Z0-9_-]{15,})",
    ):
        m = re.search(pat, u)
        if m:
            return m.group(1)
    return ""


def _download_file_from_url(url: str, dst_path: Path, timeout: int = 300) -> Path:
    """Download a `.zip` Voice Pack from Google Drive (including large-file confirm) or direct HTTP URL."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    gdrive_id = _extract_gdrive_file_id(url)

    sess = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ReviewVideoPro/1.2"}

    if gdrive_id:
        dl_url = f"https://drive.usercontent.google.com/download?id={gdrive_id}&export=download&confirm=t"
        resp = sess.get(dl_url, headers=headers, stream=True, timeout=timeout, allow_redirects=True)
        # Fallback to classic docs.google.com confirm flow if HTML warning returned
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            html = resp.text
            resp.close()
            m_tok = re.search(r'name="confirm"\s+value="([^"]+)"', html)
            m_uuid = re.search(r'name="uuid"\s+value="([^"]+)"', html)
            params: dict[str, str] = {"id": gdrive_id, "export": "download", "confirm": m_tok.group(1) if m_tok else "t"}
            if m_uuid:
                params["uuid"] = m_uuid.group(1)
            resp = sess.get(
                "https://drive.usercontent.google.com/download",
                params=params,
                headers=headers,
                stream=True,
                timeout=timeout,
                allow_redirects=True,
            )
    else:
        resp = sess.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True)

    resp.raise_for_status()
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype:
        resp.close()
        raise RuntimeError(
            "Google Drive trả về trang HTML thay vì file .zip — hãy kiểm tra lại quyền chia sẻ file là 'Bất kỳ ai có đường liên kết' (Anyone with the link)."
        )

    total_written = 0
    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
                total_written += len(chunk)
    resp.close()

    if total_written < 1024:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"File tải về quá nhỏ ({total_written} bytes) — kiểm tra lại link Google Drive.")

    os.replace(tmp_path, dst_path)
    return dst_path


def _scan_pack_assets(pack_dir: Path) -> dict[str, str]:
    """Auto-detect `.ckpt`, `.pth`, and reference audio inside `pack_dir` (up to 2 levels deep)."""
    gpt_w = ""
    sovits_w = ""
    ref_audio = ""

    if not pack_dir.is_dir():
        return {"gpt_weights": "", "sovits_weights": "", "ref_audio": ""}

    candidates = sorted(
        [p for p in pack_dir.rglob("*") if p.is_file() and not p.name.startswith(".")],
        key=lambda p: (len(p.relative_to(pack_dir).parts), p.name.lower()),
    )
    for p in candidates:
        ext = p.suffix.lower()
        rel = str(p.relative_to(pack_dir)).replace("\\", "/")
        if ext == ".ckpt" and not gpt_w:
            gpt_w = rel
        elif ext == ".pth" and not sovits_w:
            sovits_w = rel
        elif ext in _AUDIO_EXTS and not ref_audio:
            ref_audio = rel

    return {"gpt_weights": gpt_w, "sovits_weights": sovits_w, "ref_audio": ref_audio}


def list_gptsovits_voices() -> list[dict[str, Any]]:
    """Return all registered GPT-SoVITS Voice Packs from `data/gptsovits_voices/`."""
    root = ensure_voices_root()
    items: list[dict[str, Any]] = []
    for sub in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not sub.is_dir():
            continue
        meta_file = sub / "voice.json"
        meta: dict[str, Any] = {}
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        scanned = _scan_pack_assets(sub)
        vid = str(meta.get("id") or sub.name).strip()
        gpt_rel = str(meta.get("gpt_weights") or scanned["gpt_weights"]).strip()
        sov_rel = str(meta.get("sovits_weights") or scanned["sovits_weights"]).strip()
        ref_rel = str(meta.get("ref_audio") or scanned["ref_audio"]).strip()

        gpt_abs = (sub / gpt_rel) if gpt_rel else None
        sov_abs = (sub / sov_rel) if sov_rel else None
        ref_abs = (sub / ref_rel) if ref_rel else None
        has_local_files = bool(ref_abs and ref_abs.is_file())
        has_trained_weights = bool(gpt_abs and gpt_abs.is_file() and sov_abs and sov_abs.is_file())

        items.append({
            "id": f"gsv:{vid}",
            "raw_id": vid,
            "name": str(meta.get("name") or vid).strip(),
            "provider": "gptsovits",
            "language": str(meta.get("language") or "en").strip().lower(),
            "prompt_lang": str(meta.get("prompt_lang") or meta.get("language") or "en").strip().lower(),
            "prompt_text": str(meta.get("prompt_text") or "").strip(),
            "drive_url": str(meta.get("drive_url") or "").strip(),
            "pack_dir": str(sub),
            "gpt_weights": str(gpt_abs.resolve()) if (gpt_abs and gpt_abs.is_file()) else "",
            "sovits_weights": str(sov_abs.resolve()) if (sov_abs and sov_abs.is_file()) else "",
            "ref_audio": str(ref_abs.resolve()) if (ref_abs and ref_abs.is_file()) else "",
            "ready": has_local_files,
            "has_trained_weights": has_trained_weights,
        })
    return items


def get_gptsovits_voice(voice_id: str) -> dict[str, Any] | None:
    vid = (voice_id or "").strip()
    if vid.startswith("gsv:"):
        vid = vid[4:]
    for v in list_gptsovits_voices():
        if v["raw_id"] == vid or v["id"] == f"gsv:{vid}":
            return v
    return None


def save_gptsovits_voice_pack(
    name: str,
    language: str = "en",
    prompt_text: str = "",
    prompt_lang: str = "",
    drive_url: str = "",
    zip_path: str | Path = "",
    folder_path: str | Path = "",
    voice_id: str = "",
) -> dict[str, Any]:
    """Create or update a GPT-SoVITS Voice Pack from a local `.zip`, local folder, or Google Drive URL."""
    root = ensure_voices_root()
    raw_id = _slugify_voice_id(voice_id or name)
    pack_dir = root / raw_id
    pack_dir.mkdir(parents=True, exist_ok=True)

    # Import local ZIP if provided
    if zip_path and Path(zip_path).is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(pack_dir)
    # Or copy files from a local folder
    elif folder_path and Path(folder_path).is_dir():
        src_dir = Path(folder_path)
        for p in src_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in ({".ckpt", ".pth", ".json", ".txt"} | _AUDIO_EXTS):
                dst = pack_dir / p.name
                if p.resolve() != dst.resolve():
                    shutil.copy2(p, dst)

    # Read any bundled voice.json inside extracted pack so Drive zips auto-fill prompt_text & language!
    bundled_meta: dict[str, Any] = {}
    for mj in sorted(pack_dir.rglob("voice.json"), key=lambda p: len(p.relative_to(pack_dir).parts)):
        try:
            bundled_meta = json.loads(mj.read_text(encoding="utf-8"))
            break
        except Exception:
            pass

    scanned = _scan_pack_assets(pack_dir)
    eff_lang = (language or bundled_meta.get("language") or "en").strip().lower()
    eff_prompt = (prompt_text or bundled_meta.get("prompt_text") or "").strip()
    if not eff_prompt and scanned["ref_audio"]:
        try:
            from core.gptsovits_trainer import transcribe_reference_audio
            eff_prompt = transcribe_reference_audio(pack_dir / scanned["ref_audio"], language=eff_lang)
        except Exception:
            pass

    meta = {
        "id": raw_id,
        "name": (name or bundled_meta.get("name") or raw_id).strip(),
        "language": eff_lang,
        "prompt_lang": (prompt_lang or bundled_meta.get("prompt_lang") or eff_lang).strip().lower(),
        "prompt_text": eff_prompt,
        "drive_url": (drive_url or "").strip(),
        "gpt_weights": scanned["gpt_weights"],
        "sovits_weights": scanned["sovits_weights"],
        "ref_audio": scanned["ref_audio"],
    }
    (pack_dir / "voice.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return get_gptsovits_voice(raw_id) or meta


def delete_gptsovits_voice_pack(voice_id: str) -> bool:
    v = get_gptsovits_voice(voice_id)
    if not v:
        return False
    p = Path(v["pack_dir"])
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
        return True
    return False


def ensure_voice_pack_ready(voice_id: str) -> dict[str, Any]:
    """Ensure the Voice Pack's `.ckpt`/`.pth`/`ref.wav` exist locally — auto-downloading from Drive if needed."""
    v = get_gptsovits_voice(voice_id)
    if not v:
        raise FileNotFoundError(
            f"Không tìm thấy Gói Giọng GPT-SoVITS '{voice_id}'. Hãy thêm gói giọng trong Cấu Hình Video → Quản lý giọng GPT-SoVITS."
        )
    if v["ready"]:
        return v

    drive_url = v.get("drive_url") or ""
    if not drive_url:
        raise FileNotFoundError(
            f"Gói giọng '{v['name']}' chưa có file mẫu (ref.wav) và chưa gắn link Google Drive để tự tải về."
        )

    pack_dir = Path(v["pack_dir"])
    zip_dl = pack_dir / "_voice_pack_download.zip"
    logger.info("☁️ [GPT-SoVITS Drive] Đang tải gói giọng '%s' từ Google Drive về cache máy...", v["name"])
    try:
        _download_file_from_url(drive_url, zip_dl)
        if not zipfile.is_zipfile(zip_dl):
            raise RuntimeError("File tải từ Google Drive không phải định dạng .zip hợp lệ (hãy nén thư mục giọng thành .zip trước khi up Drive).")
        with zipfile.ZipFile(zip_dl, "r") as zf:
            zf.extractall(pack_dir)
    finally:
        zip_dl.unlink(missing_ok=True)

    # Refresh voice.json with newly extracted files (preserving bundled prompt_text or auto-transcribing ref.wav!)
    bundled_meta: dict[str, Any] = {}
    for mj in sorted(pack_dir.rglob("voice.json"), key=lambda p: len(p.relative_to(pack_dir).parts)):
        if mj.resolve() == (pack_dir / "voice.json").resolve():
            continue
        try:
            bundled_meta = json.loads(mj.read_text(encoding="utf-8"))
            break
        except Exception:
            pass

    scanned = _scan_pack_assets(pack_dir)
    meta_file = pack_dir / "voice.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    eff_lang = str(meta.get("language") or bundled_meta.get("language") or "en").strip().lower()
    eff_prompt = str(meta.get("prompt_text") or bundled_meta.get("prompt_text") or "").strip()
    if not eff_prompt and scanned["ref_audio"]:
        try:
            from core.gptsovits_trainer import transcribe_reference_audio
            eff_prompt = transcribe_reference_audio(pack_dir / scanned["ref_audio"], language=eff_lang)
        except Exception:
            pass

    meta.update({
        "language": eff_lang,
        "prompt_lang": str(meta.get("prompt_lang") or bundled_meta.get("prompt_lang") or eff_lang).strip().lower(),
        "prompt_text": eff_prompt,
        "gpt_weights": scanned["gpt_weights"],
        "sovits_weights": scanned["sovits_weights"],
        "ref_audio": scanned["ref_audio"],
    })
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    updated = get_gptsovits_voice(voice_id)
    if not updated or not updated["ready"]:
        raise RuntimeError(
            f"Đã giải nén gói giọng '{v['name']}' nhưng không tìm thấy file audio mẫu (.wav/.mp3) bên trong!"
        )
    logger.info(
        "✅ [GPT-SoVITS Drive] Đã tải & nạp xong gói giọng '%s' (GPT=%s, SoVITS=%s, Ref=%s).",
        updated["name"],
        Path(updated["gpt_weights"]).name if updated["gpt_weights"] else "mặc định",
        Path(updated["sovits_weights"]).name if updated["sovits_weights"] else "mặc định",
        Path(updated["ref_audio"]).name,
    )
    return updated


def test_gptsovits_connection(api_url: str = DEFAULT_GPTSOVITS_URL) -> tuple[bool, str]:
    """Quick connectivity check against a running GPT-SoVITS `api_v2.py` server."""
    base = normalize_gptsovits_url(api_url)
    for ep in ("/docs", "/openapi.json", "/"):
        try:
            r = requests.get(f"{base}{ep}", timeout=4)
            if r.status_code < 500:
                return True, f"Kết nối GPT-SoVITS thành công ({base})"
        except Exception:
            continue
    return (
        False,
        f"Không kết nối được GPT-SoVITS tại {base}. Hãy mở GPT-SoVITS API server (api_v2.py -a 0.0.0.0 -p 9880) trên máy chính.",
    )


def synthesize_with_gptsovits(
    voice_id: str,
    text: str,
    out_audio_path: Path,
    api_url: str = DEFAULT_GPTSOVITS_URL,
    speed: float = 1.0,
    beat_label: str = "",
) -> Path:
    """Synthesize `text` using a GPT-SoVITS Voice Pack via `api_v2.py` HTTP server."""
    pack = ensure_voice_pack_ready(voice_id)
    base = normalize_gptsovits_url(api_url)
    tag = f" {beat_label}" if beat_label else ""

    # Auto-start local GPT-SoVITS api_v2.py if localhost server is offline and gptsovits_dir is configured
    if ("127.0.0.1" in base or "localhost" in base):
        ok_srv, _ = test_gptsovits_connection(base)
        if not ok_srv:
            try:
                from core.config_manager import load_config
                from core.gptsovits_trainer import start_local_gptsovits_server

                gsv_dir = str((load_config() or {}).get("gptsovits_dir") or "").strip()
                if gsv_dir:
                    logger.info("🚀 [GPT-SoVITS] Server chưa bật — đang tự khởi động ngầm api_v2.py...")
                    ok_up, msg_up = start_local_gptsovits_server(gsv_dir, api_url=base, wait_sec=30.0)
                    if not ok_up:
                        logger.warning("⚠️ [GPT-SoVITS] Tự khởi động thất bại: %s", msg_up)
            except Exception:
                pass

    gpt_w = pack.get("gpt_weights") or ""
    sov_w = pack.get("sovits_weights") or ""
    ref_audio = pack.get("ref_audio") or ""
    prompt_text = pack.get("prompt_text") or ""
    lang = pack.get("language") or "en"
    prompt_lang = pack.get("prompt_lang") or lang

    # Switch model weights on server ONLY when voice changes
    if gpt_w or sov_w:
        want_key = f"{gpt_w}|{sov_w}"
        with _MODEL_SWITCH_LOCK:
            if _ACTIVE_LOADED_KEY.get(base) != want_key:
                if gpt_w:
                    r_g = requests.get(f"{base}/set_gpt_weights", params={"weights_path": gpt_w}, timeout=60)
                    if r_g.status_code >= 400:
                        raise RuntimeError(f"GPT-SoVITS lỗi nạp GPT weights ({r_g.status_code}): {r_g.text[:240]}")
                if sov_w:
                    r_s = requests.get(f"{base}/set_sovits_weights", params={"weights_path": sov_w}, timeout=60)
                    if r_s.status_code >= 400:
                        raise RuntimeError(f"GPT-SoVITS lỗi nạp SoVITS weights ({r_s.status_code}): {r_s.text[:240]}")
                _ACTIVE_LOADED_KEY[base] = want_key
                logger.info("🧬 [GPT-SoVITS] Đã nạp model giọng '%s' vào GPU.", pack["name"])

    payload = {
        "text": text,
        "text_lang": lang,
        "ref_audio_path": ref_audio,
        "prompt_text": prompt_text,
        "prompt_lang": prompt_lang,
        "text_split_method": "cut5",
        "speed_factor": max(0.6, min(1.65, float(speed or 1.0))),
        "media_type": "wav",
        "streaming_mode": False,
    }

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(f"{base}/tts", json=payload, timeout=120)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
            if len(resp.content) < 512:
                raise RuntimeError(f"Audio trả về quá ngắn ({len(resp.content)} bytes)")
            out_audio_path.parent.mkdir(parents=True, exist_ok=True)
            out_audio_path.write_bytes(resp.content)
            return out_audio_path
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                logger.warning("🔄 [GPT-SoVITS]%s Thử lại lần %d/3 (%s)...", tag, attempt, exc)
    raise RuntimeError(f"GPT-SoVITS{tag} thất bại tại {base}: {last_err}")
