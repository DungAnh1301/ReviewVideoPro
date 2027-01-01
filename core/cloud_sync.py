"""2-Way Cloud Sync for ReviewVideo Pro (Google Sheets Apps Script Web App).

Automatically syncs:
1. Shared Codex / XingchiAPI Key pool (`API_KEYS` tab) — zero manual setup on new PCs.
2. Shared YouTube Cookie pool (`COOKIES` tab) — gzip+base64 compressed, auto-upload after
   Firefox login, auto-rotate to another member's live cookie when one expires/dies.
3. Auto-bootstraps `~/.codex/config.toml` on fresh PCs when Codex keys are synced.
"""

from __future__ import annotations

import base64
import gzip
import json
import logging
import socket
from pathlib import Path
from typing import Any

from core.config_manager import DATA_DIR, load_config, save_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("CloudSync")


def _load_version_defaults() -> dict[str, Any]:
    vf = PROJECT_ROOT / "version.json"
    if vf.is_file():
        try:
            data = json.loads(vf.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def get_sync_settings(cfg: dict[str, Any] | None = None) -> tuple[str, str, str]:
    """Return (web_app_url, secret, owner_name) — always prefer `version.json` default URL/secret so updates propagate to all PCs."""
    c = cfg if isinstance(cfg, dict) else load_config()
    vdef = _load_version_defaults()
    url = str(vdef.get("default_cloud_sync_url") or c.get("cloud_sync_url") or "").strip()
    secret = str(vdef.get("default_cloud_sync_secret") or c.get("cloud_sync_secret") or "").strip()
    owner = str(c.get("cloud_owner_name") or "").strip() or socket.gethostname()
    return url, secret, owner


def compress_cookie_text(cookie_text: str) -> str:
    """Gzip + base64 encode a Netscape cookies.txt string so it fits cleanly in 1 Google Sheet cell."""
    raw = (cookie_text or "").encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")


def decompress_cookie_text(gz_b64: str) -> str:
    """Decode gzip+base64 (or raw base64) cookie payload back to UTF-8 cookies.txt."""
    blob = base64.b64decode((gz_b64 or "").strip())
    try:
        return gzip.decompress(blob).decode("utf-8", errors="replace")
    except OSError:
        return blob.decode("utf-8", errors="replace")


def ensure_codex_config_toml(first_api_key: str = "") -> bool:
    """Ensure `~/.codex/config.toml` exists with XingchiAPI settings on a fresh PC."""
    cfg_path = Path.home() / ".codex" / "config.toml"
    if cfg_path.is_file() and "model_providers.OpenAI" in cfg_path.read_text(encoding="utf-8", errors="replace"):
        return False
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    key_str = (first_api_key or "").strip().replace("\\", "\\\\").replace('"', '\\"')
    existing = cfg_path.read_text(encoding="utf-8", errors="replace") if cfg_path.is_file() else ""
    header = (
        'model_provider = "OpenAI"\n'
        'model = "gpt-6.3-astra"\n'
        'review_model = "gpt-6.3-astra"\n'
        'web_search = "live"\n'
        "disable_response_storage = true\n"
        'network_access = "enabled"\n'
        "windows_wsl_setup_acknowledged = true\n\n"
        "[model_providers.OpenAI]\n"
        'name = "OpenAI"\n'
        'base_url = "https://api.xingchiapi.com/v1"\n'
        'model_catalog_url = "https://api.xingchiapi.com/v1/models"\n'
        'wire_api = "responses"\n'
        "requires_openai_auth = false\n"
        f'experimental_bearer_token = "{key_str}"\n\n'
    )
    cfg_path.write_text(header + existing, encoding="utf-8")
    logger.info("✅ [CloudSync] Đã tự khởi tạo cấu hình Codex CLI tại %s", cfg_path)
    return True


def pull_cloud_state(
    url: str = "",
    secret: str = "",
    force_overwrite_cookie: bool = False,
    include_api_keys: bool = True,
) -> dict[str, Any]:
    """Pull active API keys & shared YouTube cookies from Google Sheet Apps Script."""
    import requests

    cfg = load_config()
    eff_url, eff_secret, _owner = get_sync_settings(cfg)
    eff_url = (url or eff_url).strip()
    eff_secret = (secret or eff_secret).strip()

    if not eff_url:
        return {"ok": False, "skipped": True, "error": "Chưa cấu hình URL Google Sheet Sync."}

    try:
        resp = requests.get(
            eff_url,
            params={"secret": eff_secret, "action": "pull"},
            timeout=20,
            allow_redirects=True,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return {"ok": False, "error": f"Lỗi kết nối Google Sheet Sync: {exc}"}

    if not isinstance(data, dict) or not data.get("ok"):
        return {"ok": False, "error": str((data or {}).get("error") or "Phản hồi Google Sheet không hợp lệ.")}

    # A completed API Sheet sync owns its URL/key/model tuples, including an empty pool.
    # Check the current config after the HTTP response so an in-flight sync cannot overwrite a new selection.
    from core.api_pool import can_use_legacy_api_pool

    cfg = load_config()
    include_api_keys = include_api_keys and can_use_legacy_api_pool(cfg)
    api_keys = [str(k).strip() for k in (data.get("api_keys") or []) if str(k).strip()] if include_api_keys else []
    ar_keys = [
        str(k).strip()
        for k in (data.get("agentrouter_keys") or data.get("claude_keys") or [])
        if str(k).strip()
    ] if include_api_keys else []
    cookies = [c for c in (data.get("cookies") or []) if isinstance(c, dict) and c.get("cookie_gz_b64")]

    changed = False
    if api_keys:
        cfg["codex_api_keys"] = api_keys
        cfg["codex_api_key"] = api_keys[0]
        changed = True
        ensure_codex_config_toml(api_keys[0])
    if ar_keys:
        cfg["agentrouter_api_keys"] = ar_keys
        cfg["agentrouter_api_key"] = ar_keys[0]
        if not str(cfg.get("agentrouter_model") or "").strip() or str(cfg.get("agentrouter_model")).strip() in ("deepseek-v3.2", "gpt-6.1-sol", "gpt-6.2-sol"):
            cfg["agentrouter_model"] = "deepseek-v4.1-flash"
        changed = True

    cookie_owner_applied = ""
    local_cookie = DATA_DIR / "youtube_cookies.txt"
    need_cookie = force_overwrite_cookie or (not local_cookie.is_file()) or (local_cookie.stat().st_size < 100)
    if cookies and need_cookie:
        chosen = cookies[0]
        try:
            decoded = decompress_cookie_text(str(chosen["cookie_gz_b64"]))
            if len(decoded.strip()) >= 80:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                local_cookie.write_text(decoded, encoding="utf-8")
                cookie_owner_applied = str(chosen.get("owner") or "Shared")
                cfg["cookie_mode"] = "firefox"
                cfg["use_firefox_cookies"] = True
                cfg["youtube_cookie_file"] = str(local_cookie)
                cfg["active_cookie_owner"] = cookie_owner_applied
                changed = True
        except Exception as exc:
            logger.warning("⚠️ [CloudSync] Không giải mã được cookie dùng chung: %s", exc)

    if changed:
        save_config(cfg)

    logger.info(
        "☁️ [CloudSync] Đồng bộ thành công: %d key Codex, %d key AgentRouter (DeepSeek), %d cookie sống%s.",
        len(api_keys),
        len(ar_keys),
        len(cookies),
        f" (đã nạp cookie của {cookie_owner_applied})" if cookie_owner_applied else "",
    )
    return {
        "ok": True,
        "api_keys": api_keys,
        "agentrouter_keys": ar_keys,
        "claude_keys": ar_keys,
        "cookies_count": len(cookies),
        "cookie_owner_applied": cookie_owner_applied,
        "server_time": data.get("server_time", ""),
    }


def upload_my_cookie(cookie_path: str | Path | None = None, owner: str = "") -> dict[str, Any]:
    """Compress local youtube_cookies.txt and upload it to Google Sheet under `owner`."""
    import requests

    cfg = load_config()
    eff_url, eff_secret, default_owner = get_sync_settings(cfg)
    if not eff_url:
        return {"ok": False, "skipped": True, "error": "Chưa cấu hình URL Google Sheet Sync."}

    ck_file = Path(cookie_path) if cookie_path else (DATA_DIR / "youtube_cookies.txt")
    if not ck_file.is_file() or ck_file.stat().st_size < 80:
        return {"ok": False, "error": "Chưa có file youtube_cookies.txt hợp lệ trên máy."}

    eff_owner = (owner or default_owner).strip() or socket.gethostname()
    gz_b64 = compress_cookie_text(ck_file.read_text(encoding="utf-8", errors="replace"))
    try:
        resp = requests.post(
            eff_url,
            json={
                "secret": eff_secret,
                "action": "upload_cookie",
                "owner": eff_owner,
                "cookie_gz_b64": gz_b64,
            },
            timeout=25,
            allow_redirects=True,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("ok"):
            cfg["active_cookie_owner"] = eff_owner
            save_config(cfg)
            logger.info("☁️ [CloudSync] Đã đẩy cookie mới của '%s' lên Google Sheet!", eff_owner)
            return {"ok": True, "message": str(data.get("message") or f"Đã đẩy cookie của {eff_owner} lên Sheet.")}
        return {"ok": False, "error": str((data or {}).get("error") or "Upload cookie thất bại.")}
    except Exception as exc:
        return {"ok": False, "error": f"Lỗi đẩy cookie lên Google Sheet: {exc}"}


def report_dead_api_key(api_key: str) -> None:
    """Best-effort mark an exhausted/dead API key on Google Sheet so other PCs skip it."""
    import requests

    eff_url, eff_secret, _ = get_sync_settings()
    if not eff_url or not api_key:
        return
    try:
        requests.post(
            eff_url,
            json={"secret": eff_secret, "action": "mark_key_dead", "api_key": api_key.strip()},
            timeout=10,
            allow_redirects=True,
        )
    except Exception:
        pass


def mark_current_cookie_dead_and_rotate(include_api_keys: bool = True) -> tuple[bool, str]:
    """Mark the currently used shared cookie as dead on Google Sheet and switch to another live one."""
    import requests

    cfg = load_config()
    eff_url, eff_secret, _ = get_sync_settings(cfg)
    if not eff_url:
        return False, "Chưa cấu hình Cloud Sync."

    cur_owner = str(cfg.get("active_cookie_owner") or "").strip()
    if cur_owner:
        try:
            requests.post(
                eff_url,
                json={"secret": eff_secret, "action": "mark_cookie_dead", "owner": cur_owner},
                timeout=12,
                allow_redirects=True,
            )
            logger.warning("⚠️ [CloudSync] Đã báo cookie của '%s' chết lên Sheet → đang lấy cookie khác...", cur_owner)
        except Exception:
            pass

    res = pull_cloud_state(force_overwrite_cookie=True, include_api_keys=include_api_keys)
    if res.get("ok") and res.get("cookie_owner_applied"):
        return True, str(res["cookie_owner_applied"])
    return False, str(res.get("error") or "Không còn cookie nào đang sống trên Google Sheet.")
