"""Fast, cached YouTube & TikTok channel avatar + channel name fetcher for QueueRowCard."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from core.config_manager import DATA_DIR

AVATAR_CACHE_DIR = DATA_DIR / "channel_avatars"

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def detect_source_platform(source_url: str) -> str:
    low = (source_url or "").strip().lower()
    if not low.startswith(("http://", "https://")):
        return "local"
    if "youtube.com" in low or "youtu.be" in low:
        return "youtube"
    if "tiktok.com" in low:
        return "tiktok"
    return "web"


def _http_get_bytes(url: str, timeout: float = 7.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _UA,
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_text(url: str, timeout: float = 7.0) -> str:
    raw = _http_get_bytes(url, timeout=timeout)
    return raw.decode("utf-8", errors="replace")


def _extract_og_image(html_text: str) -> str:
    for pat in (
        r'<meta\s+property=["\']og:image["\']\s+content=["\']([^"\']+)["\']',
        r'<meta\s+content=["\']([^"\']+)["\']\s+property=["\']og:image["\']',
    ):
        m = re.search(pat, html_text, re.IGNORECASE)
        if m:
            u = m.group(1).replace("&amp;", "&").strip()
            if u.startswith(("http://", "https://")):
                return u
    return ""


def _cache_key_path(prefix: str, key: str) -> Path:
    AVATAR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5(key.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return AVATAR_CACHE_DIR / f"{prefix}_{h}.jpg"


def _download_avatar_file(img_url: str, dst: Path) -> str:
    if not img_url or not img_url.startswith(("http://", "https://")):
        return ""
    if dst.is_file() and dst.stat().st_size > 200:
        return str(dst)
    try:
        data = _http_get_bytes(img_url, timeout=8.0)
        if len(data) < 200:
            return ""
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return str(dst)
    except Exception:
        return ""


def fetch_channel_info_and_avatar(source_url: str) -> dict[str, str]:
    """Resolve `platform`, `channel_name`, and local cached `avatar_path` for a YouTube or TikTok URL."""
    url = (source_url or "").strip()
    platform = detect_source_platform(url)
    result = {"platform": platform, "channel_name": "", "avatar_path": ""}
    if platform not in ("youtube", "tiktok"):
        return result

    try:
        if platform == "youtube":
            oembed_url = "https://www.youtube.com/oembed?url=" + urllib.parse.quote(url, safe="") + "&format=json"
            oe = json.loads(_http_get_text(oembed_url, timeout=7.0))
            author_name = str(oe.get("author_name") or "").strip()
            author_url = str(oe.get("author_url") or "").strip()
            result["channel_name"] = author_name
            cache_id = author_url.lower() or url.lower()
            dst = _cache_key_path("yt", cache_id)
            if dst.is_file() and dst.stat().st_size > 200:
                result["avatar_path"] = str(dst)
                return result
            img_url = ""
            if author_url:
                ch_html = _http_get_text(author_url, timeout=8.0)
                img_url = _extract_og_image(ch_html)
                if not img_url:
                    m_av = re.search(r'"avatar":\{"thumbnails":\[\{"url":"(https://yt3\.[^"]+)"', ch_html)
                    if m_av:
                        img_url = m_av.group(1)
            if img_url:
                result["avatar_path"] = _download_avatar_file(img_url, dst)
            return result

        if platform == "tiktok":
            oembed_url = "https://www.tiktok.com/oembed?url=" + urllib.parse.quote(url, safe="")
            oe = json.loads(_http_get_text(oembed_url, timeout=7.0))
            author_name = str(oe.get("author_name") or "").strip()
            author_url = str(oe.get("author_url") or "").strip()
            result["channel_name"] = author_name
            cache_id = author_url.lower() or url.lower()
            dst = _cache_key_path("tt", cache_id)
            if dst.is_file() and dst.stat().st_size > 200:
                result["avatar_path"] = str(dst)
                return result
            img_url = ""
            for probe_url in (author_url, url):
                if not probe_url:
                    continue
                try:
                    page_html = _http_get_text(probe_url, timeout=8.0)
                except Exception:
                    continue
                for pat in (
                    r'"avatarMedium"\s*:\s*"([^"]+)"',
                    r'"avatarThumb"\s*:\s*"([^"]+)"',
                    r'"avatarLarger"\s*:\s*"([^"]+)"',
                ):
                    m = re.search(pat, page_html)
                    if m:
                        cand = m.group(1).replace("\\u002F", "/").replace("\\/", "/").strip()
                        if cand.startswith(("http://", "https://")):
                            img_url = cand
                            break
                if not img_url:
                    img_url = _extract_og_image(page_html)
                if img_url:
                    break
            if img_url:
                result["avatar_path"] = _download_avatar_file(img_url, dst)
            return result
    except Exception:
        pass
    return result
