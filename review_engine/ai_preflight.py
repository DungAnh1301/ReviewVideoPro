"""AI preflight health checks + job-scoped sticky routing for ReviewVideo Pro V2.

Muc tieu:
- Truoc khi job bat dau goi LLM, kiem tra THAT tung provider (AGY CLI, AgentRouter, XingchiAPI)
  bang mot request/prompt nho, co timeout phu hop (AGY CLI thuong can ~25-30s) va cache ngan han.
- Chon route TEXT / VISION mot lan cho ca job. Khi provider dang chay loi giua job, chuyen
  mot lan sang provider ke tiep roi khoa lai cho phan con lai (khong goi lai provider chet
  o moi lan LLM call nhu truoc).
- Ho tro 2 che do: auto (tu fallback sang provider khoe) va strict (chi dung AI da chon).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

logger = logging.getLogger("AIPreflight")

PROVIDERS: tuple[str, ...] = ("agy", "agentrouter", "xingchi")
PROVIDER_LABELS: dict[str, str] = {
    "agy": "AGY (Gemini)",
    "agentrouter": "AgentRouter (DeepSeek)",
    "xingchi": "XingchiAPI",
}
CAPABILITIES: dict[str, tuple[str, ...]] = {
    "agy": ("text", "vision"),
    # AgentRouter hiện hỗ trợ cả ảnh (shot sheets) qua chat/completions với image_url (đã test thực tế HTTP 200).
    "agentrouter": ("text", "vision"),
    "xingchi": ("text", "vision"),
}
# Thu tu uu tien fallback mac dinh (provider duoc chon luon duoc day len dau).
# TEXT: AGY -> AgentRouter -> XingchiAPI; VISION dùng cùng thứ tự ưu tiên.
FALLBACK_ORDER: tuple[str, ...] = ("agy", "agentrouter", "xingchi")
BUILTIN_PROVIDERS: tuple[str, ...] = PROVIDERS
CUSTOM_PREFIX = "custom:"

DEFAULT_PROBE_TIMEOUT = 40.0
CACHE_TTL_SEC = 300.0

_KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]{6,}")


def _redact(text: Any) -> str:
    return _KEY_RE.sub("sk-***", str(text or ""))


def redact_secret(text: Any, secret: str = "") -> str:
    s = _redact(text)
    sec = str(secret or "").strip()
    if sec and len(sec) >= 4:
        s = s.replace(sec, "***")
    return s


def _one_line(text: Any, limit: int = 0) -> str:
    s = re.sub(r"\s*\r?\n\s*", " | ", str(text or "").strip())
    s = re.sub(r"[ \t]+", " ", s)
    return s[:limit] if (limit and len(s) > limit) else s


def _custom_provider_id(item: dict[str, Any], index: int = 0) -> str:
    raw_id = str(item.get("id") or "").strip().lower()
    if raw_id:
        return raw_id if raw_id.startswith(CUSTOM_PREFIX) else f"{CUSTOM_PREFIX}{raw_id}"
    seed = f"{item.get('base_url', '')}|{item.get('model', '')}|{index}"
    return f"{CUSTOM_PREFIX}{hashlib.sha1(seed.encode('utf-8', 'ignore')).hexdigest()[:8]}"


def custom_provider_list(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Normalized list of user-defined OpenAI-compatible providers from config."""
    cfg = cfg if cfg is not None else _load_cfg()
    raw = cfg.get("custom_providers") or []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        base_url = str(item.get("base_url") or item.get("url") or "").strip().rstrip("/")
        api_key = str(item.get("api_key") or "").strip()
        model = str(item.get("model") or "").strip()
        if not base_url and not model and not api_key:
            continue
        pid = _custom_provider_id(item, i)
        if pid in seen:
            continue
        seen.add(pid)
        name = str(item.get("name") or "").strip()
        if not name:
            host = re.sub(r"^https?://", "", base_url).split("/")[0]
            name = f"{host or 'API'} · {model or '?'}"
        out.append({
            "id": pid,
            "name": name,
            "base_url": base_url,
            "api_key": api_key,
            "model": model,
        })
    return out


def get_custom_provider(provider: str, cfg: dict[str, Any] | None = None) -> dict[str, Any] | None:
    p = str(provider or "").strip()
    if not p:
        return None
    if not p.startswith(CUSTOM_PREFIX):
        p = f"{CUSTOM_PREFIX}{p}"
    for item in custom_provider_list(cfg):
        if item["id"] == p:
            return item
    return None


def provider_ids(cfg: dict[str, Any] | None = None) -> tuple[str, ...]:
    return tuple(BUILTIN_PROVIDERS) + tuple(c["id"] for c in custom_provider_list(cfg))


def provider_capabilities(provider: str, cfg: dict[str, Any] | None = None) -> tuple[str, ...]:
    p = str(provider or "").strip()
    if p in CAPABILITIES:
        return CAPABILITIES[p]
    if p.startswith(CUSTOM_PREFIX):
        return ("text", "vision")
    return ()


def custom_endpoint_candidates(base_url: str) -> list[tuple[str, str]]:
    """Return (url, api_style) candidates for an OpenAI-compatible endpoint."""
    b = str(base_url or "").strip().rstrip("/")
    if not b:
        return []
    if not re.match(r"^https?://", b, re.I):
        b = "https://" + b
    low = b.lower()
    if low.endswith("/chat/completions"):
        return [(b, "chat")]
    if low.endswith("/responses"):
        return [(b, "responses")]
    if low.endswith("/v1"):
        return [(b + "/chat/completions", "chat"), (b + "/responses", "responses")]
    return [
        (b + "/v1/chat/completions", "chat"),
        (b + "/chat/completions", "chat"),
        (b + "/v1/responses", "responses"),
        (b + "/responses", "responses"),
    ]


def provider_label(provider: str, cfg: dict[str, Any] | None = None) -> str:
    p = str(provider or "").strip()
    if p in PROVIDER_LABELS:
        return PROVIDER_LABELS[p]
    if p.startswith(CUSTOM_PREFIX):
        cp = get_custom_provider(p, cfg)
        if cp is not None:
            return str(cp.get("name") or "API tùy chỉnh")
        return "API tùy chỉnh"
    return p or "—"


@dataclass
class ProbeResult:
    provider: str
    ok: bool
    status: str = "fail"          # ok | warn | fail | skip
    latency_ms: int = 0
    model: str = ""
    detail: str = ""
    error_code: str = ""
    key_tail: str = ""
    quota: str = ""
    capabilities: tuple[str, ...] = ()
    checked_at: float = field(default_factory=time.time)
    from_cache: bool = False

    @property
    def icon(self) -> str:
        if self.ok:
            return "🟡" if self.status == "warn" else "🟢"
        return "⚪" if self.status == "skip" else "🔴"

    def short_detail(self) -> str:
        if self.status == "skip":
            return self.detail or "Chưa cấu hình"
        base = self.detail or ("OK" if self.ok else "Lỗi")
        return base

    def compact(self) -> str:
        ms = f" {self.latency_ms / 1000.0:.1f}s" if self.latency_ms else ""
        return f"{self.icon} {provider_label(self.provider)}{ms}: {self.short_detail()}"


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
_CACHE: dict[str, ProbeResult] = {}
_CACHE_LOCK = threading.Lock()


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def _cfg_get(cfg: dict[str, Any] | None, key: str, default: Any = None) -> Any:
    if cfg is None:
        from core.config_manager import load_config

        cfg = load_config()
    return cfg.get(key, default)


def _keys_from_cfg(cfg: dict[str, Any], single_key: str, list_key: str) -> list[str]:
    keys: list[str] = []
    raw_list = cfg.get(list_key) or []
    if isinstance(raw_list, str):
        raw_list = [ln.strip() for ln in raw_list.splitlines() if ln.strip()]
    for k in raw_list:
        ks = str(k or "").strip()
        if ks and ks not in keys:
            keys.append(ks)
    single = str(cfg.get(single_key) or "").strip()
    if single and single not in keys:
        keys.insert(0, single)
    return keys


def _hash_keys(keys: list[str]) -> str:
    h = hashlib.sha1()
    for k in keys:
        h.update(k.encode("utf-8", errors="ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _agy_probe_profile(cfg: dict[str, Any]) -> tuple[str, str]:
    pref = str(os.environ.get("AGY_MODEL") or cfg.get("agy_preferred_model") or "auto:neon").strip()
    effort = str(os.environ.get("AGY_EFFORT") or "").strip()
    low_family = {
        "auto:hydrogen": "gemini-4-hydrogen-low",
        "auto:carbon": "gemini-4-carbon-low",
        "auto:neon": "gemini-4-neon-low",
        "auto:sonnet": "claude-sonnet-5-5-low",
        "auto:opus": "claude-opus-5-5-low",
    }
    low = pref.lower()
    if low in low_family:
        return low_family[low], ""
    if low.startswith("auto:"):
        # Gia tri auto la/khong ro -> thu model low an toan nhat cua ho Hydrogen.
        return "gemini-4-hydrogen-low", ""
    return pref, effort


def _provider_signature(provider: str, cfg: dict[str, Any]) -> str:
    """Short fingerprint of the exact config used by a provider (used as cache key)."""
    if provider == "agy":
        model, _eff = _agy_probe_profile(cfg)
        raw = f"agy|{model}"
    elif provider == "agentrouter":
        keys = _keys_from_cfg(cfg, "agentrouter_api_key", "agentrouter_api_keys")
        raw = "|".join(
            [
                "agentrouter",
                str(cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1"),
                str(cfg.get("agentrouter_model") or "deepseek-v4.1-flash"),
                _hash_keys(keys),
            ]
        )
    elif provider == "xingchi":
        keys = _keys_from_cfg(cfg, "codex_api_key", "codex_api_keys")
        raw = "|".join(
            [
                "xingchi",
                str(cfg.get("codex_base_url") or "https://api.xingchiapi.com/v1"),
                str(cfg.get("codex_preferred_model") or "gpt-6.3-astra"),
                _hash_keys(keys),
            ]
        )
    elif str(provider).startswith(CUSTOM_PREFIX):
        cp = get_custom_provider(provider, cfg)
        if cp is not None:
            raw = "|".join(
                [
                    "custom",
                    str(cp.get("id") or provider),
                    str(cp.get("name") or ""),
                    str(cp.get("base_url") or ""),
                    str(cp.get("model") or ""),
                    _hash_keys([str(cp.get("api_key") or "")] if cp.get("api_key") else []),
                ]
            )
        else:
            raw = f"{provider}|"
    else:
        raw = f"{provider}|"
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:20]


def _cache_key(provider: str, cfg: dict[str, Any]) -> str:
    return f"{provider}:{_provider_signature(provider, cfg)}"


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def resolve_primary_provider(cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg if cfg is not None else _load_cfg()
    be = str(cfg.get("ai_backend") or "agy").strip().lower()
    if be == "agy":
        return "agy"
    if be == "codex":
        cp = str(cfg.get("codex_provider") or "xingchi").strip().lower()
        return "agentrouter" if cp == "agentrouter" else "xingchi"
    if be.startswith(CUSTOM_PREFIX):
        return be
    if be == "custom":
        customs = custom_provider_list(cfg)
        return customs[0]["id"] if customs else "agy"
    return be or "agy"


def _load_cfg() -> dict[str, Any]:
    from core.config_manager import load_config

    return load_config()


def is_strict_mode(cfg: dict[str, Any] | None = None) -> bool:
    cfg = cfg if cfg is not None else _load_cfg()
    if str(cfg.get("ai_fallback_mode") or "auto").strip().lower() == "strict":
        return True
    return bool(cfg.get("ai_strict_mode"))


def route_config_signature(cfg: dict[str, Any] | None = None) -> str:
    """Fingerprint of AI selection + credentials; changes when user switches AI/keys/model."""
    cfg = cfg if cfg is not None else _load_cfg()
    parts = [
        str(cfg.get("ai_backend") or "agy").strip().lower(),
        str(cfg.get("codex_provider") or "xingchi").strip().lower(),
        "strict" if is_strict_mode(cfg) else "auto",
    ]
    for p in provider_ids(cfg):
        parts.append(_provider_signature(p, cfg))
    return hashlib.sha1("|".join(parts).encode("utf-8", errors="ignore")).hexdigest()[:24]


def fallback_order_for(primary: str, cfg: dict[str, Any] | None = None) -> list[str]:
    ids = provider_ids(cfg)
    p = str(primary or "").strip().lower()
    order: list[str] = [p] if p in ids else []
    for x in FALLBACK_ORDER:
        if x in ids and x not in order:
            order.append(x)
    for x in ids:
        if x not in order:
            order.append(x)
    return order


# ---------------------------------------------------------------------------
# AGY probe
# ---------------------------------------------------------------------------
def _parse_agy_envelope(raw: str) -> tuple[bool, str, str]:
    """Return (ok, response_text, error_message) from `agy --print --output-format json`."""
    text = (raw or "").strip()
    if not text:
        return False, "", "Antigravity CLI trả về rỗng."
    try:
        env = json.loads(text)
    except Exception:
        return True, text, ""
    if isinstance(env, dict):
        status = str(env.get("status") or "").strip().upper()
        if status and status != "SUCCESS":
            err_msg = env.get("error") or env.get("message") or status
            return False, "", f"Antigravity CLI báo lỗi: {err_msg}"
        for key in ("result", "response", "content", "text", "output"):
            val = env.get(key)
            if isinstance(val, str) and val.strip():
                return True, val.strip(), ""
            if isinstance(val, dict):
                return True, json.dumps(val, ensure_ascii=False), ""
        if status == "SUCCESS":
            return False, "", "Antigravity CLI thành công nhưng trả về response rỗng."
    if isinstance(env, list):
        return True, text, ""
    return True, text, ""


def _probe_agy(cfg: dict[str, Any], timeout: float, include_quota: bool = True) -> ProbeResult:
    t0 = time.perf_counter()
    deadline = t0 + max(5.0, float(timeout))
    try:
        from core.antigravity_processor import AntigravityProcessor
    except Exception as exc:
        return ProbeResult("agy", False, "fail", error_code="import_error",
                           detail=f"Không import được AntigravityProcessor: {_redact(exc)}")
    exe = AntigravityProcessor.executable()
    if not exe:
        return ProbeResult("agy", False, "fail", error_code="missing_cli",
                           detail="Chưa tìm thấy agy.exe trên máy.")
    fallback_model, fallback_effort = _agy_probe_profile(cfg)
    model_box = {"model": fallback_model, "effort": fallback_effort}
    preferred_model = str(os.environ.get("AGY_MODEL") or cfg.get("agy_preferred_model") or "auto:neon").strip()
    prompt = 'Return ONLY valid JSON, no explanation: {"ok": true}'

    def _resolve_probe_profile() -> tuple[str, str]:
        """Chọn đúng model mà pipeline thật sẽ dùng (tôn trọng catalog `agy models` hiện tại)."""
        try:
            profiles = AntigravityProcessor.get_candidate_profiles(
                prefer_tier="low", preferred_model=preferred_model,
            )
            if profiles:
                m = str(profiles[0].get("model") or "").strip()
                if m:
                    return m, str(profiles[0].get("effort") or "").strip()
        except Exception:
            pass
        return fallback_model, fallback_effort

    def _run_prompt() -> tuple[bool, str, str, str]:
        try:
            model_name, effort = _resolve_probe_profile()
            model_box["model"] = model_name
            model_box["effort"] = effort
            remaining = deadline - time.perf_counter() - 0.5
            if remaining < 3.0:
                return False, "", f"Hết thời gian kiểm tra AGY ({timeout:.0f}s) trước khi gọi thử model.", "timeout"
            try:
                cmd = AntigravityProcessor.build_print_command(exe, prompt, model_name, effort=effort)
                cmd += ["--print-timeout", f"{max(3, int(remaining))}s"]
            except Exception as exc:
                return False, "", f"Không dựng được lệnh agy: {_redact(exc)}", "cli_error"
            try:
                with tempfile.TemporaryDirectory(prefix="rvp_ai_probe_") as td:
                    res = subprocess.run(
                        cmd,
                        cwd=td,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=max(3.0, remaining),
                        creationflags=0x08000000 if os.name == "nt" else 0,
                    )
            except subprocess.TimeoutExpired:
                return False, "", f"agy không phản hồi sau {timeout:.0f}s (timeout).", "timeout"
            out = (res.stdout or "").strip()
            err = (res.stderr or "").strip()
            if res.returncode != 0:
                detail = _redact((err or out or f"exit code {res.returncode}").strip())
                low = detail.lower()
                code = "agy_error"
                if any(w in low for w in ("timed out", "timeout", "deadline")):
                    code = "timeout"
                elif any(w in low for w in ("login", "log in", "not logged", "sign in", "unauthenticated", "unauthorized", "auth")):
                    code = "not_logged_in"
                elif any(w in low for w in ("quota", "rate limit", "resource exhausted", "usage limit", "limit reached")):
                    code = "quota_exceeded"
                return False, "", f"agy lỗi (code {res.returncode}): {detail[-300:]}", code
            ok, txt, err_msg = _parse_agy_envelope(out)
            if not ok:
                low = (err_msg or "").lower()
                code = "not_logged_in" if any(w in low for w in ("login", "auth", "sign in", "unauthorized")) else "agy_error"
                return False, "", _redact(err_msg)[-300:], code
            return True, txt, "", ""
        except Exception as exc:
            return False, "", _redact(exc)[-300:], "agy_error"

    def _run_quota() -> dict[str, Any] | None:
        if not include_quota:
            return None
        try:
            return AntigravityProcessor.get_quota_status(timeout=max(6, min(12, int(timeout) - 1)))
        except Exception:
            return None

    prompt_res: tuple[bool, str, str, str] = (False, "", "agy probe không chạy.", "agy_error")
    quota_res: dict[str, Any] | None = None
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        # Chạy prompt thử + đọc /usage song song để không cộng dồn thời gian.
        fut_p = pool.submit(_run_prompt)
        fut_q = pool.submit(_run_quota) if include_quota else None
        prompt_res = fut_p.result(timeout=max(6.0, float(timeout) + 1.5))
        if fut_q is not None:
            try:
                quota_res = fut_q.result(timeout=2.0)
            except Exception:
                quota_res = None
    except Exception as exc:
        prompt_res = (False, "", _redact(exc)[-300:], "timeout" if "time" in str(exc).lower() else "agy_error")
    finally:
        # Không chờ thread quota nếu prompt đã trả kết quả (tránh cộng thêm 8-10s khi AGY lỗi nhanh).
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    latency_ms = int((time.perf_counter() - t0) * 1000)
    model = str(model_box.get("model") or fallback_model)
    ok, txt, err_detail, err_code = prompt_res
    quota_str = ""
    quota_low = False
    if isinstance(quota_res, dict) and quota_res.get("ok"):
        pcts = [p for p in (quota_res.get("gemini_5h"), quota_res.get("gemini_week")) if isinstance(p, (int, float))]
        bits: list[str] = []
        if isinstance(quota_res.get("gemini_5h"), (int, float)):
            bits.append(f"5h {quota_res['gemini_5h']}%")
        if isinstance(quota_res.get("gemini_week"), (int, float)):
            bits.append(f"week {quota_res['gemini_week']}%")
        if not bits:
            rows = quota_res.get("rows") or []
            for r in rows[:2]:
                if isinstance(r, dict) and r.get("raw_pct"):
                    bits.append(f"{r.get('group', '')} {r.get('window', '')} {r.get('raw_pct')}".strip())
        quota_str = " · ".join(bits)
        quota_low = any(float(p) <= 5.0 for p in pcts)
    if not ok:
        return ProbeResult(
            "agy", False, "fail", latency_ms=latency_ms, model=model,
            detail=_one_line(err_detail or "agy probe thất bại.", 600), error_code=err_code,
            quota=quota_str, capabilities=CAPABILITIES["agy"],
        )
    detail = f"OK ({model})"
    if quota_str:
        detail += f" · Quota {quota_str}"
    if quota_low:
        detail += " · ⚠️ quota thấp"
    return ProbeResult(
        "agy", True, "warn" if quota_low else "ok", latency_ms=latency_ms,
        model=model, detail=detail, quota=quota_str, capabilities=CAPABILITIES["agy"],
    )


# ---------------------------------------------------------------------------
# AgentRouter probe
# ---------------------------------------------------------------------------
def _extract_text_from_agentrouter_response(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    if isinstance(data.get("choices"), list) and data["choices"]:
        ch = data["choices"][0] or {}
        msg = ch.get("message") or {}
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("text") is not None:
                        parts.append(str(part.get("text")))
                    elif isinstance(part.get("content"), str):
                        parts.append(part["content"])
                elif isinstance(part, str):
                    parts.append(part)
            txt = "".join(parts).strip()
            if txt:
                return txt
        if isinstance(ch.get("text"), str) and ch["text"].strip():
            return ch["text"].strip()
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()
    chunks: list[str] = []
    for item in (data.get("output") or []):
        if not isinstance(item, dict):
            continue
        for c in (item.get("content") or []):
            if isinstance(c, dict) and c.get("type") in ("output_text", "text") and c.get("text"):
                chunks.append(str(c["text"]))
    return "\n".join(chunks).strip()


def _looks_like_vision_unsupported(status_code: int, body_low: str) -> bool:
    if status_code not in (400, 415, 422, 500):
        return False
    if any(w in body_low for w in ("model not found", "model_not_found", "unknown model", "invalid model", "does not exist")):
        return False
    return any(
        w in body_low
        for w in (
            "image", "vision", "multimodal", "content type", "content-type",
            "image_url", "input_image", "invalid", "unsupported", "format", "type",
        )
    )


def _build_custom_probe_payload(
    api_style: str, mode: str, model: str, prompt: str, img_uri: str
) -> dict[str, Any]:
    if api_style == "chat":
        if mode == "vision":
            content: Any = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": img_uri}},
            ]
        else:
            content = prompt
        return {
            "model": model,
            "messages": [{"role": "user", "content": content}],
        }
    if mode == "vision":
        in_content: list[dict[str, Any]] = [
            {"type": "input_text", "text": prompt},
            {"type": "input_image", "image_url": img_uri},
        ]
    else:
        in_content = [{"type": "input_text", "text": prompt}]
    return {
        "model": model,
        "input": [{"role": "user", "content": in_content}],
    }


def _probe_custom(provider: str, cfg: dict[str, Any], timeout: float) -> ProbeResult:
    t0 = time.perf_counter()
    cp = get_custom_provider(provider, cfg)
    if cp is None:
        return ProbeResult(
            provider, False, "skip", detail="API tùy chỉnh không tồn tại hoặc đã bị xóa.",
            error_code="not_found", capabilities=("text", "vision"),
        )
    model = str(cp.get("model") or "").strip()
    base_url = str(cp.get("base_url") or "").strip()
    api_key = str(cp.get("api_key") or "").strip()
    if not base_url or not model:
        return ProbeResult(
            provider, False, "skip", model=model, error_code="no_config",
            detail="Thiếu URL hoặc Model của API tùy chỉnh.",
            capabilities=("text", "vision"),
        )
    try:
        import requests
    except Exception as exc:
        return ProbeResult(
            provider, False, "fail", model=model, error_code="import_error",
            detail=f"Thiếu requests: {_redact(exc)}", capabilities=("text", "vision"),
        )
    prompt = 'Reply with ONLY valid JSON, no explanation: {"ok": true}'
    probe_img_uri = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAI0lEQVR4nGM8ISfHQApgIkk1w6gG4gATkergYFQDMYDkUAIATx8BJM/4Cn4AAAAASUVORK5CYII="
    )
    headers = {"Content-Type": "application/json", "User-Agent": "ReviewVideoPro/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    read_t = max(4.0, min(30.0, float(timeout) - 2.0))
    candidates = custom_endpoint_candidates(base_url)
    if not candidates:
        return ProbeResult(
            provider, False, "fail", model=model, error_code="bad_url",
            detail="URL API tùy chỉnh không hợp lệ.", capabilities=("text", "vision"),
        )
    last_err = ""
    last_code = "custom_error"
    for mode in ("vision", "text"):
        endpoint_not_found = False
        for ep_url, ep_style in candidates:
            payload = _build_custom_probe_payload(ep_style, mode, model, prompt, probe_img_uri)
            try:
                r = requests.post(
                    ep_url, headers=headers, json=payload,
                    timeout=(min(4.0, read_t), read_t),
                )
            except Exception as exc:
                msg = redact_secret(exc, api_key)[:320]
                latency_ms = int((time.perf_counter() - t0) * 1000)
                code = "timeout" if "time" in msg.lower() else "network_error"
                return ProbeResult(
                    provider, False, "fail", latency_ms=latency_ms, model=model,
                    detail=_one_line(msg, 600), error_code=code,
                    capabilities=("text", "vision"),
                )
            if r.status_code == 200:
                try:
                    data = r.json()
                except Exception:
                    data = {}
                txt = _extract_text_from_agentrouter_response(data)
                if not txt:
                    last_err = "API tùy chỉnh trả phản hồi rỗng."
                    last_code = "empty_response"
                    break
                latency_ms = int((time.perf_counter() - t0) * 1000)
                caps = ("text", "vision") if mode == "vision" else ("text",)
                status = "ok" if mode == "vision" else "warn"
                detail = (
                    f"OK ({model})"
                    if mode == "vision"
                    else f"OK ({model}) · chỉ TEXT (model không nhận ảnh)"
                )
                return ProbeResult(
                    provider, True, status, latency_ms=latency_ms, model=model,
                    detail=detail, capabilities=caps,
                )
            body = redact_secret((r.text or "")[:320], api_key)
            low = body.lower()
            if r.status_code in (404, 405) and not any(
                w in low for w in ("model", "deployment", "unauthorized", "api key", "api_key")
            ):
                last_err = f"HTTP {r.status_code} (sai endpoint {ep_url}): {body[:200]}"
                last_code = "endpoint_not_found"
                endpoint_not_found = True
                continue
            if mode == "vision" and _looks_like_vision_unsupported(r.status_code, low):
                last_err = f"HTTP {r.status_code} (model không hỗ trợ ảnh): {body[:200]}"
                last_code = "vision_unsupported"
                break
            if r.status_code in (401, 402, 403):
                last_err = f"HTTP {r.status_code} (API key lỗi/hết hạn): {body[:200]}"
                last_code = "auth_error"
            elif r.status_code == 429:
                last_err = f"HTTP {r.status_code} (rate limit): {body[:200]}"
                last_code = "rate_limit"
            elif r.status_code >= 500:
                last_err = f"HTTP {r.status_code} (server lỗi): {body[:200]}"
                last_code = "server_error"
            elif r.status_code == 404 or ("model" in low and any(
                w in low for w in ("not found", "not supported", "does not exist", "invalid")
            )):
                last_err = f"HTTP {r.status_code} (model không khả dụng): {body[:200]}"
                last_code = "model_error"
            else:
                last_err = f"HTTP {r.status_code}: {body[:220]}"
                last_code = "http_error"
            break
        if mode == "vision" and last_code == "vision_unsupported":
            continue
        if last_code == "vision_unsupported":
            break
        if mode == "vision" and endpoint_not_found:
            break
        break
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return ProbeResult(
        provider, False, "fail", latency_ms=latency_ms, model=model,
        detail=_one_line(last_err or "API tùy chỉnh probe thất bại.", 600),
        error_code=last_code, capabilities=("text", "vision"),
    )


def _probe_agentrouter(cfg: dict[str, Any], timeout: float) -> ProbeResult:
    t0 = time.perf_counter()
    keys = _keys_from_cfg(cfg, "agentrouter_api_key", "agentrouter_api_keys")
    model = str(cfg.get("agentrouter_model") or "deepseek-v4.1-flash").strip()
    base_url = str(cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1").strip().rstrip("/")
    if not keys:
        return ProbeResult("agentrouter", False, "skip", model=model, error_code="no_key",
                           detail="Chưa cấu hình key AgentRouter.", capabilities=CAPABILITIES["agentrouter"])
    try:
        import requests
    except Exception as exc:
        return ProbeResult("agentrouter", False, "fail", model=model, error_code="import_error",
                           detail=f"Thiếu requests: {_redact(exc)}", capabilities=CAPABILITIES["agentrouter"])

    prompt = 'Reply with ONLY valid JSON, no explanation: {"ok": true}'
    # Ảnh PNG 16×16 đỏ: probe thật khả năng nhận ảnh (Vision) của AgentRouter, không chỉ text.
    probe_img_uri = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAI0lEQVR4nGM8ISfHQApgIkk1w6gG4gATkergYFQDMYDkUAIATx8BJM/4Cn4AAAAASUVORK5CYII="
    )
    is_chat = "deepseek" in model.lower()
    if is_chat:
        url = f"{base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": probe_img_uri}},
                ],
            }],
            "max_tokens": 256,
        }
    else:
        url = f"{base_url}/responses"
        payload = {
            "model": model,
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": probe_img_uri},
                ],
            }],
            "reasoning": {"effort": "low"},
        }
    headers = {
        "Authorization": "Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "codex_cli_rs/0.172.0",
    }
    read_t = max(4.0, min(12.0, float(timeout) - 2.0))
    deadline = t0 + max(3.0, float(timeout))
    last_err = ""
    last_code = "ar_error"
    for idx, key in enumerate(keys, start=1):
        remaining = deadline - time.perf_counter()
        if idx > 1 and remaining <= 1.5:
            last_err = last_err or f"Hết thời gian kiểm tra ({timeout:.0f}s) sau {idx - 1} key."
            break
        hdrs = dict(headers)
        hdrs["Authorization"] = f"Bearer {key.strip()}"
        tail = key.strip()[-6:] if len(key.strip()) >= 6 else "***"
        req_read_t = max(2.0, min(read_t, remaining)) if remaining > 0 else read_t
        try:
            r = requests.post(url, headers=hdrs, json=payload, timeout=(min(3.0, req_read_t), req_read_t))
        except Exception as exc:
            last_err = _redact(exc)[:300]
            last_code = "timeout" if "time" in last_err.lower() else "network_error"
            # Loi mang/server khong phai loi key -> khong quay vong key, fail nhanh.
            if last_code == "timeout" or any(w in last_err.lower() for w in ("connection", "proxy", "ssl", "resolve", "nameresolution")):
                break
            continue
        if r.status_code == 200:
            try:
                data = r.json()
            except Exception:
                data = {}
            txt = _extract_text_from_agentrouter_response(data)
            if not txt:
                last_err = "Phản hồi rỗng từ AgentRouter."
                last_code = "empty_response"
                # Phản hồi rỗng không phải lỗi key -> không quay vòng cả pool key.
                break
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return ProbeResult(
                "agentrouter", True, "ok", latency_ms=latency_ms, model=model,
                detail=f"Key #{idx}/{len(keys)} OK (...{tail}) → {txt[:80]}",
                key_tail=tail, capabilities=CAPABILITIES["agentrouter"],
            )
        body = _redact((r.text or "")[:320])
        low = body.lower()
        if r.status_code == 400 and "content-blocked" in low:
            last_err = f"HTTP 400 content-blocked (WAF) — {body[:160]}"
            last_code = "content_blocked"
            break
        if r.status_code in (401, 402, 403, 429) or any(
            w in low for w in ("quota", "balance", "unauthorized", "invalid_api_key", "invalid key", "rate_limit", "rate limit", "inactive")
        ):
            last_err = f"HTTP {r.status_code} (key lỗi/hết hạn): {body[:180]}"
            last_code = "key_error"
            continue
        if r.status_code == 404 or ("model" in low and any(w in low for w in ("not supported", "not found", "does not exist"))):
            last_err = f"HTTP {r.status_code} (model không khả dụng): {body[:200]}"
            last_code = "model_error"
            break
        if r.status_code >= 500:
            last_err = f"HTTP {r.status_code} (server lỗi): {body[:180]}"
            last_code = "server_error"
            break
        last_err = f"HTTP {r.status_code}: {body[:220]}"
        last_code = "http_error"
        break
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return ProbeResult(
        "agentrouter", False, "fail", latency_ms=latency_ms, model=model,
        detail=_one_line(last_err or "AgentRouter probe thất bại.", 600), error_code=last_code,
        capabilities=CAPABILITIES["agentrouter"],
    )


# ---------------------------------------------------------------------------
# XingchiAPI probe
# ---------------------------------------------------------------------------
def _xingchi_model_for_key(requests_mod, key: str, base_url: str, cfg: dict[str, Any], timeout: float) -> tuple[str, bool]:
    """Detect a GPT-family model id for this key. Returns (model, detected_from_server)."""
    pref = str(cfg.get("codex_preferred_model") or "gpt-6.3-astra").strip() or "gpt-6.3-astra"
    if timeout <= 1.0:
        return pref, False
    t_read = max(2.0, min(8.0, float(timeout)))
    try:
        r = requests_mod.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {key}", "User-Agent": "codex_cli_rs/0.174.0"},
            timeout=(min(3.0, t_read), t_read),
        )
        if r.status_code == 200:
            items = (r.json() or {}).get("data") or []
            ids = [str(m.get("id") or "").strip() for m in items if isinstance(m, dict) and m.get("id")]
            gpt_ids = [m for m in ids if not m.lower().startswith("claude")]
            pool = gpt_ids or ids
            if pool:
                astra = [m for m in pool if "astra" in m.lower()]
                return (astra[0] if astra else pool[0]), True
    except Exception:
        pass
    return pref, False


def _xingchi_sse_text(r) -> str:
    chunks: list[str] = []
    fallback_full = ""
    for raw_line in r.iter_lines(decode_unicode=False):
        if not raw_line:
            continue
        ln = raw_line.decode("utf-8", errors="replace").strip()
        if not ln.startswith("data:"):
            continue
        d_str = ln[5:].strip()
        if not d_str or d_str == "[DONE]":
            continue
        try:
            ev = json.loads(d_str)
        except Exception:
            continue
        if ev.get("sub2api_placeholder"):
            continue
        ev_type = str(ev.get("type") or "")
        if ev_type == "response.output_text.delta" and ev.get("delta"):
            chunks.append(str(ev["delta"]))
        elif ev_type == "response.output_text.done" and ev.get("text") and not chunks:
            fallback_full = str(ev["text"])
        elif ev_type == "response.completed" and not chunks and not fallback_full:
            resp_obj = ev.get("response") or {}
            for item in (resp_obj.get("output") or []):
                for c in (item.get("content") or []):
                    if isinstance(c, dict) and c.get("text"):
                        chunks.append(str(c["text"]))
        elif ev_type in ("error", "response.failed"):
            err_obj = ev.get("error") or (ev.get("response") or {}).get("error") or {}
            e_code = str(err_obj.get("code") or "")
            e_msg = str(err_obj.get("message") or str(ev)[:240])
            raise RuntimeError(f"stream lỗi ({e_code or ev_type}): {e_msg[:240]}")
    return ("".join(chunks) or fallback_full).strip()


def _probe_xingchi(cfg: dict[str, Any], timeout: float) -> ProbeResult:
    t0 = time.perf_counter()
    keys = _keys_from_cfg(cfg, "codex_api_key", "codex_api_keys")
    if not keys:
        # Fallback giong LLMClient: doc token trong ~/.codex/config.toml neu co.
        try:
            cfg_toml = os.path.join(os.path.expanduser("~"), ".codex", "config.toml")
            if os.path.isfile(cfg_toml):
                for ln in open(cfg_toml, "r", encoding="utf-8", errors="ignore").read().splitlines():
                    if "experimental_bearer_token" in ln and "=" in ln:
                        tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                        if tok:
                            keys = [tok]
                            break
        except Exception:
            pass
    base_url = str(cfg.get("codex_base_url") or "https://api.xingchiapi.com/v1").strip().rstrip("/")
    pref = str(cfg.get("codex_preferred_model") or "gpt-6.3-astra").strip() or "gpt-6.3-astra"
    if not keys:
        return ProbeResult("xingchi", False, "skip", model=pref, error_code="no_key",
                           detail="Chưa cấu hình key XingchiAPI.", capabilities=CAPABILITIES["xingchi"])
    try:
        import requests
    except Exception as exc:
        return ProbeResult("xingchi", False, "fail", model=pref, error_code="import_error",
                           detail=f"Thiếu requests: {_redact(exc)}", capabilities=CAPABILITIES["xingchi"])

    read_t = max(4.0, min(12.0, float(timeout) - 2.0))
    deadline = t0 + max(3.0, float(timeout))
    shared_detected_model = ""
    saved_models = cfg.get("codex_key_models") or {}
    last_err = ""
    last_code = "xc_error"
    last_model = pref
    for idx, key in enumerate(keys, start=1):
        key = key.strip()
        tail = key[-6:] if len(key) >= 6 else "***"
        remaining = deadline - time.perf_counter()
        if idx > 1 and remaining <= 1.5:
            last_err = last_err or f"Hết thời gian kiểm tra ({timeout:.0f}s) sau {idx - 1} key."
            break
        model = ""
        if isinstance(saved_models, dict) and str(saved_models.get(key) or "").strip():
            model = str(saved_models[key]).strip()
        elif shared_detected_model:
            model = shared_detected_model
        else:
            model, detected = _xingchi_model_for_key(
                requests, key, base_url, cfg, max(3.0, remaining),
            )
            if detected:
                shared_detected_model = model
        last_model = model
        payload = {
            "model": model,
            "instructions": "Return ONLY valid JSON.",
            "input": [{"role": "user", "content": 'Reply with ONLY: {"ok": true}'}],
            "reasoning": {"effort": "low"},
            "store": False,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "codex_cli_rs/0.174.0",
        }
        req_read_t = max(2.0, min(read_t, remaining)) if remaining > 0 else read_t
        try:
            with requests.post(
                f"{base_url}/responses", headers=headers, json=payload,
                timeout=(min(3.0, req_read_t), req_read_t), stream=True,
            ) as r:
                if r.status_code != 200:
                    body = _redact((r.text or "")[:280])
                    low = body.lower()
                    if r.status_code in (401, 402, 403, 429) or any(
                        w in low for w in ("user_inactive", "not active", "insufficient", "quota", "balance", "unauthorized", "invalid_api_key", "rate_limit", "rate limit")
                    ):
                        last_err = f"HTTP {r.status_code} (key lỗi/hết hạn): {body[:180]}"
                        last_code = "key_error"
                        continue
                    if r.status_code >= 500 or any(w in low for w in ("temporarily unavailable", "upstream", "overloaded", "server_error", "timed out")):
                        last_err = f"HTTP {r.status_code} (server lỗi): {body[:180]}"
                        last_code = "server_error"
                        break
                    if r.status_code == 404 or "model" in low:
                        last_err = f"HTTP {r.status_code} (model lỗi): {body[:180]}"
                        last_code = "model_error"
                        break
                    last_err = f"HTTP {r.status_code}: {body[:200]}"
                    last_code = "http_error"
                    break
                try:
                    ctype = str(r.headers.get("Content-Type") or "").lower()
                except Exception:
                    ctype = ""
                if "application/json" in ctype and "event-stream" not in ctype:
                    try:
                        txt = _extract_text_from_agentrouter_response(r.json())
                    except Exception:
                        txt = ""
                else:
                    txt = _xingchi_sse_text(r)
                if not txt:
                    last_err = "XingchiAPI trả phản hồi rỗng."
                    last_code = "empty_response"
                    # Phản hồi rỗng không phải lỗi key -> fail nhanh, không thử cả pool key.
                    break
                latency_ms = int((time.perf_counter() - t0) * 1000)
                return ProbeResult(
                    "xingchi", True, "ok", latency_ms=latency_ms, model=model,
                    detail=f"Key #{idx}/{len(keys)} OK (...{tail}) · {model} → {txt[:80]}",
                    key_tail=tail, capabilities=CAPABILITIES["xingchi"],
                )
        except Exception as exc:
            msg = _redact(exc)[:280]
            low = msg.lower()
            if "stream lỗi" in low or any(w in low for w in ("upstream", "overloaded", "server_error", "503", "502", "504", "rate_limit", "timeout", "try again")):
                last_err = msg
                last_code = "server_error"
                break
            last_err = msg
            last_code = "network_error"
            break
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return ProbeResult(
        "xingchi", False, "fail", latency_ms=latency_ms, model=last_model,
        detail=_one_line(last_err or "XingchiAPI probe thất bại.", 600), error_code=last_code,
        capabilities=CAPABILITIES["xingchi"],
    )


# ---------------------------------------------------------------------------
# Public probe API
# ---------------------------------------------------------------------------
def _probe_provider_raw(provider: str, cfg: dict[str, Any], timeout: float, include_quota: bool = True) -> ProbeResult:
    if provider == "agy":
        return _probe_agy(cfg, timeout, include_quota=include_quota)
    if provider == "agentrouter":
        return _probe_agentrouter(cfg, timeout)
    if provider == "xingchi":
        return _probe_xingchi(cfg, timeout)
    if str(provider).startswith(CUSTOM_PREFIX):
        return _probe_custom(provider, cfg, timeout)
    return ProbeResult(provider, False, "skip", detail="Provider không hỗ trợ preflight.", error_code="unsupported")


def probe_provider(
    provider: str,
    cfg: dict[str, Any] | None = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    force: bool = False,
    include_quota: bool = True,
) -> ProbeResult:
    cfg = cfg if cfg is not None else _load_cfg()
    provider = str(provider or "").strip().lower()
    ck = _cache_key(provider, cfg)
    if not force:
        with _CACHE_LOCK:
            cached = _CACHE.get(ck)
        if cached is not None and (time.time() - cached.checked_at) <= CACHE_TTL_SEC:
            return replace(cached, from_cache=True)
    res = _probe_provider_raw(provider, cfg, timeout, include_quota=include_quota)
    res.checked_at = time.time()
    res.from_cache = False
    if res.capabilities == ():
        res.capabilities = provider_capabilities(provider, cfg)
    with _CACHE_LOCK:
        _CACHE[ck] = replace(res, from_cache=False)
    return res


def probe_all(
    cfg: dict[str, Any] | None = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    force: bool = False,
    include_quota: bool = True,
) -> dict[str, ProbeResult]:
    cfg = cfg if cfg is not None else _load_cfg()
    ids = provider_ids(cfg)
    out: dict[str, ProbeResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(len(ids), 12))) as pool:
        futs = {
            p: pool.submit(probe_provider, p, cfg, timeout, force, include_quota)
            for p in ids
        }
        for p, fut in futs.items():
            try:
                out[p] = fut.result(timeout=max(6.0, float(timeout) + 2.0))
            except Exception as exc:
                code = "timeout" if "time" in str(exc).lower() else "probe_error"
                out[p] = ProbeResult(
                    p, False, "fail", detail=f"Probe lỗi: {_redact(exc)[-200:]}",
                    error_code=code, capabilities=provider_capabilities(p, cfg),
                )
    return out


def cached_result(provider: str, cfg: dict[str, Any] | None = None) -> ProbeResult | None:
    """Return cached probe result (even if slightly expired) for UI status display only."""
    try:
        cfg = cfg if cfg is not None else _load_cfg()
        with _CACHE_LOCK:
            res = _CACHE.get(_cache_key(provider, cfg))
        if res is not None and (time.time() - res.checked_at) <= CACHE_TTL_SEC:
            return replace(res, from_cache=True)
    except Exception:
        pass
    return None


def cached_results(cfg: dict[str, Any] | None = None) -> dict[str, ProbeResult]:
    out: dict[str, ProbeResult] = {}
    try:
        cfg = cfg if cfg is not None else _load_cfg()
        for p in provider_ids(cfg):
            r = cached_result(p, cfg)
            if r is not None:
                out[p] = r
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Route session
# ---------------------------------------------------------------------------
@dataclass
class RouteSession:
    primary: str
    strict: bool
    order: list[str]
    results: dict[str, ProbeResult]
    routes: dict[str, str] = field(default_factory=dict)
    failed: set[str] = field(default_factory=set)
    waf_hit: bool = False
    error: str = ""
    created_at: float = field(default_factory=time.time)
    config_sig: str = ""
    capabilities: dict[str, tuple[str, ...]] = field(default_factory=dict)
    all_providers: tuple[str, ...] = ()
    labels: dict[str, str] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        return bool(self.routes.get("text")) and bool(self.routes.get("vision"))

    @property
    def text_provider(self) -> str:
        return self.routes.get("text", "")

    @property
    def vision_provider(self) -> str:
        return self.routes.get("vision", "")

    def provider_for(self, capability: str = "text") -> str:
        with self._lock:
            return self.routes.get(str(capability or "text").lower(), "")

    def note_waf_hit(self) -> None:
        with self._lock:
            self.waf_hit = True

    def _label(self, provider: str) -> str:
        if provider in self.labels:
            return self.labels[provider]
        return provider_label(provider)

    def _caps(self, provider: str) -> tuple[str, ...]:
        if provider in self.capabilities:
            return self.capabilities[provider]
        return provider_capabilities(provider)

    def mark_failed(self, provider: str, reason: str = "") -> list[tuple[str, str, str]]:
        """Mark provider dead for this job and advance TEXT/VISION routes.

        In strict mode routes become empty (no automatic fallback). In auto mode each
        affected route advances to the next healthy provider in `order` that supports
        the capability. Returns list of `(capability, old_provider, new_provider)`.
        """
        changes: list[tuple[str, str, str]] = []
        with self._lock:
            self.failed.add(provider)
            for cap in ("text", "vision"):
                if self.routes.get(cap) != provider:
                    continue
                old = provider
                if self.strict:
                    nxt = ""
                else:
                    nxt = ""
                    for p in self.order:
                        if p == provider or p in self.failed:
                            continue
                        if cap not in self._caps(p):
                            continue
                        r = self.results.get(p)
                        if r is not None and r.ok:
                            nxt = p
                            break
                self.routes[cap] = nxt
                changes.append((cap, old, nxt))
        return changes

    def set_route(self, capability: str, provider: str) -> None:
        with self._lock:
            self.routes[str(capability).lower()] = provider

    def fallback_labels(self) -> str:
        labels = [self._label(p) for p in self.order]
        return " → ".join(labels)

    def summary_lines(self) -> list[str]:
        mode = "STRICT" if self.strict else "AUTO"
        text_lbl = self._label(self.text_provider) if self.text_provider else "—"
        vis_lbl = self._label(self.vision_provider) if self.vision_provider else "—"
        lines: list[str] = []
        prim_res = self.results.get(self.primary)
        if (not self.strict) and self.text_provider and self.text_provider != self.primary:
            why = prim_res.short_detail() if prim_res is not None else "không khả dụng"
            lines.append(
                f"🛟 [AI Preflight] AI đã chọn ({self._label(self.primary)}) không khả dụng ({why}) "
                f"→ tự chuyển TEXT sang {text_lbl} cho job này."
            )
        lines.append(
            f"🧪 [AI Preflight] Chế độ={mode} | Chọn ban đầu={self._label(self.primary)} | "
            f"TEXT={text_lbl} | VISION={vis_lbl} | Thứ tự ưu tiên: {self.fallback_labels()}"
        )
        probe_bits = []
        ids = self.all_providers or tuple(self.results.keys()) or tuple(self.order)
        for p in ids:
            r = self.results.get(p)
            if r is None:
                probe_bits.append(f"{self._label(p)}: ⚪ chưa kiểm tra")
            else:
                ms = f" {r.latency_ms / 1000.0:.1f}s" if r.latency_ms else ""
                probe_bits.append(f"{self._label(p)}: {r.icon}{ms} — {r.short_detail()}")
        lines.append("🧪 [AI Preflight] " + " | ".join(probe_bits))
        if self.error:
            lines.append(f"⛔ [AI Preflight] {self.error}")
        return lines


def _missing_route_error(
    cfg: dict[str, Any], primary: str, strict: bool, results: dict[str, ProbeResult],
    missing_caps: list[str],
) -> str:
    ids = list(provider_ids(cfg))
    if primary and primary not in ids:
        ids.append(primary)
    if strict and primary in ids:
        pr = results.get(primary)
        if pr is None or not pr.ok:
            why = pr.short_detail() if pr is not None else "chưa kiểm tra"
            return (
                f"Chế độ Strict: AI đã chọn ({provider_label(primary, cfg)}) không khả dụng — {why}. "
                "Hãy sửa kết nối/key hoặc tắt Strict để tự động fallback."
            )
    parts: list[str] = []
    for cap in missing_caps:
        cap_lbl = "TEXT" if cap == "text" else "VISION"
        reasons = []
        for p in ids:
            r = results.get(p)
            caps = r.capabilities if (r is not None and r.capabilities) else provider_capabilities(p, cfg)
            if cap not in caps:
                continue
            if r is None:
                reasons.append(f"{provider_label(p, cfg)} ⚪ chưa kiểm tra")
            else:
                ms = f" {r.latency_ms / 1000.0:.1f}s" if r.latency_ms else ""
                reasons.append(f"{provider_label(p, cfg)} {r.icon}{ms}: {r.short_detail()}")
        parts.append(f"Thiếu AI cho {cap_lbl}: " + "; ".join(reasons))
    return " | ".join(parts) or "Không có AI khả dụng sau preflight."


def plan_routes(
    cfg: dict[str, Any] | None = None,
    strict: bool | None = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    force: bool = False,
    results: dict[str, ProbeResult] | None = None,
    require_vision: bool = True,
) -> RouteSession:
    """Probe providers (or reuse results) and build a sticky RouteSession for one job."""
    cfg = cfg if cfg is not None else _load_cfg()
    primary = resolve_primary_provider(cfg)
    strict_mode = is_strict_mode(cfg) if strict is None else bool(strict)
    config_sig = route_config_signature(cfg)
    ids = list(provider_ids(cfg))
    if primary not in ids and not str(primary).startswith(CUSTOM_PREFIX):
        # Legacy backend (claude/gemini/openai...): khong co preflight rieng, khong probe cac provider
        # va giu nguyen hanh vi cu.
        return RouteSession(
            primary=primary, strict=strict_mode, order=[primary], results={},
            routes={"text": primary, "vision": primary}, config_sig=config_sig,
        )
    if primary not in ids:
        # API tùy chỉnh đã chọn nhưng chưa có trong config (bị xóa): vẫn probe để báo lỗi rõ ràng.
        ids.append(primary)
    res_map = results if results is not None else probe_all(cfg, timeout=timeout, force=force)
    results_norm: dict[str, ProbeResult] = {}
    caps_map: dict[str, tuple[str, ...]] = {}
    labels_map: dict[str, str] = {}
    for p in ids:
        base_caps = provider_capabilities(p, cfg)
        labels_map[p] = provider_label(p, cfg)
        r = res_map.get(p)
        if r is None:
            r = ProbeResult(p, False, "skip", detail="Chưa kiểm tra.", error_code="not_probed",
                            capabilities=base_caps)
        results_norm[p] = r
        if r.ok and r.capabilities:
            caps_map[p] = r.capabilities
        else:
            caps_map[p] = base_caps

    order = fallback_order_for(primary, cfg)
    if primary and primary not in order:
        order.insert(0, primary)

    def _healthy(provider: str) -> bool:
        r = results_norm.get(provider)
        return bool(r is not None and r.ok)

    text_candidates = [p for p in order if "text" in caps_map.get(p, ()) and _healthy(p)]
    vision_candidates = [p for p in order if "vision" in caps_map.get(p, ()) and _healthy(p)]

    if strict_mode:
        if "text" in caps_map.get(primary, ()) and _healthy(primary):
            text_route = primary
        else:
            text_route = ""
        if "vision" in caps_map.get(primary, ()):
            # AI da chon co Vision: strict bat buoc dung dung no.
            vision_route = primary if _healthy(primary) else ""
        else:
            # AI da chon khong co Vision: bat buoc can 1 provider Vision phu tro.
            vision_route = vision_candidates[0] if vision_candidates else ""
    else:
        text_route = text_candidates[0] if text_candidates else ""
        vision_route = vision_candidates[0] if vision_candidates else ""

    routes = {"text": text_route, "vision": vision_route}
    missing = []
    if not text_route:
        missing.append("text")
    if require_vision and not vision_route:
        missing.append("vision")
    error = _missing_route_error(cfg, primary, strict_mode, results_norm, missing) if missing else ""
    return RouteSession(
        primary=primary,
        strict=strict_mode,
        order=order,
        results=results_norm,
        routes=routes,
        error=error,
        config_sig=config_sig,
        capabilities=caps_map,
        all_providers=tuple(ids),
        labels=labels_map,
    )


def preflight_ai_route_for_job(pipe: Any, ai_backend: str, log_line: Any = None, force: bool = True):
    """Kiểm tra AI thật đầu job, chọn route TEXT/VISION và khóa cho cả job.

    - Auto: chọn provider khỏe nhất (ưu tiên AI đã chọn) + 1 lần failover giữa job.
    - Strict: chỉ route tới AI đã chọn; nếu chết thì raise ngay trước khi tải/gọi AI.
    Trả về RouteSession đã gắn vào `pipe.llm`, hoặc None nếu rơi về cơ chế cũ.
    """
    emit = log_line if callable(log_line) else (lambda *_a, **_k: None)
    llm = getattr(pipe, "llm", None)
    try:
        route_session = plan_routes(force=force)
    except Exception as pf_exc:
        emit(
            f"⚠️ [AI Preflight] Không chạy được kiểm tra AI ({pf_exc}) — dùng cơ chế fallback cũ."
        )
        try:
            if llm is not None:
                llm.set_route_session(None)
        except Exception:
            pass
        return None
    if route_session is None:
        return None
    for _pf_line in route_session.summary_lines():
        emit(_pf_line)
    if not route_session.ok:
        raise RuntimeError(
            f"AI Preflight thất bại trước khi xử lý video: "
            f"{route_session.error or 'không có route TEXT/VISION khả dụng'}"
        )
    try:
        if llm is not None:
            llm.set_route_session(route_session, backend=ai_backend)
    except Exception as route_exc:
        emit(
            f"⚠️ [AI Preflight] Không gắn được route vào pipeline ({route_exc}) — dùng fallback cũ."
        )
        try:
            if llm is not None:
                llm.set_route_session(None)
        except Exception:
            pass
        return None
    return route_session


def format_status_line(results: dict[str, ProbeResult]) -> str:
    """Compact one-line status for UI settings panel."""
    bits: list[str] = []
    try:
        ids = list(provider_ids())
    except Exception:
        ids = list(PROVIDERS)
    for p in (results or {}):
        if p not in ids:
            ids.append(p)
    for p in ids:
        r = results.get(p)
        if r is None:
            bits.append(f"{provider_label(p)} ⚪")
        else:
            ms = f" {r.latency_ms / 1000.0:.1f}s" if r.latency_ms else ""
            bits.append(f"{provider_label(p)} {r.icon}{ms}")
    return " · ".join(bits)
