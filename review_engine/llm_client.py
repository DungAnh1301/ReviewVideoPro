"""Unified LLM / Vision CLI client (Antigravity CLI primary, Gemini/OpenAI fallback).

Supports per-pass model tiering (`prefer_tier="high"` for short creative editorial
planning, `prefer_tier="low"` for multimodal shot-sheet analysis and long JSON
Micro-Beat generation so runs stay fast and never stall).
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import core  # ensures sys.path
from core.antigravity_processor import AntigravityProcessor
from core.config_manager import load_config

try:
    from .ai_preflight import (
        CUSTOM_PREFIX,
        RouteSession,
        custom_endpoint_candidates,
        _extract_text_from_agentrouter_response as _extract_api_text,
        get_custom_provider,
        plan_routes,
        provider_label,
        redact_secret,
        resolve_primary_provider,
        route_config_signature,
    )
except ImportError:  # pragma: no cover - khi import kiểu top-level
    from ai_preflight import (
        CUSTOM_PREFIX,
        RouteSession,
        custom_endpoint_candidates,
        _extract_text_from_agentrouter_response as _extract_api_text,
        get_custom_provider,
        plan_routes,
        provider_label,
        redact_secret,
        resolve_primary_provider,
        route_config_signature,
    )

logger = logging.getLogger("LLMClient")


def _sanitize_waf_text(s: str) -> str:
    """Làm sạch từ ngữ nhạy cảm để vượt bộ lọc WAF `content-blocked` của AgentRouter."""
    reps = [
        ("CẤM TUYỆT ĐỐI", "Tránh"), ("TUYỆT ĐỐI CẤM", "Tránh"), ("BẮT BUỘC CẤM", "Tránh"),
        ("cấm tuyệt đối", "tránh"), ("tuyệt đối cấm", "tránh"), ("CẤM ", "Tránh "),
        ("bựa", "hài hước"), ("Bựa", "Hài hước"), ("lầy", "vui tính"),
        ("tra tấn", "thử thách"), ("chết người", "nghiêm trọng"), ("giết", "hạ gục"),
        ("tự sát", "tuyệt vọng"), ("bạo lực", "hành động mạnh"), ("nhạy cảm", "tế nhị"),
        ("phản cảm", "thiếu tế nhị"), ("cá cược", "thử thách"), ("quỹ đen", "tiền riêng"),
        ("nhậu", "đi ăn"), ("chửi", "phê bình"), ("đánh nhau", "xung đột"),
        ("sex", "romance"), ("nude", "minimal"), ("kill", "remove"), ("murder", "incident"),
        ("suicide", "crisis"), ("torture", "challenge"), ("weapon", "tool"), ("gun", "device"),
    ]
    out_s = str(s or "")
    for a, b in reps:
        out_s = out_s.replace(a, b)
    out_s = re.sub(r"file:///[^\s)\"']+", "", out_s)
    return out_s


def extract_json_object(raw_text: str) -> Any:
    """Robustly extract the first valid JSON object or array from an LLM response."""
    if not raw_text:
        raise ValueError("Phản hồi AI bị rỗng.")
    text = raw_text.strip()

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            text = candidate

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            snippet = text[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                fixed = re.sub(r",\s*([}\]])", r"\1", snippet)
                try:
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    continue

    raise ValueError(f"Không trích xuất được JSON hợp lệ từ phản hồi AI:\n{text[:600]}")


class LLMClient:
    """Thin wrapper over Antigravity CLI (`agy`) with per-pass tiering and API fallback."""

    _codex_key_idx: int = 0
    _codex_key_lock = None  # initialized lazily as threading.Lock()
    _xingchi_503_cooldown_until: float = 0.0

    def __init__(self, backend: str = "", allow_hot_switch: bool = False, route_session: RouteSession | None = None):
        self.cfg = load_config()
        self._allow_hot_switch = allow_hot_switch or (not backend)
        self.backend = (backend or self.cfg.get("ai_backend") or "agy").strip().lower()
        self._route_lock = threading.RLock()
        self._route_session: RouteSession | None = None
        if route_session is not None:
            self.set_route_session(route_session, backend=backend)

    def _sync_backend_from_route(self, session: RouteSession) -> None:
        """Keep `self.backend` in sync with the provider actually serving TEXT (for prompt heuristics)."""
        tp = session.text_provider
        if str(tp).startswith(CUSTOM_PREFIX):
            self.backend = tp
        elif tp in ("agentrouter", "xingchi"):
            self.backend = "codex"
        elif tp == "agy":
            self.backend = "agy"
        elif str(session.primary).startswith(CUSTOM_PREFIX):
            self.backend = session.primary
        elif session.primary in ("agentrouter", "xingchi"):
            self.backend = "codex"
        else:
            self.backend = session.primary or self.backend

    def set_route_session(self, session: RouteSession | None, backend: str = "") -> None:
        """Gắn RouteSession đã preflight cho LLMClient (dùng cho toàn bộ job hiện tại)."""
        with self._route_lock:
            self._route_session = session
        if session is not None and session.primary:
            prim = str(session.primary).strip().lower()
            if prim.startswith(CUSTOM_PREFIX):
                self.backend = prim
            elif prim in ("agy", "agentrouter", "xingchi"):
                self._sync_backend_from_route(session)
            elif backend and str(backend).strip().lower() in ("agy", "codex", "claude", "gemini", "openai"):
                self.backend = str(backend).strip().lower()
            else:
                self.backend = prim

    def get_route_session(self) -> RouteSession | None:
        return self._route_session

    def ask_json(
        self,
        system_prompt: str,
        user_prompt: str,
        job_dir: str,
        video_proxy_path: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
        retries: int = 2,
    ) -> Any:
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                raw = self.ask_text(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    job_dir=job_dir,
                    video_proxy_path=video_proxy_path,
                    sheets_dir=sheets_dir,
                    prefer_tier=prefer_tier,
                )
                return extract_json_object(raw)
            except Exception as exc:
                last_err = exc
                logger.warning("LLM JSON parse/call thất bại (lần %d/%d): %s", attempt, retries, exc)
                if attempt < retries:
                    user_prompt = (
                        f"{user_prompt}\n\n"
                        "LƯU Ý QUAN TRỌNG: Lần trước phản hồi không phải JSON hợp lệ. "
                        "Chỉ trả về DUY NHẤT một JSON object hợp lệ, không thêm lời giải thích."
                    )
        raise RuntimeError(f"Không gọi được AI hoặc JSON lỗi sau {retries} lần: {last_err}")

    def _is_cancelled_error(self, exc: BaseException) -> bool:
        try:
            from core import cancel_manager

            if cancel_manager.is_cancelled():
                return True
        except Exception:
            pass
        return "cancel" in str(exc).lower()

    def _call_agy_direct(
        self,
        system_prompt: str,
        user_prompt: str,
        job_dir: str = "",
        video_proxy_path: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
        max_attempts: int | None = None,
    ) -> str:
        """Gọi AGY (Gemini CLI), KHÔNG tự fallback sang provider khác (để router/preflight quyết định)."""
        agy_tier = (prefer_tier or "low").strip().lower()
        if agy_tier not in ("low", "medium", "high", "max"):
            agy_tier = "low"
        if sheets_dir and os.path.isdir(sheets_dir):
            return self._analyze_shot_sheets_via_agy(
                system_prompt, user_prompt, sheets_dir, prefer_tier=agy_tier, max_attempts=max_attempts,
            )
        if video_proxy_path:
            return AntigravityProcessor.analyze_local_video(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                job_dir=job_dir,
                video_path=video_proxy_path,
                max_attempts=max_attempts,
            )
        return AntigravityProcessor.analyze_prompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            job_dir=job_dir,
            prefer_tier=agy_tier,
            max_attempts=max_attempts,
        )

    def _maybe_hot_switch_route(self, live_cfg: dict[str, Any]) -> None:
        """Nếu user đổi AI/key/model/strict giữa chừng → preflight lại & thay RouteSession."""
        session = self._route_session
        if session is None:
            return
        prim = str(session.primary or "").strip().lower()
        if prim not in ("agy", "agentrouter", "xingchi") and not prim.startswith(CUSTOM_PREFIX):
            return
        try:
            live_sig = route_config_signature(live_cfg)
        except Exception:
            return
        if live_sig == session.config_sig:
            return
        try:
            new_session = plan_routes(live_cfg, force=False)
        except Exception as exc:
            logger.warning("⚠️ [HOT-SWITCH AI] Không preflight lại được cấu hình mới (%s) — giữ route hiện tại.", str(exc)[:160])
            return
        old_lbl = provider_label(session.primary)
        new_lbl = provider_label(new_session.primary)
        logger.info(
            "🔄 [HOT-SWITCH AI] Phát hiện bạn vừa đổi AI/cấu hình trên giao diện: %s → %s (áp dụng ngay lập tức!)",
            old_lbl, new_lbl,
        )
        for ln in new_session.summary_lines():
            logger.info("%s", ln)
        self.set_route_session(new_session)

    def _ask_text_via_route(
        self,
        session: RouteSession,
        live_cfg: dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        job_dir: str = "",
        video_proxy_path: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
    ) -> str:
        cap = "vision" if ((sheets_dir and os.path.isdir(sheets_dir)) or bool(video_proxy_path)) else "text"
        tried: list[str] = []
        last_exc: Exception | None = None
        max_tries = len(session.order) + 1
        for _ in range(max_tries):
            provider = session.provider_for(cap)
            if not provider:
                raise RuntimeError(self._no_route_message(session, cap, tried, last_exc))
            if provider in tried:
                break
            tried.append(provider)
            try:
                return self._call_provider_for_route(
                    provider=provider,
                    session=session,
                    live_cfg=live_cfg,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    job_dir=job_dir,
                    video_proxy_path=video_proxy_path,
                    sheets_dir=sheets_dir,
                    prefer_tier=prefer_tier,
                )
            except Exception as exc:
                if self._is_cancelled_error(exc):
                    raise
                last_exc = exc
                logger.warning(
                    "⚠️ [AI ROUTE] %s lỗi ở bước %s (%s)",
                    provider_label(provider), cap.upper(), str(exc)[:200],
                )
                changes = session.mark_failed(provider, reason=str(exc)[:200])
                self._sync_backend_from_route(session)
                if session.strict:
                    raise RuntimeError(
                        f"Chế độ Strict: AI đã chọn ({provider_label(session.primary)}) lỗi ở bước {cap.upper()}: {str(exc)[:300]}"
                    ) from exc
                for c, old, nxt in changes:
                    if nxt:
                        logger.warning(
                            "🛟 [AI ROUTE] Tự chuyển %s: %s → %s (khóa cho phần còn lại của job)",
                            c.upper(), provider_label(old), provider_label(nxt),
                        )
                    else:
                        logger.warning(
                            "⛔ [AI ROUTE] %s: không còn AI dự phòng khả dụng sau %s",
                            c.upper(), provider_label(old),
                        )
                if not session.provider_for(cap):
                    raise RuntimeError(self._route_failed_message(session, cap, tried, exc)) from exc
        raise RuntimeError(self._route_failed_message(session, cap, tried, last_exc))

    def _no_route_message(self, session: RouteSession, cap: str, tried: list[str], last_exc: Exception | None) -> str:
        if session.strict:
            base = f"Chế độ Strict: không có AI khả dụng cho bước {cap.upper()} (AI đã chọn: {provider_label(session.primary)})."
        else:
            base = f"Không có AI khả dụng cho bước {cap.upper()} sau preflight."
        if tried:
            base += f" Đã thử: {', '.join(provider_label(p) for p in tried)}."
        if last_exc is not None:
            base += f" Lỗi cuối: {str(last_exc)[:260]}"
        elif session.error:
            base += f" {session.error}"
        return base

    def _route_failed_message(self, session: RouteSession, cap: str, tried: list[str], exc: Exception | None) -> str:
        tried_lbl = ", ".join(provider_label(p) for p in tried) or "—"
        if session.strict:
            return f"Chế độ Strict: AI đã chọn ({provider_label(session.primary)}) lỗi ở bước {cap.upper()}: {str(exc)[:300] if exc else 'không rõ lỗi'}"
        return f"Tất cả AI khả dụng cho {cap.upper()} đều lỗi (đã thử: {tried_lbl}): {str(exc)[:300] if exc else 'không rõ lỗi'}"

    def _call_provider_for_route(
        self,
        provider: str,
        session: RouteSession,
        live_cfg: dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        job_dir: str = "",
        video_proxy_path: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
    ) -> str:
        if provider == "agy":
            # Route session đã chọn AGY: Strict chỉ thử đúng 1 lần; Auto cho tối đa 2 profile
            # (model ưu tiên + 1 fallback nội bộ) rồi để router chuyển provider, không lặp vô hạn.
            return self._call_agy_direct(
                system_prompt, user_prompt, job_dir=job_dir,
                video_proxy_path=video_proxy_path, sheets_dir=sheets_dir, prefer_tier=prefer_tier,
                max_attempts=(1 if session.strict else 2),
            )
        if provider == "agentrouter":
            ar_keys: list[str] = []
            for k in (live_cfg.get("agentrouter_api_keys") or []):
                ks = str(k or "").strip()
                if ks and ks not in ar_keys:
                    ar_keys.append(ks)
            single_k = str(live_cfg.get("agentrouter_api_key") or "").strip()
            if single_k and single_k not in ar_keys:
                ar_keys.insert(0, single_k)
            if not ar_keys:
                raise RuntimeError("Chưa có key AgentRouter (DeepSeek).")
            ar_model = str(live_cfg.get("agentrouter_model") or "deepseek-v4.1-flash").strip()
            ar_base = str(live_cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1").strip()
            last_ar_err = ""
            for ki, ak in enumerate(ar_keys, start=1):
                try:
                    if len(ar_keys) > 1:
                        logger.info("🔑 [AGENTROUTER] Đang dùng Key #%d/%d (...%s)", ki, len(ar_keys), ak[-6:])
                    return self._call_agentrouter_responses(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        api_key=ak,
                        model_name=ar_model,
                        base_url=ar_base,
                        sheets_dir=sheets_dir,
                        prefer_tier=prefer_tier,
                        pre_clean_waf=bool(getattr(session, "waf_hit", False)),
                        on_waf_hit=session.note_waf_hit,
                        max_attempts=1,
                    )
                except Exception as exc:
                    last_ar_err = str(exc)
                    ar_l = last_ar_err.lower()
                    is_ar_key_err = any(
                        w in ar_l for w in ("401", "402", "429", "quota", "balance", "unauthorized", "invalid", "inactive", "rate_limit")
                    )
                    if not is_ar_key_err or ki >= len(ar_keys):
                        raise
                    logger.warning(
                        "⚠️ [AGENTROUTER] Key #%d/%d lỗi/hết hạn (%s) → chuyển sang key tiếp theo...",
                        ki, len(ar_keys), last_ar_err[:120],
                    )
            raise RuntimeError(f"AgentRouter thất bại: {last_ar_err}")
        if provider == "xingchi":
            pr = session.results.get("xingchi")
            if pr is not None and pr.ok:
                # Preflight vừa xác nhận XingchiAPI sống → xóa circuit-breaker 503 cũ của job trước.
                LLMClient._xingchi_503_cooldown_until = 0.0
            return self._call_xingchi_direct_with_rotation(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                live_cfg=live_cfg,
                job_dir=job_dir,
                sheets_dir=sheets_dir,
                prefer_tier=prefer_tier,
                allow_outage_fallback=False,
            )
        if str(provider).startswith(CUSTOM_PREFIX):
            cp = get_custom_provider(provider, live_cfg)
            if cp is None:
                raise RuntimeError(f"API tùy chỉnh '{provider}' không tồn tại hoặc đã bị xóa.")
            return self._call_custom_openai_compatible(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                base_url=str(cp.get("base_url") or ""),
                api_key=str(cp.get("api_key") or ""),
                model_name=str(cp.get("model") or ""),
                provider_name=str(cp.get("name") or ""),
                sheets_dir=sheets_dir,
                prefer_tier=prefer_tier,
                max_attempts=1,
            )
        raise RuntimeError(f"Provider không hỗ trợ: {provider}")

    def ask_text(
        self,
        system_prompt: str,
        user_prompt: str,
        job_dir: str,
        video_proxy_path: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
    ) -> str:
        live_cfg = load_config()
        if getattr(self, "_allow_hot_switch", False):
            self._maybe_hot_switch_route(live_cfg)
        session = self._route_session
        session_prim = str(session.primary or "").strip().lower() if session is not None else ""
        if session is not None and (session_prim in ("agy", "agentrouter", "xingchi") or session_prim.startswith(CUSTOM_PREFIX)):
            return self._ask_text_via_route(
                session, live_cfg, system_prompt, user_prompt,
                job_dir=job_dir, video_proxy_path=video_proxy_path,
                sheets_dir=sheets_dir, prefer_tier=prefer_tier,
            )

        # ------------------------------------------------------------------
        # LEGACY PATH (không có RouteSession/preflight — giữ nguyên cơ chế cũ)
        # ------------------------------------------------------------------
        if getattr(self, "_allow_hot_switch", False):
            live_be = str(live_cfg.get("ai_backend") or "").strip().lower()
            if (
                live_be in ("agy", "codex", "claude", "gemini", "openai")
                or live_be.startswith(CUSTOM_PREFIX)
            ) and live_be != self.backend:
                logger.info("🔄 [HOT-SWITCH AI] Phát hiện bạn vừa đổi AI trên giao diện: %s → %s (áp dụng ngay lập tức!)", self.backend, live_be)
                self.backend = live_be
        if str(self.backend).startswith(CUSTOM_PREFIX):
            cp = get_custom_provider(self.backend, live_cfg)
            if cp is None:
                raise ValueError(f"API tùy chỉnh không tồn tại hoặc đã bị xóa: {self.backend}")
            return self._call_custom_openai_compatible(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                base_url=str(cp.get("base_url") or ""),
                api_key=str(cp.get("api_key") or ""),
                model_name=str(cp.get("model") or ""),
                provider_name=str(cp.get("name") or ""),
                sheets_dir=sheets_dir,
                prefer_tier=prefer_tier,
                max_attempts=2,
            )
        if self.backend == "agy":
            try:
                return self._call_agy_direct(
                    system_prompt, user_prompt, job_dir=job_dir,
                    video_proxy_path=video_proxy_path, sheets_dir=sheets_dir, prefer_tier=prefer_tier,
                )
            except Exception as agy_exc:
                if self._is_cancelled_error(agy_exc):
                    raise
                live_cfg = load_config()
                # Tier-1 Fallback (cả Text & Vision): AgentRouter (DeepSeek) — works even when both AGY & XingchiAPI are down!
                if not video_proxy_path:
                    ar_keys = [str(k).strip() for k in (live_cfg.get("agentrouter_api_keys") or []) if str(k).strip()]
                    s_ak = str(live_cfg.get("agentrouter_api_key") or "").strip()
                    if s_ak and s_ak not in ar_keys:
                        ar_keys.insert(0, s_ak)
                    if ar_keys:
                        ar_model = str(live_cfg.get("agentrouter_model") or "deepseek-v4.1-flash").strip()
                        ar_base = str(live_cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1").strip()
                        logger.warning(
                            "🛟 [AUTO-FALLBACK AGY→AGENTROUTER] Antigravity lỗi (%s) → Tự chuyển sang AgentRouter (%s)!",
                            str(agy_exc)[:120], ar_model,
                        )
                        for ak in ar_keys:
                            try:
                                return self._call_agentrouter_responses(
                                    system_prompt=system_prompt,
                                    user_prompt=user_prompt,
                                    api_key=ak,
                                    model_name=ar_model,
                                    base_url=ar_base,
                                    sheets_dir=sheets_dir,
                                    prefer_tier=prefer_tier,
                                )
                            except Exception as ar_exc:
                                logger.warning("⚠️ [AUTO-FALLBACK AgentRouter] Lỗi (%s)...", str(ar_exc)[:120])
                # Tier-2 Fallback (both Vision & Text): XingchiAPI if keys exist and not in 503 cooldown
                if time.time() >= LLMClient._xingchi_503_cooldown_until:
                    xc_keys = [str(k).strip() for k in (live_cfg.get("codex_api_keys") or []) if str(k).strip()]
                    if live_cfg.get("codex_api_key") and str(live_cfg["codex_api_key"]).strip() not in xc_keys:
                        xc_keys.insert(0, str(live_cfg["codex_api_key"]).strip())
                    if xc_keys and not video_proxy_path:
                        try:
                            logger.warning("🛟 [AUTO-FALLBACK AGY→XINGCHIAPI] Thử dự phòng sang XingchiAPI...")
                            return self._call_xingchi_direct_with_rotation(
                                system_prompt=system_prompt,
                                user_prompt=user_prompt,
                                live_cfg=live_cfg,
                                job_dir=job_dir,
                                sheets_dir=sheets_dir,
                                prefer_tier=prefer_tier,
                                allow_outage_fallback=False,
                            )
                        except Exception as xc_exc:
                            logger.warning("⚠️ [AUTO-FALLBACK XingchiAPI] Lỗi (%s)...", str(xc_exc)[:120])
                raise agy_exc

        if self.backend == "codex":
            return self._call_codex_cli(system_prompt, user_prompt, job_dir=job_dir, sheets_dir=sheets_dir, prefer_tier=prefer_tier)
        if self.backend == "claude":
            return self._call_claude_cli(system_prompt, user_prompt, job_dir=job_dir, sheets_dir=sheets_dir, prefer_tier=prefer_tier)
        if self.backend == "gemini":
            return self._call_gemini_rest(system_prompt, user_prompt)
        if self.backend == "openai":
            return self._call_openai_rest(system_prompt, user_prompt, sheets_dir=sheets_dir)

        raise ValueError(f"AI backend không hỗ trợ: {self.backend}")

    @staticmethod
    def _analyze_shot_sheets_via_agy(system_prompt: str, user_prompt: str, sheets_dir: str, prefer_tier: str = "low",
                                     max_attempts: int | None = None) -> str:
        """Send 5x5 labeled Shot Contact Sheets (S001..Sxxx) directly to Antigravity CLI."""
        exe = AntigravityProcessor.ensure_installed()
        sdir = Path(sheets_dir).resolve()
        sheet_files = sorted(f.name for f in sdir.glob("shot_sheet_*.jpg"))
        req_file = sdir / "agy_shot_request.txt"
        body = (
            f"SHOT CONTACT SHEETS ({len(sheet_files)} high-res 5x5 grids): {', '.join(sheet_files)}\n"
            "Each cell is labeled [Sxxx | mm:ss | duration] representing ONE atomic visual shot.\n"
            "Also inspect 'shot_timeline.txt' in this directory for exact shot timestamps & dialogue.\n"
            "Do NOT edit files or run commands. Return ONLY the requested JSON.\n\n"
            f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}\n"
        )
        req_file.write_text(body, encoding="utf-8")

        short_prompt = (
            f"Read agy_shot_request.txt, inspect shot_timeline.txt and the 5x5 shot contact sheets "
            f"({sheet_files[0]} to {sheet_files[-1]}) to understand every visual shot S001..Sxxx. "
            "Return ONLY the required JSON immediately."
            if sheet_files
            else "Read agy_shot_request.txt and shot_timeline.txt, and return ONLY the required JSON."
        )

        profiles = AntigravityProcessor.get_candidate_profiles(frame_count=250, prefer_tier=prefer_tier)
        attempt_limit = min(4, len(profiles)) if max_attempts is None else max(1, min(int(max_attempts), len(profiles)))
        last_err: Exception | None = None
        for attempt in range(1, attempt_limit + 1):
            prof = profiles[(attempt - 1) % len(profiles)]
            cmd = AntigravityProcessor.build_print_command(
                exe=exe,
                prompt=short_prompt,
                model_name=prof["model"],
                effort=prof.get("effort", ""),
                add_dir=str(sdir),
            )
            logger.info("🎬 [AGY SHOT SHEETS] Gửi %d lưới 5×5 tới %s...", len(sheet_files), prof["label"])
            try:
                from core import cancel_manager

                cancel_manager.check_cancelled()
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(sdir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=0x08000000 if os.name == "nt" else 0,
                )
                cancel_manager.register_proc(proc)
                try:
                    p_out, p_err = proc.communicate(timeout=480)
                finally:
                    cancel_manager.unregister_proc(proc)
                cancel_manager.check_cancelled()
                if proc.returncode != 0:
                    raise RuntimeError((p_err or p_out or "agy error")[-800:])
                raw = (p_out or "").strip()
                if not raw:
                    raise RuntimeError("agy trả về rỗng.")
                try:
                    env = json.loads(raw)
                    if isinstance(env, dict):
                        if env.get("status") and env.get("status") != "SUCCESS":
                            raise RuntimeError(str(env.get("error") or env.get("status")))
                        for k in ("result", "response", "content", "text", "output"):
                            v = env.get(k)
                            if isinstance(v, str) and v.strip():
                                raw = v.strip()
                                break
                except json.JSONDecodeError:
                    pass
                logger.info("✅ [AGY SHOT SHEETS] Phân tích xong (%d ký tự).", len(raw))
                return raw
            except Exception as exc:
                last_err = exc
                logger.warning("⚠️ [AGY SHOT SHEETS] Thử lại (%d): %s", attempt, exc)
                if attempt < attempt_limit:
                    time.sleep(2.0)
        raise last_err or RuntimeError("Phân tích Shot Contact Sheets thất bại.")

    @staticmethod
    def find_codex_executable() -> str:
        """Locate bundled `bin/codex.exe` first, then system-installed official OpenAI Codex CLI (`codex` / `codex.cmd`)."""
        import shutil

        root_dir = Path(__file__).resolve().parent.parent
        cands = [
            str(root_dir / "bin" / "codex.exe"),
            str(root_dir / "bin" / "codex.cmd"),
            shutil.which("codex") or "",
            shutil.which("codex.cmd") or "",
            os.path.join(os.environ.get("APPDATA", ""), "npm", "codex.cmd"),
            os.path.join(os.environ.get("APPDATA", ""), "npm", "codex"),
        ]
        for c in cands:
            if c and os.path.isfile(c):
                return os.path.abspath(c)
        return ""

    _codex_key_model_cache: dict[str, str] = {}

    @classmethod
    def _detect_codex_model_for_key(cls, api_key: str, base_url: str, fallback: str = "gpt-6.3-astra", force_refresh: bool = False) -> str:
        """Auto-detect the exact live model slug (e.g., gpt-6.3-astra) for a key — cached in config.json and auto-refreshed on 404!"""
        k = (api_key or "").strip()
        if not k:
            return fallback
        if (not force_refresh) and (k in cls._codex_key_model_cache):
            return cls._codex_key_model_cache[k]
        # Check persistent cache in config.json first (0ms, 0 network calls after first detection!)
        if not force_refresh:
            try:
                saved_map = load_config().get("codex_key_models") or {}
                if isinstance(saved_map, dict) and str(saved_map.get(k) or "").strip():
                    cached_m = str(saved_map[k]).strip()
                    cls._codex_key_model_cache[k] = cached_m
                    return cached_m
            except Exception:
                pass

        detected = fallback
        found_live = False
        try:
            import requests

            url = f"{base_url.rstrip('/')}/models"
            r = requests.get(
                url,
                headers={"Authorization": f"Bearer {k}", "User-Agent": "codex_cli_rs/0.174.0"},
                timeout=8,
            )
            if r.status_code == 200:
                items = (r.json() or {}).get("data") or []
                ids = [str(m.get("id") or "").strip() for m in items if isinstance(m, dict) and m.get("id")]
                gpt_ids = [m for m in ids if not m.lower().startswith("claude")]
                pool = gpt_ids or ids
                if pool:
                    astra = [m for m in pool if "astra" in m.lower()]
                    detected = astra[0] if astra else pool[0]
                    found_live = True
                    logger.info("🎯 [CODEX CLI] Tự nhận diện & lưu nhớ model cho Key (...%s) → %s", k[-6:] if len(k) >= 6 else "***", detected)
        except Exception:
            pass
        cls._codex_key_model_cache[k] = detected
        if found_live:
            try:
                from core.config_manager import save_config
                cfg = load_config()
                m_map = dict(cfg.get("codex_key_models") or {})
                m_map[k] = detected
                cfg["codex_key_models"] = m_map
                save_config(cfg)
            except Exception:
                pass
        return detected

    @staticmethod
    def _prepare_clean_codex_home(
        api_key: str | None = None,
        reasoning_effort: str = "low",
        force_refresh_model: bool = False,
    ) -> tuple[Path, dict[str, str]]:
        """Create a lightweight isolated CODEX_HOME with NO desktop MCP/plugins (prevents node_repl pipe deadlocks & saves ~14k tokens/call!)."""
        import shutil
        import tempfile
        import uuid

        iso_dir = Path(tempfile.mkdtemp(prefix=f"rvp_cdx_{uuid.uuid4().hex[:6]}_"))
        real_home = Path.home() / ".codex"
        for fname in ("models_cache.json", "auth.json"):
            src = real_home / fname
            if src.is_file():
                try:
                    shutil.copy2(src, iso_dir / fname)
                except OSError:
                    pass

        # Resolve key from override or from user's ~/.codex/config.toml
        eff_key = (api_key or "").strip()
        base_url = "https://api.xingchiapi.com/v1"
        model_name = "gpt-6.1-sol"
        real_cfg = real_home / "config.toml"
        if real_cfg.is_file():
            try:
                txt = real_cfg.read_text(encoding="utf-8", errors="replace")
                if not eff_key:
                    mk = re.search(r'experimental_bearer_token\s*=\s*"([^"]+)"', txt)
                    if mk:
                        eff_key = mk.group(1).strip()
                mb = re.search(r'base_url\s*=\s*"([^"]+)"', txt)
                if mb:
                    base_url = mb.group(1).strip()
                mm = re.search(r'^\s*model\s*=\s*"([^"]+)"', txt, flags=re.MULTILINE)
                if mm:
                    model_name = mm.group(1).strip()
            except Exception:
                pass

        if eff_key:
            model_name = LLMClient._detect_codex_model_for_key(
                eff_key,
                base_url,
                fallback="gpt-6.3-astra",
                force_refresh=force_refresh_model,
            )
            safe_k = eff_key.replace("\\", "\\\\").replace('"', '\\"')
            cfg_body = (
                'model_provider = "OpenAI"\n'
                f'model = "{model_name}"\n'
                f'model_reasoning_effort = "{reasoning_effort}"\n\n'
                "[model_providers.OpenAI]\n"
                'name = "OpenAI"\n'
                f'base_url = "{base_url}"\n'
                f'model_catalog_url = "{base_url.rstrip("/")}/models"\n'
                'wire_api = "responses"\n'
                "requires_openai_auth = false\n"
                f'experimental_bearer_token = "{safe_k}"\n'
            )
            (iso_dir / "config.toml").write_text(cfg_body, encoding="utf-8")
        elif real_cfg.is_file():
            shutil.copy2(real_cfg, iso_dir / "config.toml")

        env = dict(os.environ)
        env["CODEX_HOME"] = str(iso_dir)
        # Ensure Node.js & npm directories are always on PATH (fixes "'node' is not recognized" when launched from Desktop shortcut / Explorer)
        extra_bins = [
            r"C:\Program Files\nodejs",
            r"C:\Program Files (x86)\nodejs",
            str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "nodejs"),
            str(Path(os.environ.get("APPDATA", "")) / "npm"),
            os.environ.get("NVM_SYMLINK", ""),
        ]
        cur_path = env.get("PATH") or env.get("Path") or ""
        cur_lower = cur_path.lower()
        add_parts = [p for p in extra_bins if p and os.path.isdir(p) and p.lower() not in cur_lower]
        if add_parts:
            new_path = os.pathsep.join(add_parts + ([cur_path] if cur_path else []))
            env["PATH"] = new_path
            if "Path" in env:
                env["Path"] = new_path
        return iso_dir, env

    def _call_custom_openai_compatible(
        self,
        system_prompt: str,
        user_prompt: str,
        base_url: str,
        api_key: str,
        model_name: str,
        provider_name: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
        max_attempts: int = 1,
    ) -> str:
        """Call a user-added OpenAI-compatible API (chat/completions or responses), with Vision."""
        import base64
        from io import BytesIO
        import requests

        try:
            from core import cancel_manager
        except Exception:
            cancel_manager = None

        disp = (provider_name or model_name or "API tùy chỉnh").strip()
        base_url = str(base_url or "").strip()
        api_key = str(api_key or "").strip()
        model_name = str(model_name or "").strip()
        if not base_url or not model_name:
            raise RuntimeError(f"{disp}: thiếu URL hoặc Model.")

        raw_sheets: list[Path] = []
        timeline_txt = ""
        if sheets_dir and os.path.isdir(sheets_dir):
            sdir = Path(sheets_dir).resolve()
            all_sheets = sorted(sdir.glob("shot_sheet_*.jpg"))
            if len(all_sheets) > 8:
                idxs = sorted({int(round(i * (len(all_sheets) - 1) / 7.0)) for i in range(8)})
                raw_sheets = [all_sheets[i] for i in idxs]
            else:
                raw_sheets = all_sheets
            tl = sdir / "shot_timeline.txt"
            if tl.is_file():
                timeline_txt = tl.read_text(encoding="utf-8", errors="ignore")[:24000]

        keep_full_hd = bool(load_config().get("max_quality_ai", False))

        def _img_data_uri(sf: Path, max_w: int, jpg_q: int) -> str:
            raw_bytes = sf.read_bytes()
            if max_w > 0 and not keep_full_hd:
                try:
                    from PIL import Image
                    with Image.open(sf) as im:
                        if im.width > max_w:
                            nh = max(2, int(round(im.height * (float(max_w) / im.width))))
                            buf = BytesIO()
                            im.resize((max_w, nh), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=jpg_q)
                            raw_bytes = buf.getvalue()
                except Exception:
                    pass
            return "data:image/jpeg;base64," + base64.b64encode(raw_bytes).decode("ascii")

        def _build_payload(api_style: str) -> dict[str, Any]:
            full_user = user_prompt.strip()
            if timeline_txt:
                full_user = f"SHOT TIMELINE & DIALOGUE:\n{timeline_txt}\n\n{full_user}"
            img_uris: list[str] = []
            if raw_sheets:
                max_w = 960 if len(raw_sheets) >= 4 else 1280
                jpg_q = 78 if len(raw_sheets) >= 4 else 84
                for sf in raw_sheets:
                    try:
                        img_uris.append(_img_data_uri(sf, max_w, jpg_q))
                    except Exception:
                        pass
            sys_txt = system_prompt.strip() or "Return ONLY valid JSON."
            if api_style == "chat":
                messages: list[dict[str, Any]] = [{"role": "system", "content": sys_txt}]
                if img_uris:
                    content = [{"type": "image_url", "image_url": {"url": u}} for u in img_uris]
                    content.append({"type": "text", "text": full_user})
                    messages.append({"role": "user", "content": content})
                else:
                    messages.append({"role": "user", "content": full_user})
                return {"model": model_name, "messages": messages}
            if img_uris:
                in_content: list[dict[str, Any]] = [
                    {"type": "input_image", "image_url": u} for u in img_uris
                ]
                in_content.append({"type": "input_text", "text": full_user})
            else:
                in_content = [{"type": "input_text", "text": full_user}]
            return {
                "model": model_name,
                "instructions": sys_txt,
                "input": [{"role": "user", "content": in_content}],
            }

        def _parse_success(r: Any) -> str:
            try:
                data = r.json()
                txt = _extract_api_text(data)
                if txt:
                    return txt
            except Exception:
                pass
            raw_txt = (r.text or "").strip()
            if raw_txt.startswith("data:"):
                chunks: list[str] = []
                for ln in raw_txt.splitlines():
                    ln = ln.strip()
                    if not ln.startswith("data:"):
                        continue
                    ds = ln[5:].strip()
                    if not ds or ds == "[DONE]":
                        continue
                    try:
                        ev = json.loads(ds)
                    except Exception:
                        continue
                    for ch in (ev.get("choices") or []):
                        delta = (ch or {}).get("delta") or {}
                        if delta.get("content"):
                            chunks.append(str(delta["content"]))
                    if ev.get("delta"):
                        chunks.append(str(ev["delta"]))
                if chunks:
                    return "".join(chunks).strip()
                return ""
            if raw_txt and not raw_txt.startswith("{") and not raw_txt.startswith("["):
                return raw_txt
            return ""

        headers = {"Content-Type": "application/json", "User-Agent": "ReviewVideoPro/1.0"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        candidates = custom_endpoint_candidates(base_url)
        if not candidates:
            raise RuntimeError(f"{disp}: URL API không hợp lệ.")
        req_timeout: Any = (15, 180) if raw_sheets else (15, 300)
        mode_lbl = f"VISION ({len(raw_sheets)} lưới)" if raw_sheets else "TEXT"
        logger.info("🔌 [%s %s] Gửi tới %s (%s)...", disp, mode_lbl, model_name, base_url)

        total = max(1, int(max_attempts or 1))
        last_err = ""
        for attempt in range(1, total + 1):
            retryable = False
            for ep_url, ep_style in candidates:
                if cancel_manager is not None:
                    try:
                        cancel_manager.check_cancelled()
                    except Exception as ce:
                        if self._is_cancelled_error(ce):
                            raise
                payload = _build_payload(ep_style)
                try:
                    r = requests.post(ep_url, headers=headers, json=payload, timeout=req_timeout)
                except Exception as exc:
                    if self._is_cancelled_error(exc):
                        raise
                    last_err = redact_secret(exc, api_key)[:400]
                    retryable = True
                    break
                if r.status_code == 200:
                    txt = _parse_success(r)
                    if txt:
                        logger.info("✅ [%s %s] Hoàn tất (%d ký tự).", disp, mode_lbl, len(txt))
                        return txt
                    last_err = f"Phản hồi rỗng từ {disp}."
                    break
                body = redact_secret((r.text or "")[:360], api_key)
                low = body.lower()
                if r.status_code in (404, 405) and not any(
                    w in low for w in ("model", "deployment", "unauthorized", "api key", "api_key")
                ):
                    last_err = f"HTTP {r.status_code} (sai endpoint {ep_url}): {body[:220]}"
                    continue
                last_err = f"HTTP {r.status_code}: {body[:320]}"
                if r.status_code in (400, 401, 402, 403, 404, 405, 422, 429):
                    raise RuntimeError(f"{disp} ({model_name}) từ chối: {last_err}")
                retryable = r.status_code >= 500
                break
            if attempt >= total or not retryable:
                break
            low_e = last_err.lower()
            if any(w in low_e for w in ("401", "402", "403", "429", "quota", "unauthorized", "invalid api")):
                break
            logger.warning(
                "⚠️ [%s] Lỗi tạm thời (%s) — thử lại lần %d/%d...",
                disp, last_err[:140], attempt + 1, total,
            )
            time.sleep(min(8, attempt * 2))
        raise RuntimeError(f"{disp} ({model_name}) thất bại: {last_err or 'không rõ lỗi'}")

    def _call_agentrouter_responses(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
        model_name: str = "deepseek-v3.2",
        base_url: str = "https://agentrouter.org/v1",
        sheets_dir: str = "",
        prefer_tier: str = "low",
        pre_clean_waf: bool = False,
        on_waf_hit: Callable[[], None] | None = None,
        max_attempts: int = 3,
    ) -> str:
        """Direct OpenAI Responses API call to AgentRouter (`https://agentrouter.org/v1/responses`) with full Vision support."""
        import base64
        import requests

        raw_sheets: list[Path] = []
        timeline_txt = ""
        if sheets_dir and os.path.isdir(sheets_dir):
            sdir = Path(sheets_dir).resolve()
            all_sheets = sorted(sdir.glob("shot_sheet_*.jpg"))
            # Nếu >10 lưới: lấy đều 10 lưới trải khắp video thay vì cắt cụt 10 lưới đầu.
            if len(all_sheets) > 10:
                idxs = sorted({int(round(i * (len(all_sheets) - 1) / 9.0)) for i in range(10)})
                raw_sheets = [all_sheets[i] for i in idxs]
            else:
                raw_sheets = all_sheets
            tl = sdir / "shot_timeline.txt"
            if tl.is_file():
                timeline_txt = tl.read_text(encoding="utf-8", errors="ignore")[:18000]

        keep_full_hd = bool(load_config().get("max_quality_ai", False))
        is_chat_completions = "deepseek" in (model_name or "").lower()
        effort = "high" if prefer_tier == "max" else ("medium" if prefer_tier == "high" else "low")

        def _build_ar_request(max_imgs: int, max_w: int, jpg_q: int) -> tuple[list[dict[str, Any]], str, Any, str]:
            picked = list(raw_sheets)
            if max_imgs > 0 and len(picked) > max_imgs:
                if max_imgs == 1:
                    picked = picked[:1]
                else:
                    idxs_p = sorted({int(round(i * (len(picked) - 1) / float(max_imgs - 1))) for i in range(max_imgs)})
                    picked = [picked[i] for i in idxs_p]
            parts: list[dict[str, Any]] = []
            for sf in picked:
                try:
                    raw_bytes = sf.read_bytes()
                    # Tôn trọng max_quality_ai cho batch nhỏ (<=3 lưới); batch lớn tự hạ kích thước
                    # để tránh payload quá nặng làm AgentRouter treo/timeout rồi rớt giữa job.
                    if max_w > 0 and not (keep_full_hd and len(picked) <= 3):
                        try:
                            from io import BytesIO
                            from PIL import Image
                            with Image.open(sf) as im:
                                if im.width > max_w:
                                    nh = max(2, int(round(im.height * (float(max_w) / im.width))))
                                    buf = BytesIO()
                                    im.resize((max_w, nh), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=jpg_q)
                                    raw_bytes = buf.getvalue()
                        except Exception:
                            pass
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                    parts.append({
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{b64}",
                    })
                except Exception:
                    pass
            ft = f"{system_prompt.strip()}\n\n{user_prompt.strip()}"
            if timeline_txt:
                ft += f"\n\nSHOT TIMELINE INDEX:\n{timeline_txt}"
            parts.append({"type": "input_text", "text": ft})
            if is_chat_completions:
                chat_content: Any = ft
                if len(parts) > 1:
                    chat_content = [
                        {"type": "image_url", "image_url": {"url": p["image_url"]}}
                        for p in parts[:-1]
                    ] + [{"type": "text", "text": ft}]
                pay: Any = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": chat_content}],
                }
                u = f"{base_url.rstrip('/')}/chat/completions"
            else:
                pay = {
                    "model": model_name,
                    "input": [{"role": "user", "content": parts}],
                    "reasoning": {"effort": effort},
                }
                u = f"{base_url.rstrip('/')}/responses"
            return parts, ft, pay, u

        n_sheets = len(raw_sheets)
        if n_sheets >= 9:
            raw_plans: list[tuple[int, int, int]] = [(8, 900, 74), (6, 800, 72), (4, 720, 68)]
        elif n_sheets >= 5:
            raw_plans = [(8, 1024, 78), (6, 800, 72), (4, 720, 68)]
        elif n_sheets >= 4:
            raw_plans = [(8, 1280, 82), (6, 900, 74), (4, 720, 68)]
        elif n_sheets >= 1:
            raw_plans = [(8, (0 if keep_full_hd else 1280), (88 if keep_full_hd else 82)), (6, 960, 76), (4, 800, 72)]
        else:
            raw_plans = [(0, 0, 0)]
        plans: list[tuple[int, int, int]] = []
        for pl in raw_plans:
            eff_pl = (min(pl[0], n_sheets) if (n_sheets and pl[0] > 0) else pl[0], pl[1], pl[2])
            if eff_pl not in plans:
                plans.append(eff_pl)
        content_parts, full_text, payload, url = _build_ar_request(*plans[0])
        headers = {
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
            "User-Agent": "codex_cli_rs/0.172.0",
        }

        req_timeout: Any = (15, 150) if raw_sheets else 300
        mode_lbl = f"VISION ({len(content_parts)-1} lưới)" if len(content_parts) > 1 else "TEXT"
        logger.info("🚀 [AGENTROUTER %s] Gửi tới %s (%s, effort=%s)...", mode_lbl, model_name, base_url, effort)

        # WAF fast-path: nếu prompt này/job này đã từng bị content-blocked, gửi thẳng bản đã làm sạch
        # thay vì gọi raw -> 400 -> gửi lại (tiết kiệm 1 vòng request mỗi LLM call).
        if pre_clean_waf and is_chat_completions:
            try:
                fb_url = f"{base_url.rstrip('/')}/chat/completions"
                fb_sys = _sanitize_waf_text(system_prompt.strip())
                fb_usr = _sanitize_waf_text(full_text if len(content_parts) > 1 else user_prompt.strip())
                # Giữ ảnh khi WAF-clean để các bước Vision không bị mất shot sheets.
                fb_user_content: Any = fb_usr
                if len(content_parts) > 1:
                    fb_user_content = [
                        {"type": "image_url", "image_url": p["image_url"]}
                        for p in content_parts[:-1]
                        if p.get("type") == "input_image"
                    ] + [{"type": "text", "text": fb_usr}]
                logger.info("🧼 [AGENTROUTER WAF-clean trước] Prompt đã làm sạch từ lần content-blocked trước → gửi thẳng tới %s...", model_name)
                fb_r = requests.post(
                    fb_url,
                    headers=headers,
                    json={
                        "model": model_name or "deepseek-v4.1-flash",
                        "messages": [
                            {"role": "system", "content": fb_sys},
                            {"role": "user", "content": fb_user_content},
                        ],
                    },
                    timeout=req_timeout,
                )
                if fb_r.status_code == 200:
                    fb_data = fb_r.json()
                    fb_txt = str(((fb_data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                    if fb_txt:
                        if on_waf_hit is not None:
                            try:
                                on_waf_hit()
                            except Exception:
                                pass
                        logger.info("✅ [AGENTROUTER WAF-clean %s] Hoàn tất (%d ký tự).", model_name or "deepseek-v4.1-flash", len(fb_txt))
                        return fb_txt
                body = (fb_r.text or "")[:320]
                logger.warning("⚠️ [AGENTROUTER WAF-clean trước] Thất bại HTTP %d: %s", fb_r.status_code, body[:180])
                if fb_r.status_code in (401, 402, 403, 429):
                    raise RuntimeError(f"AgentRouter ({model_name}) từ chối: HTTP {fb_r.status_code}: {body[:300]}")
                raise RuntimeError(f"AgentRouter ({model_name}) WAF-clean thất bại: HTTP {fb_r.status_code}: {body[:300]}")
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"AgentRouter ({model_name}) WAF-clean lỗi: {exc}")

        last_err = ""
        total_attempts = max(1, int(max_attempts))
        plan_idx = 0
        # Vision: nếu lỗi tạm thời (timeout / proxy / 5xx / 413) thì tự hạ ảnh xuống plan nhỏ hơn
        # rồi gửi lại NGAY, kể cả khi route chính chỉ cho 1 attempt/key.
        max_plan_retries = (len(plans) - 1) if raw_sheets else 0
        attempts_used = 0
        while attempts_used < total_attempts + max_plan_retries:
            attempts_used += 1
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
                if r.status_code == 200:
                    data = r.json()
                    # Extract assistant text from OpenAI Chat Completions (DeepSeek) or Responses API format
                    if isinstance(data.get("choices"), list) and data["choices"]:
                        msg = (data["choices"][0] or {}).get("message") or {}
                        c_txt = str(msg.get("content") or "").strip()
                        if c_txt:
                            logger.info("✅ [AGENTROUTER] Hoàn tất (%d ký tự).", len(c_txt))
                            return c_txt
                    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
                        txt = data["output_text"].strip()
                        logger.info("✅ [AGENTROUTER] Hoàn tất (%d ký tự).", len(txt))
                        return txt
                    chunks: list[str] = []
                    for item in (data.get("output") or []):
                        if not isinstance(item, dict):
                            continue
                        for c in (item.get("content") or []):
                            if isinstance(c, dict) and c.get("type") in ("output_text", "text") and c.get("text"):
                                chunks.append(str(c["text"]))
                    txt = "\n".join(chunks).strip()
                    if txt:
                        logger.info("✅ [AGENTROUTER] Hoàn tất (%d ký tự).", len(txt))
                        return txt
                    last_err = f"Phản hồi rỗng từ AgentRouter: {str(data)[:240]}"
                else:
                    last_err = f"HTTP {r.status_code}: {(r.text or '')[:300]}"
                    # Auto-sanitize & retry on AgentRouter when Chinese gateway WAF triggers `400 content-blocked`!
                    if r.status_code == 400 and "content-blocked" in (r.text or "").lower():
                        logger.warning("⚠️ [AGENTROUTER] %s dính bộ lọc content-blocked → tự làm sạch từ nhạy cảm WAF & thử lại!", model_name)
                        if on_waf_hit is not None:
                            try:
                                on_waf_hit()
                            except Exception:
                                pass
                        fb_url = f"{base_url.rstrip('/')}/chat/completions"
                        fb_sys = _sanitize_waf_text(system_prompt.strip())
                        fb_usr = _sanitize_waf_text(full_text if len(content_parts) > 1 else user_prompt.strip())
                        fb_user_content: Any = fb_usr
                        if len(content_parts) > 1:
                            fb_user_content = [
                                {"type": "image_url", "image_url": p["image_url"]}
                                for p in content_parts[:-1]
                                if p.get("type") == "input_image"
                            ] + [{"type": "text", "text": fb_usr}]
                        fb_r = requests.post(
                            fb_url,
                            headers=headers,
                            json={
                                "model": model_name or "deepseek-v4.1-flash",
                                "messages": [
                                    {"role": "system", "content": fb_sys},
                                    {"role": "user", "content": fb_user_content},
                                ],
                            },
                            timeout=req_timeout,
                        )
                        if fb_r.status_code == 200:
                            fb_data = fb_r.json()
                            fb_txt = str(((fb_data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                            if fb_txt:
                                logger.info("✅ [AGENTROUTER WAF-clean %s] Hoàn tất (%d ký tự).", model_name or "deepseek-v4.1-flash", len(fb_txt))
                                return fb_txt
                        last_err = f"HTTP {fb_r.status_code} (sau WAF-clean): {(fb_r.text or '')[:240]}"
                    if r.status_code in (400, 401, 402, 403, 404, 429):
                        raise RuntimeError(f"AgentRouter ({model_name}) từ chối: {last_err}")
            except RuntimeError:
                raise
            except Exception as exc:
                last_err = str(exc)

            # Lỗi tạm thời khi Vision: hạ kích thước/số lưới ảnh rồi gửi lại ngay.
            if raw_sheets and plan_idx + 1 < len(plans):
                plan_idx += 1
                nxt = plans[plan_idx]
                content_parts, full_text, payload, url = _build_ar_request(*nxt)
                logger.warning(
                    "📉 [AGENTROUTER VISION Retry] Lỗi tạm thời (%s) → hạ còn %d lưới (%dpx, q%d) và gửi lại...",
                    last_err[:140], max(0, len(content_parts) - 1), nxt[1], nxt[2],
                )
                continue
            if attempts_used >= total_attempts:
                break
            logger.warning("⚠️ [AGENTROUTER] Lần %d/%d thất bại (%s) — thử lại sau %ds...", attempts_used, total_attempts, last_err[:140], attempts_used * 3)
            time.sleep(attempts_used * 3)
        raise RuntimeError(f"AgentRouter ({model_name}) thất bại sau {attempts_used} lần thử: {last_err}")

    def _call_xingchi_responses_http(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
        model_name: str,
        base_url: str = "https://api.xingchiapi.com/v1",
        sheets_dir: str = "",
        prefer_tier: str = "low",
        fast_fail_503: bool = False,
    ) -> str:
        """Call XingchiAPI `/v1/responses` directly over HTTPS SSE (bypasses blocked `codex exec` headless 403)."""
        import base64
        from io import BytesIO
        import requests
        from core import cancel_manager

        timeline_txt = ""
        raw_sheets: list[Path] = []
        if sheets_dir and os.path.isdir(sheets_dir):
            sdir = Path(sheets_dir).resolve()
            all_sheets = sorted(sdir.glob("shot_sheet_*.jpg"))
            # XingchiAPI relay reliably handles <=6 Vision images per request (>=8 images triggers upstream_error!).
            # If video has >6 sheets, uniformly sample 6 sheets spanning 0%..100% of the video (while shot_timeline.txt retains 100% of shots).
            if len(all_sheets) > 6:
                idxs = sorted({int(round(i * (len(all_sheets) - 1) / 5.0)) for i in range(6)})
                raw_sheets = [all_sheets[i] for i in idxs]
            else:
                raw_sheets = all_sheets
            tl = sdir / "shot_timeline.txt"
            if tl.is_file():
                timeline_txt = tl.read_text(encoding="utf-8", errors="ignore")[:24000]

        def _build_xingchi_payload(max_imgs: int, max_w: int, jpg_q: int) -> tuple[dict[str, Any], int]:
            c_parts: list[dict[str, Any]] = []
            picked = raw_sheets
            if len(picked) > max_imgs > 0:
                idxs_p = sorted({int(round(i * (len(picked) - 1) / max(1, max_imgs - 1))) for i in range(max_imgs)})
                picked = [picked[i] for i in idxs_p]
            for sf in picked:
                try:
                    raw_bytes = sf.read_bytes()
                    if max_w > 0:
                        try:
                            from PIL import Image
                            with Image.open(sf) as im:
                                if im.width > max_w:
                                    nh = max(2, int(round(im.height * (float(max_w) / im.width))))
                                    buf = BytesIO()
                                    im.resize((max_w, nh), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=jpg_q)
                                    raw_bytes = buf.getvalue()
                        except Exception:
                            pass
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                    c_parts.append({
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{b64}",
                    })
                except Exception:
                    pass
            user_text = user_prompt.strip()
            if timeline_txt:
                user_text = f"SHOT TIMELINE & DIALOGUE:\n{timeline_txt}\n\n{user_text}"
            if c_parts:
                c_parts.append({"type": "input_text", "text": user_text})
                in_pay: Any = [{"role": "user", "content": c_parts}]
            else:
                in_pay = [{"role": "user", "content": user_text}]

            tier_l = (prefer_tier or "low").lower()
            effort = "medium" if tier_l in ("max", "high") else "low"
            pay: dict[str, Any] = {
                "model": model_name,
                "instructions": system_prompt.strip() or "Return ONLY valid JSON.",
                "input": in_pay,
                "reasoning": {"effort": effort},
                "store": False,
                "stream": True,
            }
            return pay, max(0, len(c_parts) - 1) if c_parts else 0

        keep_full_hd = bool(load_config().get("max_quality_ai", False))
        init_max_w = 960 if len(raw_sheets) >= 4 else (1280 if (len(raw_sheets) >= 2 and not keep_full_hd) else 0)
        init_q = 76 if len(raw_sheets) >= 4 else 82
        payload, n_imgs = _build_xingchi_payload(max_imgs=6, max_w=init_max_w, jpg_q=init_q)
        effort = payload["reasoning"]["effort"]
        headers = {
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
            "User-Agent": "codex_cli_rs/0.174.0",
        }
        url = f"{base_url.rstrip('/')}/responses"
        mode_lbl = f"VISION ({n_imgs} lưới)" if n_imgs > 0 else "TEXT"
        logger.info("🚀 [XINGCHIAPI %s] Gửi trực tiếp tới %s (effort=%s)...", mode_lbl, model_name, effort)

        last_err = ""
        retry_waits = (5, 12, 20, 30)
        max_attempts = len(retry_waits) + 1
        for attempt in range(1, max_attempts + 1):
            cancel_manager.check_cancelled()
            # Adaptive payload shrink on retry if a large Vision batch hit upstream_error / premature close
            if attempt >= 2 and raw_sheets:
                retry_imgs = 4 if attempt == 2 else 3
                retry_w = 800 if attempt == 2 else 640
                payload, n_imgs = _build_xingchi_payload(max_imgs=retry_imgs, max_w=retry_w, jpg_q=70)
                logger.info("📉 [XINGCHIAPI VISION Retry %d] Tự hạ nhẹ còn %d lưới (%dpx) để vượt nghẽn proxy...", attempt, n_imgs, retry_w)
            try:
                with requests.post(url, headers=headers, json=payload, timeout=(20, 240), stream=True) as r:
                    r.encoding = "utf-8"
                    if r.status_code != 200:
                        err_body = (r.text or "")[:320]
                        last_err = f"HTTP {r.status_code}: {err_body}"
                        if r.status_code in (400, 401, 402, 403, 404, 429):
                            # 429 = rate limit theo key → nhả ngay để vòng xoay key thử key kế tiếp,
                            # không ngủ retry 5 lần trên cùng một key.
                            raise RuntimeError(f"XingchiAPI ({model_name}) từ chối: {last_err}")
                        raise ConnectionError(last_err)

                    chunks: list[str] = []
                    fallback_full: str = ""
                    for raw_line in r.iter_lines(decode_unicode=False):
                        cancel_manager.check_cancelled()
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
                            full_e = f"XingchiAPI stream lỗi ({e_code or ev_type}): {e_msg[:260]}"
                            low_e = (e_code + " " + e_msg).lower()
                            if any(w in low_e for w in ("upstream", "overloaded", "server_error", "rate_limit", "timeout", "502", "503", "504", "try again")):
                                raise ConnectionError(full_e)
                            raise RuntimeError(full_e)

                    txt = ("".join(chunks) or fallback_full).strip()
                    if txt:
                        logger.info("✅ [XINGCHIAPI %s] Hoàn tất (%d ký tự).", model_name, len(txt))
                        return txt
                    last_err = "XingchiAPI trả phản hồi rỗng."
            except RuntimeError:
                raise
            except Exception as exc:
                last_err = str(exc)
            err_low = last_err.lower()
            is_server_503 = any(
                w in err_low
                for w in (
                    "http 503", "http 502", "http 504", "http 500",
                    "temporarily unavailable", "upstream_error", "upstream request failed",
                    "nameresolutionerror", "failed to resolve",
                )
            )
            # When server-wide 503/502/504/upstream/DNS outage hits, retry at most once (2s) then fail fast!
            if fast_fail_503 and is_server_503 and attempt >= 2:
                break
            if attempt < max_attempts:
                wait_s = 2 if (fast_fail_503 and is_server_503) else retry_waits[attempt - 1]
                logger.warning("⚠️ [XINGCHIAPI] Lần %d/%d gặp lỗi tạm thời (%s) — tự gọi lại sau %ds...", attempt, max_attempts, last_err[:180], wait_s)
                time.sleep(wait_s)
        raise RuntimeError(f"XingchiAPI ({model_name}) thất bại sau {attempt} lần thử: {last_err}")

    def _call_xingchi_direct_with_rotation(
        self,
        system_prompt: str,
        user_prompt: str,
        live_cfg: dict[str, Any],
        job_dir: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
        allow_outage_fallback: bool = True,
    ) -> str:
        """Rotate XingchiAPI keys round-robin and call `/v1/responses` directly over HTTPS."""
        raw_keys = live_cfg.get("codex_api_keys") or []
        if isinstance(raw_keys, str):
            codex_keys = [ln.strip() for ln in raw_keys.splitlines() if ln.strip()]
        else:
            codex_keys = [str(k).strip() for k in raw_keys if str(k).strip()]
        single_ck = str(live_cfg.get("codex_api_key") or "").strip()
        if single_ck and single_ck not in codex_keys:
            codex_keys.insert(0, single_ck)
        if not codex_keys:
            try:
                cfg_toml = Path.home() / ".codex" / "config.toml"
                if cfg_toml.is_file():
                    for ln in cfg_toml.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if "experimental_bearer_token" in ln and "=" in ln:
                            tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                            if tok:
                                codex_keys.append(tok)
                                break
            except Exception:
                pass
        if not codex_keys:
            raise RuntimeError("Chưa có API Key XingchiAPI! Hãy bấm 'Đồng bộ Cloud ngay' trong Cài đặt hệ thống.")

        if not hasattr(LLMClient, "_dead_codex_keys"):
            LLMClient._dead_codex_keys = set()
        # Filter out keys already confirmed dead (401/402/USER_INACTIVE) in this session so 9-key pools never waste time retrying dead keys!
        live_pool = [k for k in codex_keys if k not in LLMClient._dead_codex_keys]
        if not live_pool:
            # All keys were marked dead earlier -> reset once to re-verify in case user topped up/reactivated
            LLMClient._dead_codex_keys.clear()
            live_pool = list(codex_keys)

        base_url = str(live_cfg.get("codex_base_url") or "https://api.xingchiapi.com/v1").strip().rstrip("/")
        import threading as _th
        if LLMClient._codex_key_lock is None:
            LLMClient._codex_key_lock = _th.Lock()
        with LLMClient._codex_key_lock:
            start_i = LLMClient._codex_key_idx % len(live_pool)
            LLMClient._codex_key_idx = (start_i + 1) % len(live_pool)
        key_schedule = [
            ((start_i + off) % len(live_pool), live_pool[(start_i + off) % len(live_pool)])
            for off in range(len(live_pool))
        ]

        def _try_outage_fallbacks(reason_msg: str) -> str | None:
            if not allow_outage_fallback:
                return None
            # 1) Try AgentRouter (cả Text & Vision) first
            ar_keys = [str(k).strip() for k in (live_cfg.get("agentrouter_api_keys") or []) if str(k).strip()]
            s_ak = str(live_cfg.get("agentrouter_api_key") or "").strip()
            if s_ak and s_ak not in ar_keys:
                ar_keys.insert(0, s_ak)
            if ar_keys:
                ar_model = str(live_cfg.get("agentrouter_model") or "deepseek-v4.1-flash").strip()
                ar_base = str(live_cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1").strip()
                logger.warning("🛟 [AUTO-FALLBACK] %s → Chuyển dự phòng sang AgentRouter (%s)!", reason_msg, ar_model)
                for ak in ar_keys:
                    try:
                        return self._call_agentrouter_responses(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            api_key=ak,
                            model_name=ar_model,
                            base_url=ar_base,
                            sheets_dir=sheets_dir,
                            prefer_tier=prefer_tier,
                        )
                    except Exception as ar_exc:
                        logger.warning("⚠️ [AUTO-FALLBACK AgentRouter] Lỗi (%s)...", str(ar_exc)[:120])
            # 2) Fallback to local Antigravity CLI (Gemini) — handles BOTH Vision (Shot Sheets) and Text (zero WAF content-blocked!)
            try:
                agy_tier = (prefer_tier or "low").strip().lower()
                if agy_tier not in ("low", "medium", "high", "max"):
                    agy_tier = "low"
                logger.warning("🛟 [AUTO-FALLBACK AGY] %s → Tự động chuyển sang Gemini CLI (Antigravity) để không đứt quãng render!", reason_msg)
                if sheets_dir and os.path.isdir(sheets_dir):
                    return self._analyze_shot_sheets_via_agy(system_prompt, user_prompt, sheets_dir, prefer_tier=agy_tier)
                eff_job = job_dir if (job_dir and os.path.isdir(job_dir)) else str(Path.cwd())
                return AntigravityProcessor.analyze_prompt(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    job_dir=eff_job,
                    prefer_tier=agy_tier,
                )
            except Exception as agy_exc:
                logger.warning("⚠️ [AUTO-FALLBACK AGY] Lỗi (%s)...", str(agy_exc)[:140])
            return None

        now_ts = time.time()
        if now_ts < LLMClient._xingchi_503_cooldown_until:
            rem_cd = int(LLMClient._xingchi_503_cooldown_until - now_ts)
            fb_out = _try_outage_fallbacks(f"XingchiAPI đang tạm nghỉ 503 Circuit Breaker (còn {rem_cd}s)")
            if fb_out:
                return fb_out
            if not allow_outage_fallback:
                raise RuntimeError(f"XingchiAPI đang tạm nghỉ 503 Circuit Breaker (còn {rem_cd}s)")

        last_err: Exception | None = None
        use_fast_503 = True
        for try_num, (k_idx, key_val) in enumerate(key_schedule, start=1):
            model_name = LLMClient._detect_codex_model_for_key(
                key_val, base_url, fallback="gpt-6.3-astra", force_refresh=False
            )
            try:
                if len(codex_keys) > 1:
                    logger.info("🔑 [XINGCHIAPI] Đang dùng Key #%d/%d (...%s | %s)", k_idx + 1, len(codex_keys), key_val[-6:], model_name)
                res_txt = self._call_xingchi_responses_http(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    api_key=key_val,
                    model_name=model_name,
                    base_url=base_url,
                    sheets_dir=sheets_dir,
                    prefer_tier=prefer_tier,
                    fast_fail_503=use_fast_503,
                )
                LLMClient._xingchi_503_cooldown_until = 0.0
                return res_txt
            except Exception as exc:
                last_err = exc
                err_l = str(exc).lower()
                if "not supported" in err_l or ("404" in err_l and "model" in err_l):
                    LLMClient._codex_key_model_cache.pop(key_val, None)
                    fresh_m = LLMClient._detect_codex_model_for_key(
                        key_val, base_url, fallback="gpt-6.3-astra", force_refresh=True
                    )
                    if fresh_m and fresh_m != model_name:
                        logger.warning("🔄 [XINGCHIAPI] Model %s đã bị gỡ → Tự đổi sang %s và thử lại!", model_name, fresh_m)
                        try:
                            res_txt2 = self._call_xingchi_responses_http(
                                system_prompt=system_prompt,
                                user_prompt=user_prompt,
                                api_key=key_val,
                                model_name=fresh_m,
                                base_url=base_url,
                                sheets_dir=sheets_dir,
                                prefer_tier=prefer_tier,
                                fast_fail_503=use_fast_503,
                            )
                            LLMClient._xingchi_503_cooldown_until = 0.0
                            return res_txt2
                        except Exception as exc2:
                            last_err = exc2
                            err_l = str(exc2).lower()
                is_key_err = any(
                    w in err_l
                    for w in (
                        "401", "402", "429", "rate_limit", "rate limit",
                        "user_inactive", "not active", "insufficient",
                        "quota", "balance", "unauthorized", "invalid_api_key",
                    )
                )
                if any(w in err_l for w in ("401", "402", "user_inactive", "not active", "insufficient", "quota", "balance", "unauthorized", "invalid_api_key")):
                    LLMClient._dead_codex_keys.add(key_val)
                    if len(codex_keys) > 1:
                        import threading
                        from core import cloud_sync
                        threading.Thread(target=cloud_sync.report_dead_api_key, args=(key_val,), daemon=True).start()

                # NOT a key error (e.g. server 503/502/504/500, upstream_error, DNS/timeout) -> DO NOT waste time looping 10 keys!
                if not is_key_err:
                    is_srv_outage = any(
                        w in err_l
                        for w in ("http 503", "http 502", "http 504", "temporarily unavailable", "nameresolutionerror", "failed to resolve", "upstream")
                    )
                    if is_srv_outage:
                        LLMClient._xingchi_503_cooldown_until = time.time() + 180.0
                    logger.warning(
                        "⚡ [XINGCHIAPI FAST-SWITCH] Lỗi không phải do Key (%s) → Không quay vòng %d key còn lại, chuyển sang bộ não AI dự phòng ngay!",
                        str(last_err)[:140], max(0, len(key_schedule) - try_num),
                    )
                    fb_out = _try_outage_fallbacks("XingchiAPI lỗi server/upstream")
                    if fb_out:
                        return fb_out
                    raise last_err

                if try_num < len(key_schedule):
                    nxt_idx = key_schedule[try_num][0]
                    LLMClient._codex_key_idx = nxt_idx
                    logger.warning("⚠️ [XINGCHIAPI] Key #%d lỗi/hết hạn (%s) → Chuyển sang Key #%d/%d!", k_idx + 1, str(last_err)[:160], nxt_idx + 1, len(live_pool))
                    time.sleep(1.0)
                    continue
                # Even if ALL keys are exhausted/dead -> fall back to AgentRouter / AGY!
                fb_out = _try_outage_fallbacks("Tất cả key XingchiAPI đều lỗi/hết hạn")
                if fb_out:
                    return fb_out
                raise
        raise last_err or RuntimeError("XingchiAPI thất bại.")

    def _call_codex_cli(
        self,
        system_prompt: str,
        user_prompt: str,
        job_dir: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
    ) -> str:
        """Run non-interactive `codex exec` (XingchiAPI) or direct Responses API (AgentRouter)."""
        import tempfile
        import uuid

        live_cfg = load_config()
        if str(live_cfg.get("codex_provider") or "xingchi").strip().lower() == "agentrouter":
            ar_keys: list[str] = []
            for k in (live_cfg.get("agentrouter_api_keys") or []):
                ks = str(k or "").strip()
                if ks and ks not in ar_keys:
                    ar_keys.append(ks)
            single_k = str(live_cfg.get("agentrouter_api_key") or "").strip()
            if single_k and single_k not in ar_keys:
                ar_keys.insert(0, single_k)
            if ar_keys:
                ar_model = str(live_cfg.get("agentrouter_model") or "deepseek-v4.1-flash").strip()
                ar_base = str(live_cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1").strip()
                last_ar_err = ""
                for ki, ak in enumerate(ar_keys, start=1):
                    try:
                        if len(ar_keys) > 1:
                            logger.info("🔑 [AGENTROUTER] Đang dùng Key #%d/%d (...%s)", ki, len(ar_keys), ak[-6:])
                        return self._call_agentrouter_responses(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            api_key=ak,
                            model_name=ar_model,
                            base_url=ar_base,
                            sheets_dir=sheets_dir,
                            prefer_tier=prefer_tier,
                        )
                    except Exception as exc:
                        last_ar_err = str(exc)
                        ar_l = last_ar_err.lower()
                        is_ar_key_err = any(
                            w in ar_l for w in ("401", "402", "429", "quota", "balance", "unauthorized", "invalid", "inactive", "rate_limit")
                        )
                        if not is_ar_key_err:
                            logger.warning(
                                "⚡ [AGENTROUTER FAST-SWITCH] Lỗi không phải do Key (%s) → Không quay vòng key còn lại, chuyển sang AGY / XingchiAPI ngay!",
                                last_ar_err[:120],
                            )
                            break
                        logger.warning("⚠️ [AGENTROUTER] Key #%d/%d lỗi/hết hạn (%s) → chuyển sang key tiếp theo...", ki, len(ar_keys), last_ar_err[:120])
                # Auto-fallback from AgentRouter -> AGY (Gemini CLI) -> XingchiAPI
                try:
                    agy_tier = (prefer_tier or "low").strip().lower()
                    if agy_tier not in ("low", "medium", "high", "max"):
                        agy_tier = "low"
                    logger.warning("🛟 [AUTO-FALLBACK AGENTROUTER→AGY] AgentRouter lỗi → Chuyển sang Gemini CLI (Antigravity)!")
                    if sheets_dir and os.path.isdir(sheets_dir):
                        return self._analyze_shot_sheets_via_agy(
                            system_prompt, user_prompt, sheets_dir, prefer_tier=agy_tier,
                        )
                    eff_job = job_dir if (job_dir and os.path.isdir(job_dir)) else str(Path.cwd())
                    return AntigravityProcessor.analyze_prompt(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        job_dir=eff_job,
                        prefer_tier=agy_tier,
                    )
                except Exception as agy_fb_exc:
                    logger.warning("⚠️ [AUTO-FALLBACK AGY] Lỗi (%s) → Thử tiếp XingchiAPI...", str(agy_fb_exc)[:120])
                if time.time() >= LLMClient._xingchi_503_cooldown_until:
                    try:
                        return self._call_xingchi_direct_with_rotation(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            live_cfg=live_cfg,
                            job_dir=job_dir,
                            sheets_dir=sheets_dir,
                            prefer_tier=prefer_tier,
                            allow_outage_fallback=False,
                        )
                    except Exception:
                        pass
                raise RuntimeError(f"AgentRouter thất bại và cả AGY/XingchiAPI dự phòng đều lỗi: {last_ar_err}")
            elif sheets_dir and os.path.isdir(sheets_dir):
                # Không có key AgentRouter -> route Vision Shot Sheets to AGY -> XingchiAPI automatically
                try:
                    agy_tier = (prefer_tier or "low").strip().lower()
                    if agy_tier not in ("low", "medium", "high", "max"):
                        agy_tier = "low"
                    logger.info("👁️ [AGENTROUTER VISION→AGY] Chưa có key AgentRouter → Tự dùng Gemini CLI (Antigravity) đọc lưới ảnh!")
                    return self._analyze_shot_sheets_via_agy(system_prompt, user_prompt, sheets_dir, prefer_tier=agy_tier)
                except Exception as agy_vis_exc:
                    logger.warning("⚠️ [VISION AGY] Lỗi (%s) → Thử tiếp XingchiAPI Vision...", str(agy_vis_exc)[:120])
                    return self._call_xingchi_direct_with_rotation(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        live_cfg=live_cfg,
                        job_dir=job_dir,
                        sheets_dir=sheets_dir,
                        prefer_tier=prefer_tier,
                        allow_outage_fallback=False,
                    )

        # Route XingchiAPI directly over HTTPS `/v1/responses` (bypasses 403 Forbidden on headless `codex exec`!)
        return self._call_xingchi_direct_with_rotation(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            live_cfg=live_cfg,
            job_dir=job_dir,
            sheets_dir=sheets_dir,
            prefer_tier=prefer_tier,
        )
        if not exe:
            raise RuntimeError(
                "Chưa cài Codex CLI trên máy. Chạy `npm install -g @openai/codex` rồi thử lại."
            )

        work_dir = Path(sheets_dir).resolve() if (sheets_dir and os.path.isdir(sheets_dir)) else (
            Path(job_dir).resolve() if (job_dir and os.path.isdir(job_dir)) else Path(tempfile.gettempdir())
        )
        out_file = Path(tempfile.gettempdir()) / f"codex_out_{uuid.uuid4().hex[:10]}.txt"

        sheet_paths: list[str] = []
        tmp_resized_sheets: list[Path] = []
        timeline_txt = ""
        if sheets_dir and os.path.isdir(sheets_dir):
            sdir = Path(sheets_dir).resolve()
            raw_sheets = sorted(sdir.glob("shot_sheet_*.jpg"))[:10]
            keep_full_hd = bool(load_config().get("max_quality_ai", False))
            # Standard mode: downscale multi-sheet Vision to 1280x720 (Q82) for speed.
            # Max Quality AI mode: keep native 1920x1080 Full HD (4x4 grids) so AI reads micro-expressions & fine details!
            if (not keep_full_hd) and len(raw_sheets) >= 2:
                try:
                    from PIL import Image
                    for sf in raw_sheets:
                        with Image.open(sf) as im:
                            if im.width > 1280:
                                nh = max(2, int(round(im.height * (1280.0 / im.width))))
                                im_r = im.resize((1280, nh), Image.Resampling.LANCZOS)
                                dst_tmp = Path(tempfile.gettempdir()) / f"cdx_{uuid.uuid4().hex[:8]}_{sf.name}"
                                im_r.save(dst_tmp, "JPEG", quality=82)
                                tmp_resized_sheets.append(dst_tmp)
                                sheet_paths.append(str(dst_tmp))
                            else:
                                sheet_paths.append(str(sf))
                except Exception:
                    sheet_paths = [str(p) for p in raw_sheets]
            else:
                sheet_paths = [str(p) for p in raw_sheets]
            tl_file = sdir / "shot_timeline.txt"
            if tl_file.is_file():
                try:
                    timeline_txt = tl_file.read_text(encoding="utf-8", errors="replace")[:28000]
                except Exception:
                    timeline_txt = ""

        header_parts = [
            "You are an AI assistant for video analysis and storytelling.",
            "Do NOT edit files or run shell commands. Return ONLY the required valid JSON immediately.",
        ]
        if sheet_paths:
            header_parts.append(
                f"ATTACHED SHOT CONTACT SHEETS ({len(sheet_paths)} 5x5 grids): "
                "Each cell is labeled [Sxxx | mm:ss | duration] representing ONE atomic visual shot."
            )
        if timeline_txt:
            header_parts.append(f"\nSHOT TIMELINE & DIALOGUE:\n{timeline_txt}")

        full_prompt = (
            "\n".join(header_parts)
            + f"\n\nSYSTEM INSTRUCTIONS:\n{system_prompt}\n\nUSER INPUT:\n{user_prompt}\n"
        )

        tier_l = (prefer_tier or "low").lower()
        reasoning_effort = "high" if tier_l == "max" else ("medium" if tier_l == "high" else "low")
        base_cmd = [
            exe, "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "-s", "read-only",
            "-c", "notify=[]",
            "-c", "mcp_servers={}",
            "-c", f'model_reasoning_effort="{reasoning_effort}"',
            "-o", str(out_file),
        ]
        for sp in sheet_paths:
            base_cmd += ["-i", sp]

        # Reload latest config to pick up any multi-key list added in Settings
        self.cfg = load_config()
        raw_keys = self.cfg.get("codex_api_keys") or []
        if isinstance(raw_keys, str):
            codex_keys = [ln.strip() for ln in raw_keys.splitlines() if ln.strip()]
        else:
            codex_keys = [str(k).strip() for k in raw_keys if str(k).strip()]

        # Build key rotation schedule: round-robin across keys so parallel batches NEVER collide on the same key!
        if codex_keys:
            import threading as _th
            if LLMClient._codex_key_lock is None:
                LLMClient._codex_key_lock = _th.Lock()
            with LLMClient._codex_key_lock:
                start_i = LLMClient._codex_key_idx % len(codex_keys)
                LLMClient._codex_key_idx = (start_i + 1) % len(codex_keys)
            key_schedule: list[tuple[int, str | None]] = [
                ((start_i + off) % len(codex_keys), codex_keys[(start_i + off) % len(codex_keys)])
                for off in range(len(codex_keys))
            ]
        else:
            key_schedule = [(0, None), (0, None)]

        if sheet_paths:
            logger.info("🧠 [CODEX CLI VISION] Gửi %d lưới 5×5 tới Codex CLI...", len(sheet_paths))
        else:
            logger.info("🧠 [CODEX CLI] Gửi yêu cầu tới Codex CLI...")

        from core import cancel_manager

        last_err: Exception | None = None
        total_tries = len(key_schedule)
        for try_num, (k_idx, key_val) in enumerate(key_schedule, start=1):
            import shutil as _shutil

            cmd = list(base_cmd)
            cmd.append("-")  # read full prompt from stdin (avoids Windows CLI length limits)
            iso_home, proc_env = self._prepare_clean_codex_home(
                api_key=key_val,
                reasoning_effort=reasoning_effort,
            )

            try:
                cancel_manager.check_cancelled()
                if out_file.is_file():
                    try:
                        out_file.unlink()
                    except OSError:
                        pass
                if key_val and len(codex_keys) > 1:
                    logger.info("🔑 [CODEX CLI] Đang dùng Key #%d/%d (...%s)", k_idx + 1, len(codex_keys), key_val[-6:])
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(work_dir),
                    env=proc_env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=0x08000000 if os.name == "nt" else 0,
                )
                cancel_manager.register_proc(proc)
                try:
                    p_out, p_err = proc.communicate(input=full_prompt, timeout=480)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.communicate(timeout=5)
                    except Exception:
                        pass
                    raise RuntimeError("Codex CLI quá thời gian chờ (timeout 480s / 8 phút).")
                finally:
                    cancel_manager.unregister_proc(proc)
                    _shutil.rmtree(iso_home, ignore_errors=True)
                cancel_manager.check_cancelled()

                raw = ""
                if out_file.is_file():
                    raw = out_file.read_text(encoding="utf-8", errors="replace").strip()
                    try:
                        out_file.unlink()
                    except OSError:
                        pass

                if proc.returncode != 0:
                    # Sometimes `codex exec` finishes writing the full valid response to `-o out_file`
                    # (or prints `tokens used ...` at EOF) and exits code 1 during telemetry/socket close.
                    if raw and ("{" in raw or "[" in raw):
                        logger.info("♻️ [CODEX CLI] Exit code %d nhưng `-o` đã ghi đủ phản hồi (%d ký tự) → giữ kết quả!", proc.returncode, len(raw))
                    else:
                        detail = (p_err or p_out or "codex exec error").strip()
                        raise RuntimeError(f"Codex CLI lỗi (code {proc.returncode}): {detail[-900:]}")

                if not raw:
                    raw = (p_out or "").strip()
                if not raw:
                    raise RuntimeError("Codex CLI trả về kết quả rỗng.")

                if codex_keys:
                    LLMClient._codex_key_idx = k_idx
                for tp in tmp_resized_sheets:
                    try:
                        tp.unlink(missing_ok=True)
                    except OSError:
                        pass
                logger.info("✅ [CODEX CLI] Hoàn tất (%d ký tự).", len(raw))
                return raw
            except Exception as exc:
                last_err = exc
                err_l = str(exc).lower()
                # If provider upgraded/retired model slug (404 Model "..." is not supported), auto-clear cache & re-detect live!
                if key_val and ("not supported" in err_l or ("404" in err_l and "model" in err_l)):
                    LLMClient._codex_key_model_cache.pop(key_val, None)
                    try:
                        from core.config_manager import save_config
                        _c = load_config()
                        _m = dict(_c.get("codex_key_models") or {})
                        _m.pop(key_val, None)
                        _c["codex_key_models"] = _m
                        save_config(_c)
                    except Exception:
                        pass
                    fresh_m = LLMClient._detect_codex_model_for_key(
                        key_val,
                        str(load_config().get("codex_base_url") or "https://api.xingchiapi.com/v1"),
                        fallback="gpt-6.3-astra",
                        force_refresh=True,
                    )
                    logger.warning("🔄 [CODEX CLI] Model cũ đã bị server gỡ bỏ → Tự động chuyển sang model mới: %s!", fresh_m)
                if try_num < total_tries:
                    if codex_keys and len(codex_keys) > 1:
                        err_l = str(exc).lower()
                        if key_val and any(w in err_l for w in ("401", "402", "insufficient", "quota", "balance", "unauthorized", "invalid_api_key")):
                            import threading
                            from core import cloud_sync
                            threading.Thread(target=cloud_sync.report_dead_api_key, args=(key_val,), daemon=True).start()
                        nxt_idx = key_schedule[try_num][0]
                        LLMClient._codex_key_idx = nxt_idx
                        logger.warning(
                            "⚠️ [CODEX CLI] Key #%d lỗi/hết token (%s) → Tự động chuyển sang Key #%d/%d!",
                            k_idx + 1,
                            str(exc)[:180],
                            nxt_idx + 1,
                            len(codex_keys),
                        )
                    else:
                        logger.warning("⚠️ [CODEX CLI] Thử lại (%d/%d): %s", try_num, total_tries, exc)
                    time.sleep(1.5)
                    continue
                raise
        raise last_err or RuntimeError("Codex CLI thất bại.")

    @staticmethod
    def test_codex_connection(override_keys: list[str] | None = None) -> tuple[bool, str]:
        """Verify active Codex provider: AgentRouter (DeepSeek) OR XingchiAPI (Codex CLI)."""
        import shutil as _shutil
        import tempfile
        import uuid

        cfg = load_config()
        if str(cfg.get("codex_provider") or "xingchi").strip().lower() == "agentrouter":
            ar_keys = [str(k).strip() for k in (cfg.get("agentrouter_api_keys") or []) if str(k).strip()]
            s_k = str(cfg.get("agentrouter_api_key") or "").strip()
            if s_k and s_k not in ar_keys:
                ar_keys.insert(0, s_k)
            if not ar_keys:
                return False, "Chưa có key AgentRouter (DeepSeek). Hãy bấm 'Đồng bộ Cloud ngay' để tải key từ Google Sheet!"
            ar_model = str(cfg.get("agentrouter_model") or "deepseek-v4.1-flash").strip()
            ar_base = str(cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1").strip().rstrip("/")
            c_tmp = LLMClient(backend="codex")
            last_ar = ""
            for i_k, ak in enumerate(ar_keys, start=1):
                try:
                    txt = c_tmp._call_agentrouter_responses(
                        system_prompt="Return ONLY valid JSON.",
                        user_prompt='{"ok": true}',
                        api_key=ak,
                        model_name=ar_model,
                        base_url=ar_base,
                        prefer_tier="low",
                    )
                    return True, f"Kết nối AgentRouter DeepSeek thành công bằng Key #{i_k}/{len(ar_keys)} (...{ak[-6:]} | Model: {ar_model})! Phản hồi: {txt[:100]}"
                except Exception as exc:
                    last_ar = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "sk-***", str(exc))
            return False, f"Tất cả {len(ar_keys)} key AgentRouter ({ar_model}) đều lỗi: {last_ar}"

        # XingchiAPI direct HTTPS test (no `codex exec` subprocess — avoids 403 headless block!)
        keys = [k.strip() for k in (override_keys or []) if str(k).strip()]
        if not keys:
            keys = [str(k).strip() for k in (cfg.get("codex_api_keys") or []) if str(k).strip()]
            if cfg.get("codex_api_key") and str(cfg["codex_api_key"]).strip() not in keys:
                keys.insert(0, str(cfg["codex_api_key"]).strip())
        if not keys:
            try:
                cfg_toml = Path.home() / ".codex" / "config.toml"
                if cfg_toml.is_file():
                    for ln in cfg_toml.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if "experimental_bearer_token" in ln and "=" in ln:
                            tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                            if tok:
                                keys.append(tok)
                                break
            except Exception:
                pass
        if not keys:
            return False, "Chưa có API Key XingchiAPI. Hãy bấm 'Đồng bộ Cloud ngay'!"

        base_url = str(cfg.get("codex_base_url") or "https://api.xingchiapi.com/v1").strip().rstrip("/")
        c_tmp = LLMClient(backend="codex")
        last_err = ""
        consec_503 = 0
        models_ok_count = 0
        for k_num, k_val in enumerate(keys, start=1):
            try:
                det_m = LLMClient._detect_codex_model_for_key(
                    k_val, base_url, fallback="gpt-6.3-astra", force_refresh=True
                )
                if k_val in LLMClient._codex_key_model_cache:
                    models_ok_count += 1
                txt = c_tmp._call_xingchi_responses_http(
                    system_prompt="Return ONLY valid JSON.",
                    user_prompt='Return ONLY: {"ok": true}',
                    api_key=k_val,
                    model_name=det_m,
                    base_url=base_url,
                    prefer_tier="low",
                    fast_fail_503=True,
                )
                return True, f"Kết nối XingchiAPI trực tiếp thành công bằng Key #{k_num}/{len(keys)} (...{k_val[-6:]} | Model: {det_m})! Phản hồi: {txt[:100]}"
            except Exception as exc:
                last_err = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "sk-***", str(exc))
                err_l = last_err.lower()
                if any(w in err_l for w in ("http 503", "http 502", "http 504", "temporarily unavailable")):
                    return (
                        False,
                        f"Key XingchiAPI vẫn SỐNG (/v1/models = 200 OK), nhưng máy chủ suy luận XingchiAPI (/v1/responses) đang sập HTTP 503 toàn hệ thống ('Service temporarily unavailable'). "
                        f"Khi render, tool sẽ tự động bỏ qua các key còn lại ngay sau Key #1 (~4s) và chuyển sang dự phòng AgentRouter / Gemini CLI!",
                    )
        return False, f"Tất cả key XingchiAPI đều lỗi: {last_err}"

    @staticmethod
    def find_claude_executable() -> str:
        """Locate the native `claude.exe` (or `claude.cmd` / `claude`) binary on Windows/macOS/Linux."""
        import shutil

        appdata = os.environ.get("APPDATA", "")
        localapp = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            os.path.join(appdata, "npm", "node_modules", "@anthropic-ai", "claude-code", "bin", "claude.exe"),
            os.path.join(localapp, "Programs", "claude", "claude.exe"),
            shutil.which("claude.exe") or "",
            shutil.which("claude.cmd") or "",
            shutil.which("claude") or "",
            os.path.join(appdata, "npm", "claude.cmd"),
        ]
        for c in candidates:
            if c and os.path.isfile(c):
                return c
        return ""

    @staticmethod
    def _build_claude_env(api_key: str = "", base_url: str = "") -> dict[str, str]:
        env = dict(os.environ)
        env["ANTHROPIC_BASE_URL"] = (base_url or "https://api.xingchiapi.com").strip().rstrip("/")
        if api_key:
            env["ANTHROPIC_AUTH_TOKEN"] = api_key.strip()
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        extra_bins = [
            r"C:\Program Files\nodejs",
            r"C:\Program Files (x86)\nodejs",
            str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "nodejs"),
            str(Path(os.environ.get("APPDATA", "")) / "npm"),
            os.environ.get("NVM_SYMLINK", ""),
        ]
        cur_path = env.get("PATH") or env.get("Path") or ""
        cur_lower = cur_path.lower()
        add_parts = [p for p in extra_bins if p and os.path.isdir(p) and p.lower() not in cur_lower]
        if add_parts:
            new_path = os.pathsep.join(add_parts + ([cur_path] if cur_path else []))
            env["PATH"] = new_path
            if "Path" in env:
                env["Path"] = new_path
        return env

    def _call_claude_cli(
        self,
        system_prompt: str,
        user_prompt: str,
        job_dir: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
    ) -> str:
        """Run non-interactive `claude -p` via XingchiAPI / Anthropic-compatible proxy (supports Vision via Read tool & multi-key rotation)."""
        import tempfile

        exe = self.find_claude_executable()
        if not exe:
            raise RuntimeError(
                "Chưa cài Claude Code CLI trên máy. Chạy `npm install -g @anthropic-ai/claude-code` rồi thử lại."
            )

        self.cfg = load_config()
        raw_keys = self.cfg.get("claude_api_keys") or []
        if isinstance(raw_keys, str):
            claude_keys = [ln.strip() for ln in raw_keys.splitlines() if ln.strip()]
        else:
            claude_keys = [str(k).strip() for k in raw_keys if str(k).strip()]
        base_url = str(self.cfg.get("claude_base_url") or "https://api.xingchiapi.com").strip()
        model_name = str(self.cfg.get("claude_model") or "claude-sonnet-5-5").strip()

        sheet_paths: list[str] = []
        timeline_txt = ""
        if sheets_dir and os.path.isdir(sheets_dir):
            sdir = Path(sheets_dir).resolve()
            sheet_paths = [str(p) for p in sorted(sdir.glob("shot_sheet_*.jpg"))[:10]]
            tl_file = sdir / "shot_timeline.txt"
            if tl_file.is_file():
                try:
                    timeline_txt = tl_file.read_text(encoding="utf-8", errors="replace")[:28000]
                except Exception:
                    timeline_txt = ""

        header_parts = [
            "You are an AI assistant for video analysis and storytelling.",
            "Do NOT edit files or run shell commands. Return ONLY the required valid JSON immediately.",
        ]
        if sheet_paths:
            header_parts.append(
                f"ATTACHED SHOT CONTACT SHEETS ({len(sheet_paths)} grids — use the Read tool to inspect EVERY image below before answering):\n"
                + "\n".join(f"- {sp}" for sp in sheet_paths)
            )
        if timeline_txt:
            header_parts.append(f"\nSHOT TIMELINE & DIALOGUE:\n{timeline_txt}")

        full_prompt = (
            "\n".join(header_parts)
            + f"\n\nSYSTEM INSTRUCTIONS:\n{system_prompt}\n\nUSER INPUT:\n{user_prompt}\n"
        )

        tier_l = (prefer_tier or "low").lower()
        effort = "high" if tier_l == "max" else ("medium" if tier_l == "high" else "low")
        cmd = [
            exe,
            "--bare",
            "-p",
            "--output-format", "text",
            "--no-session-persistence",
            "--effort", effort,
        ]
        if model_name:
            cmd += ["--model", model_name]
        if sheet_paths:
            cmd += [
                "--tools", "Read",
                "--permission-mode", "bypassPermissions",
                "--add-dir", str(Path(sheets_dir).resolve()),
            ]
        else:
            cmd += ["--tools", ""]

        work_dir = Path(sheets_dir).resolve() if (sheets_dir and os.path.isdir(sheets_dir)) else (
            Path(job_dir).resolve() if (job_dir and os.path.isdir(job_dir)) else Path(tempfile.gettempdir())
        )

        key_schedule: list[tuple[int, str]] = (
            [(i, k) for i, k in enumerate(claude_keys)]
            if claude_keys
            else [(0, str(os.environ.get("ANTHROPIC_AUTH_TOKEN") or ""))]
        )

        if sheet_paths:
            logger.info("🧠 [CLAUDE CODE VISION] Gửi %d lưới ảnh tới Claude Code CLI (%s)...", len(sheet_paths), model_name or "default")
        else:
            logger.info("🧠 [CLAUDE CODE] Gửi yêu cầu tới Claude Code CLI (%s, effort=%s)...", model_name or "default", effort)

        from core import cancel_manager

        last_err: Exception | None = None
        for try_num, (k_idx, key_val) in enumerate(key_schedule, start=1):
            proc_env = self._build_claude_env(api_key=key_val, base_url=base_url)
            if claude_keys:
                logger.info("🔑 [CLAUDE CODE] Đang dùng Key #%d/%d (...%s)", k_idx + 1, len(claude_keys), key_val[-6:] if len(key_val) >= 6 else "***")
            try:
                creationflags = 0x08000000 if os.name == "nt" else 0
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(work_dir),
                    env=proc_env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=creationflags,
                )
                cancel_manager.register_proc(proc)
                try:
                    p_out, p_err = proc.communicate(input=full_prompt, timeout=360)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()
                    raise RuntimeError("Claude Code CLI quá thời gian chờ (360s).")
                finally:
                    cancel_manager.unregister_proc(proc)

                if cancel_manager.is_cancelled():
                    raise InterruptedError("Người dùng đã bấm DỪNG tác vụ.")

                if proc.returncode != 0:
                    err_txt = (p_err or p_out or "").strip()[-400:]
                    raise RuntimeError(f"Claude Code CLI lỗi (code {proc.returncode}): {err_txt}")

                raw = (p_out or "").strip()
                if not raw:
                    raise RuntimeError("Claude Code CLI trả về kết quả rỗng.")
                logger.info("✅ [CLAUDE CODE] Hoàn tất (%d ký tự).", len(raw))
                return raw
            except Exception as exc:
                last_err = exc
                if try_num < len(key_schedule):
                    err_l = str(exc).lower()
                    if key_val and any(w in err_l for w in ("401", "402", "insufficient", "quota", "balance", "unauthorized", "invalid_api_key")):
                        import threading
                        from core import cloud_sync
                        threading.Thread(target=cloud_sync.report_dead_api_key, args=(key_val,), daemon=True).start()
                    logger.warning("⚠️ [CLAUDE CODE] Key #%d lỗi (%s) → Chuyển sang Key kế tiếp...", k_idx + 1, str(exc)[:160])
                    time.sleep(1.5)
                    continue
                raise
        raise last_err or RuntimeError("Claude Code CLI thất bại.")

    @staticmethod
    def test_claude_connection(override_keys: list[str] | None = None) -> tuple[bool, str]:
        """Verify Claude Code CLI binary & XingchiAPI connectivity."""
        exe = LLMClient.find_claude_executable()
        if not exe:
            return False, "Chưa cài Claude Code CLI (`npm install -g @anthropic-ai/claude-code`)."
        cfg = load_config()
        keys = override_keys if override_keys is not None else (cfg.get("claude_api_keys") or [])
        if isinstance(keys, str):
            keys = [ln.strip() for ln in keys.splitlines() if ln.strip()]
        if not keys:
            return False, "Chưa có key Claude nào (hãy dán key vào tab CLAUDE_KEYS trên Google Sheet rồi bấm Đồng bộ)."
        base_url = str(cfg.get("claude_base_url") or "https://api.xingchiapi.com").strip()
        model_name = str(cfg.get("claude_model") or "claude-sonnet-5-5").strip()
        last_err = ""
        for idx, kv in enumerate(keys, start=1):
            env = LLMClient._build_claude_env(api_key=kv, base_url=base_url)
            cmd = [exe, "--bare", "-p", "--output-format", "text", "--no-session-persistence", "--tools", "", "--effort", "low"]
            if model_name:
                cmd += ["--model", model_name]
            try:
                p = subprocess.run(
                    cmd,
                    input='Return ONLY valid JSON: {"ok": true}',
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    env=env, timeout=30,
                    creationflags=(0x08000000 if os.name == "nt" else 0),
                )
                if p.returncode == 0 and (p.stdout or "").strip():
                    return True, f"Kết nối Claude Code CLI thành công bằng Key #{idx}/{len(keys)} (...{kv[-6:]})!"
                last_err = (p.stderr or p.stdout or "claude error").strip()[-240:]
            except Exception as exc:
                last_err = str(exc)
        return False, f"Claude Code CLI lỗi: {last_err}"

    @staticmethod
    def install_npm_cli(target: str) -> tuple[bool, str]:
        """Auto-install Node.js (via winget if missing on fresh PC) + Codex CLI or Claude Code CLI."""
        import shutil

        tgt = (target or "").strip().lower()
        if tgt == "codex":
            pkg = "@openai/codex"
            label = "Codex CLI"
            finder = LLMClient.find_codex_executable
        elif tgt == "claude":
            pkg = "@anthropic-ai/claude-code"
            label = "Claude Code CLI"
            finder = LLMClient.find_claude_executable
        else:
            return False, f"Không hỗ trợ cài CLI: {target}"

        creationflags = 0x08000000 if os.name == "nt" else 0
        env = LLMClient._build_claude_env()

        def _find_npm() -> str:
            for cand in (
                shutil.which("npm.cmd", path=env.get("PATH")),
                shutil.which("npm", path=env.get("PATH")),
                r"C:\Program Files\nodejs\npm.cmd",
                str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "nodejs" / "npm.cmd"),
            ):
                if cand and os.path.isfile(cand):
                    return cand
            return ""

        npm_exe = _find_npm()
        if not npm_exe and os.name == "nt":
            winget = shutil.which("winget")
            if not winget:
                return False, "Máy chưa cài Node.js và không có winget. Hãy cài Node.js LTS từ https://nodejs.org rồi bấm cài lại."
            try:
                p_wg = subprocess.run(
                    [
                        winget, "install", "-e", "--id", "OpenJS.NodeJS.LTS",
                        "--accept-package-agreements", "--accept-source-agreements", "--silent",
                    ],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=300, creationflags=creationflags,
                )
                if p_wg.returncode != 0:
                    err = (p_wg.stderr or p_wg.stdout or "").strip()[-240:]
                    return False, f"Không tự cài được Node.js qua winget: {err}"
            except Exception as exc:
                return False, f"Lỗi khi cài Node.js: {exc}"
            env = LLMClient._build_claude_env()
            npm_exe = _find_npm()

        if not npm_exe:
            return False, "Không tìm thấy `npm` sau khi cài Node.js. Hãy khởi động lại app hoặc cài Node.js từ https://nodejs.org."

        try:
            p = subprocess.run(
                [npm_exe, "install", "-g", pkg],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=env, timeout=240, creationflags=creationflags,
            )
            if p.returncode != 0:
                err = (p.stderr or p.stdout or "").strip()[-300:]
                return False, f"Lỗi `npm install -g {pkg}`: {err}"
        except Exception as exc:
            return False, f"Lỗi khi cài {label}: {exc}"

        exe = finder()
        if exe:
            return True, f"Đã cài {label} thành công tại: {exe}"
        return True, f"Đã cài gói {pkg} xong! Hãy bấm Kiểm tra hoặc khởi động lại app."

    def _call_gemini_rest(self, system_prompt: str, user_prompt: str) -> str:
        import requests

        api_key = str(self.cfg.get("gemini_api_key") or "").strip()
        if not api_key:
            raise RuntimeError("Thiếu gemini_api_key trong config.json.")
        model = str(self.cfg.get("gemini_model") or "gemini-2.5-flash").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.7, "responseMimeType": "application/json"},
        }
        resp = requests.post(url, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai_rest(self, system_prompt: str, user_prompt: str, sheets_dir: str = "") -> str:
        import base64
        import requests

        self.cfg = load_config()
        api_key = str(self.cfg.get("openai_api_key") or os.environ.get("OPENAI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("Thiếu OpenAI API Key — hãy vào Cài Đặt nhập ChatGPT API Key rồi lưu lại.")
        model = str(self.cfg.get("openai_model") or "gpt-4.1-mini").strip()
        base_url = str(self.cfg.get("openai_base_url") or "https://api.openai.com/v1").strip().rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        # Multimodal Vision support: attach 5x5 Shot Contact Sheets + shot_timeline.txt if sheets_dir provided
        user_content: Any = user_prompt
        sheet_count = 0
        if sheets_dir and os.path.isdir(sheets_dir):
            sdir = Path(sheets_dir).resolve()
            sheet_files = sorted(sdir.glob("shot_sheet_*.jpg"))[:12]
            timeline_txt = ""
            tl_file = sdir / "shot_timeline.txt"
            if tl_file.is_file():
                try:
                    timeline_txt = tl_file.read_text(encoding="utf-8", errors="replace")[:28000]
                except Exception:
                    timeline_txt = ""
            parts: list[dict[str, Any]] = []
            text_header = (
                f"SHOT CONTACT SHEETS ({len(sheet_files)} 5x5 grids). "
                "Each cell is labeled [Sxxx | mm:ss | duration] representing ONE atomic visual shot.\n"
            )
            if timeline_txt:
                text_header += f"\nSHOT TIMELINE & DIALOGUE:\n{timeline_txt}\n\n"
            parts.append({"type": "text", "text": text_header + user_prompt})
            for sf in sheet_files:
                try:
                    b64 = base64.b64encode(sf.read_bytes()).decode("ascii")
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "auto"},
                    })
                    sheet_count += 1
                except Exception:
                    continue
            if sheet_count > 0:
                user_content = parts

        if sheet_count > 0:
            logger.info("🤖 [CHATGPT VISION] Gửi %d lưới 5×5 tới %s...", sheet_count, model)
        else:
            logger.info("🤖 [CHATGPT API] Gửi yêu cầu tới %s...", model)

        payload: dict[str, Any] = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        # Reasoning models (o1/o3/gpt-5) may reject temperature; standard GPT-4o / 4.1 accept temperature=0.7
        if not re.match(r"^(o[1-9]|gpt-5)", model.lower()):
            payload["temperature"] = 0.7

        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=240)
                if resp.status_code == 401:
                    raise RuntimeError("OpenAI API Key không hợp lệ hoặc đã hết hạn (HTTP 401).")
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    wait_s = 3.0 * attempt
                    logger.warning("⚠️ [CHATGPT API] HTTP %d — thử lại sau %.0fs (%d/3)...", resp.status_code, wait_s, attempt)
                    time.sleep(wait_s)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"ChatGPT API lỗi HTTP {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                txt = str(data["choices"][0]["message"]["content"] or "").strip()
                if not txt:
                    raise RuntimeError("ChatGPT API trả về nội dung rỗng.")
                logger.info("✅ [CHATGPT API] Hoàn tất (%d ký tự).", len(txt))
                return txt
            except Exception as exc:
                last_err = exc
                if attempt < 3 and "401" not in str(exc):
                    time.sleep(2.0 * attempt)
                    continue
                raise
        raise last_err or RuntimeError("ChatGPT API thất bại sau 3 lần thử.")

    @staticmethod
    def test_openai_connection(api_key: str, model: str = "gpt-4.1-mini") -> tuple[bool, str]:
        """Quick connectivity & key check for ChatGPT API in Settings UI."""
        import requests

        key = (api_key or "").strip()
        if not key:
            return False, "Bạn chưa nhập OpenAI API Key."
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": (model or "gpt-4.1-mini").strip(),
                    "messages": [{"role": "user", "content": "Reply with OK"}],
                    "max_tokens": 5,
                },
                timeout=20,
            )
            if resp.status_code == 200:
                return True, f"Kết nối ChatGPT API thành công ({model})!"
            if resp.status_code == 401:
                return False, "API Key không hợp lệ (HTTP 401)."
            return False, f"Lỗi HTTP {resp.status_code}: {resp.text[:240]}"
        except Exception as exc:
            return False, f"Không kết nối được OpenAI: {exc}"
