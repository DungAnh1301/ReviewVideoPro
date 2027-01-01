"""LLM and vision client using the active GUI selection and per-video fallback.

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
from core import cancel_manager
from core.antigravity_processor import AntigravityProcessor
from core.config_manager import load_config
from review_engine.api_transport import ANALYSIS_READ_TIMEOUT, ApiCallError

try:
    from .ai_preflight import (
        CUSTOM_PREFIX,
        RouteSession,
        custom_endpoint_candidates,
        get_custom_provider,
        redact_secret,
        _extract_text_from_agentrouter_response as _extract_api_text,
        confirm_pool_capability,
        legacy_probe_kind,
        plan_routes,
        is_routed_provider,
        pool_entry,
        keys_from_cfg,
        probe_provider,
        probe_selection,
        resolve_primary_provider,
        route_config_signature,
    )
except ImportError:  # pragma: no cover - khi import kiểu top-level
    from ai_preflight import (
        CUSTOM_PREFIX,
        RouteSession,
        custom_endpoint_candidates,
        get_custom_provider,
        redact_secret,
        _extract_text_from_agentrouter_response as _extract_api_text,
        confirm_pool_capability,
        legacy_probe_kind,
        plan_routes,
        is_routed_provider,
        pool_entry,
        keys_from_cfg,
        probe_provider,
        probe_selection,
        resolve_primary_provider,
        route_config_signature,
    )

logger = logging.getLogger("LLMClient")


class _RouteError(RuntimeError):
    """Router has handled recovery. Do not replay the same call as a JSON correction."""


class VisionBatchError(_RouteError):
    """The caller can reduce this image request while keeping the selected route."""


def _failure_kind(exc: Exception) -> str:
    if isinstance(exc, ApiCallError):
        return exc.kind
    # Older direct clients and AGY don't expose structured errors. Only known service
    # failures are evidence against a provider. Local errors must never advance a route.
    if isinstance(exc, (TimeoutError, ConnectionError, subprocess.TimeoutExpired)):
        return "transient"
    if not isinstance(exc, RuntimeError):
        return "request"
    msg = str(exc).lower()
    if re.search(r"\bhttp\s+(400|413|422)\b", msg) or "content-blocked" in msg:
        return "request"
    if msg.strip() == "quota" or re.search(r"\bhttp\s+(401|402)\b", msg) or any(s in msg for s in (
        "invalid_api_key", "invalid api key", "insufficient balance", "quota reached", "quota exceeded",
        "insufficient_quota", "user_inactive", "unauthenticated", "key expired", "account disabled",
        "not logged in", "chưa có key", "chưa có api key", "không có key",
    )):
        return "account"
    if any(s in msg for s in ("http 404", "404 model", "model_not_found", "cli chưa sẵn sàng")):
        return "unavailable"
    if re.search(r"\bhttp\s+(408|429|5\d\d)\b", msg) or any(s in msg for s in (
        "timeout", "timed out", "connection reset", "connection refused", "server_error", "rate_limit",
        "failed to resolve", "upstream_error", "overloaded", "không trả kết quả", "response rỗng",
        "không kết nối được api", "hết thời gian chờ api", "trả về rỗng", "phản hồi rỗng",
    )):
        return "transient"
    return "request"


def _retry_pause() -> None:
    for _ in range(10):
        cancel_manager.check_cancelled()
        time.sleep(0.1)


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
    """Ask one selected AI and move to a backup only after failure."""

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
        if tp.startswith(CUSTOM_PREFIX):
            self.backend = tp
        elif tp in ("agentrouter", "xingchi") or tp.startswith("pool:"):
            self.backend = "codex"
        elif tp == "agy":
            self.backend = "agy"
        elif session.primary.startswith(CUSTOM_PREFIX):
            self.backend = session.primary
        elif session.primary in ("agentrouter", "xingchi") or session.primary.startswith("pool:"):
            self.backend = "codex"
        else:
            self.backend = session.primary or self.backend

    def set_route_session(self, session: RouteSession | None, backend: str = "") -> None:
        """Gắn RouteSession đã preflight cho LLMClient (dùng cho toàn bộ job hiện tại)."""
        with self._route_lock:
            self._route_session = session
        if session is not None and session.primary:
            prim = str(session.primary).strip().lower()
            if is_routed_provider(prim):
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
        *, adaptive_vision: bool = False,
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
                    adaptive_vision=adaptive_vision,
                )
            except _RouteError:
                raise
            except Exception as exc:
                if self._is_cancelled_error(exc):
                    raise
                last_err = exc
                logger.warning("Lỗi gọi AI (lần %d/%d). %s", attempt, retries, exc)
                continue
            try:
                return extract_json_object(raw)
            except ValueError:
                # A model answering in the wrong format is still online.
                last_err = ValueError("AI trả về JSON không hợp lệ.")
                logger.warning("JSON chưa hợp lệ (lần %d/%d). Giữ nguyên AI đã chọn.", attempt, retries)
                if attempt < retries:
                    user_prompt += ("\n\nThe previous response was invalid JSON. "
                                    "Return only valid JSON matching the requested schema, without explanation.")
        raise RuntimeError(f"Không gọi được AI hoặc JSON lỗi: {last_err}") from last_err

    def _is_cancelled_error(self, exc: BaseException) -> bool:
        return (cancel_manager.is_cancelled() or isinstance(exc, InterruptedError)
                or (not isinstance(exc, ApiCallError) and "cancel" in str(exc).lower()))

    def _call_agy_direct(
        self,
        system_prompt: str,
        user_prompt: str,
        job_dir: str = "",
        video_proxy_path: str = "",
        sheets_dir: str = "",
        prefer_tier: str = "low",
        max_attempts: int | None = None,
        preferred_model: str = "",
    ) -> str:
        """Gọi AGY (Gemini CLI), KHÔNG tự fallback sang provider khác (để router/preflight quyết định)."""
        agy_tier = (prefer_tier or "low").strip().lower()
        if agy_tier not in ("low", "medium", "high", "max"):
            agy_tier = "low"
        if sheets_dir and os.path.isdir(sheets_dir):
            return self._analyze_shot_sheets_via_agy(
                system_prompt, user_prompt, sheets_dir, prefer_tier=agy_tier, max_attempts=max_attempts, preferred_model=preferred_model,
            )
        if video_proxy_path:
            return AntigravityProcessor.analyze_local_video(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                job_dir=job_dir,
                video_path=video_proxy_path,
                max_attempts=max_attempts, preferred_model=preferred_model,
            )
        return AntigravityProcessor.analyze_prompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            job_dir=job_dir,
            prefer_tier=agy_tier,
            max_attempts=max_attempts, preferred_model=preferred_model,
        )

    def _maybe_hot_switch_route(self, live_cfg: dict[str, Any]) -> None:
        """Read GUI changes before the next request without probing any backups."""
        session = self._route_session
        if session is None or route_config_signature(live_cfg) == session.config_sig:
            return
        new_session = plan_routes(live_cfg, probe=False)
        old_lbl = session.label(session.primary)
        new_lbl = new_session.label(new_session.primary)
        logger.info(
            "🔄 [HOT-SWITCH AI] Phát hiện bạn vừa đổi AI/cấu hình trên giao diện: %s → %s (áp dụng ngay lập tức!)",
            old_lbl, new_lbl,
        )
        for ln in new_session.summary_lines():
            logger.info("%s", ln)
        self.set_route_session(new_session)

    def _call_with_recovery(self, session: RouteSession, provider: str, cap: str,
                            live_cfg: dict[str, Any], *, adaptive_vision: bool = False, **request: Any) -> str:
        """Retry the exact request. A small check distinguishes an outage from a failing job."""
        label = session.label(provider)
        pool = provider.startswith("pool:")
        for attempt in range(1, 4):
            cancel_manager.check_cancelled()
            started = time.monotonic()
            try:
                answer = self._call_provider_for_route(provider=provider, session=session, live_cfg=live_cfg,
                                                       **request)
                if not answer or not answer.strip():
                    raise ApiCallError("AI trả về nội dung rỗng.", kind="response")
                if attempt > 1:
                    logger.info("✅ [AI ROUTE] %s · %s đã trả lời ở lần %d. Giữ nguyên AI.",
                                label, cap.upper(), attempt)
                return answer
            except Exception as exc:
                if self._is_cancelled_error(exc):
                    raise
                kind = _failure_kind(exc)
                can_reduce = (adaptive_vision and cap == "vision" and isinstance(exc, ApiCallError)
                              and exc.reduce_images)
                if can_reduce and kind == "request":  # HTTP 413 cannot succeed with the same body.
                    raise VisionBatchError(f"{label} · VISION · {exc}") from exc
                if kind not in ("transient", "response"):
                    raise
                logger.warning("⚠️ [AI ROUTE] %s · %s lần %d sau %.1fs. %s",
                               label, cap.upper(), attempt, time.monotonic() - started, str(exc)[:190])
                # Strict never switches or checks another provider.
                if session.strict and not pool:
                    raise
                if attempt == 1:
                    logger.info("🔁 [AI ROUTE] Thử lại cùng yêu cầu trên %s · %s.", label, cap.upper())
                    _retry_pause()
                    continue
                if session.strict:
                    if can_reduce:
                        raise VisionBatchError(f"{label} · VISION · {exc}") from exc
                    raise ApiCallError(str(exc)[:190], kind="capability") from exc
                if attempt == 3:
                    raise _RouteError(f"{label} · {cap.upper()} vẫn trả lời kiểm tra nhưng yêu cầu này "
                                      f"lỗi sau 3 lần. Giữ nguyên AI. {exc}") from exc
                logger.info("🧪 [AI ROUTE] Kiểm tra lại riêng %s trên %s trước khi đổi AI.", cap.upper(), label)
                cancel_manager.check_cancelled()
                if pool:
                    check = confirm_pool_capability(provider, live_cfg, cap)
                else:
                    check = probe_provider(provider, live_cfg, force=True, include_quota=False)
                cancel_manager.check_cancelled()
                if not check.ok:
                    code = check.error_code if pool else legacy_probe_kind(check)
                    if code in ("transient", "response", "capability"):
                        failure = "capability"
                    elif code in ("account", "unavailable"):
                        failure = code
                    else:
                        raise _RouteError(f"{label} · Chưa xác định được lỗi {cap.upper()}. "
                                          f"Giữ nguyên AI. {check.detail}") from exc
                    raise ApiCallError(f"Hai lần gọi và kiểm tra {cap.upper()} đều lỗi. {check.detail}",
                                       kind=failure) from exc
                if can_reduce:
                    raise VisionBatchError(f"{label} · VISION vẫn trả lời kiểm tra. {exc}") from exc
                logger.info("🟢 [AI ROUTE] %s · %s vẫn phản hồi. Thử lại yêu cầu gốc lần cuối.", label, cap.upper())
        raise AssertionError("Hết lượt gọi mà chưa có kết quả")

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
        *, adaptive_vision: bool = False,
    ) -> str:
        cap = "vision" if ((sheets_dir and os.path.isdir(sheets_dir)) or bool(video_proxy_path)) else "text"
        tried: list[str] = []
        last_exc: Exception | None = None
        for _ in range(len(session.order) + 1):
            provider = session.provider_for(cap)
            if not provider:
                raise _RouteError(self._no_route_message(session, cap, tried, last_exc))
            if provider in tried:
                break
            tried.append(provider)
            try:
                return self._call_with_recovery(
                    session, provider, cap, live_cfg, system_prompt=system_prompt, user_prompt=user_prompt,
                    job_dir=job_dir, video_proxy_path=video_proxy_path, sheets_dir=sheets_dir, prefer_tier=prefer_tier,
                    adaptive_vision=adaptive_vision,
                )
            except _RouteError:
                raise
            except Exception as exc:
                if self._is_cancelled_error(exc):
                    raise
                kind = _failure_kind(exc)
                if kind not in ("account", "unavailable", "capability") and not (
                        session.strict and kind in ("transient", "response")):
                    raise _RouteError(f"{session.label(provider)} · {cap.upper()} chưa xử lý được yêu cầu. "
                                      f"Giữ nguyên AI. {str(exc)[:250]}") from exc
                last_exc = exc
                logger.warning("⚠️ [AI ROUTE] %s không khả dụng cho %s. %s",
                               session.label(provider), cap.upper(), str(exc)[:200])
                changes = session.mark_failed(provider, reason=str(exc)[:200],
                                              capability=cap if kind == "capability" else None)
                with self._route_lock:
                    if session is self._route_session:
                        self._sync_backend_from_route(session)
                for c, old, nxt in changes:
                    if nxt:
                        logger.warning("🛟 [AI ROUTE] Đổi %s cho video này từ %s sang %s.",
                                       c.upper(), session.label(old), session.label(nxt))
                    else:
                        logger.warning("⛔ [AI ROUTE] %s không còn AI dự phòng sau %s.",
                                       c.upper(), session.label(old))
                if not session.provider_for(cap):
                    raise _RouteError(self._route_failed_message(session, cap, tried, exc)) from exc
        raise _RouteError(self._route_failed_message(session, cap, tried, last_exc))

    def _no_route_message(self, session: RouteSession, cap: str, tried: list[str], last_exc: Exception | None) -> str:
        if session.strict:
            base = f"Chế độ Strict: không có AI khả dụng cho bước {cap.upper()} (AI đã chọn: {session.label(session.primary)})."
        else:
            base = f"Không có AI khả dụng cho bước {cap.upper()} sau preflight."
        if tried:
            base += f" Đã thử: {', '.join(session.label(p) for p in tried)}."
        if last_exc is not None:
            base += f" Lỗi cuối: {str(last_exc)[:260]}"
        elif session.error:
            base += f" {session.error}"
        return base

    def _route_failed_message(self, session: RouteSession, cap: str, tried: list[str], exc: Exception | None) -> str:
        tried_lbl = ", ".join(session.label(p) for p in tried) or "—"
        if session.strict:
            return f"Chế độ Strict: AI đã chọn ({tried_lbl}) lỗi ở bước {cap.upper()}: {str(exc)[:300] if exc else 'không rõ lỗi'}"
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
            # Keep the chosen profile for the retry. The router decides when to switch.
            return self._call_agy_direct(
                system_prompt, user_prompt, job_dir=job_dir,
                video_proxy_path=video_proxy_path, sheets_dir=sheets_dir, prefer_tier=prefer_tier,
                max_attempts=1,
                preferred_model=str(live_cfg.get("agy_preferred_model") or ""),
            )
        if provider.startswith("pool:"):
            from review_engine.api_transport import call_api_entry

            entry = pool_entry(provider, live_cfg)
            if not entry:
                raise ApiCallError("API đã chọn bị tắt hoặc không còn trong Sheet.", kind="unavailable")
            if video_proxy_path and not sheets_dir:
                raise RuntimeError("API này cần ảnh phân cảnh để phân tích video.")
            return call_api_entry(
                entry, user_prompt, images=sheets_dir or None, system_prompt=system_prompt,
                prefer_tier=prefer_tier, max_quality=bool(live_cfg.get("max_quality_ai")),
            )
        if provider == "agentrouter":
            ar_keys = keys_from_cfg(live_cfg, "agentrouter_api_key", "agentrouter_api_keys")
            if not ar_keys:
                raise RuntimeError("Chưa có key AgentRouter (DeepSeek).")
            ar_model = str(live_cfg.get("agentrouter_model") or "deepseek-v4.1-flash").strip()
            ar_base = str(live_cfg.get("agentrouter_base_url") or "https://agentrouter.org/v1").strip()
            last_ar_err = ""
            for ki, ak in enumerate(ar_keys, start=1):
                try:
                    if len(ar_keys) > 1:
                        logger.info("🔑 [AGENTROUTER] Đang dùng Key #%d/%d", ki, len(ar_keys))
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
                    if (self._is_cancelled_error(exc) or _failure_kind(exc) != "account"
                            or session.strict or ki >= len(ar_keys)):
                        raise
                    logger.warning(
                        "⚠️ [AGENTROUTER] Key #%d/%d không khả dụng, thử key tiếp theo.", ki, len(ar_keys),
                    )
            raise RuntimeError(f"AgentRouter thất bại: {last_ar_err}")
        if provider == "xingchi":
            pr = session.results.get("xingchi")
            if pr is None or pr.ok:
                # A past job cannot veto the current selection.
                LLMClient._xingchi_503_cooldown_until = 0.0
            return self._call_xingchi_direct_with_rotation(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                live_cfg=live_cfg,
                job_dir=job_dir,
                sheets_dir=sheets_dir,
                prefer_tier=prefer_tier,
                allow_outage_fallback=False, allow_key_rotation=not session.strict,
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
        *, adaptive_vision: bool = False,
    ) -> str:
        with self._route_lock:
            live_cfg = load_config()
            if self._allow_hot_switch:
                self._maybe_hot_switch_route(live_cfg)
            if self._route_session is None:
                backend = live_cfg.get("ai_backend") if self._allow_hot_switch else self.backend
                backend = str(backend or self.backend).strip().lower()
                if backend in ("agy", "codex", "custom") or backend.startswith(CUSTOM_PREFIX):
                    # Standalone tools and jobs without preflight follow the same priority.
                    config = {**live_cfg, "ai_backend": backend}
                    self.set_route_session(plan_routes(config, probe=False))
                else:
                    self.backend = backend
            session = self._route_session
        if session is not None and is_routed_provider(session.primary):
            return self._ask_text_via_route(
                session, live_cfg, system_prompt, user_prompt,
                job_dir=job_dir, video_proxy_path=video_proxy_path,
                sheets_dir=sheets_dir, prefer_tier=prefer_tier, adaptive_vision=adaptive_vision,
            )

        if self.backend == "claude":
            return self._call_claude_cli(system_prompt, user_prompt, job_dir=job_dir, sheets_dir=sheets_dir, prefer_tier=prefer_tier)
        if self.backend == "gemini":
            return self._call_gemini_rest(system_prompt, user_prompt, sheets_dir=sheets_dir)
        if self.backend == "openai":
            return self._call_openai_rest(system_prompt, user_prompt, sheets_dir=sheets_dir)

        raise ValueError(f"AI backend không hỗ trợ: {self.backend}")

    @staticmethod
    def _analyze_shot_sheets_via_agy(system_prompt: str, user_prompt: str, sheets_dir: str, prefer_tier: str = "low",
                                     max_attempts: int | None = None, preferred_model: str = "") -> str:
        """Send labeled shot contact sheets directly to Antigravity CLI."""
        exe = AntigravityProcessor.ensure_installed()
        sdir = Path(sheets_dir).resolve()
        sheet_files = sorted(f.name for f in sdir.glob("shot_sheet_*.jpg"))
        req_file = sdir / "agy_shot_request.txt"
        body = (
            f"SHOT CONTACT SHEETS ({len(sheet_files)} grids): {', '.join(sheet_files)}\n"
            "Use the IDs and times as labelled. Repeated IDs in a row are frames of the same shot.\n"
            "Also inspect 'shot_timeline.txt' in this directory for exact shot timestamps & dialogue.\n"
            "Do NOT edit files or run commands. Return ONLY the requested JSON.\n\n"
            f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}\n"
        )
        req_file.write_text(body, encoding="utf-8")

        short_prompt = (
            f"Read agy_shot_request.txt, inspect shot_timeline.txt and the shot contact sheets "
            f"({sheet_files[0]} to {sheet_files[-1]}) to understand every visual shot. "
            "Return ONLY the required JSON immediately."
            if sheet_files
            else "Read agy_shot_request.txt and shot_timeline.txt, and return ONLY the required JSON."
        )

        profiles = AntigravityProcessor.get_candidate_profiles(
            frame_count=250, prefer_tier=prefer_tier, preferred_model=preferred_model,
        )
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
            logger.info("🎬 [AGY SHOT SHEETS] Gửi %d bảng ảnh tới %s...", len(sheet_files), prof["label"])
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

    _codex_key_model_cache: dict[tuple[str, str], str] = {}

    @classmethod
    def _detect_codex_model_for_key(cls, api_key: str, base_url: str, fallback: str = "gpt-6.3-astra", force_refresh: bool = False) -> str:
        """Legacy auto mode only. Never write a detected model to the GUI config."""
        import requests
        from review_engine.ai_preflight import _xingchi_model_for_key

        cfg = load_config()
        pinned = str(cfg.get("codex_preferred_model") or "").strip()
        if pinned or not api_key:
            return pinned or fallback
        cache_key = (base_url, api_key)
        if not force_refresh:
            saved = cfg.get("codex_key_models") or {}
            cached = cls._codex_key_model_cache.get(cache_key) or saved.get(api_key)
            if cached:
                return str(cached)
        detected, found = _xingchi_model_for_key(requests, api_key, base_url, cfg, timeout=8)
        if found:
            cls._codex_key_model_cache[cache_key] = detected
            return detected
        return fallback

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
                except Exception as exc:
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

        req_timeout = (45 if raw_sheets else 15, ANALYSIS_READ_TIMEOUT)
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
                except Exception as exc:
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
        max_attempts = 1 if fast_fail_503 else len(retry_waits) + 1
        for attempt in range(1, max_attempts + 1):
            cancel_manager.check_cancelled()
            # Adaptive payload shrink on retry if a large Vision batch hit upstream_error / premature close
            if attempt >= 2 and raw_sheets:
                retry_imgs = 4 if attempt == 2 else 3
                retry_w = 800 if attempt == 2 else 640
                payload, n_imgs = _build_xingchi_payload(max_imgs=retry_imgs, max_w=retry_w, jpg_q=70)
                logger.info("📉 [XINGCHIAPI VISION Retry %d] Tự hạ nhẹ còn %d lưới (%dpx) để vượt nghẽn proxy...", attempt, n_imgs, retry_w)
            try:
                with requests.post(url, headers=headers, json=payload,
                                   timeout=(45 if n_imgs else 20, ANALYSIS_READ_TIMEOUT), stream=True) as r:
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
            except (RuntimeError, InterruptedError):
                raise
            except Exception as exc:
                last_err = str(exc)
            if attempt < max_attempts:
                wait_s = retry_waits[attempt - 1]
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
        allow_key_rotation: bool = True,
    ) -> str:
        """Legacy settings without a Sheet snapshot. Only the session may change AI."""
        keys = keys_from_cfg(live_cfg, "codex_api_key", "codex_api_keys")
        if not keys:
            raise RuntimeError("Chưa có API Key XingchiAPI. Hãy đồng bộ API Sheet.")
        if time.time() < LLMClient._xingchi_503_cooldown_until:
            raise RuntimeError("XingchiAPI đang tạm nghỉ 503 Circuit Breaker.")
        base_url = str(live_cfg.get("codex_base_url") or "https://api.xingchiapi.com/v1").strip().rstrip("/")
        pinned = str(live_cfg.get("codex_preferred_model") or "").strip()
        for index, key in enumerate(keys, start=1):
            model = pinned or self._detect_codex_model_for_key(key, base_url)
            try:
                return self._call_xingchi_responses_http(
                    system_prompt=system_prompt, user_prompt=user_prompt, api_key=key,
                    model_name=model, base_url=base_url, sheets_dir=sheets_dir,
                    prefer_tier=prefer_tier, fast_fail_503=True,
                )
            except Exception as exc:
                if (self._is_cancelled_error(exc) or _failure_kind(exc) != "account"
                        or not allow_key_rotation or index == len(keys)):
                    raise
                logger.warning("XingchiAPI lỗi key #%d, thử key #%d.", index, index + 1)
        raise RuntimeError("Không có key XingchiAPI khả dụng.")

    def _call_codex_cli(
        self, system_prompt: str, user_prompt: str, job_dir: str = "",
        sheets_dir: str = "", prefer_tier: str = "low",
    ) -> str:
        """Compatibility entry point for callers requesting the API selected in the GUI."""
        cfg = {**load_config(), "ai_backend": "codex"}
        return self._ask_text_via_route(
            plan_routes(cfg, probe=False), cfg, system_prompt, user_prompt,
            job_dir=job_dir, sheets_dir=sheets_dir, prefer_tier=prefer_tier,
        )

    @staticmethod
    def test_codex_connection(override_keys: list[str] | None = None) -> tuple[bool, str]:
        """Probe the selected API without letting a successful backup mask its failure."""
        cfg = {**load_config(), "ai_backend": "codex"}
        provider = resolve_primary_provider(cfg)
        if override_keys:
            if provider.startswith("pool:"):
                return False, "Hãy dùng Test trong hộp Thêm API để kiểm tra key riêng."
            prefix = "agentrouter" if provider == "agentrouter" else "codex"
            cfg[prefix + "_api_key"] = ""
            cfg[prefix + "_api_keys"] = override_keys
        result = probe_selection(provider, cfg)
        return result.ok, result.short_detail()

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

    def _call_gemini_rest(self, system_prompt: str, user_prompt: str, sheets_dir: str = "") -> str:
        import base64
        import requests

        api_key = str(self.cfg.get("gemini_api_key") or "").strip()
        if not api_key:
            raise RuntimeError("Thiếu gemini_api_key trong config.json.")
        model = str(self.cfg.get("gemini_model") or "gemini-2.5-flash").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        if sheets_dir:
            images = sorted(Path(sheets_dir).glob('shot_sheet_*.jpg'))
            if not images:
                raise ValueError('Thiếu bảng ảnh để đối chiếu với lời kể.')
            for jpg in images:
                parts.append({'inlineData': {'mimeType': 'image/jpeg',
                                             'data': base64.b64encode(jpg.read_bytes()).decode('ascii')}})
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.7, "responseMimeType": "application/json"},
        }
        resp = requests.post(url, json=payload, timeout=(45 if sheets_dir else 15, ANALYSIS_READ_TIMEOUT))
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

        # Attach labelled shot contact sheets and the associated timeline.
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
                f"SHOT CONTACT SHEETS ({len(sheet_files)} grids). "
                "Use the IDs and times as labelled. Repeated IDs in a row are frames of the same shot.\n"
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
                except Exception as exc:
                    pass
            if sheet_count > 0:
                user_content = parts

        if sheet_count > 0:
            logger.info("🤖 [CHATGPT VISION] Gửi %d bảng ảnh tới %s...", sheet_count, model)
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
                resp = requests.post(url, headers=headers, json=payload,
                                     timeout=(45 if sheet_count else 15, ANALYSIS_READ_TIMEOUT))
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
                pass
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
