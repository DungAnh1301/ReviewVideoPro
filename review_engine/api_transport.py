"""HTTP for one explicit API Sheet row. Provider selection belongs to the router."""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from concurrent.futures import Future, wait
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit

import requests

from core import cancel_manager


_CHAT, _RESPONSES, _MESSAGES = "/chat/completions", "/responses", "/messages"
_ENDPOINTS = (_CHAT, _RESPONSES, _MESSAGES)
_Images = str | Path | Iterable[str | Path] | None
# Read inactivity, including the wait for the first byte. An active stream can run longer.
ANALYSIS_READ_TIMEOUT = 600.0
_PROGRESS_INTERVAL = 60.0
_ERROR_DETAIL_TIMEOUT = 2.0
logger = logging.getLogger("LLMClient")


class ApiCallError(RuntimeError):
    """Safe user-facing detail and a separate routing decision input."""

    def __init__(self, message: str, *, kind: str, reduce_images: bool = False):
        super().__init__(message)
        self.kind = kind
        self.reduce_images = reduce_images


def _failure_kind(data: Any, status: int = 0) -> str:
    """Inspect only error metadata. Never forward bodies, prompts or keys to logs."""
    if status in (401, 402):
        return 'account'
    if status == 413:
        return 'request'
    if status == 408 or 500 <= status < 600:
        return 'transient'
    if isinstance(data, dict):
        nested = data.get('response')
        if isinstance(nested, dict):
            data = nested
        data = data.get('error') or data.get('incomplete_details') or data
    if isinstance(data, dict):
        data = ' '.join(str(data.get(k) or '') for k in ('code', 'type', 'message', 'reason'))
    detail = str(data or '')[:1500].lower().replace('_', ' ').replace('-', ' ')
    if any(s in detail for s in (
        'invalid api key', 'incorrect api key', 'key disabled', 'key expired', 'key revoked',
        'account disabled', 'account suspended', 'user inactive', 'authentication error',
        'insufficient quota', 'quota exhausted', 'quota reached', 'quota exceeded',
        'exceeded your current quota', 'insufficient balance', 'insufficient credits', 'billing hard limit',
    )):
        return 'account'
    if status == 429:
        return 'transient'
    if any(s in detail for s in (
        'unsupported image input', 'unsupported input image', 'image input is not supported',
        'image input not supported', 'input image is not supported', 'input image not supported',
        'image inputs are not supported', 'does not support image', 'does not support vision',
        'does not accept image', 'images are not supported', 'vision not supported',
    )):
        return 'capability'
    if status in (404, 405, 410) or (status != 403 and any(s in detail for s in (
        'model not found', 'unknown model', 'model does not exist', 'model not supported',
        'api route not found', 'unknown endpoint', 'unsupported endpoint',
    ))):
        return 'unavailable'
    if status or any(s in detail for s in (
        'invalid request', 'context length', 'content filter', 'content policy', 'prompt too long',
        'max output tokens', 'invalid image', 'payload too large', 'unsupported parameter',
    )):
        return 'request'
    if any(s in detail for s in ('server error', 'upstream error', 'upstream unavailable', 'rate limit',
                                 'timeout', 'timed out', 'overloaded', 'temporarily unavailable')):
        return 'transient'
    return 'response'


def _check_response(data: dict) -> None:
    if (data.get('error') or data.get('status') in ('failed', 'incomplete', 'cancelled', 'canceled')
            or data.get('type') in ('error', 'response.failed', 'response.incomplete',
                                    'response.cancelled', 'response.canceled')):
        raise ApiCallError('API báo lỗi hoặc phản hồi chưa hoàn tất.', kind=_failure_kind(data))
    if data.get('choices') and data['choices'][0].get('finish_reason') in ('length', 'content_filter'):
        raise ApiCallError('API dừng trả lời do giới hạn độ dài hoặc nội dung.', kind='request')


def _prefers_responses(provider: str, model: str) -> bool:
    low = model.lower()
    if provider == "xingchi":
        return True
    if provider == "agentrouter":
        return "deepseek" not in low
    # GPT-6 relays (a6api gpt-6.2-sol) support vision reliably on the Responses
    # streaming endpoint, while their chat/completions image route hangs/fails.
    return provider == "custom" and low.startswith("gpt-6")


def _endpoints(url: str, provider: str, model: str) -> list[tuple[str, str]]:
    base = url.strip().rstrip("/")
    parsed = urlsplit(base)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or "\\" in base or any(c.isspace() for c in base)):
        raise ApiCallError("Web URL cần dùng HTTPS và không chứa thông tin đăng nhập hoặc query.", kind='request')
    for endpoint in _ENDPOINTS:
        if parsed.path.lower().endswith(endpoint):
            return [(base, endpoint)]  # The exact URL is authoritative, even on a known host.

    if not parsed.path or parsed.path.lower().endswith("/anthropic"):
        base += "/v1"
    if parsed.hostname == "api.anthropic.com" or base.lower().endswith("/anthropic/v1"):
        first = _MESSAGES
    elif _prefers_responses(provider, model):
        first = _RESPONSES
    else:
        first = _CHAT
    return [(base + first, first)] + [(base + ep, ep) for ep in _ENDPOINTS if ep != first]


def _unsupported_endpoint(response: requests.Response) -> bool:
    # Retry another protocol on this base URL only for a missing route. In particular,
    # an unknown model, bad key, rate limit or server failure must go back to the router.
    if response.status_code not in (400, 404, 405, 422):
        return False
    detail = response.text[:1024].lower()
    if any(token in detail for token in (
        "unsupported endpoint", "unknown endpoint", "unsupported_endpoint",
        "api_route_not_found", "invalid url",
    )):
        return True
    return response.status_code in (404, 405) and "model" not in detail


def _use_entry_headers(request: requests.PreparedRequest) -> requests.PreparedRequest:
    # An explicit auth hook prevents requests from replacing the selected key via netrc.
    return request


def fetch_api_models(url: str, key: str, timeout: float = 15) -> list[str]:
    """List models using the same host and credentials as inference, without a prompt."""
    from core.api_pool import normalize_api_pool_entry

    entry = normalize_api_pool_entry({"name": "Danh sách", "api": key, "url": url, "model": "_"})
    endpoint, suffix = _endpoints(entry["url"], entry["provider"], "")[0]
    base = endpoint[:-len(suffix)]
    target = base if base.lower().endswith("/models") else base + "/models"
    headers, _ = _request(suffix, entry["provider"], "", entry["api"], "", "", [], "low")
    try:
        with requests.get(target, headers=headers, auth=_use_entry_headers, timeout=(5, timeout),
                          allow_redirects=False) as response:
            if response.status_code != 200:
                raise RuntimeError(f"Không lấy được model (HTTP {response.status_code}). Có thể nhập tay.")
            data = response.json()
    except (requests.RequestException, ValueError):
        raise RuntimeError("Không đọc được danh sách model của web. Có thể nhập tay.") from None
    if isinstance(data, dict):
        data = data.get("data") or data.get("models")
    names = {}
    for item in data if isinstance(data, list) else []:
        name = item.get("id") or item.get("name") if isinstance(item, dict) else item
        if not isinstance(name, str) or not name.strip() or any(c in name for c in ",;\r\n"):
            continue
        try:
            name = normalize_api_pool_entry({**entry, "model": name})["model"]
        except ValueError:
            continue
        names[name] = None
    if not names:
        raise RuntimeError("Web không trả về danh sách model. Hãy nhập tên model bằng tay.")
    return list(names)


def _image_uri(image: str | Path, width: int) -> str:
    if str(image).startswith("data:image/") and ";base64," in str(image):
        return str(image)
    from PIL import Image

    with Image.open(image) as im:
        if im.width <= width or not width:
            mime = Image.MIME.get(im.format)
            if mime in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
                return f"data:{mime};base64," + base64.b64encode(Path(image).read_bytes()).decode("ascii")
        else:
            im = im.resize((width, max(1, round(im.height * width / im.width))), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=78)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _vision_input(images: _Images, provider: str, max_quality: bool) -> tuple[list[str], str]:
    if not images:
        return [], ""
    timeline = ""
    if isinstance(images, (str, Path)) and not str(images).startswith("data:") and Path(images).is_dir():
        directory = Path(images)
        files = sorted(directory.glob("shot_sheet_*.jpg"))
        timeline_file = directory / "shot_timeline.txt"
        if timeline_file.is_file():
            timeline = timeline_file.read_text(encoding="utf-8", errors="replace")[:24000]
    else:
        files = [images] if isinstance(images, (str, Path)) else list(images)
    # Preserve the existing relay limits and sample across the whole video.
    limit = 6 if provider == "xingchi" else 8
    if len(files) > limit:
        files = [files[round(i * (len(files) - 1) / (limit - 1))] for i in range(limit)]
    width = 960 if len(files) >= 4 else (0 if max_quality else 1280)
    return [_image_uri(f, width) for f in files], timeline


def _request(endpoint: str, provider: str, model: str, key: str, system: str,
             text: str, images: list[str], tier: str) -> tuple[dict, dict]:
    headers = {"Content-Type": "application/json"}
    payload: dict[str, Any] = {"model": model}
    if endpoint == _MESSAGES:
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        parts = []
        for uri in images:
            mime, data = uri[5:].split(";base64,", 1)
            parts.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
        parts.append({"type": "text", "text": text})
        payload.update(max_tokens=4096, messages=[{"role": "user", "content": parts}])
        if system:
            payload["system"] = system
        return headers, payload

    headers["Authorization"] = f"Bearer {key}"
    if provider in ("agentrouter", "xingchi"):
        headers["User-Agent"] = "codex_cli_rs/0.174.0"
    if endpoint == _RESPONSES:
        parts = [{"type": "input_image", "image_url": uri} for uri in images]
        parts.append({"type": "input_text", "text": text})
        payload["input"] = [{"role": "user", "content": parts}]
        if system:
            payload["instructions"] = system
        payload.setdefault("instructions", "Follow the user's instructions.")
        if provider in ("agentrouter", "xingchi") or (
            provider == "custom" and model.lower().startswith("gpt-6")
        ):
            effort = "medium" if tier in ("high", "max") else "low"
            payload["reasoning"] = {"effort": "high" if tier == "max" and provider == "agentrouter" else effort}
        if provider == "xingchi":
            payload.update(store=False, stream=True)
        elif provider == "custom":
            payload.setdefault("store", False)
            payload.setdefault("stream", True)
    else:
        messages = [{"role": "system", "content": system}] if system else []
        parts = [{"type": "image_url", "image_url": {"url": uri}} for uri in images]
        parts.append({"type": "text", "text": text})
        messages.append({"role": "user", "content": parts if images else text})
        payload["messages"] = messages
    return headers, payload


def _output(data: dict) -> str:
    _check_response(data)
    if data.get("choices"):
        content = data["choices"][0]["message"]["content"]
    elif data.get("output_text"):
        content = data["output_text"]
    elif data.get("output"):
        content = [part for item in data["output"] for part in item.get("content", [])]
    else:
        content = data.get("content") or []
    if isinstance(content, str):
        return content.strip()
    return "\n".join(p["text"] for p in content if p.get("type") in ("text", "output_text")).strip()


def _stream_output(response: requests.Response, *, check_stop: Callable[[], None]) -> str:
    chunks = []
    full = ""
    started = False
    for line in response.iter_lines():
        check_stop()
        if not line.startswith(b"data:"):
            continue
        raw = line[5:].strip()
        if raw == b"[DONE]":
            break
        if not raw:
            continue
        event = json.loads(raw)
        started = True
        kind = event.get("type")
        _check_response(event)
        if kind == "response.output_text.delta":
            chunks.append(event["delta"])
        elif kind == "response.output_text.done":
            full = event["text"]
        elif kind == "response.completed":
            full = _output(event.get("response") or {}) or full
            break
        elif event.get("choices"):
            chunks.append(event["choices"][0].get("delta", {}).get("content") or "")
    else:
        # Some relays close cleanly after output_text.done without a response.completed
        # envelope. Only an explicit final text can stand alone, never partial deltas.
        if started and not full:
            raise ApiCallError("API ngắt kết nối trước khi trả lời xong.", kind='transient', reduce_images=True)
    return (full or "".join(chunks)).strip()


class _ApiRequest:
    """One HTTP exchange. Only the calling thread may retry or change endpoints."""

    def __init__(self, probe: bool, vision: bool, timeout: float):
        self.probe = probe
        self.mode = 'VISION' if vision else 'TEXT'
        self.timeout = timeout
        # The bundled HTTP client also uses the connect timeout to write the body.
        self.send_timeout = min(45 if vision and not probe else 15, timeout)
        self.phase = "trước khi nhận phản hồi HTTP"
        self.stopped = threading.Event()
        self.error_status: tuple[float, ApiCallError] | None = None

    def check_stop(self) -> None:
        if not self.probe:
            if self.stopped.is_set():
                raise InterruptedError("Đã dừng chờ phản hồi AI.")
            cancel_manager.check_cancelled()

    def read_timeout(self) -> ApiCallError:
        return ApiCallError(f"Hết thời gian chờ API {self.phase} "
                            f"(giới hạn {self.timeout:g} giây không nhận dữ liệu).",
                            kind='transient', reduce_images=True)

    def _http_error(self, response: requests.Response, endpoint: str, can_fallback: bool) -> None:
        status = response.status_code
        message = f"API trả về HTTP {status} ({endpoint})."
        basic = ApiCallError(message, kind=_failure_kind(None, status), reduce_images=status == 413)
        if status in (401, 402, 408, 413) or status >= 500:
            raise basic
        # A known error must not wait for the analysis timeout if its detail body stalls.
        self.error_status = (time.monotonic() + _ERROR_DETAIL_TIMEOUT, basic)
        try:
            if can_fallback and _unsupported_endpoint(response):
                return
            try:
                detail = response.json()
            except ValueError:
                detail = response.text[:1500]
        except (requests.RequestException, TimeoutError, ConnectionError):
            raise basic from None
        raise ApiCallError(message, kind=_failure_kind(detail, status))

    def _send(self, target: str, endpoint: str, headers: dict, payload: dict, can_fallback: bool) -> str | None:
        self.check_stop()
        # Inspect headers as soon as they arrive, including for non-streaming JSON.
        with requests.post(target, headers=headers, auth=_use_entry_headers, json=payload,
                           timeout=(self.send_timeout, self.timeout), stream=True, allow_redirects=False) as response:
            self.check_stop()
            self.phase = "khi đọc phản hồi HTTP"
            if not 200 <= response.status_code < 300:
                self._http_error(response, endpoint, can_fallback)
                return None
            mime = response.headers.get("Content-Type", "").lower()
            if "event-stream" in mime or (payload.get("stream") and "json" not in mime):
                self.phase = "khi nhận luồng SSE"
                text = _stream_output(response, check_stop=self.check_stop)
            else:
                text = _output(response.json())
            if text:
                return text
            raise ApiCallError("API trả về nội dung rỗng.", kind='response')

    def execute(self, target: str, endpoint: str, headers: dict, payload: dict, can_fallback: bool) -> str | None:
        if self.probe:
            return self._send(target, endpoint, headers, payload, can_fallback)
        result: Future[str | None] = Future()

        def run() -> None:
            try:
                result.set_result(self._send(target, endpoint, headers, payload, can_fallback))
            except BaseException as exc:
                result.set_exception(exc)

        started = time.monotonic()
        next_log = started + _PROGRESS_INTERVAL
        threading.Thread(target=run, name=f"AI-{self.mode}", daemon=True).start()
        try:
            while not wait([result], timeout=0.25).done:
                self.check_stop()
                now = time.monotonic()
                if self.error_status:
                    deadline, error = self.error_status
                    if now >= deadline:
                        raise error
                elif now >= next_log:
                    logger.info("⏳ [AI ROUTE] %s · Đang chờ AI trả lời, đã qua %.0f giây. "
                                "Giới hạn chờ là %g giây liên tiếp không nhận dữ liệu.",
                                self.mode, now - started, self.timeout)
                    next_log = now + _PROGRESS_INTERVAL
            self.check_stop()
            return result.result()
        finally:
            # Discard late data even after another job resets the global Stop flag.
            self.stopped.set()


def call_api_entry(entry: dict[str, Any], prompt: str, images: _Images = None,
                   timeout: float = ANALYSIS_READ_TIMEOUT,
                   *, system_prompt: str = "", prefer_tier: str = "low", max_quality: bool = False,
                   _probe: bool = False) -> str:
    """Call exactly the selected URL/key/model. Never include server bodies or keys in errors."""
    url, key, model, provider = (str(entry.get(k) or "").strip() for k in ("url", "api", "model", "provider"))
    if not url or not key or not model:
        raise ApiCallError("Thiếu Web URL, API Key hoặc Model.", kind='request')
    if any(c in model for c in ",;\r\n"):
        raise ApiCallError("Mỗi lần gọi API chỉ dùng một model.", kind='request')
    try:
        endpoints = _endpoints(url, provider, model)
        image_uris, timeline = _vision_input(images, provider, max_quality)
    except InterruptedError:
        raise
    except (OSError, ValueError, TypeError, AttributeError):
        raise ApiCallError("Không đọc được URL, ảnh hoặc timeline.", kind='request') from None
    try:
        if timeline and not prompt.startswith(timeline):
            prompt = f"SHOT TIMELINE & DIALOGUE:\n{timeline}\n\n{prompt}"
        for index, (target, endpoint) in enumerate(endpoints):
            request = _ApiRequest(_probe, bool(image_uris), timeout)
            headers, payload = _request(endpoint, provider, model, key, system_prompt, prompt, image_uris, prefer_tier)
            text = request.execute(target, endpoint, headers, payload, index + 1 < len(endpoints))
            if text is not None:
                return text
    except InterruptedError:
        raise
    except requests.ConnectTimeout:
        raise ApiCallError(f"Hết thời gian kết nối tới API (giới hạn {request.send_timeout:g} giây).",
                           kind='transient') from None
    except (requests.Timeout, TimeoutError):
        raise request.read_timeout() from None
    except requests.exceptions.ChunkedEncodingError:
        raise ApiCallError("API ngắt luồng dữ liệu trước khi hoàn tất.", kind='transient', reduce_images=True) from None
    except requests.ConnectionError as exc:
        # iter_lines() wraps urllib3 read timeouts in ConnectionError.
        if 'write timed out' in str(exc).lower() or 'write operation timed out' in str(exc).lower():
            raise ApiCallError("Hết thời gian gửi dữ liệu tới API.", kind='transient', reduce_images=True) from None
        if 'read timed out' in str(exc).lower() or any(type(a).__name__ == 'ReadTimeoutError' for a in exc.args):
            raise request.read_timeout() from None
        raise ApiCallError(f"Mất kết nối với API {request.phase}.", kind='transient', reduce_images=True) from None
    except (requests.exceptions.InvalidURL, requests.exceptions.InvalidHeader, requests.exceptions.InvalidSchema):
        raise ApiCallError("Cấu hình URL hoặc tiêu đề HTTP không hợp lệ.", kind='request') from None
    except requests.exceptions.JSONDecodeError:
        raise ApiCallError("Phản hồi HTTP không phải JSON hợp lệ.", kind='response') from None
    except requests.RequestException:
        raise ApiCallError("Lỗi khi đọc phản hồi API.", kind='response') from None
    except ConnectionError:
        raise ApiCallError(f"Mất kết nối với API {request.phase}.", kind='transient', reduce_images=True) from None
    except OSError:
        raise ApiCallError("Lỗi cục bộ khi gửi yêu cầu API.", kind='request') from None
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        raise ApiCallError("Định dạng phản hồi API không hợp lệ.", kind='response') from None
    raise ApiCallError("Không có endpoint API phù hợp.", kind='unavailable')


def test_api_entry(entry: dict[str, Any]) -> str:
    """Manual GUI test is independent of a previous job's cancellation flag."""
    call_api_entry(entry, "Reply with only OK.", timeout=30, _probe=True)
    return "OK"
