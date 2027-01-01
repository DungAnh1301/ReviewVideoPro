"""Shared AI registry. A refresh updates the pool, never the chosen backend."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
from typing import Any
from urllib.parse import urlparse

import requests

from core.cloud_sync import get_sync_settings
from core.config_manager import load_config, save_config


DEFAULT_API_POOL_SHEET_ID = "1JPDx8QEYSO6RaTz9WXtZ9gXr5FYs0DTF0yNmqOF-VgY"
DEFAULT_API_POOL_GID = "0"
_FIELDS = ("name", "api", "url", "model")
_DISABLED = {"0", "false", "off", "disabled", "dead", "inactive", "expired", "invalid", "blocked", "banned", "deleted", "error", "no"}
_XINGCHI_COMPAT_MODELS = ("gpt-6.3-astra", "gpt-6.1-sol")


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _active(row: dict[str, Any]) -> bool:
    enabled = _clean(row.get("enabled")).lower()
    return (enabled in {"", "1", "true", "yes", "on", "active", "enabled"}
            and _clean(row.get("status")).lower() not in _DISABLED)


def _provider_for_url(base_url: str) -> str:
    host = (urlparse(base_url).hostname or "").lower()
    if host == "agentrouter.org" or host.endswith(".agentrouter.org"):
        return "agentrouter"
    if host == "xingchiapi.com" or host.endswith(".xingchiapi.com"):
        return "xingchi"
    return "custom"


def _record_id(row: dict[str, str]) -> str:
    # Without an explicit ID the same model can have several distinct API keys.
    if row.get("id"):
        return row["id"]
    raw = "\0".join(row[k] for k in _FIELDS)
    return "api-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def model_names(value: Any) -> list[str]:
    """A Sheet cell may list several model IDs. Keep the provider's case and order."""
    return list(dict.fromkeys(m.strip() for m in re.split(r"[,;\r\n]+", _clean(value)) if m.strip()))


def _xingchi_priority(row: dict[str, Any]) -> tuple[int, int, int]:
    """Prefer newer Astra/Sol versions. Keep unrecognized models in Sheet order."""
    model = _clean(row.get("model")).lower()
    match = re.fullmatch(r"(?:gpt-(\d{1,4})\.(\d{1,4})-)?(astra|sol)", model)
    if not match:
        return (1, 0, 0)
    major, minor, family = match.groups()
    return (-int(major or 0), -int(minor or 0), 0 if family == "astra" else 1)


def _xingchi_identity(row: dict[str, Any]) -> tuple[str, str] | None:
    if row.get("provider") != "xingchi" or not row.get("url") or not row.get("api"):
        return None
    url = urlparse(row["url"].rstrip("/"))
    return url._replace(netloc=url.netloc.lower()).geturl(), row["api"]


def api_choice_groups(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """One choice per Xingchi endpoint/key. Keep the physical rows for edits and requests."""
    groups = []
    xingchi = {}
    for row in records:
        identity = _xingchi_identity(row)
        if identity is None:
            groups.append([row])
            continue
        if identity not in xingchi:
            xingchi[identity] = []
            groups.append(xingchi[identity])
        xingchi[identity].append(row)
    for group in xingchi.values():
        group.sort(key=_xingchi_priority)
    return groups


def normalize_api_pool_entry(entry: dict[str, Any]) -> dict[str, str]:
    """Validate the four GUI fields without putting credentials in errors or labels."""
    row = {k: _clean(entry.get(k)) for k in (*_FIELDS, "id", "status")}
    row["url"] = row["url"].rstrip("/")
    models = model_names(row["model"])
    if any(m.startswith("=") for m in models):
        raise ValueError("Tên model không được bắt đầu bằng dấu =.")
    row["model"] = ", ".join(models)
    if not all(row[k] for k in _FIELDS):
        raise ValueError("Cần điền đủ Tên, API Key, Web URL và Model.")
    if any(len(v) > 5000 or v.startswith("=") or re.search(r"[\0-\x1f\x7f]", v) for v in row.values()):
        raise ValueError("Thông tin API chứa ký tự không hợp lệ hoặc quá dài.")
    key = row["api"]
    if re.search(r"\s", key) or any(key == val or (len(key) >= 8 and key in val)
                                   for k, val in row.items() if k != "api"):
        raise ValueError("Kiểm tra lại API Key. Không điền key vào các ô khác.")
    try:
        url = urlparse(row["url"])
        valid = (url.scheme == "https" and url.hostname and url.username is None and
                 not (url.query or url.fragment or re.search(r"[\s\\?#]", row["url"])) and url.port != 0)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Web URL phải bắt đầu bằng https:// và không chứa tài khoản, tham số hoặc ký tự trống.")
    row["provider"] = _provider_for_url(row["url"])
    row["id"] = _record_id(row)
    return row


def legacy_api_pool_entries(cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Recover saved legacy URL/key/model pairs without a request or config write."""
    entries = {}
    for prefix, name, default_url, model_field, default_model in (
        ("codex", "XingchiAPI", "https://api.xingchiapi.com/v1", "codex_preferred_model", "gpt-6.3-astra"),
        ("agentrouter", "AgentRouter", "https://agentrouter.org/v1", "agentrouter_model", "deepseek-v4.1-flash"),
    ):
        keys = cfg.get(prefix + "_api_keys") or []
        if isinstance(keys, str):
            keys = keys.splitlines()
        keys = dict.fromkeys(_clean(key) for key in [cfg.get(prefix + "_api_key"), *keys] if _clean(key))
        for key in keys:
            try:
                row = normalize_api_pool_entry(dict(
                    name=name, api=key, url=cfg.get(prefix + "_base_url") or default_url,
                    model=cfg.get(model_field) or default_model, status="local",
                ))
            except ValueError:
                continue
            if row["provider"] == "xingchi":
                saved = model_names(row["model"])
                for previous in cfg.get("api_pool_records") or []:
                    if (isinstance(previous, dict) and previous.get("status") == "local"
                            and _xingchi_identity(previous) == _xingchi_identity(row)):
                        saved.extend(model_names(previous.get("model")))
                        saved.extend(model_names(previous.get("source_models")))
                row = normalize_api_pool_entry({**row, "id": "", "model": ", ".join(dict.fromkeys(saved))})
            entries.setdefault((row["url"], row["api"], row["model"]), row)
    return list(entries.values())


def can_use_legacy_api_pool(cfg: dict[str, Any]) -> bool:
    """Legacy recovery applies before a Sheet snapshot or to an entirely local pool."""
    if _clean(os.environ.get("REVIEW_API_POOL_SECRET") or cfg.get("api_pool_secret")):
        return False
    if "api_pool_records" not in cfg:
        return True
    rows = cfg["api_pool_records"] or []
    return bool(rows) and all(isinstance(row, dict) and row.get("status") == "local" for row in rows)


def discover_legacy_api_pool(cfg: dict[str, Any], timeout: float = 10) -> list[dict[str, str]]:
    """Recover local model candidates. Job preflight checks each model with its exact key."""
    from review_engine.api_transport import fetch_api_models

    if not can_use_legacy_api_pool(cfg):
        return []
    entries = legacy_api_pool_entries(cfg)
    catalogues = {}
    recovered = []
    for row in entries:
        if row["provider"] != "xingchi":
            recovered.append(row)
            continue
        url = _xingchi_identity(row)[0]
        if url not in catalogues:
            try:
                catalogues[url] = fetch_api_models(url, row["api"], timeout=min(timeout, 5))
            except (RuntimeError, requests.RequestException):
                catalogues[url] = []
        available = [model for model in catalogues[url] if _xingchi_priority({"model": model})[0] <= 0]
        models = list(dict.fromkeys([*model_names(row["model"]), *_XINGCHI_COMPAT_MODELS, *available]))
        models.sort(key=lambda model: _xingchi_priority({"model": model}))
        recovered.append(normalize_api_pool_entry({**row, "id": "", "model": ", ".join(models)}))
    return recovered


def source_row(record: dict[str, Any]) -> dict[str, str]:
    """Recover the original Sheet row from an individual GUI choice."""
    row = normalize_api_pool_entry(record)
    if record.get("source_models"):
        row["model"] = record["source_models"]
        row["id"] = record["source_id"]
    return row


def _explicit_id(row: dict[str, str]) -> str:
    return "" if row["id"] == _record_id({**row, "id": ""}) else row["id"]


def _explicit_model_id(explicit: str, model: str) -> str:
    return "model-" + hashlib.sha256((explicit + "\0" + model).encode()).hexdigest()[:24]


def _model_id(row: dict[str, str], model: str) -> str:
    explicit = _explicit_id(row)
    if not explicit:
        return _record_id({**row, "model": model, "id": ""})
    if row["model"] == model:
        return explicit  # Keep old single-model selections working.
    return _explicit_model_id(explicit, model)


def _local_key(row: dict[str, str]) -> str:
    # An extra local model must never follow a changed API key or a different web.
    # Legacy rows have no ID. Keep them distinct while tolerating model reordering.
    identity = _explicit_id(row) or _record_id({**row, "id": "", "model": ", ".join(sorted(model_names(row["model"])))})
    raw = "\0".join((row["name"], row["url"], row["api"], identity))
    return hashlib.sha256(raw.encode()).hexdigest()


def _expand(rows, extras: dict[str, list[str]]) -> list[dict[str, str]]:
    choices = {}
    for row in rows:
        models = model_names(row["model"])
        for model in dict.fromkeys([*models, *extras.get(_local_key(row), [])]):
            rid = _model_id(row, model)
            choice = {**row, "model": model, "id": rid}
            if model != row["model"]:
                choice.update(source_id=row["id"], source_models=row["model"])
            if rid in choices and choices[rid] != choice:
                raise ValueError("Các dòng API bị trùng model. Hãy kiểm tra ID trong Sheet.")
            choices[rid] = choice
    return list(choices.values())


def api_sources(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    return list({row["id"]: row for row in map(source_row, records)}.values())


def save_local_models(record: dict[str, Any], models: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Overlay extra models only while the exact Sheet row still exists."""
    source = source_row(record)
    sources = api_sources(cfg.get("api_pool_records") or [])
    if source not in sources:
        raise ValueError("Dòng API đã thay đổi. Hãy mở lại Cập nhật model.")
    names = model_names(normalize_api_pool_entry({**source, "model": models})["model"])
    shared = model_names(source["model"])
    if not set(shared).issubset(names):
        raise ValueError("Để bỏ model chung, hãy chọn Lưu lên Sheet. Lưu trên máy chỉ quản lý model bổ sung.")
    extras = dict(cfg.get("api_pool_local_models") or {})
    extras[_local_key(source)] = [m for m in names if m not in shared]
    return apply_api_pool_entries(sources, {**cfg, "api_pool_local_models": extras})


def _records(rows) -> list[dict[str, str]]:
    by_id: dict[str, dict[str, str]] = {}
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        row = {_clean(k).lower(): _clean(v) for k, v in raw.items()
               if _clean(k).lower() in (*_FIELDS, "id", "enabled", "status")}
        if not _active(row):
            continue
        try:
            row = normalize_api_pool_entry(row)
        except ValueError:
            continue
        if row["id"] in by_id and by_id[row["id"]] != row:
            raise ValueError("API Sheet có nhiều dòng trùng ID. Hãy đặt ID riêng cho từng dòng.")
        by_id[row["id"]] = row
    return list(by_id.values())


def _target(sheet_id: str, gid: str) -> dict[str, str]:
    sid = _clean(sheet_id)
    tab = _clean(gid) or DEFAULT_API_POOL_GID
    if not re.fullmatch(r"[\w-]+", sid, re.ASCII) or not re.fullmatch(r"[0-9]+", tab):
        raise ValueError("Google Sheet ID hoặc gid không hợp lệ.")
    return {"sheet_id": sid, "gid": tab}


def _private_settings() -> tuple[str, str]:
    cfg = load_config()
    # The legacy cookie sync secret may be distributed with the application.
    # It never grants access to the private API registry.
    secret = _clean(os.environ.get("REVIEW_API_POOL_SECRET") or cfg.get("api_pool_secret"))
    if not secret:
        return "", ""
    url = _clean(cfg.get("api_pool_web_app_url") or get_sync_settings(cfg)[0])
    if not re.fullmatch(r"https://script\.google\.com/macros/s/[\w-]+/exec/?", url, re.ASCII):
        raise RuntimeError("Cần cấu hình URL Apps Script trong api_pool_web_app_url. Xem HOWTO_API_SHEET.md.")
    return url, secret


_SCRIPT_ERRORS = {
    "auth": "Sai hoặc thiếu mã bí mật API_POOL_SECRET.",
    "target": "Sheet ID hoặc gid không khớp cấu hình Apps Script.",
    "public": "Hãy đặt quyền truy cập API Sheet thành Bị hạn chế trước khi thêm key.",
    "headers": "API Sheet cần các cột name, api, url và model.",
    "invalid": "Thông tin API không hợp lệ.",
    "duplicate": "API Key, Web URL và Model này đã có trong Sheet.",
    "conflict": "Dòng API đã thay đổi hoặc bị tắt. Hãy đồng bộ API Sheet rồi thử lại.",
    "busy": "API Sheet đang được cập nhật. Hãy thử lại.",
}


def _script_request(url: str, secret: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    try:
        # Apps Script ContentService returns a one-time redirect. Never replay
        # the authenticated body to an arbitrary redirect target.
        response = requests.post(url, json={**body, "secret": secret}, timeout=timeout, allow_redirects=False)
        if response.status_code in (302, 303):
            target = response.headers.get("Location", "")
            if not target.startswith("https://script.googleusercontent.com/"):
                raise ValueError
            response = requests.get(target, timeout=timeout, allow_redirects=False)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        raise RuntimeError("Không kết nối được Apps Script của API Sheet. Kiểm tra triển khai và quyền truy cập.") from None
    if not isinstance(data, dict) or data.get("ok") is not True:
        code = str(data.get("code")) if isinstance(data, dict) else ""
        raise RuntimeError(_SCRIPT_ERRORS.get(code, "Apps Script chưa hỗ trợ API Sheet hoặc không đọc/ghi được Sheet. Xem HOWTO_API_SHEET.md."))
    return data


def fetch_api_pool(
    sheet_id: str = DEFAULT_API_POOL_SHEET_ID,
    gid: str = DEFAULT_API_POOL_GID,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    """Use authenticated reads when configured, otherwise retain legacy CSV reads."""
    target = _target(sheet_id, gid)
    url, secret = _private_settings()
    if secret:
        data = _script_request(url, secret, {**target, "action": "read_api_pool"}, timeout)
        if not isinstance(data.get("entries"), list):
            raise RuntimeError("Apps Script trả về danh sách API không hợp lệ.")
        return _records(data["entries"])

    csv_url = f"https://docs.google.com/spreadsheets/d/{target['sheet_id']}/export?format=csv&gid={target['gid']}"
    try:
        response = requests.get(csv_url, timeout=timeout, allow_redirects=True)
        response.raise_for_status()
    except requests.RequestException:
        raise RuntimeError("Không đọc được API Sheet. Với Sheet riêng tư, xem HOWTO_API_SHEET.md.") from None
    text = response.content.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if ("text/html" in str(response.headers.get("Content-Type", "")).lower() or
            not set(_FIELDS).issubset({_clean(k).lower() for k in reader.fieldnames or []})):
        raise RuntimeError("Không đọc được các cột name, api, url, model. Với Sheet riêng tư, xem HOWTO_API_SHEET.md.")
    return _records(reader)


def add_api_pool_entry(
    entry: dict[str, Any],
    sheet_id: str = DEFAULT_API_POOL_SHEET_ID,
    gid: str = DEFAULT_API_POOL_GID,
    timeout: float = 25.0,
) -> dict[str, str]:
    """Append exactly one row to the configured private Google Sheet."""
    target = _target(sheet_id, gid)
    row = normalize_api_pool_entry(entry)
    url, secret = _private_settings()
    if not secret:
        raise RuntimeError("Chưa cấu hình api_pool_secret để ghi API Sheet riêng tư. Xem HOWTO_API_SHEET.md.")
    fields = {k: row[k] for k in _FIELDS}
    data = _script_request(url, secret, {**target, "action": "add_api_pool_entry", "entry": fields}, timeout)
    if "id" not in data:
        raise RuntimeError("Apps Script chưa xác nhận thêm API. Hãy đồng bộ lại Sheet.")
    return normalize_api_pool_entry({**fields, "id": data["id"], "status": "active"})


def update_api_models(record: dict[str, Any], models: str, sheet_id: str = DEFAULT_API_POOL_SHEET_ID,
                      gid: str = DEFAULT_API_POOL_GID, timeout: float = 25.0) -> dict[str, str]:
    """Replace only the matching row's model cell, with an optimistic concurrency check."""
    old = source_row(record)
    new = normalize_api_pool_entry({**old, "id": _explicit_id(old), "model": models})
    url, secret = _private_settings()
    if not secret:
        raise RuntimeError("Chưa có quyền ghi Sheet. Chọn Lưu trên máy hoặc xem HOWTO_API_SHEET.md.")
    body = {**_target(sheet_id, gid), "action": "update_api_models", "id": _explicit_id(old),
            "previous_model": old["model"], "entry": {k: new[k] for k in _FIELDS}}
    data = _script_request(url, secret, body, timeout)
    if data.get("updated") is not True:
        raise RuntimeError("Apps Script chưa xác nhận cập nhật model. Hãy đồng bộ lại Sheet.")
    return new


def _resolve_selection(cfg: dict[str, Any], rows: list[dict[str, str]]) -> str:
    selected = _clean(cfg.get("api_pool_selected_id"))
    missing = cfg.pop("api_pool_missing_model", None)
    provider = _clean(cfg.get("codex_provider")) or "xingchi"
    if not selected:
        choices = [group[0] for group in api_choice_groups(rows)]
        first = next((r for r in choices if r["provider"] == provider), choices[0] if choices else {})
        return first.get("id", "")
    old_rows = cfg.get("api_pool_records") or []
    old = next((r for r in old_rows if r.get("id") == selected), None)
    # A grouped choice survives removal of its representative while a sibling
    # from the previous selection is still enabled on the same endpoint and key.
    identity = _xingchi_identity(old or {})
    if identity:
        previous = [r["model"] for r in old_rows if _xingchi_identity(r) == identity]
        current = [r for r in rows if _xingchi_identity(r) == identity]
        if (len(previous) > 1 and any(r["model"] in previous for r in current)
                and not any(r["id"] == selected and r["model"] == old["model"] for r in current)):
            return min(current, key=_xingchi_priority)["id"]
    # Keep a missing single-model row's legacy ID, but remember which model it
    # meant. A different model under the same ID must not become the preference.
    if old and old.get("status") != "local" and _explicit_id(source_row(old)) == selected:
        missing = {"id": selected, "model": old["model"]}
    if not old or old.get("status") != "local":
        if missing and missing["id"] == selected:
            if not any(r.get("source_id", r["id"]) == selected for r in rows):
                cfg["api_pool_missing_model"] = missing
                return selected
            selected = _explicit_model_id(selected, missing["model"])
    if any(row["id"] == selected for row in rows):
        return selected
    if selected.startswith("model-"):
        for row in rows:
            explicit = _explicit_id(source_row(row))
            if explicit and _explicit_model_id(explicit, row["model"]) == selected:
                return row["id"]
    # Migrate legacy IDs, only where the old selection can be identified.
    # A removed/disabled preference remains unavailable until it returns.
    local = next((r for r in old_rows if r.get("id") == selected and r.get("status") == "local"), None)
    if local:
        for row in rows:
            if all(row[k] == local.get(k) for k in ("api", "url", "model")):
                return row["id"]
    if not old_rows or local:
        matches = []
        for row in rows:
            old_ids = {hashlib.sha1("|".join((row["name"], url, row["model"])).encode("utf-8")).hexdigest()[:12]
                       for url in (row["url"], row["url"] + "/")}
            if selected in old_ids or (not local and selected == "local-" + row["provider"]):
                matches.append(row)
        if len(matches) == 1:
            return matches[0]["id"]
        for row in matches:
            key_field = "agentrouter_api_key" if row["provider"] == "agentrouter" else "codex_api_key"
            if row["api"] == cfg.get(key_field):
                return row["id"]
    return selected


def apply_api_pool_entries(entries: list[dict[str, Any]], cfg: dict[str, Any] | None = None,
                           *, replaced: dict[str, Any] | None = None) -> dict[str, Any]:
    """Save a complete snapshot once. Other settings, including AGY, stay untouched."""
    updated = dict(cfg if cfg is not None else load_config())
    sources = _records(entries)
    extras = dict(updated.get("api_pool_local_models") or {})
    if extras:
        if replaced:
            # A confirmed Sheet edit supersedes the local checklist for this row only.
            extras.pop(_local_key(source_row(replaced)), None)
        extras = {_local_key(r): [m for m in extras[_local_key(r)] if m not in model_names(r["model"])]
                  for r in sources if _local_key(r) in extras}
        updated["api_pool_local_models"] = {k: v for k, v in extras.items() if v}
    rows = _expand(sources, extras)
    selected = _resolve_selection(updated, rows)
    updated["api_pool_records"] = rows
    updated["api_pool_selected_id"] = selected
    chosen = next((r for r in rows if r["id"] == selected), None)
    if chosen:
        updated["codex_provider"] = chosen["provider"]
    # Legacy clients only understand one URL/model per provider. Keep keys
    # grouped by that pair and never send a key to a different site.
    for provider, prefix in (("agentrouter", "agentrouter"), ("xingchi", "codex")):
        group = [r for r in rows if r["provider"] == provider]
        if group:
            primary = chosen if chosen in group else group[0]
            if provider == "xingchi":
                identity = _xingchi_identity(primary)
                candidates = [r for r in group if _xingchi_identity(r) == identity]
                primary = min([primary, *candidates], key=_xingchi_priority)
            compatible = [r["api"] for r in group if (r["url"], r["model"]) == (primary["url"], primary["model"])]
            updated[prefix + "_api_key"] = primary["api"]
            updated[prefix + "_api_keys"] = list(dict.fromkeys([primary["api"], *compatible]))
            updated[prefix + "_base_url"] = primary["url"]
            updated["agentrouter_model" if provider == "agentrouter" else "codex_preferred_model"] = primary["model"]
    save_config(updated)
    return updated


def apply_api_pool_entry(entry: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Persist an explicit GUI pick, preserving the remaining fallback records."""
    if not _active(entry):
        raise ValueError("API này đang bị tắt.")
    chosen = normalize_api_pool_entry(entry)
    updated = dict(cfg if cfg is not None else load_config())
    rows = {r["id"]: r for r in map(source_row, updated.get("api_pool_records") or [])}
    source = source_row(entry)
    rows[source["id"]] = source
    updated["api_pool_selected_id"] = chosen["id"]
    return apply_api_pool_entries(list(rows.values()), updated)
