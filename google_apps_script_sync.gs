/**
 * ReviewVideo Pro — Google Sheets 2-Way Cloud Sync (API Keys + Shared YouTube Cookies)
 *
 * Riêng danh sách API theo web/model, xem HOWTO_API_SHEET.md. Các thao tác
 * này dùng API_POOL_SECRET riêng, không gọi setupSheets hoặc sửa tab cookie.
 *
 * HƯỚNG DẪN DÁN VÀO GOOGLE SHEETS:
 * 1. Tạo 1 Google Sheet mới → menu "Tiện ích mở rộng" (Extensions) → "Apps Script".
 * 2. Xóa code mẫu cũ, dán toàn bộ file này vào, đổi SYNC_SECRET bên dưới thành mã riêng của bạn.
 * 3. Bấm nút ▶ Chạy hàm `setupSheets` 1 lần (cấp quyền) để tự tạo sẵn 2 tab API_KEYS & COOKIES.
 * 4. Bấm "Triển khai" (Deploy) → "Triển khai mới" (New deployment) → chọn loại "Ứng dụng web" (Web app):
 *      - Thực thi với tư cách: Tôi (Me)
 *      - Ai có quyền truy cập: Bất kỳ ai (Anyone)
 * 5. Copy đường dẫn Web App (https://script.google.com/macros/s/.../exec) dán vào app ReviewVideo Pro!
 */

const SYNC_SECRET = "ReviewVideoPro2026"; // Đổi thành mật khẩu chung của nhóm bạn

const SHEET_KEYS = "API_KEYS";
const SHEET_CLAUDE_KEYS = "CLAUDE_KEYS";
const SHEET_COOKIES = "COOKIES";

function setupSheets() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();

  let shKeys = ss.getSheetByName(SHEET_KEYS);
  if (!shKeys) {
    shKeys = ss.insertSheet(SHEET_KEYS);
    shKeys.appendRow(["api_key", "status", "note", "updated_at"]);
    shKeys.getRange("A1:D1").setFontWeight("bold").setBackground("#1e3a8a").setFontColor("#ffffff");
    shKeys.setColumnWidths(1, 1, 460);
    shKeys.setColumnWidths(2, 1, 90);
    shKeys.setColumnWidths(3, 1, 200);
    shKeys.setColumnWidths(4, 1, 170);
  }

  let shClaude = ss.getSheetByName(SHEET_CLAUDE_KEYS);
  if (!shClaude) {
    shClaude = ss.insertSheet(SHEET_CLAUDE_KEYS);
    shClaude.appendRow(["api_key", "status", "note", "updated_at"]);
    shClaude.getRange("A1:D1").setFontWeight("bold").setBackground("#5b21b6").setFontColor("#ffffff");
    shClaude.setColumnWidths(1, 1, 460);
    shClaude.setColumnWidths(2, 1, 90);
    shClaude.setColumnWidths(3, 1, 200);
    shClaude.setColumnWidths(4, 1, 170);
  }

  let shCookies = ss.getSheetByName(SHEET_COOKIES);
  if (!shCookies) {
    shCookies = ss.insertSheet(SHEET_COOKIES);
    shCookies.appendRow(["owner", "status", "updated_at", "cookie_gz_b64"]);
    shCookies.getRange("A1:D1").setFontWeight("bold").setBackground("#065f46").setFontColor("#ffffff");
    shCookies.setColumnWidths(1, 1, 160);
    shCookies.setColumnWidths(2, 1, 90);
    shCookies.setColumnWidths(3, 1, 170);
    shCookies.setColumnWidths(4, 1, 360);
  }

  return { ss, shKeys, shClaude, shCookies };
}

function _jsonOut(obj) {
  return ContentService
    .createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}

function _nowStr() {
  return Utilities.formatDate(new Date(), "Asia/Ho_Chi_Minh", "yyyy-MM-dd HH:mm:ss");
}

function _checkSecret(secret) {
  return String(secret || "").trim() === String(SYNC_SECRET).trim();
}

function doGet(e) {
  try {
    const params = (e && e.parameter) ? e.parameter : {};
    if (!_checkSecret(params.secret)) {
      return _jsonOut({ ok: false, error: "Sai mã bí mật (SYNC_SECRET)." });
    }

    const { shKeys, shClaude, shCookies } = setupSheets();

    // 1. Pull active Codex API keys (if note explicitly says 'claude', route to claudeKeys!)
    const keyRows = shKeys.getDataRange().getValues();
    const apiKeys = [];
    const claudeKeys = [];
    for (let i = 1; i < keyRows.length; i++) {
      const k = String(keyRows[i][0] || "").trim();
      const st = String(keyRows[i][1] || "active").trim().toLowerCase();
      const note = String(keyRows[i][2] || "").trim().toLowerCase();
      if (k && st !== "off" && st !== "dead" && st !== "disabled") {
        if (note.indexOf("claude") !== -1) {
          claudeKeys.push(k);
        } else {
          apiKeys.push(k);
        }
      }
    }

    // 1B. Pull active Claude Code API keys from dedicated CLAUDE_KEYS tab
    const clRows = shClaude.getDataRange().getValues();
    for (let i = 1; i < clRows.length; i++) {
      const k = String(clRows[i][0] || "").trim();
      const st = String(clRows[i][1] || "active").trim().toLowerCase();
      if (k && st !== "off" && st !== "dead" && st !== "disabled") {
        if (claudeKeys.indexOf(k) === -1) {
          claudeKeys.push(k);
        }
      }
    }

    // 2. Pull active shared YouTube cookies (sorted newest first)
    const ckRows = shCookies.getDataRange().getValues();
    const cookies = [];
    for (let i = 1; i < ckRows.length; i++) {
      const owner = String(ckRows[i][0] || "").trim();
      const st = String(ckRows[i][1] || "active").trim().toLowerCase();
      const updatedAt = String(ckRows[i][2] || "").trim();
      const payload = String(ckRows[i][3] || "").trim();
      if (owner && payload && st !== "off" && st !== "dead" && st !== "disabled") {
        cookies.push({ owner: owner, updated_at: updatedAt, cookie_gz_b64: payload });
      }
    }
    cookies.sort((a, b) => (b.updated_at || "").localeCompare(a.updated_at || ""));

    return _jsonOut({
      ok: true,
      api_keys: apiKeys,
      claude_keys: claudeKeys,
      cookies: cookies,
      server_time: _nowStr(),
    });
  } catch (err) {
    return _jsonOut({ ok: false, error: String(err) });
  }
}

// Keep the allowed spreadsheet, tab and separate secret in Script Properties.
// Never open a spreadsheet chosen by the request or return raw server errors.
function _apiPoolRequest(body, write) {
  const fail = code => _jsonOut({ ok: false, code: code });
  let lock;
  try {
    const props = PropertiesService.getScriptProperties();
    const secret = props.getProperty("API_POOL_SECRET");
    if (!secret || secret === SYNC_SECRET || secret !== body.secret) return fail("auth");
    const sheetId = props.getProperty("API_POOL_SHEET_ID");
    const gid = props.getProperty("API_POOL_GID") || "0";
    if (!sheetId || body.sheet_id !== sheetId || String(body.gid) !== gid) return fail("target");
    if (DriveApp.getFileById(sheetId).getSharingAccess() !== DriveApp.Access.PRIVATE) return fail("public");
    const sheet = SpreadsheetApp.openById(sheetId).getSheets().find(s => String(s.getSheetId()) === gid);
    if (!sheet) return fail("target");
    if (write) {
      lock = LockService.getScriptLock();
      if (!lock.tryLock(10000)) return fail("busy");
    }
    const data = sheet.getDataRange().getDisplayValues();
    const headers = data.shift().map(h => h.trim().toLowerCase());
    const required = ["name", "api", "url", "model"];
    const fields = required.concat(["id", "enabled", "status"]);
    if (required.some(k => !headers.includes(k)) ||
        fields.some(k => headers.indexOf(k) !== headers.lastIndexOf(k))) return fail("headers");
    const rows = data.map(values => {
      const row = {};
      for (const key of fields) row[key] = (values[headers.indexOf(key)] || "").trim();
      return row;
    });
    if (!write) return _jsonOut({ ok: true, entries: rows });

    const entry = {};
    for (const key of required) {
      const raw = body.entry && body.entry[key];
      if (typeof raw !== "string") return fail("invalid");
      const val = raw.trim();
      if (!val || val.length > 5000 || /^=|[\x00-\x1f\x7f]/.test(val)) return fail("invalid");
      entry[key] = val;
    }
    entry.url = entry.url.replace(/\/+$/, "");
    if (!/^https:\/\/[^@\/?#\s\\]+(?:\/[^?#\s\\]*)?$/i.test(entry.url) || /\s/.test(entry.api) ||
        [entry.name, entry.url, entry.model].some(v => v === entry.api ||
          (entry.api.length >= 8 && v.includes(entry.api)))) return fail("invalid");
    const splitModels = value => [...new Set(value.split(/[,;\r\n]+/).map(m => m.trim()).filter(Boolean))];
    const models = splitModels(entry.model);
    if (!models.length || models.some(m => m.startsWith("="))) return fail("invalid");
    entry.model = models.join(", ");
    const sameKey = r => r.api === entry.api && r.url.replace(/\/+$/, "") === entry.url;
    if (body.action === "update_api_models") {
      const matches = rows.filter(r => sameKey(r) && r.name === entry.name && r.id === body.id &&
        splitModels(r.model).join(", ") === body.previous_model);
      if (matches.length !== 1) return fail("conflict");
      const old = matches[0];
      if (!/^(1|true|yes|on|active|enabled)?$/i.test(old.enabled) ||
          /^(0|false|off|disabled|dead|inactive|expired|invalid|blocked|banned|deleted|error|no)$/i.test(old.status))
        return fail("conflict");
      if (rows.some(r => r !== old && sameKey(r) && splitModels(r.model).some(m => models.includes(m))))
        return fail("duplicate");
      sheet.getRange(rows.indexOf(old) + 2, headers.indexOf("model") + 1, 1, 1)
        .setNumberFormat("@").setValues([[entry.model]]);
      SpreadsheetApp.flush();
      return _jsonOut({ok: true, updated: true});
    }
    if (rows.some(r => sameKey(r) && splitModels(r.model).some(m => models.includes(m)))) return fail("duplicate");
    entry.id = headers.includes("id") ? Utilities.getUuid() : "";
    entry.enabled = "TRUE";
    entry.status = "active";
    const values = headers.map(h => fields.includes(h) ? entry[h] : "");
    const next = sheet.getLastRow() + 1;
    if (next > sheet.getMaxRows()) sheet.insertRowsAfter(next - 1, 1);
    sheet.getRange(next, 1, 1, values.length).setNumberFormat("@").setValues([values]);
    SpreadsheetApp.flush();
    return _jsonOut({ ok: true, id: entry.id });
  } catch (err) {
    return fail("sheet");
  } finally {
    if (lock && lock.hasLock()) lock.releaseLock();
  }
}

function doPost(e) {
  try {
    const body = JSON.parse((e && e.postData && e.postData.contents) ? e.postData.contents : "{}");
    if (["read_api_pool", "add_api_pool_entry", "update_api_models"].includes(body.action)) {
      return _apiPoolRequest(body, body.action !== "read_api_pool");
    }
    if (!_checkSecret(body.secret)) {
      return _jsonOut({ ok: false, error: "Sai mã bí mật (SYNC_SECRET)." });
    }

    const action = String(body.action || "").trim().toLowerCase();
    const { shKeys, shClaude, shCookies } = setupSheets();
    const now = _nowStr();

    if (action === "upload_cookie") {
      const owner = String(body.owner || "Unknown").trim();
      const payload = String(body.cookie_gz_b64 || "").trim();
      if (!payload) {
        return _jsonOut({ ok: false, error: "Thiếu dữ liệu cookie." });
      }
      const rows = shCookies.getDataRange().getValues();
      let foundRow = -1;
      for (let i = 1; i < rows.length; i++) {
        if (String(rows[i][0] || "").trim().toLowerCase() === owner.toLowerCase()) {
          foundRow = i + 1;
          break;
        }
      }
      if (foundRow > 0) {
        shCookies.getRange(foundRow, 1, 1, 4).setValues([[owner, "active", now, payload]]);
      } else {
        shCookies.appendRow([owner, "active", now, payload]);
      }
      return _jsonOut({ ok: true, message: "Đã cập nhật cookie của " + owner, updated_at: now });
    }

    if (action === "mark_cookie_dead") {
      const owner = String(body.owner || "").trim();
      const rows = shCookies.getDataRange().getValues();
      for (let i = 1; i < rows.length; i++) {
        if (String(rows[i][0] || "").trim().toLowerCase() === owner.toLowerCase()) {
          shCookies.getRange(i + 1, 2, 1, 2).setValues([["dead", now]]);
          return _jsonOut({ ok: true, message: "Đã đánh dấu cookie của " + owner + " là dead." });
        }
      }
      return _jsonOut({ ok: true, message: "Không tìm thấy owner để đánh dấu." });
    }

    if (action === "mark_key_dead") {
      const key = String(body.api_key || "").trim();
      for (const sheetObj of [shKeys, shClaude]) {
        const rows = sheetObj.getDataRange().getValues();
        for (let i = 1; i < rows.length; i++) {
          if (String(rows[i][0] || "").trim() === key) {
            sheetObj.getRange(i + 1, 2).setValue("dead");
            sheetObj.getRange(i + 1, 4).setValue(now);
            return _jsonOut({ ok: true, message: "Đã đánh dấu API key là dead (" + sheetObj.getName() + ")." });
          }
        }
      }
      return _jsonOut({ ok: true, message: "Không tìm thấy key." });
    }

    return _jsonOut({ ok: false, error: "Action không hợp lệ: " + action });
  } catch (err) {
    return _jsonOut({ ok: false, error: String(err) });
  }
}
