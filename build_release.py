#!/usr/bin/env python3
"""ReviewVideo Pro — One-Command GitHub Release Packager.

Usage:
    python build_release.py --version 1.0.1 --notes "Tối ưu Shorts, Codex CLI & Cloud Sync"
    python build_release.py --version 1.0.1 --notes "..." --publish   # auto-publishes via `gh release create`

Outputs into `release_out/`:
    1. ReviewVideoPro_v<version>.zip   (clean app code only — NEVER includes config.json, cookies, data, temp, output!)
    2. latest.json                     (manifest with exact version, package name, SHA-256, release notes)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "release_out"

INCLUDE_FILES = [
    "app_gui.py",
    "version.json",
    "requirements.txt",
    "ReviewVideoPro.exe",
    "CAI_DAT_MAY_MOI.bat",
    "CHAY_APP_DEBUG.bat",
    "google_apps_script_sync.gs",
    "HOWTO_API_SHEET.md",
]
INCLUDE_DIRS = [
    "core",
    "review_engine",
    "studios",
    "forms",
    "assets",
    "vendor",
    "luts",
]
EXCLUDE_DIR_NAMES = {"__pycache__", ".git", ".pytest_cache", "cache", "data", "temp", "output", "runtime", "release_out"}
EXCLUDE_FILE_NAMES = {"config.json", "hardware_profile.json", "youtube_cookies.txt", ".env"}
EXCLUDE_EXTS = {".pyc", ".pyo", ".mp4", ".wav", ".mp3", ".log", ".tmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_release(version: str, notes: str = "", github_repo: str = "") -> tuple[Path, Path]:
    ver = version.strip().lstrip("vV")
    vf = ROOT / "version.json"
    vmeta = json.loads(vf.read_text(encoding="utf-8-sig")) if vf.is_file() else {}
    vmeta["version"] = ver
    if github_repo:
        vmeta["github_repo"] = github_repo.strip()
    vf.write_text(json.dumps(vmeta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pkg_name = f"ReviewVideoPro_v{ver}.zip"
    pkg_path = OUT_DIR / pkg_name

    added = 0
    with zipfile.ZipFile(pkg_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fname in INCLUDE_FILES:
            fp = ROOT / fname
            if fp.is_file():
                zf.write(fp, arcname=fname)
                added += 1

        for dname in INCLUDE_DIRS:
            dpath = ROOT / dname
            if not dpath.is_dir():
                continue
            for fp in sorted(dpath.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(ROOT)
                if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
                    continue
                if fp.name.lower() in EXCLUDE_FILE_NAMES or fp.suffix.lower() in EXCLUDE_EXTS:
                    continue
                zf.write(fp, arcname=rel.as_posix())
                added += 1

    digest = sha256_file(pkg_path)
    manifest = {
        "version": ver,
        "package": pkg_name,
        "size": pkg_path.stat().st_size,
        "sha256": digest,
        "notes": notes.strip() or f"Phiên bản ReviewVideo Pro v{ver}",
        "released_at": datetime.now().isoformat(timespec="seconds"),
        "runtime_update": False,
    }
    manifest_path = OUT_DIR / "latest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"✅ Đã đóng gói thành công ReviewVideo Pro v{ver} ({added} files, {pkg_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"   📦 Gói ZIP  : {pkg_path}")
    print(f"   📄 Manifest : {manifest_path}")
    print(f"   🔐 SHA-256  : {digest}")
    return pkg_path, manifest_path


def publish_to_github(version: str, notes: str, pkg_path: Path, manifest_path: Path, repo: str) -> None:
    gh = shutil.which("gh")
    if not gh:
        raise RuntimeError("Chưa cài GitHub CLI (`gh`). Hãy upload thủ công 2 file trong thư mục release_out/ lên GitHub Releases.")
    tag = f"v{version.strip().lstrip('vV')}"
    cmd = [
        gh, "release", "create", tag,
        str(pkg_path), str(manifest_path),
        "--repo", repo,
        "--title", f"ReviewVideo Pro {tag}",
        "--notes", notes or f"Bản cập nhật {tag}",
    ]
    print(f"🚀 Đang phát hành {tag} lên GitHub ({repo})...")
    subprocess.run(cmd, check=True)
    print(f"🎉 Đã đăng thành công Release {tag} lên https://github.com/{repo}/releases/tag/{tag}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Đóng gói & phát hành ReviewVideo Pro lên GitHub Releases")
    ap.add_argument("--version", required=True, help="Số phiên bản mới (VD: 1.0.1)")
    ap.add_argument("--notes", default="", help="Ghi chú thay đổi của bản cập nhật")
    ap.add_argument("--repo", default="", help="Tên repo GitHub (mặc định đọc từ version.json)")
    ap.add_argument("--publish", action="store_true", help="Tự đăng lên GitHub Release bằng `gh` CLI")
    args = ap.parse_args()

    pkg, man = build_release(args.version, args.notes, args.repo)
    if args.publish:
        vmeta = json.loads((ROOT / "version.json").read_text(encoding="utf-8-sig"))
        repo = args.repo or str(vmeta.get("github_repo") or "DungAnh1301/ReviewVideoPro")
        publish_to_github(args.version, args.notes, pkg, man, repo)
    else:
        print("\n👉 Bước tiếp theo: Mở GitHub → Releases → Draft a new release → tạo tag v" + args.version.lstrip("vV"))
        print("   và kéo thả ĐÚNG 2 FILE trong thư mục release_out/ vào rồi bấm Publish release!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
