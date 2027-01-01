"""Build the native Windows launcher with Zig, without an embedded Python runtime."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent


def build_launcher(zig: str = "zig") -> Path:
    compiler = shutil.which(zig)
    if not compiler:
        raise RuntimeError("Cần cài Zig và thêm zig.exe vào PATH để build launcher.")
    with tempfile.TemporaryDirectory(prefix=".launcher_build_", dir=ROOT) as folder:
        build = Path(folder)
        resource_source = build / "launcher.rc"
        resource = build / "launcher.res"
        icon = (ROOT / "assets/app_icon.ico").as_posix()
        resource_source.write_text(f'1 ICON "{icon}"\n', encoding="utf-8")
        subprocess.run([compiler, "rc", "/fo", str(resource), str(resource_source)], check=True)
        executable = build / "ReviewVideoPro.exe"
        subprocess.run([
            compiler, "cc", "-target", "x86_64-windows-gnu", "-O2", "-Wall", "-Wextra",
            "-municode", "-Wl,--subsystem,windows", "-s", str(ROOT / "launcher_exe.c"), str(resource),
            "-o", str(executable), "-luser32", "-ladvapi32", "-lshell32",
        ], check=True)
        target = ROOT / "ReviewVideoPro.exe"
        os.replace(executable, target)
    print(f"Built {target} ({target.stat().st_size:,} bytes)")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", default="zig", help="Path to zig.exe or its command name")
    arguments = parser.parse_args()
    build_launcher(arguments.zig)


if __name__ == "__main__":
    main()
