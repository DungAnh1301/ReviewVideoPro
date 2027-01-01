"""Exercise the distributed Windows launcher without opening the application UI."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import venv


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "ReviewVideoPro.exe"


def imported_dlls(binary: bytes) -> list[str]:
    """Read the PE import table using only the Python standard library."""
    pe_offset = struct.unpack_from("<I", binary, 0x3C)[0]
    if binary[pe_offset:pe_offset + 4] != b"PE\0\0":
        raise AssertionError("Launcher is not a Windows PE executable")
    sections_count = struct.unpack_from("<H", binary, pe_offset + 6)[0]
    optional_size = struct.unpack_from("<H", binary, pe_offset + 20)[0]
    optional_offset = pe_offset + 24
    magic = struct.unpack_from("<H", binary, optional_offset)[0]
    directories_offset = optional_offset + (112 if magic == 0x20B else 96)
    import_rva = struct.unpack_from("<I", binary, directories_offset + 8)[0]
    sections_offset = optional_offset + optional_size

    def file_offset(rva: int) -> int:
        for index in range(sections_count):
            section = sections_offset + index * 40
            virtual_size, address, raw_size, raw_offset = struct.unpack_from("<IIII", binary, section + 8)
            if address <= rva < address + max(virtual_size, raw_size):
                return raw_offset + rva - address
        raise AssertionError("PE import address is outside its sections")

    imports = []
    offset = file_offset(import_rva)
    while any(binary[offset:offset + 20]):
        name_rva = struct.unpack_from("<I", binary, offset + 12)[0]
        start = file_offset(name_rva)
        imports.append(binary[start:binary.index(b"\0", start)].decode("ascii").lower())
        offset += 20
    return imports


@unittest.skipUnless(os.name == "nt", "Windows executable integration tests")
class NativeWindowsLauncherTests(unittest.TestCase):
    def test_executable_uses_native_system_imports(self):
        binary = LAUNCHER.read_bytes()
        imports = imported_dlls(binary)
        self.assertIn("kernel32.dll", imports)
        self.assertNotIn(b"_MEI", binary)
        self.assertFalse(any(name.startswith(("python", "vcruntime", "msvcp", "mscoree"))
                             for name in imports), imports)

    def setUp(self):
        # Avoid a dialog from the previous PyInstaller executable during a failed rebuild.
        if b"_MEI" in LAUNCHER.read_bytes():
            self.fail("Build the native launcher before running its integration tests")
        folder = self.enterContext(tempfile.TemporaryDirectory(prefix="rvp_launcher_test_"))
        self.folder = Path(folder).resolve()
        self.project = self.folder / "Máy thử có dấu (demo) & space"
        self.project.mkdir()
        self.other_cwd = self.folder / "unrelated working directory"
        self.other_cwd.mkdir()
        shutil.copy2(LAUNCHER, self.project / LAUNCHER.name)
        (self.project / "app_gui.py").write_text(
            """import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys


class StartupInfo(ctypes.Structure):
    _fields_ = [
        ('cb', wintypes.DWORD),
        ('lpReserved', wintypes.LPWSTR),
        ('lpDesktop', wintypes.LPWSTR),
        ('lpTitle', wintypes.LPWSTR),
        ('dwX', wintypes.DWORD),
        ('dwY', wintypes.DWORD),
        ('dwXSize', wintypes.DWORD),
        ('dwYSize', wintypes.DWORD),
        ('dwXCountChars', wintypes.DWORD),
        ('dwYCountChars', wintypes.DWORD),
        ('dwFillAttribute', wintypes.DWORD),
        ('dwFlags', wintypes.DWORD),
        ('wShowWindow', wintypes.WORD),
        ('cbReserved2', wintypes.WORD),
        ('lpReserved2', ctypes.c_void_p),
        ('hStdInput', wintypes.HANDLE),
        ('hStdOutput', wintypes.HANDLE),
        ('hStdError', wintypes.HANDLE),
    ]


startup = StartupInfo()
startup.cb = ctypes.sizeof(startup)
kernel = ctypes.WinDLL('kernel32')
kernel.GetStartupInfoW.argtypes = [ctypes.POINTER(StartupInfo)]
kernel.GetStartupInfoW.restype = None
kernel.GetStartupInfoW(ctypes.byref(startup))
result = Path(__file__).with_name('launch-result.json')
pending = result.with_suffix('.tmp')
pending.write_text(json.dumps(dict(
    pid=os.getpid(), executable=sys.executable, cwd=os.getcwd(), argv=sys.argv,
    pythonutf8=os.environ.get('PYTHONUTF8'), path=os.environ.get('PATH'),
    marker=os.environ.get('RVP_LAUNCH_TEST'), startup_flags=startup.dwFlags,
    show_window=startup.wShowWindow,
)), encoding='utf-8')
pending.replace(result)
""",
            encoding="utf-8",
        )

    def make_runtime(self, portable: bool = False, dependencies: bool = True) -> Path:
        root = self.project / "runtime" / ("python" if portable else "venv")
        venv.EnvBuilder(with_pip=False, system_site_packages=dependencies).create(root)
        executable_dir = root / "Scripts"
        if portable:
            for filename in ("python.exe", "pythonw.exe"):
                shutil.copy2(executable_dir / filename, root / filename)
            executable_dir = root
        check = subprocess.run(
            [str(executable_dir / "python.exe"), "-c", "import PySide6.QtWidgets"],
            capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if dependencies:
            self.assertEqual(check.returncode, 0, check.stderr)
        else:
            self.assertNotEqual(check.returncode, 0, "Expected the incomplete environment to lack PySide6")
        return executable_dir

    def run_launcher(self, *, python_dir: Path | None = None) -> dict:
        env = os.environ.copy()
        env["RVP_LAUNCH_TEST"] = "kept"
        env["PYTHONUTF8"] = "0"
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        if python_dir is not None:
            env["PATH"] = str(python_dir) + os.pathsep + env.get("PATH", "")
        process = subprocess.run(
            [str(self.project / LAUNCHER.name)], cwd=self.other_cwd, env=env,
            capture_output=True, timeout=25, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.assertEqual(process.returncode, 0, process.stderr.decode(errors="replace"))
        result_file = self.project / "launch-result.json"
        deadline = time.monotonic() + 10
        while not result_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(result_file.is_file(), "Launcher did not start the temporary app")
        result = json.loads(result_file.read_text(encoding="utf-8"))
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x00100000, False, result["pid"])
        if handle:
            try:
                self.assertEqual(kernel.WaitForSingleObject(handle, 5000), 0)
            finally:
                kernel.CloseHandle(handle)
        self.assertEqual(Path(result["cwd"]).resolve(), self.project)
        self.assertEqual(Path(result["argv"][0]).resolve(), self.project / "app_gui.py")
        self.assertEqual(result["pythonutf8"], "1")
        self.assertEqual(result["marker"], "kept")
        self.assertEqual(Path(result["path"].split(os.pathsep)[0]), self.project / "bin")
        return result

    def test_project_venv_precedes_other_python_installations(self):
        expected = self.make_runtime()
        self.make_runtime(portable=True)
        result = self.run_launcher()
        self.assertEqual(Path(result["executable"]).parent, expected)

    def test_project_venv_console_python_works_without_pythonw(self):
        expected = self.make_runtime()
        (expected / "pythonw.exe").unlink()
        result = self.run_launcher()
        self.assertEqual(Path(result["executable"]), expected / "python.exe")

    def test_portable_python_runtime_is_detected(self):
        expected = self.make_runtime(portable=True)
        result = self.run_launcher()
        self.assertEqual(Path(result["executable"]).parent, expected)

    def test_incomplete_venv_falls_back_to_working_portable_runtime(self):
        self.make_runtime(dependencies=False)
        expected = self.make_runtime(portable=True)
        result = self.run_launcher()
        self.assertEqual(Path(result["executable"]).parent, expected)

    def test_gui_window_visibility_is_left_to_application(self):
        # A venv redirector replaces STARTUPINFO, so inspect a direct Python child here.
        result = self.run_launcher(python_dir=Path(sys._base_executable).parent)
        self.assertFalse(
            result["startup_flags"] & 0x00000001 and result["show_window"] == 0,
            "Launcher must allow the GUI process to show its first window",
        )


if __name__ == "__main__":
    unittest.main()
