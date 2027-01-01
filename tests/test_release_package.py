"""Check that an update carries the API code without machine-specific files."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import build_release


class ReleasePackageTests(unittest.TestCase):
    def test_api_update_excludes_nested_cache_and_preserves_version_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            metadata = {"version": "1.3.1", "github_repo": "owner/app", "setting": "kept"}
            (root / "version.json").write_text(json.dumps(metadata), encoding="utf-8")
            for name in ("app_gui.py", "HOWTO_API_SHEET.md", "core/api_pool.py",
                         "review_engine/api_transport.py", "config.json",
                         "core/cache/private.json", "core/data/private.json"):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("fixture", encoding="utf-8")
            with patch.object(build_release, "ROOT", root), \
                 patch.object(build_release, "OUT_DIR", root / "release_out"), \
                 contextlib.redirect_stdout(io.StringIO()):
                package, manifest_file = build_release.build_release("1.3.2", "API model update")
            with zipfile.ZipFile(package) as archive:
                self.assertEqual(set(archive.namelist()), {
                    "app_gui.py", "version.json", "HOWTO_API_SHEET.md",
                    "core/api_pool.py", "review_engine/api_transport.py",
                })
                self.assertEqual(json.loads(archive.read("version.json")),
                                 {**metadata, "version": "1.3.2"})
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertEqual(manifest["size"], package.stat().st_size)
            self.assertEqual(manifest["sha256"], hashlib.sha256(package.read_bytes()).hexdigest())
            self.assertFalse(manifest["runtime_update"])
