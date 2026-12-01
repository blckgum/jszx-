# -*- coding: utf-8 -*-
"""打包入口参数补全逻辑的单元测试（不依赖 PyInstaller 本体）。"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app_packaging.campusmotion_launcher import build_argv  # noqa: E402
from scripts import fetch_demo_videos  # noqa: E402
import web_app  # noqa: E402
from analysis import desktop as desktop_mod  # noqa: E402


class TestLauncherArgv(unittest.TestCase):
    def test_no_args_defaults_to_desktop_mode(self):
        argv = build_argv([])
        self.assertEqual(argv[0], "--desktop")

    def test_web_flag_switches_to_service_mode(self):
        argv = build_argv(["--web", "--port", "8123"])
        self.assertNotIn("--desktop", argv)
        self.assertNotIn("--web", argv)
        self.assertIn("--port", argv)

    def test_explicit_desktop_not_duplicated(self):
        argv = build_argv(["--desktop", "--browser-only"])
        self.assertEqual(argv.count("--desktop"), 1)

    def test_runs_root_injected_and_not_overridden(self):
        injected = build_argv(["--no-open"])
        self.assertIn("--runs-root", injected)
        custom = build_argv(["--runs-root", "D:/tmp/runs"])
        self.assertEqual(custom.count("--runs-root"), 1)
        self.assertIn("D:/tmp/runs", custom)

    def test_flag_with_equals_form_is_respected(self):
        argv = build_argv(["--runs-root=D:/tmp/runs2"])
        self.assertEqual(argv.count("--runs-root=D:/tmp/runs2"), 1)
        self.assertNotIn("--runs-root", argv)

    def test_desktop_backend_forwarding_and_validation(self):
        with mock.patch.object(desktop_mod, "run_desktop", return_value=0) as patched:
            rc = web_app.main(["--desktop", "--no-open", "--backend", "fastapi", "--port", "8011"])
        self.assertEqual(rc, 0)
        self.assertEqual(patched.call_args.kwargs["backend"], "fastapi")

        with self.assertRaises(ValueError):
            desktop_mod.run_desktop(backend="invalid_backend", no_open=True)

        if importlib.util.find_spec("uvicorn") is None or importlib.util.find_spec("fastapi") is None:
            with tempfile.TemporaryDirectory() as tmp:
                with (
                    mock.patch.object(desktop_mod, "get_app_data_dir", return_value=Path(tmp) / "appdata"),
                    self.assertRaises(SystemExit) as sys_exc,
                ):
                    desktop_mod.main([
                        "--no-open",
                        "--port", "0",
                        "--runs-root", str(Path(tmp) / "runs"),
                        "--backend", "fastapi",
                    ])
                self.assertEqual(sys_exc.exception.code, 1)

    def test_build_exe_ps1_bom_no_args_clash_and_powershell_ast(self):
        ps1_path = REPO_ROOT / "scripts" / "build_exe.ps1"
        raw_bytes = ps1_path.read_bytes()
        self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))
        text = raw_bytes.decode("utf-8-sig")
        self.assertNotIn("$args =", text)
        self.assertIn("CM_CONSOLE", text)
        self.assertNotIn('+= "--console"', text)

        if sys.platform.startswith("win"):
            ps_cmd = (
                "$err = $null; $tok = $null; "
                f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1_path}', [ref]$tok, [ref]$err); "
                "if ($err.Count -ne 0) { exit 1 }"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_fetch_demo_videos_cleans_part_and_returns_nonzero_when_all_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "demos"
            video = fetch_demo_videos.VIDEOS["mot17-04"]

            class _FailingOpener:
                def open(self, *_args, **_kwargs):
                    part = dest / (video.filename + ".part")
                    part.parent.mkdir(parents=True, exist_ok=True)
                    part.write_bytes(b"partial")
                    raise OSError("network down")

            with (
                mock.patch.object(fetch_demo_videos, "_opener", return_value=_FailingOpener()),
                mock.patch.object(fetch_demo_videos.time, "sleep"),
            ):
                rc = fetch_demo_videos.main(["--dest", str(dest), "--only", "mot17-04"])
            self.assertEqual(rc, 1)
            self.assertFalse((dest / (video.filename + ".part")).exists())


if __name__ == "__main__":
    unittest.main()
