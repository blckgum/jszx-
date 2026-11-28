# -*- coding: utf-8 -*-
"""打包入口参数补全逻辑的单元测试（不依赖 PyInstaller 本体）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app_packaging.campusmotion_launcher import build_argv  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
