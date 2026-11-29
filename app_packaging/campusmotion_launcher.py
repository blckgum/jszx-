# -*- coding: utf-8 -*-
"""
CampusMotion 打包入口 (PyInstaller Entry Point)
=============================================================================
本文件只做三件事，业务逻辑全部复用 ``web_app.py`` / ``analysis.desktop``：

1. 冻结环境适配：PyInstaller 下 ``sys._MEIPASS`` 是只读资源目录，
   可写的运行产物必须落在 exe 同级目录，因此这里改写默认值。
2. 双击即用：不带任何参数启动时自动切到 ``--desktop``（独立 App 窗口），
   避免双击后只有一个黑框控制台。
3. 默认值兜底：未显式指定 ``--runs-root`` / ``--default-calib`` 时，
   分别指向 ``<exe 目录>/runs/analysis`` 与打包进 ``_MEIPASS`` 的标定模板。

用法（源码模式同样可用）::

    python app_packaging/campusmotion_launcher.py --help
    python app_packaging/campusmotion_launcher.py --no-open --port 8123
"""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path
from typing import List, Optional

# 冻结包内被 collect 的 torch/torchvision 若走 DataLoader 子进程，需要这一步。
multiprocessing.freeze_support()


def _repository_root() -> Path:
    """源码模式下的仓库根目录（本文件位于 <repo>/app_packaging/）。"""
    return Path(__file__).resolve().parents[1]


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def application_dir() -> Path:
    """可写目录：exe 所在目录；源码模式为仓库根目录。"""
    if _is_frozen():
        return Path(sys.executable).resolve().parent
    return _repository_root()


def resource_dir() -> Path:
    """只读资源目录：PyInstaller 的 ``_MEIPASS``；源码模式为仓库根目录。"""
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle)
    return _repository_root()


def _ensure_import_path() -> None:
    """源码模式下把仓库根目录加进 sys.path，便于直接运行本脚本。"""
    if _is_frozen():
        return
    root = str(_repository_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _has_flag(argv: List[str], flag: str) -> bool:
    for token in argv:
        if token == flag or token.startswith(flag + "="):
            return True
    return False


def build_argv(raw_args: Optional[List[str]] = None) -> List[str]:
    """把用户参数补全成 ``web_app.main`` 可直接消费的列表。

    默认走 ``--desktop``（独立 App 窗口），双击 exe 即可用；
    想要纯后端服务（不弹窗口）时显式传 ``--web``。
    """
    argv = list(sys.argv[1:] if raw_args is None else raw_args)

    wants_web_only = "--web" in argv
    argv = [token for token in argv if token != "--web"]
    if not wants_web_only and "--desktop" not in argv:
        argv.insert(0, "--desktop")

    if not _has_flag(argv, "--runs-root"):
        argv += ["--runs-root", str(application_dir() / "runs" / "analysis")]

    if not _has_flag(argv, "--default-calib"):
        bundled = resource_dir() / "configs" / "calibration.yaml"
        if bundled.is_file():
            argv += ["--default-calib", str(bundled)]

    return argv


def main(raw_args: Optional[List[str]] = None) -> int:
    _ensure_import_path()
    from web_app import main as web_main

    return int(web_main(build_argv(raw_args)))


if __name__ == "__main__":
    raise SystemExit(main())
