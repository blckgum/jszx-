# -*- mode: python ; coding: utf-8 -*-
"""
CampusMotion 打包配置 (PyInstaller Spec)
=============================================================================
生成形态：one-dir（目录式），产出 ``dist/CampusMotion/CampusMotion.exe``。

为什么用 one-dir 而不是 one-file：
  torch + ultralytics 解包后 2~4 GB，one-file 每次启动都要把整包解到临时目录，
  冷启动 20s 以上且吃满磁盘 IO；one-dir 首启即用，后续可做增量更新。

构建命令（见 scripts/build_exe.ps1）::

    pyinstaller --noconfirm --clean app_packaging/campusmotion.spec

可选依赖策略：
  fastapi / uvicorn 若已安装则打进包（启用 WebSocket 帧推流），
  未安装也照样出包，只是自动退回标准库后端 + MJPEG。
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

REPO_ROOT = Path(SPECPATH).resolve().parent  # noqa: F821 - SPECPATH 由 PyInstaller 注入
PACKAGING_DIR = REPO_ROOT / "app_packaging"

# ---------------------------------------------------------------- 静态资源
# 目的路径必须与源码中的相对位置一致：
#   analysis/service.py 里 DEFAULT_WEB_ROOT = Path(__file__).parent / "web"
# 冻结后 __file__ 指向 _MEIPASS/analysis/service.py，因此前端要落在 analysis/web。
datas = [
    (str(REPO_ROOT / "analysis" / "web"), "analysis/web"),
    (str(REPO_ROOT / "configs"), "configs"),
]

binaries = []

hiddenimports = [
    "analysis.desktop",
    "analysis.service",
    "analysis.pipeline",
    "analysis.realtime",
    "analysis.calibration",
    "analysis.conflict",
    "analysis.events",
    "analysis.kalman",
    "analysis.speed",
    "analysis.ssm",
    "analysis.visualization",
    "analysis.interactive_calibrator",
    "web_app",
]

# ---------------------------------------------------------------- 可选 Web 后端
if importlib.util.find_spec("fastapi") is not None:
    hiddenimports += ["fastapi", "starlette", "starlette.routing", "anyio"]
    hiddenimports += collect_submodules("uvicorn")
    for ws_pkg in ("websockets", "wsproto"):
        if importlib.util.find_spec(ws_pkg) is not None:
            hiddenimports += collect_submodules(ws_pkg)
else:
    print("[spec] 未检测到 fastapi/uvicorn，产物将只支持 --backend stdlib（MJPEG 兜底）")

# ---------------------------------------------------------------- 可选桌面壳（WebView2）
if importlib.util.find_spec("webview") is not None:
    hiddenimports += ["webview"] + collect_submodules("webview.platforms")
    print("[spec] 已收集 pywebview（--window webview 可用，依赖系统 WebView2 运行时）")
else:
    print("[spec] 未安装 pywebview，桌面壳将回退 Edge/Chrome App 模式")

# ---------------------------------------------------------------- 视觉依赖
# torch / ultralytics 体积巨大且带二进制，用 collect_all 保证 weights、yaml 与动态导入可用。
for package in ("torch", "torchvision", "ultralytics", "cv2", "numpy", "pandas", "yaml"):
    if importlib.util.find_spec(package) is None:
        print(f"[spec] 未安装 {package}，跳过收集")
        continue
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    except Exception as exc:  # pragma: no cover - 打包期提示用
        print(f"[spec] collect_all({package}) 失败，改用基础收集: {exc}")
        hiddenimports += collect_submodules(package)
        continue
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

analysis = Analysis(  # noqa: F821 - PyInstaller 注入
    [str(PACKAGING_DIR / "campusmotion_launcher.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "tests",
        "tkinter",
        "PyQt5",
        "PySide6",
        "IPython",
        "jupyter",
        "matplotlib.tests",
    ],
    noarchive=False,
)

pyz = PYZ(analysis.pure)  # noqa: F821 - PyInstaller 注入

exe = EXE(  # noqa: F821 - PyInstaller 注入
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="CampusMotion",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=(os.environ.get("CM_CONSOLE", "").strip() == "1"),  # 双击不弹黑框；排查问题可用 build_exe.ps1 -Console 重新构建
    disable_windowed_traceback=False,
)

coll = COLLECT(  # noqa: F821 - PyInstaller 注入
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="CampusMotion",
)
