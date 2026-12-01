# -*- coding: utf-8 -*-
"""
CampusMotion 前端控制台统一启动入口 (Web & Desktop UI Entrypoint)
=============================================================================
本文件位于仓库根目录，用于显式暴露项目自带的 Web 前端与桌面 App-Mode 入口：

1. 启动 Web 前端控制台（默认监听 http://127.0.0.1:8000/）：
   python web_app.py
   python web_app.py --host 0.0.0.0 --port 8000

2. 启动独立桌面窗口模式（自动探测 Edge / Chrome App-Mode）：
   python web_app.py --desktop
   pythonw -m analysis.desktop

3. 前端源码目录（零构建原生 HTML5 + CSS + Vanilla JS）：
   - 页面入口：analysis/web/index.html
   - 主控逻辑：analysis/web/assets/app.js
   - 动效模块：analysis/web/assets/motion.js
   - 样式表：  analysis/web/assets/styles.css
   - 静态托管与 REST / WebSocket / MJPEG 后端：analysis/service.py
   - 独立桌面应用宿主与单实例守护：            analysis/desktop.py

4. 前端四大工作区：
   - 实时监测台 (monitor)
   - 双端预警镜像 (alerts)
   - 历史档案与时间轴 (history)
   - 标定与实验中心 (studio)
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import List, Optional

from analysis.service import DEFAULT_WEB_ROOT

FRONTEND_DIR: Path = DEFAULT_WEB_ROOT
FRONTEND_ENTRY: Path = FRONTEND_DIR / "index.html"
FRONTEND_ASSETS_DIR: Path = FRONTEND_DIR / "assets"

_VALUE_FLAGS = frozenset({
    "--host",
    "--port",
    "--runs-root",
    "--default-calib",
    "--web-root",
    "--backend",
    "--window",
    "--window-size",
})


def _extract_flags(args_list: List[str]) -> tuple[bool, bool, List[str]]:
    """提取顶层 --desktop 与通用帮助标志，跳过带值参数与 '--' 后的参数。"""
    desktop_mode = False
    help_requested = False
    raw_forwarded: List[str] = []
    after_dash_start: Optional[int] = None

    skip_next = False
    after_double_dash = False
    for token in args_list:
        if after_double_dash:
            raw_forwarded.append(token)
            continue
        if skip_next:
            skip_next = False
            raw_forwarded.append(token)
            continue
        if token == "--":
            after_double_dash = True
            after_dash_start = len(raw_forwarded)
            raw_forwarded.append(token)
            continue
        if token in _VALUE_FLAGS:
            skip_next = True
            raw_forwarded.append(token)
            continue
        if token == "--desktop":
            desktop_mode = True
            continue
        if token in ("-h", "--help"):
            help_requested = True
        raw_forwarded.append(token)

    if desktop_mode:
        return desktop_mode, help_requested, raw_forwarded

    # 无头 Web 服务模式本来就不自动弹窗，透传前忽略裸 --no-open 以兼容常见启动习惯。
    forwarded: List[str] = []
    skip_val = False
    for idx, token in enumerate(raw_forwarded):
        if after_dash_start is not None and idx >= after_dash_start:
            forwarded.append(token)
            continue
        if skip_val:
            skip_val = False
            forwarded.append(token)
            continue
        if token in _VALUE_FLAGS:
            skip_val = True
            forwarded.append(token)
            continue
        if token == "--no-open":
            continue
        forwarded.append(token)

    return desktop_mode, help_requested, forwarded


def _print_help() -> None:
    help_text = """CampusMotion 前端控制台统一入口 (Web UI / Desktop App-Mode)

用法:
  python web_app.py [选项]               启动 Web 控制台后端（默认 http://127.0.0.1:8000/）
  python web_app.py --desktop [选项]     启动 Edge/Chrome 独立桌面 App 窗口（委托 analysis.desktop）

前端静态资源位置（无需 Node/npm 构建）:
  入口页面:   analysis/web/index.html
  交互脚本:   analysis/web/assets/app.js
  动效脚本:   analysis/web/assets/motion.js
  样式文件:   analysis/web/assets/styles.css
  后端服务:   analysis/service.py（等价命令: python -m analysis.service）
  桌面宿主:   analysis/desktop.py（等价命令: python -m analysis.desktop）

常用服务参数（Web 与 --desktop 均支持）:
  --host HOST              监听地址，默认 127.0.0.1
  --port PORT              监听端口，默认 8000（--desktop 下默认自动扫描 8000..8020）
  --runs-root DIR          历史运行记录根目录，默认 <repo>/runs/analysis
  --default-calib FILE     默认道路标定 YAML，默认 <repo>/configs/calibration.yaml
  --web-root DIR           前端静态资源根目录，默认 analysis/web
  --backend {stdlib,fastapi}  Web 服务后端实现，默认 stdlib

--desktop 专属参数（透传至 analysis.desktop）:
  --window {auto,webview,browser}  窗口实现，默认 auto（装有 pywebview 用 WebView2，否则回退浏览器 App 模式）
  --window-size WxH        内嵌窗口尺寸，默认 1440x920
  --browser-only           强制使用默认浏览器标签页打开而非独立 App 窗口
  --no-open                仅启动桌面模式后端，不自动打开浏览器窗口（Web 模式下自动忽略）
"""
    print(help_text, end="")


def main(argv: Optional[List[str]] = None) -> int:
    """统一转发至 Web 服务（analysis.service）或独立桌面宿主（analysis.desktop）。"""
    args_list = list(sys.argv[1:] if argv is None else argv)
    desktop_mode, help_requested, forwarded = _extract_flags(args_list)

    if desktop_mode:
        from analysis.desktop import main as desktop_main
        return int(desktop_main(forwarded))

    if help_requested:
        _print_help()
        return 0

    from analysis.service import main as service_main
    return int(service_main(forwarded))


if __name__ == "__main__":
    raise SystemExit(main())
