# -*- coding: utf-8 -*-
"""
CampusMotion 独立桌面应用宿主模块 (Standalone Desktop App-Mode Host)
=============================================================================
提供零原生打包 (.exe) 的独立桌面启动器，兼容 `python -m analysis.desktop` 与
`pythonw -m analysis.desktop`：
1. `%LOCALAPPDATA%/CampusMotion/instance.json` 单实例检测与复用唤醒；
2. 自动扫描 `8000..8020` 可用本地端口并启动 `AnalysisService(desktop_mode=True, allow_shutdown=True)`；
3. 自动探测 Edge / Chrome 并以独立 `--app=...` 桌面窗口模式启动（支持 `--browser-only` 回退）；
4. 监听应用窗口关闭或 `POST /api/system/shutdown` 信号，有序停止后台分析任务并清理状态文件。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Iterator, List, Optional, Tuple
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4
import webbrowser
import importlib.util

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - POSIX 分支仅在 Linux/macOS 下使用
    import fcntl

from detection.core import is_blank_path
from .service import AnalysisService, create_http_server


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORT_START = 8000
DEFAULT_PORT_END = 8020
_DESKTOP_READY_TIMEOUT_S = 3.0
_BROWSER_HANDOFF_GRACE_S = 0.6
_BROWSER_HANDOFF_POLL_S = 0.05


def get_app_data_dir() -> Path:
    """返回本地应用运行状态与日志目录（优先使用 %LOCALAPPDATA%/CampusMotion）。"""
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data).expanduser() / "CampusMotion"
    return Path.home() / ".campus_motion"


def _ensure_stdio_for_windowless() -> None:
    """在 pythonw 无控制台窗口环境下为 None 的标准流兜底，防止下游 print 报错。"""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _create_logger(log_path: Path) -> tuple[logging.Logger, logging.FileHandler]:
    """配置独立的桌面宿主文件日志器，返回 (logger, file_handler) 以便退出时释放句柄。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"campus_motion.desktop.{os.getpid()}.{id(log_path)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    )
    logger.addHandler(file_handler)
    return logger, file_handler


def _is_health_ok(base_url: str, *, timeout_s: float = 0.8) -> bool:
    """向指定 URL 的 /api/health 发送探活请求并校验返回状态为 ok。"""
    if not isinstance(base_url, str) or not base_url.strip():
        return False
    clean_base = base_url.strip().rstrip("/")
    if not (clean_base.startswith("http://") or clean_base.startswith("https://")):
        return False
    try:
        with urlopen(f"{clean_base}/api/health", timeout=timeout_s) as resp:
            if resp.status != 200:
                return False
            payload = json.loads(resp.read().decode("utf-8"))
            return isinstance(payload, dict) and payload.get("status") == "ok"
    except (URLError, OSError, ValueError, json.JSONDecodeError):
        return False


def _is_tcp_port_in_use(host: str, port: int, *, timeout_s: float = 0.15) -> bool:
    """在绑定前探测本机端口是否已有监听服务，避免 Windows SO_REUSEADDR 冲突。"""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with socket.create_connection((probe_host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def find_chromium_app_binary() -> Optional[Path]:
    """跨平台探测支持独立 --app= 窗口模式的 Microsoft Edge 或 Google Chrome 可执行文件。"""
    candidates: List[Path] = []
    if sys.platform.startswith("win"):
        roots = [
            os.environ.get("PROGRAMFILES(X86)", ""),
            os.environ.get("PROGRAMFILES", ""),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rel_bins = (
            Path("Microsoft") / "Edge" / "Application" / "msedge.exe",
            Path("Google") / "Chrome" / "Application" / "chrome.exe",
        )
        for root_str in roots:
            clean = root_str.strip()
            if not clean:
                continue
            for rel in rel_bins:
                candidates.append(Path(clean) / rel)
        for cmd in ("msedge.exe", "msedge", "chrome.exe", "chrome"):
            found = shutil.which(cmd)
            if found:
                candidates.append(Path(found))
    elif sys.platform == "darwin":
        candidates.extend([
            Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        ])
    else:
        for cmd in (
            "microsoft-edge",
            "microsoft-edge-stable",
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
        ):
            found = shutil.which(cmd)
            if found:
                candidates.append(Path(found))

    for exe_path in candidates:
        try:
            if exe_path.is_file():
                return exe_path
        except OSError:
            continue
    return None


def _build_app_mode_cmd(browser_exe: Path, url: str, profile_dir: Path) -> List[str]:
    return [
        str(browser_exe),
        f"--app={url}",
        f"--user-data-dir={profile_dir}",
        "--window-size=1440,920",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-mode",
    ]


def _is_chromium_profile_active(profile_dir: Path) -> bool:
    """检测独立 browser_profile 目录是否仍有存活的 Edge/Chrome 进程占用。"""
    if not profile_dir.is_dir():
        return False
    if os.name == "nt":
        lock_path = profile_dir / "lockfile"
        if not lock_path.is_file():
            return False
        try:
            with open(lock_path, "rb"):
                return False
        except PermissionError:
            return True
        except OSError:
            return False
    singleton_lock = profile_dir / "SingletonLock"
    if not singleton_lock.is_symlink():
        return False
    try:
        target = os.readlink(singleton_lock)
    except OSError:
        return False
    if "-" not in target:
        return False
    pid_str = target.rsplit("-", 1)[-1]
    if not (pid_str.isascii() and pid_str.isdigit()):
        return False
    pid = int(pid_str)
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _is_fastapi_backend_available() -> bool:
    """检测 fastapi 与 uvicorn 可选后端依赖是否已安装（或已在 sys.modules 中提供）。"""
    for mod_name in ("fastapi", "uvicorn"):
        if mod_name in sys.modules:
            if sys.modules[mod_name] is None:
                return False
            continue
        try:
            if importlib.util.find_spec(mod_name) is None:
                return False
        except Exception:
            return False
    return True


def _open_url(
    url: str,
    *,
    app_data_dir: Path,
    browser_only: bool,
    logger: logging.Logger,
) -> Optional[subprocess.Popen]:
    """启动 Edge/Chrome 独立 App-Mode 窗口；若回退浏览器模式则调用 webbrowser.open。"""
    browser_exe = None if browser_only else find_chromium_app_binary()
    if browser_exe is not None:
        profile_dir = app_data_dir / "browser_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        cmd = _build_app_mode_cmd(browser_exe, url, profile_dir)
        logger.info("Launching browser app-mode: %s", cmd[0])
        return subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    logger.info("Launching default system browser for %s", url)
    webbrowser.open(url)
    return None


WINDOW_MODES = ("auto", "webview", "browser")
BACKEND_MODES = ("stdlib", "fastapi")


class _MissingFastApiBackendError(RuntimeError):
    """显式请求 --backend fastapi 但缺少 fastapi/uvicorn 可选依赖。"""


class _UvicornDesktopServerAdapter:
    """把 uvicorn.Server + 预绑定 socket 适配为与 HTTPServer 一致的控制接口。"""

    def __init__(self, uvi_server, sock: socket.socket, bound_host: str, bound_port: int) -> None:
        self._uvi_server = uvi_server
        self._sock = sock
        self.server_address = (bound_host, bound_port)

    def serve_forever(self) -> None:
        self._uvi_server.run(sockets=[self._sock])

    def shutdown(self) -> None:
        self._uvi_server.should_exit = True

    def server_close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


def is_webview_available() -> bool:
    """检测可选依赖 pywebview（Edge WebView2 内嵌窗口）是否可用。"""
    try:
        return importlib.util.find_spec("webview") is not None
    except Exception:
        return False


def resolve_window_mode(window_mode: str = "auto", *, browser_only: bool = False) -> str:
    """把 auto / browser-only 归一为最终窗口实现：webview 或 browser。"""
    if not isinstance(window_mode, str) or window_mode.strip().lower() not in WINDOW_MODES:
        raise ValueError(f"window_mode 必须是 {'/'.join(WINDOW_MODES)} 之一")
    mode = window_mode.strip().lower()
    if browser_only:
        return "browser"
    if mode == "auto":
        return "webview" if is_webview_available() else "browser"
    return mode


def _run_webview_window(
    url: str,
    *,
    title: str,
    width: int,
    height: int,
    logger: logging.Logger,
) -> None:
    """用 pywebview 打开内嵌 WebView2 窗口；阻塞直到用户关闭窗口。

    pywebview 的 GUI 事件循环必须占用主线程，因此只在主线程调用。
    """
    try:
        import webview  # 可选依赖，未安装时回退浏览器 App 模式
    except Exception as exc:  # noqa: BLE001 - 依赖缺失/平台不支持统一转成可读错误
        raise RuntimeError(
            "已指定 --window webview，但未安装 pywebview；"
            "请执行 pip install pywebview 后重试"
        ) from exc

    logger.info("Launching WebView2 window (%sx%s): %s", width, height, url)
    webview.create_window(
        title,
        url,
        width=int(width),
        height=int(height),
        min_size=(1024, 640),
        text_select=True,
    )
    webview.start()
    logger.info("WebView2 window closed by user")


def _check_existing_instance(instance_path: Path, logger: logging.Logger) -> Optional[str]:
    """检查 instance.json 指向的既有桌面实例是否健康存活；若已失活则清理过期文件。"""
    if not instance_path.is_file():
        return None
    try:
        data = json.loads(instance_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Ignoring unreadable instance file %s: %s", instance_path, exc)
        try:
            instance_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    if not isinstance(data, dict):
        try:
            instance_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None

    url = data.get("url")
    if not isinstance(url, str) or not url.strip():
        host = data.get("host")
        port = data.get("port")
        if isinstance(host, str) and type(port) is int:
            url = f"http://{host}:{port}/"
        else:
            url = ""

    if url and _is_health_ok(url):
        return url

    try:
        instance_path.unlink(missing_ok=True)
    except OSError:
        pass
    return None


def _bind_server_with_port_scan(
    service: AnalysisService,
    host: str,
    requested_port: Optional[int],
):
    """绑定指定端口或自动扫描 8000..8020 首个可用端口并返回 HTTPServer 实例。"""
    if requested_port is not None:
        if requested_port != 0 and _is_tcp_port_in_use(host, requested_port):
            raise OSError(f"指定端口 {requested_port} 已被占用")
        return create_http_server(service, host=host, port=requested_port)

    last_exc: Optional[Exception] = None
    for candidate in range(DEFAULT_PORT_START, DEFAULT_PORT_END + 1):
        if _is_tcp_port_in_use(host, candidate):
            continue
        try:
            return create_http_server(service, host=host, port=candidate)
        except OSError as exc:
            last_exc = exc
            continue
    raise RuntimeError(
        f"端口 {DEFAULT_PORT_START}..{DEFAULT_PORT_END} 均已被占用，无法启动桌面服务"
    ) from last_exc


@contextmanager
def _startup_lock(lock_path: Path, timeout_s: float = 10.0) -> Iterator[None]:
    """跨进程启动互斥锁，保护单实例检查、端口绑定与 instance.json 原子发布窗口。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + float(timeout_s)
    fp = open(lock_path, "a+", encoding="utf-8")
    locked = False
    try:
        while True:
            try:
                if os.name == "nt":
                    fp.seek(0)
                    if fp.tell() == 0 and os.path.getsize(lock_path) == 0:
                        fp.write("\0")
                        fp.flush()
                    fp.seek(0)
                    msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover
                    fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"等待桌面单实例启动锁超时: {lock_path}") from None
                time.sleep(0.025)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    fp.seek(0)
                    msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
                else:  # pragma: no cover
                    fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fp.close()


def _write_instance_file(
    instance_path: Path,
    *,
    pid: int,
    host: str,
    port: int,
    url: str,
) -> None:
    instance_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": int(pid),
        "host": host,
        "port": int(port),
        "url": url,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tmp_path = instance_path.with_name(f"{instance_path.name}.{os.getpid()}.{uuid4().hex[:6]}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        tmp_path.replace(instance_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _cleanup_own_instance_file(instance_path: Path, *, pid: int, port: int) -> None:
    if not instance_path.is_file():
        return
    try:
        data = json.loads(instance_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("pid") == pid and data.get("port") == port:
            instance_path.unlink(missing_ok=True)
    except Exception:
        try:
            instance_path.unlink(missing_ok=True)
        except OSError:
            pass


def _bind_fastapi_uvicorn_server(
    service: AnalysisService,
    host: str,
    requested_port: Optional[int],
) -> _UvicornDesktopServerAdapter:
    """绑定端口并构造 FastAPI + uvicorn 桌面端服务器适配器。"""
    from .service import create_fastapi_app

    try:
        import uvicorn
        app = create_fastapi_app(service)
    except ImportError as exc:
        raise _MissingFastApiBackendError(
            "已指定 --backend fastapi，但未安装 fastapi/uvicorn 可选依赖；"
            "请改用 --backend stdlib 或安装 fastapi 与 uvicorn。"
        ) from exc

    if importlib.util.find_spec("websockets") is None and importlib.util.find_spec("wsproto") is None:
        print(
            "[!] 未检测到 websockets/wsproto：/ws/jobs/<id>/frames 将不可用，"
            "前端会回落 MJPEG。安装 `pip install websockets` 可启用低延迟帧通道。",
            flush=True,
        )

    def _bind_socket(port_num: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port_num))
            sock.listen(128)
            sock.setblocking(False)
            return sock
        except Exception:
            sock.close()
            raise

    bound_sock: Optional[socket.socket] = None
    if requested_port is not None:
        if requested_port != 0 and _is_tcp_port_in_use(host, requested_port):
            raise OSError(f"指定端口 {requested_port} 已被占用")
        bound_sock = _bind_socket(requested_port)
    else:
        last_exc: Optional[Exception] = None
        for candidate in range(DEFAULT_PORT_START, DEFAULT_PORT_END + 1):
            if _is_tcp_port_in_use(host, candidate):
                continue
            try:
                bound_sock = _bind_socket(candidate)
                break
            except OSError as exc:
                last_exc = exc
        if bound_sock is None:
            raise RuntimeError(
                f"端口 {DEFAULT_PORT_START}..{DEFAULT_PORT_END} 均已被占用，无法启动桌面服务"
            ) from last_exc

    try:
        addr = bound_sock.getsockname()
        bound_host = str(addr[0])
        bound_port = int(addr[1])
        config = uvicorn.Config(app, host=bound_host, port=bound_port, log_level="warning")
        uvi_server = uvicorn.Server(config)
        # 桌面宿主在后台线程托管 HTTP 服务，禁止 uvicorn 抢占主线程信号处理。
        uvi_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        return _UvicornDesktopServerAdapter(uvi_server, bound_sock, bound_host, bound_port)
    except BaseException:
        try:
            bound_sock.close()
        except OSError:
            pass
        raise


def run_desktop(
    *,
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    runs_root: str | Path = REPO_ROOT / "runs" / "analysis",
    default_calib: str | Path = REPO_ROOT / "configs" / "calibration.yaml",
    web_root: Optional[str | Path] = None,
    browser_only: bool = False,
    no_open: bool = False,
    app_data_dir: Optional[str | Path] = None,
    window_mode: str = "auto",
    window_title: str = "CampusMotion 校园道路冲突感知与车速预警",
    window_size: Tuple[int, int] = (1440, 920),
    backend: str = "stdlib",
) -> int:
    """运行独立桌面应用宿主直到窗口关闭或收到服务关停信号。"""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host 不能为空")
    if port is not None and (type(port) is not int or not (0 <= port <= 65535)):
        raise ValueError("port 必须是 0..65535 范围内的整数")
    if is_blank_path(runs_root) or type(runs_root) is bool:
        raise ValueError("runs_root 不能为空")
    if is_blank_path(default_calib) or type(default_calib) is bool:
        raise ValueError("default_calib 不能为空")
    if web_root is not None and (is_blank_path(web_root) or type(web_root) is bool):
        raise ValueError("web_root 不能为空")
    if type(window_size) is not tuple or len(window_size) != 2 or not all(
        type(v) is int and 640 <= v <= 8192 for v in window_size
    ):
        raise ValueError("window_size 必须是 (宽, 高) 且各在 640..8192 范围内")
    if not isinstance(backend, str) or backend.strip().lower() not in BACKEND_MODES:
        raise ValueError(f"backend 必须是 {'/'.join(BACKEND_MODES)} 之一")
    resolved_backend = backend.strip().lower()
    if resolved_backend == "fastapi" and not _is_fastapi_backend_available():
        raise _MissingFastApiBackendError(
            "已指定 --backend fastapi，但未安装 fastapi/uvicorn 可选依赖；"
            "请改用 --backend stdlib 或安装 fastapi 与 uvicorn。"
        )
    effective_window_mode = resolve_window_mode(window_mode, browser_only=browser_only)
    if effective_window_mode == "webview" and not is_webview_available():
        raise RuntimeError(
            "已指定 --window webview，但未安装 pywebview；请执行 pip install pywebview 后重试"
        )

    data_dir = (
        Path(app_data_dir).expanduser().resolve()
        if app_data_dir is not None
        else get_app_data_dir().resolve()
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "desktop.log"
    instance_path = data_dir / "instance.json"

    logger, file_handler = _create_logger(log_path)
    lock_path = data_dir / "instance.lock"
    service = None
    server = None
    server_thread: Optional[threading.Thread] = None
    bound_port: Optional[int] = None
    instance_written = False
    browser_proc: Optional[subprocess.Popen] = None
    browser_exit_code: Optional[int] = None
    fatal_error = False
    try:
        try:
            with _startup_lock(lock_path):
                existing_url = _check_existing_instance(instance_path, logger)
                if existing_url is not None:
                    logger.info("Existing CampusMotion instance alive at %s", existing_url)
                    if not no_open:
                        _open_url(
                            existing_url,
                            app_data_dir=data_dir,
                            browser_only=browser_only,
                            logger=logger,
                        )
                    return 0

                shutdown_event = threading.Event()
                service = AnalysisService(
                    runs_root=runs_root,
                    default_calib=default_calib,
                    web_root=web_root,
                    desktop_mode=True,
                    allow_shutdown=True,
                    shutdown_callback=shutdown_event.set,
                )
                if resolved_backend == "fastapi":
                    server = _bind_fastapi_uvicorn_server(service, host, port)
                else:
                    server = _bind_server_with_port_scan(service, host, port)
                bound_host, bound_port = server.server_address[:2]
                display_host = "127.0.0.1" if bound_host in ("0.0.0.0", "::", "") else bound_host
                url = f"http://{display_host}:{bound_port}/"

                server_exited = threading.Event()
                server_error: List[BaseException] = []

                def _serve_forever_guarded() -> None:
                    try:
                        server.serve_forever()
                    except BaseException as exc:  # noqa: BLE001 - 捕获后台服务线程异常以免主线程假死
                        server_error.append(exc)
                    finally:
                        server_exited.set()

                server_thread = threading.Thread(
                    target=_serve_forever_guarded,
                    name="CampusMotionDesktopHTTP",
                    daemon=True,
                )
                server_thread.start()

                ready_deadline = time.monotonic() + _DESKTOP_READY_TIMEOUT_S
                health_ok = False
                while time.monotonic() < ready_deadline:
                    if server_exited.is_set():
                        break
                    if _is_health_ok(url, timeout_s=0.3):
                        health_ok = True
                        break
                    if server_exited.wait(timeout=0.025):
                        break

                if not health_ok:
                    if server_error:
                        raise RuntimeError(
                            f"桌面 HTTP 服务启动失败: {server_error[0]}"
                        ) from server_error[0]
                    if server_exited.is_set():
                        raise RuntimeError("桌面 HTTP 服务在就绪前意外退出")
                    raise RuntimeError(
                        f"桌面 HTTP 服务在 {_DESKTOP_READY_TIMEOUT_S:.1f}s 内未就绪: {url}"
                    )

                _write_instance_file(
                    instance_path,
                    pid=os.getpid(),
                    host=display_host,
                    port=int(bound_port),
                    url=url,
                )
                instance_written = True
                logger.info("CampusMotion desktop server listening at %s", url)

            browser_launch_ts: Optional[float] = None
            if not no_open:
                if effective_window_mode == "webview":
                    # WebView2 的 GUI 循环必须占用主线程，窗口关闭即视为退出信号
                    _run_webview_window(
                        url,
                        title=window_title,
                        width=window_size[0],
                        height=window_size[1],
                        logger=logger,
                    )
                    shutdown_event.set()
                else:
                    browser_proc = _open_url(
                        url,
                        app_data_dir=data_dir,
                        browser_only=browser_only,
                        logger=logger,
                    )
                    browser_launch_ts = time.monotonic()

            profile_dir = data_dir / "browser_profile"
            detached_browser_active = False
            try:
                while not shutdown_event.is_set():
                    if browser_proc is not None and browser_proc.poll() is not None:
                        browser_exit_code = int(browser_proc.returncode)
                        if browser_exit_code != 0:
                            logger.error(
                                "Browser app process exited abnormally with return code %s (0x%x)",
                                browser_exit_code,
                                browser_exit_code & 0xFFFFFFFF,
                            )
                            break
                        profile_active = _is_chromium_profile_active(profile_dir)
                        if (
                            not profile_active
                            and browser_launch_ts is not None
                            and (time.monotonic() - browser_launch_ts) < 5.0
                            and _BROWSER_HANDOFF_GRACE_S > 0
                        ):
                            # Edge/Chrome 启动器可能先返回 0，独立子进程稍后才创建并锁住 profile lockfile。
                            handoff_deadline = time.monotonic() + _BROWSER_HANDOFF_GRACE_S
                            while not shutdown_event.is_set():
                                remaining = handoff_deadline - time.monotonic()
                                if remaining <= 0:
                                    break
                                shutdown_event.wait(timeout=min(_BROWSER_HANDOFF_POLL_S, remaining))
                                profile_active = _is_chromium_profile_active(profile_dir)
                                if profile_active:
                                    break
                        if profile_active:
                            # Windows 下 Edge/Chrome 在交接给独立浏览器进程或既有 profile 实例后，
                            # 初始 Popen 句柄会立即返回 0；只要 profile 锁仍活跃就保持后端服务存活。
                            logger.info(
                                "Browser launcher exited with return code 0; detached browser profile still active."
                            )
                            detached_browser_active = True
                            browser_proc = None
                        else:
                            logger.info(
                                "Browser app process exited with return code %s",
                                browser_exit_code,
                            )
                            break
                    elif detached_browser_active and not _is_chromium_profile_active(profile_dir):
                        logger.info("Detached browser profile closed; stopping desktop host.")
                        break
                    shutdown_event.wait(timeout=0.25)
            except KeyboardInterrupt:
                logger.info("Received KeyboardInterrupt; shutting down desktop host.")
        except Exception as exc:
            fatal_error = True
            logger.exception("Desktop host encountered fatal error: %s", exc)
            raise
        finally:
            if browser_proc is not None and browser_proc.poll() is None:
                try:
                    browser_proc.terminate()
                    browser_proc.wait(timeout=2.0)
                except Exception:
                    pass
            if service is not None:
                try:
                    service.stop_active_jobs(wait_timeout_s=2.0)
                except Exception as exc:
                    logger.warning("Error stopping active jobs: %s", exc)
            if server is not None:
                if server_thread is not None and server_thread.is_alive():
                    try:
                        server.shutdown()
                    except Exception:
                        pass
                    try:
                        server_thread.join(timeout=2.0)
                    except Exception:
                        pass
                try:
                    server.server_close()
                except Exception:
                    pass
            if instance_written and bound_port is not None:
                _cleanup_own_instance_file(
                    instance_path, pid=os.getpid(), port=int(bound_port)
                )
            if server is not None and not fatal_error and (
                browser_exit_code is None or browser_exit_code == 0
            ):
                logger.info("CampusMotion desktop host stopped cleanly.")
        if browser_exit_code is not None and browser_exit_code != 0:
            return browser_exit_code if 1 <= browser_exit_code <= 255 else 1
        return 0
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_stdio_for_windowless()
    parser = argparse.ArgumentParser(
        description="CampusMotion 独立桌面应用宿主 (Edge/Chrome App-Mode)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="HTTP 服务监听主机地址，默认 127.0.0.1",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="HTTP 服务监听端口；不指定时自动探测 8000..8020 空闲端口",
    )
    parser.add_argument(
        "--runs-root",
        type=str,
        default=str(REPO_ROOT / "runs" / "analysis"),
        help="历史运行结果根目录，默认 <repo>/runs/analysis",
    )
    parser.add_argument(
        "--default-calib",
        type=str,
        default=str(REPO_ROOT / "configs" / "calibration.yaml"),
        help="默认标定 YAML 配置路径，默认 <repo>/configs/calibration.yaml",
    )
    parser.add_argument(
        "--web-root",
        type=str,
        default=None,
        help="前端静态资源根目录，默认 analysis/web；可指向外置皮肤目录免重打包",
    )
    parser.add_argument(
        "--window",
        choices=list(WINDOW_MODES),
        default="auto",
        help="窗口实现：auto=有 pywebview 用内嵌 WebView2，否则回退浏览器 App 模式（默认）；"
        "webview=强制内嵌窗口；browser=强制浏览器 App 模式",
    )
    parser.add_argument(
        "--window-size",
        type=str,
        default="1440x920",
        help="内嵌窗口尺寸，形如 1440x920（仅 --window webview/auto 生效）",
    )
    parser.add_argument(
        "--browser-only",
        action="store_true",
        help="强制回退使用系统默认浏览器标签页打开，而不启动独立 App 窗口",
    )
    parser.add_argument(
        "--backend",
        choices=list(BACKEND_MODES),
        default="stdlib",
        help="Web 服务实现后端：stdlib（标准库，默认）或 fastapi（需可选依赖）",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="仅启动桌面模式后端服务，不自动打开浏览器窗口",
    )
    args = parser.parse_args(argv)

    if not args.host.strip():
        parser.error("--host 不能为空")
    if args.port is not None and not (0 <= args.port <= 65535):
        parser.error("--port 必须是 0..65535 范围内的整数")
    if not args.runs_root.strip():
        parser.error("--runs-root 不能为空")
    if not args.default_calib.strip():
        parser.error("--default-calib 不能为空")
    if args.web_root is not None and not args.web_root.strip():
        parser.error("--web-root 不能为空")
    window_size = (1440, 920)
    if args.window_size.strip():
        raw = args.window_size.strip().lower().replace("x", " ").replace("*", " ").replace(",", " ")
        parts = raw.split()
        try:
            parsed = (int(parts[0]), int(parts[1]))
        except (IndexError, ValueError):
            parser.error("--window-size 需形如 1440x920")
        if len(parts) != 2 or not all(640 <= v <= 8192 for v in parsed):
            parser.error("--window-size 宽高需在 640..8192 范围内")
        window_size = parsed

    try:
        return run_desktop(
            host=args.host,
            port=args.port,
            runs_root=args.runs_root,
            default_calib=args.default_calib,
            web_root=args.web_root,
            browser_only=bool(args.browser_only),
            no_open=bool(args.no_open),
            window_mode=args.window,
            window_size=window_size,
            backend=args.backend,
        )
    except _MissingFastApiBackendError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
