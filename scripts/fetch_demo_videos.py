# -*- coding: utf-8 -*-
"""
演示视频获取脚本 (fetch demo traffic videos)
=============================================================================
仓库里不含视频（`data/` 在 .gitignore 中），首次使用按下法拉取少量样本即可跑通全链路::

    python scripts/fetch_demo_videos.py --list
    python scripts/fetch_demo_videos.py                     # 全部（约 110 MB）
    python scripts/fetch_demo_videos.py --only mot17-04-gt  # 单条
    python scripts/fetch_demo_videos.py --dest D:/videos --proxy http://127.0.0.1:7897

许可说明（务必保留出处）：
  MOT17 系列为 CC BY-NC-SA 3.0，仅限非商业研究用途，转载需同许可并注明来源
  （https://motchallenge.net/data/MOT17/）。
  vehicles.mp4 来自 Roboflow supervision 示例集，未明示再分发许可，仅建议本地内部演示。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler, urlopen


@dataclass(frozen=True)
class DemoVideo:
    key: str
    filename: str
    url: str
    size_bytes: int
    license: str
    note: str


VIDEOS: Dict[str, DemoVideo] = {
    "mot17-04": DemoVideo(
        key="mot17-04",
        filename="MOT17-04-SDP-raw.mp4",
        url="https://motchallenge.net/sequenceVideos/MOT17-04-SDP-raw.mp4",
        size_bytes=14745062,
        license="CC BY-NC-SA 3.0",
        note="夜间步行街，960x540/30fps/1050 帧，固定高位机位，仅行人",
    ),
    "mot17-08": DemoVideo(
        key="mot17-08",
        filename="MOT17-08-SDP-raw.mp4",
        url="https://motchallenge.net/sequenceVideos/MOT17-08-SDP-raw.mp4",
        size_bytes=29906623,
        license="CC BY-NC-SA 3.0",
        note="白天拥挤步行街，625 帧，固定机位，仅行人",
    ),
    "mot17-04-gt": DemoVideo(
        key="mot17-04-gt",
        filename="MOT17-04-gt.mp4",
        url="https://motchallenge.net/sequenceVideos/MOT17-04-gt.mp4",
        size_bytes=28523274,
        license="CC BY-NC-SA 3.0",
        note="MOT17-04 带人工标注示意，可当跟踪结果对照",
    ),
    "vehicles": DemoVideo(
        key="vehicles",
        filename="vehicles.mp4",
        url="https://media.roboflow.com/supervision/video-examples/vehicles.mp4",
        size_bytes=35345757,
        license="示例素材，再分发许可未明示",
        note="固定高位道路，车流密集，用于验证车辆测速分支",
    ),
}


def _human(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024.0
    return f"{size:.1f} GB"


def _opener(proxy: Optional[str]):
    if proxy:
        return build_opener(ProxyHandler({"http": proxy, "https": proxy}))
    return build_opener()


def download(video: DemoVideo, dest_dir: Path, proxy: Optional[str], *, retries: int = 3) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / video.filename
    if target.is_file() and target.stat().st_size == video.size_bytes:
        print(f"[skip] {video.filename} 已存在且大小匹配")
        return target

    opener = _opener(proxy)
    tmp = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = Request(video.url, headers={"User-Agent": "CampusMotion-demo-fetch/1.0"})
            started = time.time()
            with opener.open(request, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or video.size_bytes)
                done = 0
                last_pct = -1
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        pct = int(done * 100 / total) if total else 0
                        if pct != last_pct and pct % 5 == 0:
                            last_pct = pct
                            speed = done / max(time.time() - started, 1e-6) / 1024 / 1024
                            print(f"\r       {pct:3d}%  {_human(done)} / {_human(total)}  {speed:.1f} MB/s", end="")
                print()
                tmp.replace(target)
            if target.stat().st_size != video.size_bytes:
                print(f"[warn] 大小与预期不符: {target.stat().st_size} != {video.size_bytes}")
            return target
        except (HTTPError, URLError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            print(f"[retry {attempt}/{retries}] {video.filename}: {exc}")
            if attempt == retries:
                raise
            time.sleep(2 * attempt)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return target


def _probe(path: Path) -> str:
    """尝试用 OpenCV 打开，确认是真能解码的视频（可选依赖，缺失则跳过）。"""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return "未安装 opencv，跳过解码校验"
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return "打开失败"
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if count <= 0 or w <= 0 or h <= 0:
        return "读不到有效帧"
    return f"{w}x{h} @ {fps:.1f} fps, {count} 帧"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="下载 CampusMotion 演示视频样本")
    parser.add_argument("--dest", default="data/demo_videos", help="保存目录，默认 data/demo_videos")
    parser.add_argument("--only", nargs="*", choices=sorted(VIDEOS), help="只下载指定条目")
    parser.add_argument("--list", action="store_true", help="仅列出可选条目")
    parser.add_argument(
        "--proxy",
        default=os.environ.get("CM_PROXY", ""),
        help="HTTP 代理，例如 http://127.0.0.1:7897；默认读环境变量 CM_PROXY",
    )
    args = parser.parse_args(argv)

    if args.list:
        total = 0
        for video in VIDEOS.values():
            total += video.size_bytes
            print(f"{video.key:14s} {_human(video.size_bytes):>10s}  {video.license}")
            print(f"{'':14s} {video.note}")
            print(f"{'':14s} {video.url}")
        print(f"\n合计约 {_human(total)}；下载后目录需保持在 data/demo_videos 供 UI 一键示范使用")
        return 0

    keys = args.only or sorted(VIDEOS)
    dest_dir = Path(args.dest).expanduser().resolve()
    proxy = args.proxy.strip() or None
    if proxy:
        print(f"[info] 使用代理 {proxy}")

    succeeded = 0
    failed = 0
    for key in keys:
        video = VIDEOS[key]
        print(f"[get ] {video.filename} ({_human(video.size_bytes)}, {video.license})")
        try:
            path = download(video, dest_dir, proxy)
        except Exception as exc:  # 网络断开时给出可复制的替代命令
            failed += 1
            print(f"[fail] {video.filename}: {exc}")
            print(f"       可手动下载: curl -L -o \"{dest_dir / video.filename}\" \"{video.url}\"")
            continue
        succeeded += 1
        print(f"[ok  ] {path}  -> {_probe(path)}")

    if succeeded == 0 and failed > 0:
        print(f"\n[fail] 全部 {failed} 个演示视频下载失败，请检查网络或 --proxy 设置。")
        return 1

    print(f"\n完成（成功 {succeeded}，失败 {failed}）。示例命令: python -m analysis --source \"{dest_dir / VIDEOS[keys[0]].filename}\" --demo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
