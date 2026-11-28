"""设计评审用的孤岛桩服务器（不是产品代码）。

作用：在没有真实推理任务的情况下，把构建产物 ``analysis/web/next/monitor.*``
挂起来，用一张真实摄像头帧做 MJPEG 底层、用合成的轨迹快照驱动表格，
从而在设计阶段直接看到"真跑起来"的样子。

用法：
    python docs/design/island-preview/server.py --port 8899
    浏览器打开 http://127.0.0.1:8899/island.html
"""

from __future__ import annotations

import argparse
import io
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
NEXT = ROOT / "analysis" / "web" / "next"
FRAME = ROOT / "docs" / "design" / "screens" / "frame-night.png"

START_TS = time.time()


def _track(track_id, kind, x, y, speed, risk, length=4.4, width=1.8, heading=90.0):
    return {
        "trackId": track_id,
        "kind": kind,
        "category": kind,
        "x": x,
        "y": y,
        "vx": 0.0,
        "vy": 0.0,
        "headingDeg": heading,
        "lengthM": length,
        "widthM": width,
        "speedKmh": speed,
        "riskLevel": risk,
        "inParkingZone": False,
    }


def snapshot() -> dict:
    elapsed = time.time() - START_TS
    wobble = math.sin(elapsed * 1.7) * 0.6
    frame_index = 1284 + int(elapsed * 25)
    vehicles = [
        _track(21, "car", 3.4, 0.9, 22.4 + wobble, 3, length=4.6, width=1.8),
    ]
    vrus = [
        _track(88, "pedestrian", 6.55, 1.35, 1.4, 3, length=0.5, width=0.5),
        _track(91, "pedestrian", 6.95, 2.10, 1.2, 2, length=0.5, width=0.5),
        _track(92, "pedestrian", 5.10, -2.80, 1.1, 0, length=0.5, width=0.5),
        _track(93, "pedestrian", 8.60, 3.20, 1.3, 0, length=0.5, width=0.5),
        _track(94, "pedestrian", -3.20, 2.60, 1.0, 0, length=0.5, width=0.5),
        _track(95, "pedestrian", -1.10, -2.20, 1.2, 0, length=0.5, width=0.5),
        _track(96, "pedestrian", 10.40, -1.10, 0.9, 0, length=0.5, width=0.5),
        _track(97, "pedestrian", 2.10, 3.60, 1.1, 0, length=0.5, width=0.5),
        _track(98, "pedestrian", -5.60, 0.40, 1.0, 0, length=0.5, width=0.5),
        _track(99, "pedestrian", 12.20, 2.40, 1.2, 0, length=0.5, width=0.5),
        _track(100, "pedestrian", 0.60, -1.90, 1.1, 0, length=0.5, width=0.5),
    ]
    return {
        "job_id": "demo",
        "status": "running",
        "frame_seq": frame_index,
        "frames_processed": frame_index,
        "latest_timestamp_s": round(elapsed, 3),
        "frame_index": frame_index,
        "risk_level": 3,
        "max_speed_kmh": round(22.4 + wobble, 1),
        "min_ttc_s": 1.2,
        "vehicles": vehicles,
        "vrus": vrus,
        "conflicts": [
            {
                "vehTrackId": 21,
                "pedTrackId": 88,
                "riskLevel": 3,
                "ttcSeconds": 1.2,
                "petSeconds": 0.34,
                "minDistanceM": 1.4,
                "conflictGroundXY": [6.6, 0.6],
            }
        ],
    }


def frame_jpeg(scale_shift: bool) -> bytes:
    image = Image.open(FRAME).convert("RGB")
    if scale_shift:
        width, height = image.size
        image = image.crop((0, 0, width - 6, height - 4)).resize((width, height))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82)
    return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 静默
        return

    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/api/jobs/demo/tracks":
            self._send(200, json.dumps(snapshot()).encode("utf-8"), "application/json")
            return
        if path == "/api/jobs/demo/mjpeg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                alternate = False
                while True:
                    payload = frame_jpeg(alternate)
                    alternate = not alternate
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(payload)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError):
                return
            return
        if path in ("/", "/island.html"):
            html = (NEXT / "monitor.html").read_text(encoding="utf-8")
            html = html.replace('data-host="127.0.0.1:8000"', 'data-host="127.0.0.1:8899"')
            html = html.replace('<div id="monitor-react-root"', '<div id="monitor-react-root" data-job-id="demo"')
            html = html.replace("<body", '<body style="margin:0;background:#0b0c0d"')
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path in ("/monitor.js", "/monitor.css"):
            file = NEXT / path.lstrip("/")
            ctype = "text/javascript; charset=utf-8" if path.endswith(".js") else "text/css; charset=utf-8"
            self._send(200, file.read_bytes(), ctype)
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8899)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"island preview: http://127.0.0.1:{args.port}/island.html")
    server.serve_forever()


if __name__ == "__main__":
    main()
