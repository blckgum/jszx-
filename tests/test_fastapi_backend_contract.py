# -*- coding: utf-8 -*-
"""FastAPI 后端的真实契约测试（不经桩实现）。

这里刻意使用 FastAPI 自带的 TestClient，而不是仓库里那套 `_FakeFastAPI` 桩：
`analysis/service.py` 启用了 `from __future__ import annotations`，路由注解是惰性字符串，
一旦 FastAPI 无法从函数 `__globals__` 解析 `Request` / `WebSocket`，它会把它们当成查询参数，
表现为「POST /api/jobs 一律 422」「WebSocket 端点连不上」——桩测试完全发现不了这类问题。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis.service import AnalysisService, create_fastapi_app

# 用 find_spec 探测而不真正 import，避免污染 `fastapi` 懒加载断言
# （tests/test_service_and_gui_calib.py 会断言 sys.modules 里没有 fastapi）。
_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


def tearDownModule():  # noqa: N802 - unittest 约定的模块级钩子
    """测试结束后清掉本模块引入的 fastapi/uvicorn，保证后续用例的懒加载断言成立。"""
    for name in [
        mod for mod in list(sys.modules)
        if mod in {"fastapi", "uvicorn"} or mod.startswith(("fastapi.", "uvicorn."))
    ]:
        sys.modules.pop(name, None)


@unittest.skipUnless(_HAS_FASTAPI, "未安装 FastAPI 可选依赖")
class TestFastapiBackendContract(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        web = self.root / "web"
        (web / "next").mkdir(parents=True)
        (web / "index.html").write_text("<html>ok</html>", encoding="utf-8")
        (web / "next" / "monitor.js").write_text("export const x = 1;", encoding="utf-8")
        self.svc = AnalysisService(self.root / "runs", web_root=web)
        self.app = create_fastapi_app(self.svc)
        from fastapi.testclient import TestClient

        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self._tmp.cleanup()

    def test_post_job_reads_request_body(self):
        """注解解析失效时这里会变成 422，而不是业务校验的 400。"""
        resp = self.client.post("/api/jobs", json={"source": "missing.mp4", "unknown_key": 1})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("不支持的作业参数", resp.text)

        bad = self.client.post("/api/jobs", json={"nope": 1})
        self.assertEqual(bad.status_code, 400)
        self.assertIn("source", bad.text)

    def test_metrics_and_job_lookup(self):
        metrics = self.client.get("/api/metrics")
        self.assertEqual(metrics.status_code, 200)
        payload = metrics.json()
        self.assertIn("jobs", payload)
        self.assertIn("count", payload)
        self.assertEqual(self.client.get("/api/jobs/does-not-exist").status_code, 404)

    def test_island_assets_and_tracks_route(self):
        js = self.client.get("/next/monitor.js")
        self.assertEqual(js.status_code, 200)
        self.assertEqual(js.headers["content-type"], "application/javascript; charset=utf-8")
        self.assertEqual(self.client.get("/next/missing.js").status_code, 404)
        self.assertEqual(self.client.get("/api/jobs/nope/tracks").status_code, 404)

    def test_runs_charts_listing_and_no_store_header(self):
        runs_dir = self.root / "runs" / "run-fa-charts"
        (runs_dir / "charts").mkdir(parents=True)
        (runs_dir / "summary.json").write_text('{"frames_processed": 1}', encoding="utf-8")
        (runs_dir / "charts" / "fig01.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        resp = self.client.get("/api/runs/run-fa-charts/charts")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("cache-control"), "no-store")
        data = resp.json()
        self.assertEqual(len(data["charts"]), 1)
        self.assertEqual(data["charts"][0]["name"], "fig01.png")

    def test_frames_websocket_rejects_unknown_job(self):
        from starlette.websockets import WebSocketDisconnect

        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/jobs/nope/frames"):
                pass


if __name__ == "__main__":
    unittest.main()
