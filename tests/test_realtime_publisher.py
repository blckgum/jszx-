"""P1 实时通道测试：单槽覆盖、发布线程、作业帧阻塞等待与 WS 路由注册。

实时链路的核心约束是"任何环节慢都不允许积压"：主循环只往单槽投最新帧，
渲染/编码/推送在独立线程消费，消费者慢时旧帧被直接覆盖而不是排队。
"""

from __future__ import annotations

import threading
import time
import unittest

from analysis.realtime import FramePublisher, LatestSlot
from analysis.service import AnalysisService, _ServiceJob


class TestLatestSlot(unittest.TestCase):
    def test_put_keeps_only_newest_and_counts_replacement(self):
        slot = LatestSlot()
        self.assertEqual(slot.put("a"), 1)
        self.assertEqual(slot.put("b"), 2)
        got = slot.get(timeout_s=0.1)
        self.assertEqual(got, (2, "b"))
        # 覆盖计数只统计"尚未被消费就被新帧顶掉"的写，未消费残留由读取侧计数。
        self.assertEqual(slot.replaced, 1)
        self.assertEqual(slot.replaced, 1)

    def test_get_times_out_when_empty(self):
        slot = LatestSlot()
        t0 = time.perf_counter()
        self.assertEqual(slot.get(timeout_s=0.05), (0, None))
        self.assertLess(time.perf_counter() - t0, 1.0)

    def test_close_wakes_waiter(self):
        slot = LatestSlot()
        result = {}

        def _waiter():
            result["got"] = slot.get(timeout_s=5.0)

        thread = threading.Thread(target=_waiter)
        thread.start()
        time.sleep(0.05)
        slot.close()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(result["got"][1])


class TestFramePublisher(unittest.TestCase):
    def test_publishes_latest_frames_in_order(self):
        seen = []
        pub = FramePublisher(lambda idx, ts, frame: seen.append(frame)).start()
        try:
            for i in range(20):
                pub.submit(i, float(i), f"f{i}")
            pub.close(timeout_s=2.0)
        finally:
            pub.close(timeout_s=2.0)
        self.assertTrue(seen)
        self.assertEqual(seen[-1], "f19")
        # 消费者只可能跳过旧帧，但顺序必须严格单调（不会乱序渲染）。
        self.assertEqual(seen, sorted(seen, key=lambda s: int(s[1:])))

    def test_callback_false_requests_stop(self):
        pub = FramePublisher(lambda idx, ts, frame: False).start()
        try:
            pub.submit(0, 0.0, "f0")
            deadline = time.perf_counter() + 2.0
            while pub.submit(1, 1.0, "f1") and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertFalse(pub.submit(2, 2.0, "f2"))
        finally:
            pub.close(timeout_s=1.0)

    def test_callback_exception_is_recorded_not_swallowed(self):
        def _boom(idx, ts, frame):
            raise RuntimeError("encode failed")

        pub = FramePublisher(_boom).start()
        try:
            pub.submit(0, 0.0, "f0")
            deadline = time.perf_counter() + 2.0
            while pub.error is None and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertIsInstance(pub.error, RuntimeError)
            self.assertFalse(pub.submit(1, 1.0, "f1"))
        finally:
            pub.close(timeout_s=1.0)

    def test_stats_expose_drop_and_latency(self):
        gate = threading.Event()
        seen = []

        def _slow(idx, ts, frame):
            gate.wait(timeout=2.0)
            seen.append(frame)

        pub = FramePublisher(_slow).start()
        try:
            for i in range(5):
                pub.submit(i, float(i), f"f{i}")
            time.sleep(0.05)
            gate.set()
            pub.close(timeout_s=2.0)
        finally:
            pub.close(timeout_s=1.0)
        stats = pub.stats()
        self.assertEqual(stats["sent"], len(seen))
        self.assertGreaterEqual(stats["dropped"], 1)
        self.assertIn("consume_ms_p95", stats)


class TestWaitLatestFrame(unittest.TestCase):
    def _service_with_job(self, job_id="job-1"):
        svc = AnalysisService()
        job = _ServiceJob(job_id=job_id, source="0", output_dir="out")
        with svc._lock:
            svc._jobs[job_id] = job
        return svc, job

    def test_returns_newer_frame_and_reports_metadata(self):
        svc, job = self._service_with_job()
        with job.cond:
            job.status = "running"
            job.latest_jpeg = b"\xff\xd8jpeg"
            job.frame_seq = 7
            job.frames_processed = 42
            job.latest_timestamp_s = 1.25
        payload = svc.wait_latest_frame("job-1", after_seq=6, timeout_s=0.5)
        self.assertEqual(payload["seq"], 7)
        self.assertEqual(payload["jpeg"], b"\xff\xd8jpeg")
        self.assertEqual(payload["frame_index"], 42)
        self.assertEqual(payload["timestamp_s"], 1.25)

    def test_returns_none_when_finished_without_new_frame(self):
        svc, job = self._service_with_job("job-2")
        with job.cond:
            job.status = "completed"
            job.latest_jpeg = b"x"
            job.frame_seq = 3
        self.assertIsNone(svc.wait_latest_frame("job-2", after_seq=3, timeout_s=0.2))

    def test_unknown_job_raises(self):
        svc = AnalysisService()
        with self.assertRaises(KeyError):
            svc.wait_latest_frame("missing", after_seq=0, timeout_s=0.1)

    def test_include_timeout_distinguishes_active_wait_from_terminal_finish(self):
        svc, job = self._service_with_job("job-timeout")
        with job.cond:
            job.status = "queued"
        timed_out = svc.wait_latest_frame(
            "job-timeout", after_seq=0, timeout_s=0.03, include_timeout=True
        )
        self.assertIsNotNone(timed_out)
        self.assertTrue(timed_out["timed_out"])
        self.assertIsNone(timed_out["jpeg"])
        self.assertEqual(timed_out["status"], "queued")

        with job.cond:
            job.status = "running"
        timed_out_run = svc.wait_latest_frame(
            "job-timeout", after_seq=0, timeout_s=0.03, include_timeout=True
        )
        self.assertIsNotNone(timed_out_run)
        self.assertTrue(timed_out_run["timed_out"])
        self.assertEqual(timed_out_run["status"], "running")

        with job.cond:
            job.status = "completed"
        self.assertIsNone(
            svc.wait_latest_frame(
                "job-timeout", after_seq=0, timeout_s=0.03, include_timeout=True
            )
        )

    def test_invalid_arguments_rejected(self):
        svc, _ = self._service_with_job("job-3")
        with self.assertRaises(ValueError):
            svc.wait_latest_frame("job-3", after_seq=-1)
        with self.assertRaises(ValueError):
            svc.wait_latest_frame("job-3", timeout_s=0)


class TestPipelineLivePublishPath(unittest.TestCase):
    """实时源必须走独立发布线程，并且默认不建渲染视频写入器。"""

    def test_live_source_uses_async_publisher_and_skips_writer(self):
        import cv2
        import tempfile
        from pathlib import Path
        from unittest import mock

        from analysis.calibration import RoadCalibrator
        from analysis.pipeline import ConflictPerceptionPipeline

        calib = RoadCalibrator(
            [(10.0, 10.0), (60.0, 10.0), (60.0, 60.0), (10.0, 60.0)], 4.0, 4.0
        )
        frame_bytes = 64 * 64 * 3
        frames = [bytes(frame_bytes)] * 6
        fake_cap = mock.Mock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 25.0,
            cv2.CAP_PROP_FRAME_WIDTH: 64.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
        }.get(prop, 0.0)

        state = {"i": 0}

        def _read():
            idx = state["i"]
            state["i"] += 1
            if idx >= len(frames):
                return (False, None)
            import numpy as np

            return (True, np.zeros((64, 64, 3), dtype=np.uint8))

        fake_cap.read.side_effect = _read
        published = []

        with tempfile.TemporaryDirectory() as d:
            with mock.patch("analysis.pipeline.cv2.VideoCapture", return_value=fake_cap):
                with mock.patch("analysis.pipeline.TrackingSession"):
                    with mock.patch("analysis.pipeline.cv2.VideoWriter") as m_writer:
                        summary = ConflictPerceptionPipeline(calibrator=calib).process_video(
                            "rtsp://127.0.0.1:8554/cam",
                            Path(d) / "out",
                            frame_callback=lambda idx, ts, fr: published.append(idx) or True,
                            max_frames=4,
                        )
                        self.assertFalse(m_writer.called)

        self.assertIsNone(summary["annotated_output"])
        self.assertIs(summary["video_recorded"], False)
        self.assertIs(summary["publish_async"], True)
        self.assertEqual(summary["frames_processed"], 4)
        self.assertTrue(published)


class _StubWebSocket:
    """只实现端点实际用到的最小 WebSocket 协议，避免引入服务器依赖。"""

    def __init__(self, stop_after: int = 2):
        self.sent = []
        self.accepted = False
        self.closed = None
        self.stop_after = stop_after

    async def accept(self):
        self.accepted = True

    async def close(self, code: int = 1000):
        self.closed = code

    async def send_bytes(self, payload: bytes):
        self.sent.append(payload)
        if len(self.sent) >= self.stop_after:
            from starlette.websockets import WebSocketDisconnect

            raise WebSocketDisconnect(code=1000)


class TestFramesWebSocketRoute(unittest.TestCase):
    """fastapi 是可选依赖：本类导入后必须把新模块从 sys.modules 清掉，
    否则会污染同进程内"fastapi 懒加载"的断言（该断言要求默认入口不导入 fastapi）。"""

    def setUp(self):
        import sys

        self._modules_before = set(sys.modules)

    def tearDown(self):
        import sys

        for name in list(sys.modules):
            if name not in self._modules_before:
                del sys.modules[name]

    def test_route_registered_on_fastapi_backend(self):
        try:
            import fastapi  # noqa: F401
        except Exception:  # pragma: no cover - 可选依赖缺席时跳过
            self.skipTest("fastapi 未安装")
        from analysis.service import create_fastapi_app

        app = create_fastapi_app(AnalysisService())
        paths = {getattr(route, "path", None) for route in app.routes}
        self.assertIn("/ws/jobs/{job_id}/frames", paths)

    def test_handler_streams_latest_frames_as_binary(self):
        try:
            import fastapi  # noqa: F401
            from analysis.service import create_fastapi_app
        except Exception:  # pragma: no cover
            self.skipTest("fastapi 未安装")
        import asyncio

        svc = AnalysisService()
        job = _ServiceJob(job_id="ws-job", source="0", output_dir="out")
        with svc._lock:
            svc._jobs["ws-job"] = job
        app = create_fastapi_app(svc)
        endpoint = None
        for route in app.routes:
            if getattr(route, "path", None) == "/ws/jobs/{job_id}/frames":
                endpoint = route.endpoint
        self.assertIsNotNone(endpoint)

        def _feed():
            for i in range(2):
                time.sleep(0.03)
                with job.cond:
                    job.status = "running"
                    job.latest_jpeg = b"JPEG-%d" % i
                    job.frame_seq = i + 1
                    job.frames_processed = i + 1
                    job.cond.notify_all()

        publisher = threading.Thread(target=_feed, daemon=True)
        publisher.start()
        stub = _StubWebSocket(stop_after=2)
        asyncio.run(endpoint(stub, "ws-job"))
        publisher.join(timeout=2.0)

        self.assertTrue(stub.accepted)
        self.assertEqual(stub.sent, [b"JPEG-0", b"JPEG-1"])
        # 客户端主动断开时端点应静默返回（不再补发 close），也不把断开当成异常抛出。
        self.assertIsNone(stub.closed)

    def test_ws_frames_survives_timeout_while_queued_or_running_without_fastapi_pkg(self):
        import asyncio
        import sys
        import types
        from unittest import mock
        from analysis.service import create_fastapi_app

        registered = []

        class _FakeFastAPI:
            def __init__(self, **_kwargs):
                pass

            def _reg(self, method: str, path: str):
                def _dec(fn):
                    registered.append((method, path, fn))
                    return fn
                return _dec

            get = lambda self, p: self._reg("GET", p)
            post = lambda self, p: self._reg("POST", p)
            delete = lambda self, p: self._reg("DELETE", p)
            websocket = lambda self, p: self._reg("WS", p)

        class _FakeDisconnect(Exception):
            pass

        fake_fastapi = types.ModuleType("fastapi")
        fake_fastapi.FastAPI = _FakeFastAPI
        fake_fastapi.HTTPException = RuntimeError
        fake_fastapi.Request = object
        fake_fastapi.WebSocket = object
        fake_fastapi.WebSocketDisconnect = _FakeDisconnect
        fake_responses = types.ModuleType("fastapi.responses")
        fake_responses.Response = dict
        fake_responses.StreamingResponse = lambda content, **kw: {"content": content, **kw}

        svc = AnalysisService()
        job = _ServiceJob(job_id="ws-wait-job", source="0", output_dir="out")
        with svc._lock:
            svc._jobs["ws-wait-job"] = job

        with mock.patch.dict(
            sys.modules,
            {"fastapi": fake_fastapi, "fastapi.responses": fake_responses},
        ):
            create_fastapi_app(svc)

        ws_ep = next(fn for m, p, fn in registered if m == "WS" and p == "/ws/jobs/{job_id}/frames")

        class _StubWS:
            def __init__(self):
                self.accepted = False
                self.sent = []
                self.closed = False

            async def accept(self):
                self.accepted = True

            async def close(self, code: int = 1000):
                self.closed = True

            async def send_bytes(self, payload: bytes):
                self.sent.append(payload)

        calls = {"n": 0}
        orig_wait = svc.wait_latest_frame

        def _fast_wait(jid, *, after_seq=0, timeout_s=1.0, include_timeout=False):
            calls["n"] += 1
            if calls["n"] == 1:
                # 模拟 queued/running 期间多次 1s 超时
                return orig_wait(jid, after_seq=after_seq, timeout_s=0.02, include_timeout=include_timeout)
            if calls["n"] == 2:
                with job.cond:
                    job.status = "running"
                    job.latest_jpeg = b"FRAME-1"
                    job.frame_seq = 1
                    job.frames_processed = 1
                return orig_wait(jid, after_seq=after_seq, timeout_s=0.05, include_timeout=include_timeout)
            with job.cond:
                job.status = "completed"
            return orig_wait(jid, after_seq=after_seq, timeout_s=0.02, include_timeout=include_timeout)

        stub = _StubWS()
        with mock.patch.object(svc, "wait_latest_frame", side_effect=_fast_wait):
            asyncio.run(ws_ep(stub, "ws-wait-job"))

        self.assertTrue(stub.accepted)
        self.assertEqual(stub.sent, [b"FRAME-1"])
        self.assertTrue(stub.closed)
        self.assertGreaterEqual(calls["n"], 3)


if __name__ == "__main__":
    unittest.main()
