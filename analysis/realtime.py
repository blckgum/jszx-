"""低延迟实时链路原语：单槽最新优先缓冲 + 异步帧发布线程。

设计约束（与 ``analysis.pipeline`` 的实时主循环配套）：

1. **只保留最新一份**。实时画面没人需要第 N-1 帧，槽位满时直接覆盖并计数，
   绝不能退化成无界队列——一旦积压，延迟只会越跑越大。
2. **分析线程永不阻塞在发布上**。渲染、JPEG 编码、WebSocket 推送都是毫秒级
   但不确定的操作，放到独立线程执行，主循环只做 O(1) 覆盖写入。
3. **可观测**。覆盖计数、消费耗时、停止请求都暴露出来，便于 ``/api/metrics``
   判断"是发布端拖慢了，还是推理端本身慢"。

本模块不依赖 OpenCV / PyTorch，可在纯标准库环境下单测。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Optional, Tuple


def _is_finite_real(value: Any) -> bool:
    """判断是否为有限实数（排除 bool/NaN/Inf），与 pipeline 内同名校验保持一致。"""
    return (
        type(value) is not bool
        and isinstance(value, (int, float))
        and value == value
        and value not in (float("inf"), float("-inf"))
    )


class LatestSlot:
    """线程安全的单槽缓冲：写入覆盖旧值，读取取走最新值。"""

    def __init__(self, name: str = "latest") -> None:
        self.name = str(name)
        self._cond = threading.Condition()
        self._item: Any = None
        self._seq: int = 0
        self._closed: bool = False
        self.replaced: int = 0

    def put(self, item: Any) -> int:
        """覆盖写入并返回新的序号；槽内已有未消费项时计入 ``replaced``。"""
        with self._cond:
            if self._closed:
                raise RuntimeError(f"槽位 {self.name} 已关闭")
            if self._item is not None:
                self.replaced += 1
            self._item = item
            self._seq += 1
            seq = self._seq
            self._cond.notify_all()
            return seq

    def get(self, timeout_s: float = 0.1) -> Tuple[int, Any]:
        """取走最新项；超时或已关闭时返回 ``(0, None)``。

        ``item is None`` 被用作"空"的哨兵，因此调用方不应写入 ``None``。
        """
        if not _is_finite_real(timeout_s) or float(timeout_s) <= 0.0:
            raise ValueError("timeout_s 必须为有限正数")
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            while self._item is None and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return 0, None
                self._cond.wait(timeout=remaining)
            if self._item is None:
                return 0, None
            item = self._item
            seq = self._seq
            self._item = None
            return seq, item

    def close(self) -> None:
        """幂等关闭：唤醒所有等待者并拒绝后续写入。"""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        return self._closed

    def pending(self) -> bool:
        with self._cond:
            return self._item is not None


class FramePublisher:
    """异步帧发布线程：消费"最新帧"槽位，调用 ``callback(frame_idx, ts, frame)``。

    ``callback`` 返回 ``False`` 表示请求上游停止（与 ``process_video`` 原有的
    ``frame_callback`` 契约一致）。回调抛出的异常会被记录到 :attr:`error`，
    并停止发布线程，由主循环在收尾时重新抛出，避免异常被吞掉。
    """

    def __init__(
        self,
        callback: Callable[[int, float, Optional[Any]], object],
        *,
        name: str = "FramePublisher",
        stats_window: int = 300,
    ) -> None:
        if not callable(callback):
            raise ValueError("callback 必须是可调用对象")
        if type(stats_window) is not int or stats_window <= 0:
            raise ValueError("stats_window 必须是正整数")
        self._callback = callback
        self.name = str(name)
        self._slot: LatestSlot = LatestSlot(name=f"{name}.slot")
        self._stop_requested = threading.Event()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.sent: int = 0
        self._consume_ms: deque[float] = deque(maxlen=stats_window)
        self.error: Optional[BaseException] = None

    # -- 生命周期 ---------------------------------------------------------
    def start(self) -> "FramePublisher":
        if self._thread is not None:
            raise RuntimeError("FramePublisher 已启动")
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                seq, item = self._slot.get(timeout_s=0.1)
                if item is None:
                    continue
                started = time.perf_counter()
                try:
                    keep_going = self._callback(*item)
                except BaseException as exc:  # 记录后交给主循环重抛，绝不静默吞掉
                    self.error = exc
                    self._stop_requested.set()
                    return
                self._consume_ms.append((time.perf_counter() - started) * 1000.0)
                self.sent += 1
                if keep_going is False:
                    self._stop_requested.set()
                    return
        finally:
            self._slot.close()

    def submit(self, frame_idx: int, timestamp_s: float, render_frame: Optional[Any]) -> bool:
        """投递一帧（覆盖旧帧）；返回 False 表示发布线程已停止，主循环应退出。"""
        if self._stop_event.is_set():
            return False
        if self.error is not None:
            return False
        try:
            self._slot.put((frame_idx, timestamp_s, render_frame))
        except RuntimeError:
            return False
        return True

    def close(self, timeout_s: float = 5.0) -> None:
        """等待槽位排空后停止线程；超时则强制停止，返回时线程必然已结束。"""
        if self._thread is None:
            self._slot.close()
            return
        # 先让线程把最后一帧发完，避免实时流结束时丢掉收尾帧。
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while self._slot.pending() and time.monotonic() < deadline:
            if self._stop_requested.is_set() or not self._thread.is_alive():
                break
            self._stop_event.wait(0.001)
        self._stop_event.wait(0.001)
        self._stop_event.set()
        self._thread.join(timeout=max(0.0, float(timeout_s)))
        self._slot.close()

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested.is_set()

    @property
    def dropped(self) -> int:
        """因消费慢而被覆盖掉的帧数。"""
        return self._slot.replaced

    def stats(self) -> dict:
        samples = list(self._consume_ms)
        if not samples:
            return {
                "sent": self.sent,
                "dropped": self.dropped,
                "consume_ms_p50": 0.0,
                "consume_ms_p95": 0.0,
            }
        ordered = sorted(samples)
        return {
            "sent": self.sent,
            "dropped": self.dropped,
            "consume_ms_p50": round(_percentile(ordered, 50.0), 2),
            "consume_ms_p95": round(_percentile(ordered, 95.0), 2),
        }


def _percentile(sorted_values: list, percent: float) -> float:
    """线性插值分位数；``sorted_values`` 必须已升序且非空。"""
    if not sorted_values:
        return 0.0
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    rank = (percent / 100.0) * (n - 1)
    low = int(rank)
    high = min(low + 1, n - 1)
    frac = rank - low
    return float(sorted_values[low]) + (float(sorted_values[high]) - float(sorted_values[low])) * frac
