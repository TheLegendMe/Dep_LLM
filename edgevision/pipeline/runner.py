"""异步检测流水线：采集线程 + 推理线程，队列满时丢弃最旧帧。"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..config import JudgeConfig
from ..core.detector import BaseDetector, Detection
from .judge import judge
from .source import FrameSource


@dataclass
class FrameResult:
    index: int
    verdict: str
    defects: list[Detection]
    latency_ms: float


@dataclass
class PipelineStats:
    frames_read: int = 0
    frames_inferred: int = 0
    frames_dropped: int = 0
    ok_count: int = 0
    ng_count: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def fps(self) -> float:
        return self.frames_inferred / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def yield_rate(self) -> float:
        total = self.ok_count + self.ng_count
        return self.ok_count / total if total else 0.0

    def percentile(self, q: float) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        idx = min(len(ordered) - 1, int(round(q / 100.0 * (len(ordered) - 1))))
        return ordered[idx]

    @property
    def p50_ms(self) -> float:
        return self.percentile(50)

    @property
    def p99_ms(self) -> float:
        return self.percentile(99)


def _put_latest(q: queue.Queue, item) -> int:
    """非阻塞放入；队列满则丢弃最旧元素。返回被丢弃的元素数。"""
    dropped = 0
    while True:
        try:
            q.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                q.get_nowait()
                dropped += 1
            except queue.Empty:
                pass


class InspectionPipeline:
    def __init__(
        self,
        source: FrameSource,
        detector: BaseDetector,
        judge_cfg: JudgeConfig,
        on_result: Callable[[FrameResult, np.ndarray], None] | None = None,
        queue_size: int = 2,
        fps_limit: float = 0.0,
    ) -> None:
        self.source = source
        self.detector = detector
        self.judge_cfg = judge_cfg
        self.on_result = on_result
        self.queue_size = max(1, queue_size)
        self.fps_limit = fps_limit

    def run(self, max_frames: int = 0) -> PipelineStats:
        stats = PipelineStats()
        q: queue.Queue = queue.Queue(maxsize=self.queue_size)
        sentinel = object()
        errors: list[BaseException] = []
        dropped = 0

        def produce() -> None:
            nonlocal dropped
            index = 0
            interval = 1.0 / self.fps_limit if self.fps_limit > 0 else 0.0
            next_t = time.perf_counter()
            try:
                while True:
                    if max_frames and index >= max_frames:
                        break
                    frame = self.source.read()
                    if frame is None:
                        break
                    dropped += _put_latest(q, (index, frame))
                    index += 1
                    if interval:
                        next_t += interval
                        delay = next_t - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
            except BaseException as exc:  # 透传给主线程
                errors.append(exc)
            finally:
                dropped += _put_latest(q, sentinel)

        reader = threading.Thread(target=produce, name="ev-producer", daemon=True)
        t_start = time.perf_counter()
        reader.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                index, frame = item
                t0 = time.perf_counter()
                detections = self.detector.detect(frame)
                verdict = judge(detections, self.judge_cfg)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                result = FrameResult(
                    index=index,
                    verdict=verdict.verdict,
                    defects=verdict.defects,
                    latency_ms=latency_ms,
                )
                stats.frames_inferred += 1
                stats.latencies_ms.append(latency_ms)
                if result.verdict == "NG":
                    stats.ng_count += 1
                else:
                    stats.ok_count += 1
                if self.on_result is not None:
                    self.on_result(result, frame)
        finally:
            reader.join(timeout=5.0)
            stats.elapsed_s = time.perf_counter() - t_start
            stats.frames_read = self.source.frames_read
            stats.frames_dropped = dropped
            self.source.close()
        if errors:
            raise errors[0]
        return stats
