import numpy as np

from edgevision.config import JudgeConfig
from edgevision.core.detector import BaseDetector, Detection
from edgevision.pipeline.runner import InspectionPipeline
from edgevision.pipeline.source import FrameSource


class FakeSource(FrameSource):
    """交替产出暗帧(10)与亮帧(200)，各 n/2 帧。"""

    def __init__(self, n: int):
        super().__init__()
        self._values = [10 if i % 2 == 0 else 200 for i in range(n)]
        self._idx = 0
        self.closed = False

    def read(self):
        if self._idx >= len(self._values):
            return None
        value = self._values[self._idx]
        self._idx += 1
        self.frames_read += 1
        return np.full((16, 16, 3), value, dtype=np.uint8)

    def close(self):
        self.closed = True


class FakeDetector(BaseDetector):
    """暗帧输出一个缺陷，亮帧无缺陷。"""

    def detect(self, frame):
        if frame.mean() < 128:
            return [Detection(0, 0, 10, 10, 0.9, 0)]
        return []


def test_pipeline_counts_and_callback():
    source = FakeSource(10)
    results = []
    pipe = InspectionPipeline(
        source, FakeDetector(), JudgeConfig(),
        on_result=lambda r, f: results.append(r), queue_size=4,
    )
    stats = pipe.run()
    # 队列满时丢最旧帧，因此只断言守恒关系与判定正确性
    assert stats.frames_read == 10
    assert stats.frames_inferred >= 1
    assert stats.frames_inferred + stats.frames_dropped == 10
    assert stats.ok_count + stats.ng_count == stats.frames_inferred
    assert len(results) == stats.frames_inferred
    assert len(stats.latencies_ms) == stats.frames_inferred
    assert all((r.verdict == "NG") == (r.index % 2 == 0) for r in results)
    assert stats.elapsed_s > 0
    assert stats.fps > 0
    assert source.closed


def test_pipeline_max_frames():
    pipe = InspectionPipeline(FakeSource(10), FakeDetector(), JudgeConfig(), queue_size=2)
    stats = pipe.run(max_frames=3)
    assert stats.frames_read == 3
    assert stats.frames_inferred + stats.frames_dropped == 3
    assert stats.frames_inferred >= 1
