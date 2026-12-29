"""检测器抽象与 ONNX Runtime 实现（YOLOv8 风格输出 [1, 4+nc, N]）。"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .postprocess import batched_nms


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """frame: BGR HWC uint8，返回原图坐标系下的检测结果。"""

    def warmup(self) -> None:
        pass


def letterbox(frame: np.ndarray, input_size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """等比缩放并居中 pad 到 input_size×input_size(填充 114)。

    返回 (BGR 画布, 缩放比, (pad_x, pad_y))。
    """
    import cv2

    h, w = frame.shape[:2]
    scale = min(input_size / h, input_size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (input_size - nw) // 2, (input_size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, (pad_x, pad_y)


def to_tensor(canvas: np.ndarray) -> np.ndarray:
    """BGR HWC uint8 画布 → RGB NCHW float32 [0,1]。"""
    rgb = canvas[:, :, ::-1]
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor)


class OnnxDetector(BaseDetector):
    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.last_timings: dict[str, float] = {}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        canvas, scale, (pad_x, pad_y) = letterbox(frame, self.input_size)
        tensor = to_tensor(canvas)
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input_name: tensor})[0]
        t2 = time.perf_counter()

        preds = np.squeeze(out, 0).T  # (N, 4+nc)
        scores_all = preds[:, 4:]
        class_ids = scores_all.argmax(axis=1)
        scores = scores_all[np.arange(len(preds)), class_ids]
        mask = scores >= self.conf_threshold
        dets: list[Detection] = []
        if mask.any():
            boxes = preds[mask, :4]
            scores = scores[mask]
            class_ids = class_ids[mask]
            cx, cy, bw, bh = boxes.T
            x1 = (cx - bw / 2 - pad_x) / scale
            y1 = (cy - bh / 2 - pad_y) / scale
            x2 = (cx + bw / 2 - pad_x) / scale
            y2 = (cy + bh / 2 - pad_y) / scale
            xyxy = np.stack([x1, y1, x2, y2], axis=1)
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)

            keep = batched_nms(xyxy, scores, class_ids, self.iou_threshold)
            dets = [
                Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), int(c))
                for b, s, c in zip(xyxy[keep], scores[keep], class_ids[keep])
            ]
        self.last_timings = {
            "pre_ms": (t1 - t0) * 1000.0,
            "infer_ms": (t2 - t1) * 1000.0,
            "post_ms": (time.perf_counter() - t2) * 1000.0,
        }
        return dets

    def warmup(self) -> None:
        self.detect(np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8))
