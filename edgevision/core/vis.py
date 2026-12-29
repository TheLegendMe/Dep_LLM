"""检测结果可视化。"""
from __future__ import annotations

import numpy as np

from .detector import Detection

_COLORS = [(0, 0, 255), (0, 200, 0), (255, 120, 0), (0, 200, 255), (200, 0, 200)]


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    import cv2

    canvas = frame.copy()
    for d in detections:
        color = _COLORS[d.class_id % len(_COLORS)]
        cv2.rectangle(canvas, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
        label = f"#{d.class_id} {d.score:.2f}"
        cv2.putText(
            canvas, label, (int(d.x1), max(0, int(d.y1) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )
    return canvas
