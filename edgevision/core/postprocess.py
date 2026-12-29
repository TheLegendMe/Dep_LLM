"""后处理：纯 numpy 实现的 NMS。"""
from __future__ import annotations

import numpy as np


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """贪心 NMS。boxes: (N,4) xyxy；返回保留的下标(按分数降序)。"""
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return np.array(keep, dtype=np.int64)


def batched_nms(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """按类别独立做 NMS（不同类别互不抑制）。返回保留下标(按分数降序)。"""
    keep = []
    for cid in np.unique(class_ids):
        idx = np.where(class_ids == cid)[0]
        sub_keep = nms(boxes[idx], scores[idx], iou_threshold)
        keep.extend(idx[sub_keep].tolist())
    if not keep:
        return np.empty(0, dtype=np.int64)
    keep_arr = np.array(keep, dtype=np.int64)
    return keep_arr[np.argsort(scores[keep_arr])[::-1]]
