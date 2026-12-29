import numpy as np

from edgevision.core.postprocess import batched_nms, nms


def test_nms_suppresses_overlap():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [500, 500, 600, 600]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, 0.45)
    assert keep.tolist() == [0, 2]


def test_nms_keeps_low_overlap():
    # iou = 40*100 / (2*100*100 - 40*100) = 4000/16000 = 0.25 < 0.45
    boxes = np.array([[0, 0, 100, 100], [60, 0, 160, 100]], dtype=np.float32)
    keep = nms(boxes, np.array([0.9, 0.8], dtype=np.float32), 0.45)
    assert keep.tolist() == [0, 1]


def test_batched_nms_per_class():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    keep = batched_nms(boxes, scores, np.array([0, 1]), 0.45)
    assert sorted(keep.tolist()) == [0, 1]


def test_nms_empty():
    keep = nms(np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32), 0.5)
    assert len(keep) == 0
