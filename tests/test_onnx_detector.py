import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from edgevision.core.detector import OnnxDetector
from fake_model import build_fake_yolo_onnx


def test_onnx_detector_decodes_and_nms(tmp_path):
    model_path = str(tmp_path / "fake.onnx")
    build_fake_yolo_onnx(model_path)
    det = OnnxDetector(model_path, input_size=640, conf_threshold=0.25, iou_threshold=0.45)
    dets = det.detect(np.zeros((640, 640, 3), dtype=np.uint8))

    assert len(dets) == 2  # 重叠框被 NMS 抑制，低分框被过滤
    by_class = {d.class_id: d for d in dets}
    d0 = by_class[0]
    assert abs(d0.x1 - 270.0) < 1e-3 and abs(d0.y1 - 280.0) < 1e-3
    assert abs(d0.x2 - 370.0) < 1e-3 and abs(d0.y2 - 360.0) < 1e-3
    assert d0.score == pytest.approx(0.9, abs=1e-4)
    d1 = by_class[1]
    assert abs(d1.x1 - 70.0) < 1e-3 and abs(d1.y1 - 70.0) < 1e-3
    assert d1.score == pytest.approx(0.4, abs=1e-4)


def test_onnx_detector_letterbox_padding(tmp_path):
    model_path = str(tmp_path / "fake.onnx")
    build_fake_yolo_onnx(model_path)
    det = OnnxDetector(model_path, input_size=640)
    # 640x480 → scale=1, pad_y=80
    dets = det.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    d0 = {d.class_id: d for d in dets}[0]
    assert abs(d0.x1 - 270.0) < 1e-3
    assert abs(d0.y1 - 200.0) < 1e-3  # 280 - 80
    assert abs(d0.y2 - 280.0) < 1e-3  # 360 - 80
