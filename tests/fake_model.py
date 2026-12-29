"""构造 YOLOv8 输出格式 [1, 4+nc, N] 的假 ONNX 模型，用于测试解码链路。"""
import numpy as np

NC = 3
NUM_BOXES = 100

# (cx, cy, w, h, class_id, score)，模型输入坐标系 (640x640)
BOXES = [
    (320.0, 320.0, 100.0, 80.0, 0, 0.90),
    (325.0, 323.0, 100.0, 80.0, 0, 0.80),  # 与上框高度重叠 → 被 NMS 抑制
    (100.0, 100.0, 60.0, 60.0, 1, 0.40),
    (320.0, 320.0, 100.0, 80.0, 0, 0.10),  # 低于置信度阈值 → 被过滤
]


def build_fake_yolo_onnx(path: str, input_size: int = 640) -> str:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    out = np.zeros((1, 4 + NC, NUM_BOXES), dtype=np.float32)
    for i, (cx, cy, w, h, cid, score) in enumerate(BOXES):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + cid, i] = score

    const_node = helper.make_node(
        "Constant", inputs=[], outputs=["output0"],
        value=numpy_helper.from_array(out, name="fake_out"),
    )
    graph = helper.make_graph(
        [const_node],
        "fake_yolo",
        [helper.make_tensor_value_info(
            "images", TensorProto.FLOAT, [1, 3, input_size, input_size])],
        [helper.make_tensor_value_info(
            "output0", TensorProto.FLOAT, [1, 4 + NC, NUM_BOXES])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path
