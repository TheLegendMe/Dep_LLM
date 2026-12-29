"""静态 INT8 量化 (ONNX Runtime)。

用法:
    python scripts/quantize.py --model models/defect_fp32.onnx \
        --calib-dir data/calib --output models/defect_int8.onnx
"""
import argparse
from pathlib import Path

from edgevision.core.detector import letterbox, to_tensor

_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def make_reader(image_dir: str, input_name: str, input_size: int):
    from onnxruntime.quantization import CalibrationDataReader

    class ImageReader(CalibrationDataReader):
        def __init__(self) -> None:
            paths = sorted(
                p for p in Path(image_dir).iterdir() if p.suffix.lower() in _EXTS
            )
            if not paths:
                raise SystemExit(f"校准目录为空: {image_dir}")
            self._iter = iter(paths)

        def get_next(self):
            import cv2

            for path in self._iter:
                frame = cv2.imread(str(path))
                if frame is None:
                    continue
                canvas, _, _ = letterbox(frame, input_size)
                return {input_name: to_tensor(canvas)}
            return None

    return ImageReader()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="fp32 输入 onnx")
    parser.add_argument("--calib-dir", required=True, help="校准图片目录")
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-size", type=int, default=640)
    args = parser.parse_args()

    import onnxruntime as ort
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    reader = make_reader(args.calib_dir, input_name, args.input_size)
    quantize_static(
        args.model,
        args.output,
        reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        # 全图量化会把 YOLO11 输出头打成全 0，只量化卷积层
        op_types_to_quantize=["Conv"],
    )
    print(f"saved quantized model: {args.output}")


if __name__ == "__main__":
    main()
