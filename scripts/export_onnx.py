"""把训练好的权重导出为 ONNX。

用法:
    python scripts/export_onnx.py --weights runs/train/defect/weights/best.pt
"""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    path = model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=args.opset)
    print(f"exported: {path}")


if __name__ == "__main__":
    main()
