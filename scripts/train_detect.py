"""训练缺陷检测模型 (ultralytics YOLO)。

用法:
    python scripts/train_detect.py --data data/neu_det/data.yaml --epochs 100
"""
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="数据集 yaml 路径")
    parser.add_argument("--model", default="yolo11n.pt", help="基础权重")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="'0' 用 GPU，'cpu' 强制 CPU；默认自动")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(Path("runs/train").resolve()),
        name="defect",
    )
    if args.device:
        kwargs["device"] = args.device
    model.train(**kwargs)


if __name__ == "__main__":
    main()
