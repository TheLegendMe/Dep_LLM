"""多模型延迟对比（输出 markdown 表格，可直接贴进 README）。

用法:
    python scripts/benchmark.py --models models/defect_fp32.onnx models/defect_int8.onnx
"""
import argparse
import time
from pathlib import Path

import numpy as np

from edgevision.core.detector import OnnxDetector


def bench(model_path: str, input_size: int, frames: int) -> dict:
    detector = OnnxDetector(model_path, input_size)
    for _ in range(3):
        detector.warmup()
    frame = np.random.randint(0, 255, (input_size, input_size, 3), dtype=np.uint8)
    latencies = []
    for _ in range(frames):
        t0 = time.perf_counter()
        detector.detect(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    lat = np.array(latencies)
    return {
        "model": Path(model_path).name,
        "size_mb": Path(model_path).stat().st_size / 2**20,
        "mean": lat.mean(),
        "p50": np.percentile(lat, 50),
        "p99": np.percentile(lat, 99),
        "fps": 1000.0 / lat.mean(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--input-size", type=int, default=640)
    args = parser.parse_args()

    rows = [bench(m, args.input_size, args.frames) for m in args.models]
    print("| model | size(MB) | mean(ms) | p50(ms) | p99(ms) | FPS |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['size_mb']:.1f} | {r['mean']:.1f} "
              f"| {r['p50']:.1f} | {r['p99']:.1f} | {r['fps']:.1f} |")


if __name__ == "__main__":
    main()
