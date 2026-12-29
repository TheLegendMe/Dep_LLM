"""命令行入口: edgevision detect | benchmark | serve。"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .config import load_config

DEFAULT_CONFIG = "configs/default.yaml"


def _cmd_detect(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from .core.detector import OnnxDetector
    from .core.vis import draw_detections
    from .pipeline.runner import InspectionPipeline
    from .pipeline.source import open_source
    from .storage.db import RecordStore
    from .storage.images import save_frame

    detector = OnnxDetector(
        cfg.model.path, cfg.model.input_size,
        cfg.model.conf_threshold, cfg.model.iou_threshold,
    )
    detector.warmup()
    store = RecordStore(cfg.storage.db_path)

    def on_result(result, frame) -> None:
        image_name = None
        if result.verdict == "NG" and cfg.pipeline.save_ng:
            drawn = draw_detections(frame, result.defects)
            image_name = f"ng_{result.index:06d}.jpg"
            save_frame(drawn, cfg.pipeline.output_dir, image_name)
        store.add(result.verdict, result.latency_ms, len(result.defects), image_name)

    pipeline = InspectionPipeline(
        source=open_source(cfg.source),
        detector=detector,
        judge_cfg=cfg.judge,
        on_result=on_result,
        queue_size=cfg.pipeline.queue_size,
        fps_limit=cfg.source.fps_limit,
    )
    stats = pipeline.run(max_frames=args.max_frames)
    store.close()

    print(f"frames: read={stats.frames_read} inferred={stats.frames_inferred} "
          f"dropped={stats.frames_dropped}")
    print(f"verdict: OK={stats.ok_count} NG={stats.ng_count} "
          f"yield={stats.yield_rate * 100:.1f}%")
    print(f"speed: fps={stats.fps:.1f} p50={stats.p50_ms:.1f}ms p99={stats.p99_ms:.1f}ms")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from .core.detector import OnnxDetector

    detector = OnnxDetector(
        cfg.model.path, cfg.model.input_size,
        cfg.model.conf_threshold, cfg.model.iou_threshold,
    )
    frame = np.random.randint(
        0, 255, (cfg.model.input_size, cfg.model.input_size, 3), dtype=np.uint8
    )
    for _ in range(3):
        detector.warmup()
    latencies = []
    for _ in range(args.frames):
        t0 = time.perf_counter()
        detector.detect(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    lat = np.array(latencies)
    size_mb = Path(cfg.model.path).stat().st_size / 2**20
    print(f"model: {cfg.model.path} ({size_mb:.1f} MB)")
    print(f"frames: {args.frames} fps: {1000.0 / lat.mean():.1f} "
          f"mean: {lat.mean():.1f}ms p50: {np.percentile(lat, 50):.1f}ms "
          f"p99: {np.percentile(lat, 99):.1f}ms")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    import uvicorn

    from .web.app import create_app

    uvicorn.run(create_app(cfg), host=cfg.web.host, port=cfg.web.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="edgevision", description="端侧工业视觉缺陷检测")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="配置文件路径")
    sub = parser.add_subparsers(dest="command", required=True)

    p_detect = sub.add_parser("detect", help="对配置的输入源执行检测")
    p_detect.add_argument("--max-frames", type=int, default=0)
    p_detect.set_defaults(func=_cmd_detect)

    p_bench = sub.add_parser("benchmark", help="测量单帧推理延迟")
    p_bench.add_argument("--frames", type=int, default=50)
    p_bench.set_defaults(func=_cmd_benchmark)

    p_serve = sub.add_parser("serve", help="启动 Web 看板")
    p_serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
