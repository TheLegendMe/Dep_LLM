"""命令行入口: edgevision detect | benchmark | serve | gui。"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from .config import load_config

DEFAULT_CONFIG = "configs/default.yaml"


def _setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("edgevision")


def _cmd_detect(args: argparse.Namespace) -> int:
    log = _setup_logging()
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
    names = cfg.model.class_names
    t_start = time.perf_counter()

    def describe(defects) -> str:
        return "; ".join(
            f"{names[d.class_id] if d.class_id < len(names) else f'#{d.class_id}'}"
            f" {d.score:.2f} {d.area:.0f}px2"
            for d in defects
        ) or "-"

    def on_result(result, frame) -> None:
        timings = getattr(detector, "last_timings", None) or {}
        log.info(
            "frame %06d %s defects=%d [%s] pre=%.1fms infer=%.1fms post=%.1fms "
            "total=%.1fms t+%.2fs",
            result.index, result.verdict, len(result.defects),
            describe(result.defects),
            timings.get("pre_ms", 0.0), timings.get("infer_ms", 0.0),
            timings.get("post_ms", 0.0), result.latency_ms,
            time.perf_counter() - t_start,
        )
        image_name = None
        if result.verdict == "NG" and cfg.pipeline.save_ng:
            drawn = draw_detections(frame, result.defects)
            image_name = f"ng_{result.index:06d}.jpg"
            save_frame(drawn, cfg.pipeline.output_dir, image_name)
        store.add(result.verdict, result.latency_ms, len(result.defects), image_name)

    log.info("start: model=%s input=%d conf=%.2f iou=%.2f source=%s:%s queue=%d",
             cfg.model.path, cfg.model.input_size, cfg.model.conf_threshold,
             cfg.model.iou_threshold, cfg.source.type, cfg.source.uri,
             cfg.pipeline.queue_size)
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

    log.info("done: read=%d inferred=%d dropped=%d OK=%d NG=%d yield=%.1f%% "
             "fps=%.1f p50=%.1fms p99=%.1fms elapsed=%.2fs",
             stats.frames_read, stats.frames_inferred, stats.frames_dropped,
             stats.ok_count, stats.ng_count, stats.yield_rate * 100,
             stats.fps, stats.p50_ms, stats.p99_ms, stats.elapsed_s)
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


def _cmd_gui(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from .gui.app import run_gui

    return run_gui(cfg)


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

    p_gui = sub.add_parser("gui", help="启动 Qt 上位机界面")
    p_gui.set_defaults(func=_cmd_gui)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
