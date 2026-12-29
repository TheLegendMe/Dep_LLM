"""Qt 上位机界面 (PySide6)：实时画面 + 检测框 + OK/NG 统计面板。"""
from __future__ import annotations

import time
from collections import deque

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..config import Config
from ..core.detector import OnnxDetector
from ..core.vis import draw_detections
from ..pipeline.judge import judge
from ..pipeline.source import open_source

# 配置未提供 class_names 时的兜底(NEU-DET 6 类)
_CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]

_QSS = """
QMainWindow, QWidget { background: #1e1e24; color: #e8e8ee; font-size: 13px; }
QGroupBox { border: 1px solid #3a3a46; border-radius: 6px; margin-top: 10px; padding-top: 4px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #9a9ab0; }
QPushButton#startBtn { background: #2f6fed; border: none; border-radius: 6px;
    padding: 10px; font-size: 15px; font-weight: bold; }
QPushButton#startBtn:hover { background: #3d7bf5; }
QPushButton#startBtn[running="true"] { background: #c0392b; }
QListWidget { background: #17171c; border: none; }
QSlider::groove:horizontal { height: 4px; background: #3a3a46; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; margin: -6px 0; border-radius: 7px; background: #2f6fed; }
QCheckBox { color: #c8c8d8; }
"""


class InspectionWorker(QThread):
    """采集-推理循环：逐帧检测并通过信号把可视化结果发回主线程。"""

    frame_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, detector: OnnxDetector, cfg: Config) -> None:
        super().__init__()
        self._detector = detector
        self._cfg = cfg
        self.loop = False
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        latencies: deque[float] = deque(maxlen=1000)
        total = ok = ng = 0
        t_start = time.perf_counter()
        try:
            while not self._stop:
                source = open_source(self._cfg.source)
                try:
                    for frame in source:
                        if self._stop:
                            break
                        t0 = time.perf_counter()
                        dets = self._detector.detect(frame)
                        result = judge(dets, self._cfg.judge)
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        total += 1
                        if result.verdict == "NG":
                            ng += 1
                        else:
                            ok += 1
                        latencies.append(latency_ms)

                        drawn = draw_detections(frame, dets)
                        rgb = np.ascontiguousarray(drawn[:, :, ::-1])
                        h, w = rgb.shape[:2]
                        qimg = QImage(
                            rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888
                        ).copy()
                        elapsed = time.perf_counter() - t_start
                        lat = np.fromiter(latencies, dtype=float)
                        self.frame_ready.emit({
                            "image": qimg,
                            "verdict": result.verdict,
                            "dets": dets,
                            "index": total,
                            "latency_ms": latency_ms,
                            "stats": {
                                "total": total,
                                "ok": ok,
                                "ng": ng,
                                "yield": ok / total * 100.0,
                                "fps": total / elapsed if elapsed > 0 else 0.0,
                                "p50": float(np.percentile(lat, 50)),
                                "p99": float(np.percentile(lat, 99)),
                            },
                        })
                finally:
                    source.close()
                if not self.loop:
                    break
        except Exception as exc:  # noqa: BLE001 - 传给界面提示
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self, cfg: Config, model_dir_name: str = "") -> None:
        super().__init__()
        self._cfg = cfg
        self._class_names = cfg.model.class_names or _CLASS_NAMES
        self._last_image: QImage | None = None
        self._worker: InspectionWorker | None = None

        self.setWindowTitle("EdgeVision · 端侧工业视觉检测")
        self.resize(1180, 720)
        self.setStyleSheet(_QSS)

        detector = OnnxDetector(
            cfg.model.path, cfg.model.input_size,
            cfg.model.conf_threshold, cfg.model.iou_threshold,
        )
        detector.warmup()
        self._detector = detector

        self._build_ui(model_dir_name)

    def _build_ui(self, model_dir_name: str) -> None:
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        self.image_label = QLabel("点击「开始检测」\n加载画面中…")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet(
            "background: #111116; border-radius: 6px; color: #6a6a80; font-size: 16px;"
        )
        self.image_label.setMinimumSize(640, 480)
        layout.addWidget(self.image_label, stretch=1)

        panel = QVBoxLayout()
        panel.setSpacing(10)

        src_box = QGroupBox("数据源")
        src_layout = QGridLayout(src_box)
        src_layout.addWidget(QLabel("输入源"), 0, 0)
        src_layout.addWidget(QLabel(f"{self._cfg.source.type}: {self._cfg.source.uri}"), 0, 1)
        src_layout.addWidget(QLabel("模型"), 1, 0)
        model_name = model_dir_name or self._cfg.model.path
        src_layout.addWidget(QLabel(model_name), 1, 1)
        panel.addWidget(src_box)

        ctrl_box = QGroupBox("控制")
        ctrl_layout = QVBoxLayout(ctrl_box)

        self.start_btn = QPushButton("▶ 开始检测")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self._toggle_running)
        ctrl_layout.addWidget(self.start_btn)

        self.loop_check = QCheckBox("循环播放（演示用）")
        self.loop_check.setChecked(True)
        self.loop_check.toggled.connect(self._on_loop_toggled)
        ctrl_layout.addWidget(self.loop_check)

        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("置信度阈值"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(int(self._cfg.model.conf_threshold * 100))
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        conf_row.addWidget(self.conf_slider, stretch=1)
        self.conf_value = QLabel(f"{self._cfg.model.conf_threshold:.2f}")
        self.conf_value.setFixedWidth(36)
        conf_row.addWidget(self.conf_value)
        ctrl_layout.addLayout(conf_row)
        panel.addWidget(ctrl_box)

        verdict_box = QGroupBox("判定")
        verdict_layout = QVBoxLayout(verdict_box)
        self.verdict_label = QLabel("待机")
        self.verdict_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verdict_label.setStyleSheet(
            "background: #2a2a34; border-radius: 6px; padding: 14px;"
            "font-size: 30px; font-weight: bold; color: #9a9ab0;"
        )
        verdict_layout.addWidget(self.verdict_label)
        self.verdict_note = QLabel(" ")
        self.verdict_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verdict_note.setStyleSheet("color: #9a9ab0;")
        verdict_layout.addWidget(self.verdict_note)
        panel.addWidget(verdict_box)

        stat_box = QGroupBox("统计")
        stat_grid = QGridLayout(stat_box)
        self._stat_labels: dict[str, QLabel] = {}
        items = [
            ("total", "已检测", "0"),
            ("ok", "良品(OK)", "0"),
            ("ng", "不良(NG)", "0"),
            ("yield", "良率", "-"),
            ("fps", "帧率", "-"),
            ("p50", "延迟 P50", "-"),
            ("p99", "延迟 P99", "-"),
            ("last", "本帧延迟", "-"),
        ]
        for i, (key, title, init) in enumerate(items):
            stat_grid.addWidget(QLabel(title), i // 2, (i % 2) * 2)
            val = QLabel(init)
            val.setStyleSheet("font-weight: bold;")
            stat_grid.addWidget(val, i // 2, (i % 2) * 2 + 1)
            self._stat_labels[key] = val
        panel.addWidget(stat_box)

        det_box = QGroupBox("本帧缺陷明细")
        det_layout = QVBoxLayout(det_box)
        self.det_list = QListWidget()
        self.det_list.setMinimumHeight(110)
        det_layout.addWidget(self.det_list)
        panel.addWidget(det_box, stretch=1)

        side = QWidget()
        side.setFixedWidth(340)
        side.setLayout(panel)
        layout.addWidget(side)

        self.setCentralWidget(root)
        self.statusBar().showMessage("模型已加载，等待开始检测")

    # ---- controls ----

    def _toggle_running(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_running()
        else:
            self._start_running()

    def _start_running(self) -> None:
        self._worker = InspectionWorker(self._detector, self._cfg)
        self._worker.loop = self.loop_check.isChecked()
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()
        self.start_btn.setText("■ 停止检测")
        self.start_btn.setProperty("running", "true")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self.statusBar().showMessage("检测中…")

    def _stop_running(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(3000)

    def _on_worker_finished(self) -> None:
        self.start_btn.setText("▶ 开始检测")
        self.start_btn.setProperty("running", "false")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self.statusBar().showMessage("已停止")

    def _on_failed(self, msg: str) -> None:
        self.statusBar().showMessage(f"错误: {msg}")

    def _on_conf_changed(self, value: int) -> None:
        self._detector.conf_threshold = value / 100.0
        self.conf_value.setText(f"{value / 100.0:.2f}")

    def _on_loop_toggled(self, checked: bool) -> None:
        if self._worker is not None:
            self._worker.loop = checked

    # ---- frame display ----

    def _on_frame(self, payload: dict) -> None:
        qimg: QImage = payload["image"]
        self._last_image = qimg
        self._apply_pixmap()

        verdict = payload["verdict"]
        if verdict == "NG":
            self.verdict_label.setText("NG")
            self.verdict_label.setStyleSheet(
                "background: #b03434; border-radius: 6px; padding: 14px;"
                "font-size: 30px; font-weight: bold; color: white;"
            )
            self.verdict_note.setText(f"检出 {len(payload['dets'])} 处缺陷")
        else:
            self.verdict_label.setText("OK")
            self.verdict_label.setStyleSheet(
                "background: #1f7a3d; border-radius: 6px; padding: 14px;"
                "font-size: 30px; font-weight: bold; color: white;"
            )
            self.verdict_note.setText("无缺陷")

        self.det_list.clear()
        for d in payload["dets"]:
            name = (
                self._class_names[d.class_id]
                if d.class_id < len(self._class_names) else f"#{d.class_id}"
            )
            self.det_list.addItem(f"{name}  score {d.score:.2f}  面积 {d.area:.0f}px²")

        stats = payload["stats"]
        self._stat_labels["total"].setText(str(stats["total"]))
        self._stat_labels["ok"].setText(str(stats["ok"]))
        self._stat_labels["ng"].setText(str(stats["ng"]))
        self._stat_labels["yield"].setText(f"{stats['yield']:.1f}%")
        self._stat_labels["fps"].setText(f"{stats['fps']:.1f}")
        self._stat_labels["p50"].setText(f"{stats['p50']:.1f} ms")
        self._stat_labels["p99"].setText(f"{stats['p99']:.1f} ms")
        self._stat_labels["last"].setText(f"{payload['latency_ms']:.1f} ms")
        self.statusBar().showMessage(
            f"第 {payload['index']} 帧  推理 {payload['latency_ms']:.1f} ms  "
            f"目标 {self._cfg.model.path}"
        )

    def _apply_pixmap(self) -> None:
        if self._last_image is None:
            return
        pix = QPixmap.fromImage(self._last_image)
        scaled = pix.scaled(
            self.image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._apply_pixmap()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._stop_running()
        super().closeEvent(event)


def run_gui(cfg: Config) -> int:
    app = QApplication([])
    window = MainWindow(cfg)
    window.show()
    return app.exec()
