"""帧输入源：视频 / RTSP / 相机 / 图片目录。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from ..config import SourceConfig


class FrameSource(ABC):
    def __init__(self) -> None:
        self.frames_read = 0

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """读取一帧 BGR 图像；读完或失败返回 None。"""

    def close(self) -> None:
        pass

    def __iter__(self):
        while True:
            frame = self.read()
            if frame is None:
                return
            yield frame


class VideoSource(FrameSource):
    """本地视频文件或 RTSP 流。"""

    def __init__(self, uri: str) -> None:
        super().__init__()
        import cv2

        self._cap = cv2.VideoCapture(uri)

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok:
            return None
        self.frames_read += 1
        return frame

    def close(self) -> None:
        self._cap.release()


class CameraSource(FrameSource):
    def __init__(self, index: int = 0) -> None:
        super().__init__()
        import cv2

        self._cap = cv2.VideoCapture(index)

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok:
            return None
        self.frames_read += 1
        return frame

    def close(self) -> None:
        self._cap.release()


class DirSource(FrameSource):
    """按文件名顺序遍历目录中的图片（损坏文件自动跳过）。"""

    _EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, directory: str) -> None:
        super().__init__()
        self._paths = sorted(
            p for p in Path(directory).iterdir() if p.suffix.lower() in self._EXTS
        )
        self._idx = 0

    def read(self) -> np.ndarray | None:
        import cv2

        while self._idx < len(self._paths):
            path = self._paths[self._idx]
            self._idx += 1
            frame = cv2.imread(str(path))
            if frame is not None:
                self.frames_read += 1
                return frame
        return None


def open_source(cfg: SourceConfig) -> FrameSource:
    kind = cfg.type.lower()
    if kind in ("video", "rtsp"):
        return VideoSource(cfg.uri)
    if kind == "camera":
        return CameraSource(int(cfg.uri))
    if kind == "dir":
        return DirSource(cfg.uri)
    raise ValueError(f"未知输入源类型: {cfg.type}")
