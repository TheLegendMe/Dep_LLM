"""NG 帧图片落盘。"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_frame(frame: np.ndarray, out_dir: str, name: str) -> str:
    import cv2

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    cv2.imwrite(str(path), frame)
    return str(path)
