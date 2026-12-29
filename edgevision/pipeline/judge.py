"""OK/NG 判定规则。"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import JudgeConfig
from ..core.detector import Detection


@dataclass
class JudgeResult:
    verdict: str  # "OK" | "NG"
    defects: list[Detection] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def judge(detections: list[Detection], cfg: JudgeConfig) -> JudgeResult:
    defects = [d for d in detections if d.area >= cfg.min_area]
    if cfg.ng_classes:
        defects = [d for d in defects if d.class_id in cfg.ng_classes]
    if len(defects) > cfg.max_defect_count:
        reason = f"缺陷数 {len(defects)} 超过允许上限 {cfg.max_defect_count}"
        return JudgeResult(verdict="NG", defects=defects, reasons=[reason])
    return JudgeResult(verdict="OK", defects=defects)
