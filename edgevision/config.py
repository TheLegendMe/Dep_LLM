"""YAML 配置加载：dataclass 定义 + load_config。"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    path: str = "models/defect_fp32.onnx"
    input_size: int = 640
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    class_names: list[str] = field(default_factory=list)


@dataclass
class JudgeConfig:
    ng_classes: list[int] = field(default_factory=list)
    min_area: float = 0.0
    max_defect_count: int = 0


@dataclass
class SourceConfig:
    type: str = "video"
    uri: str = "data/sample.mp4"
    fps_limit: float = 0.0


@dataclass
class PipelineConfig:
    queue_size: int = 2
    save_ng: bool = True
    output_dir: str = "outputs"


@dataclass
class StorageConfig:
    db_path: str = "outputs/records.db"


@dataclass
class WebConfig:
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    web: WebConfig = field(default_factory=WebConfig)


_SECTIONS: dict[str, type] = {
    "model": ModelConfig,
    "judge": JudgeConfig,
    "source": SourceConfig,
    "pipeline": PipelineConfig,
    "storage": StorageConfig,
    "web": WebConfig,
}


def load_config(path: str | Path) -> Config:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是映射: {path}")
    unknown = set(data) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"未知配置段: {sorted(unknown)}")
    sections = {}
    for name, cls in _SECTIONS.items():
        raw = data.get(name) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"配置段 {name} 必须是映射")
        valid = {f.name for f in fields(cls)}
        bad = set(raw) - valid
        if bad:
            raise ValueError(f"配置段 {name} 含未知配置项: {sorted(bad)}")
        sections[name] = cls(**raw)
    return Config(**sections)
