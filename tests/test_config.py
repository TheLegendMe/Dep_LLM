from pathlib import Path

import pytest

from edgevision.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_default_config():
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg.model.input_size == 640
    assert cfg.source.type == "video"
    assert cfg.pipeline.save_ng is True
    assert cfg.judge.max_defect_count == 0


def test_unknown_section_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("nope: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("model:\n  foo: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)
