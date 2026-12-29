import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from edgevision.config import Config
from edgevision.storage.db import RecordStore
from edgevision.web.app import create_app


def test_dashboard_api(tmp_path):
    cfg = Config()
    cfg.storage.db_path = str(tmp_path / "records.db")
    cfg.pipeline.output_dir = str(tmp_path / "out")
    client = TestClient(create_app(cfg))

    r = client.get("/api/summary")
    assert r.status_code == 200
    assert r.json()["total"] == 0

    store = RecordStore(cfg.storage.db_path)
    store.add("OK", 10.0)
    store.add("NG", 12.0, defects=1, image_path="ng_000000.jpg")
    store.close()

    assert client.get("/api/summary").json()["ng"] == 1
    records = client.get("/api/records").json()
    assert records[0]["verdict"] == "NG"
    assert client.get("/").status_code == 200

    # 路径穿越防护与不存在的文件
    assert client.get("/api/ng-image", params={"name": "../secret"}).status_code == 404
    assert client.get("/api/ng-image", params={"name": "ng_000000.jpg"}).status_code == 404
