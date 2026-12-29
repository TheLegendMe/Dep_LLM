from edgevision.storage.db import RecordStore


def test_record_store(tmp_path):
    store = RecordStore(str(tmp_path / "sub" / "records.db"))
    store.add("OK", 10.0)
    store.add("NG", 12.5, defects=2, image_path="ng_000001.jpg")

    s = store.summary()
    assert s["total"] == 2
    assert s["ok"] == 1
    assert s["ng"] == 1
    assert abs(s["yield_rate"] - 0.5) < 1e-9
    assert abs(s["avg_latency_ms"] - 11.25) < 1e-6

    recent = store.recent(10)
    assert recent[0]["verdict"] == "NG"  # 最新的在前
    assert recent[0]["image_path"] == "ng_000001.jpg"
    assert recent[0]["defects"] == 2
    store.close()


def test_empty_summary(tmp_path):
    store = RecordStore(str(tmp_path / "records.db"))
    s = store.summary()
    assert s["total"] == 0
    assert s["yield_rate"] == 0.0
    assert s["avg_latency_ms"] == 0.0
    store.close()
