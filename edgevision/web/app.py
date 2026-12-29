"""FastAPI 良率看板。"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from ..config import Config
from ..storage.db import RecordStore

_INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>EdgeVision 看板</title>
<style>
body{font-family:system-ui,sans-serif;margin:24px}
.cards{display:flex;gap:12px;margin-bottom:16px;flex-wrap:wrap}
.card{background:#f4f4f5;border-radius:8px;padding:12px 16px;min-width:110px}
.card b{display:block;font-size:22px}
table{border-collapse:collapse;width:100%}
td,th{padding:6px 8px;border-bottom:1px solid #ddd;text-align:left;font-size:13px}
</style></head>
<body><h2>EdgeVision 良率看板</h2>
<div class="cards" id="cards"></div>
<table><thead><tr><th>ID</th><th>时间(UTC)</th><th>判定</th><th>延迟(ms)</th><th>缺陷数</th><th>图片</th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
async function refresh(){
  const s = await (await fetch('/api/summary')).json();
  document.getElementById('cards').innerHTML =
    `<div class="card"><b>${s.total}</b>检测总数</div>` +
    `<div class="card"><b>${s.ok}</b>OK</div>` +
    `<div class="card"><b>${s.ng}</b>NG</div>` +
    `<div class="card"><b>${(s.yield_rate*100).toFixed(1)}%</b>良率</div>` +
    `<div class="card"><b>${s.avg_latency_ms.toFixed(1)}</b>平均延迟 ms</div>`;
  const rows = await (await fetch('/api/records?limit=30')).json();
  document.getElementById('rows').innerHTML = rows.map(r =>
    `<tr><td>${r.id}</td><td>${r.ts}</td><td>${r.verdict}</td>` +
    `<td>${r.latency_ms.toFixed(1)}</td><td>${r.defects}</td><td>` +
    (r.image_path ? `<a href="/api/ng-image?name=${r.image_path}" target="_blank">查看</a>` : '') +
    `</td></tr>`).join('');
}
refresh(); setInterval(refresh, 2000);
</script></body></html>"""


def create_app(config: Config) -> FastAPI:
    app = FastAPI(title="EdgeVision Dashboard")
    store = RecordStore(config.storage.db_path)
    output_dir = Path(config.pipeline.output_dir).resolve()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    @app.get("/api/summary")
    def summary() -> dict:
        return store.summary()

    @app.get("/api/records")
    def records(limit: int = 50) -> list[dict]:
        return store.recent(limit)

    @app.get("/api/ng-image")
    def ng_image(name: str) -> FileResponse:
        path = (output_dir / name).resolve()
        if not path.is_relative_to(output_dir) or not path.is_file():
            raise HTTPException(status_code=404, detail="image not found")
        return FileResponse(path)

    return app
