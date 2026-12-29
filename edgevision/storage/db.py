"""SQLite 检测记录存储。"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


class RecordStore:
    def __init__(self, db_path: str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    defects INTEGER NOT NULL DEFAULT 0,
                    image_path TEXT
                )"""
            )
            self._conn.commit()

    def add(
        self,
        verdict: str,
        latency_ms: float,
        defects: int = 0,
        image_path: str | None = None,
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO records (ts, verdict, latency_ms, defects, image_path)"
                " VALUES (?,?,?,?,?)",
                (ts, verdict, latency_ms, defects, image_path),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def summary(self) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS total,"
                " SUM(verdict='OK') AS ok,"
                " SUM(verdict='NG') AS ng,"
                " AVG(latency_ms) AS avg_latency"
                " FROM records"
            ).fetchone()
        total = row["total"] or 0
        ok = row["ok"] or 0
        return {
            "total": total,
            "ok": ok,
            "ng": row["ng"] or 0,
            "yield_rate": ok / total if total else 0.0,
            "avg_latency_ms": row["avg_latency"] or 0.0,
        }

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM records ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self._conn.close()
