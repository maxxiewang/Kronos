"""LLM records are separate from the Kronos database."""
import json
import os
from pathlib import Path
import sqlite3
import time

DB = Path(os.getenv("LLM_DB", Path(__file__).resolve().parents[1] / "outputs/llm/btc_1h_4h.sqlite3"))


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def open_store(path=DB):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS markets(
          slug TEXT PRIMARY KEY, period TEXT, start INTEGER, end INTEGER,
          market TEXT, prompt TEXT, version TEXT, winner TEXT);
        CREATE TABLE IF NOT EXISTS predictions(
          slug TEXT, model TEXT, status TEXT, decision TEXT, confidence INTEGER,
          reason TEXT, received REAL, latency REAL, quote TEXT, response TEXT,
          PRIMARY KEY(slug,model));
        CREATE TABLE IF NOT EXISTS heartbeat(id INTEGER PRIMARY KEY, updated INTEGER, phase TEXT);
    """)
    return db


def dashboard(path=DB):
    if not path.exists():
        return dict(phase="尚未启动", stats=[], recent=[])
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        beat = db.execute("SELECT * FROM heartbeat").fetchone()
        stats = db.execute("""
            SELECT model,period,version,count(*) total,
              sum(status='ok' AND decision='SKIP') skips,
              sum(status NOT IN ('ok','pending')) errors,
              sum(status='ok' AND decision IN ('UP','DOWN') AND winner IS NOT NULL) settled,
              sum(CASE WHEN status='ok' AND decision=winner THEN 1 ELSE 0 END) hits
            FROM predictions JOIN markets USING(slug)
            GROUP BY model,period,version ORDER BY period,model,version""").fetchall()
        recent = db.execute("""
            SELECT start,period,model,status,decision,confidence,reason,latency,winner,
                   json_extract(quote,'$.ask') ask
            FROM predictions JOIN markets USING(slug)
            ORDER BY start DESC,period,model LIMIT 80""").fetchall()
        phase = beat["phase"] if beat else "等待心跳"
        if beat and time.time()-beat["updated"] > 180:
            phase = "心跳超时"
        return dict(phase=phase, stats=stats, recent=recent)
    finally:
        db.close()
