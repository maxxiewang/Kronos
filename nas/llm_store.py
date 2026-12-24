"""LLM records are separate from the Kronos database."""
import json
import os
from pathlib import Path
import sqlite3
import time

from nas.llm_limits import OPEN_WINDOW_SECONDS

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
          reason TEXT, received REAL, latency REAL, quote TEXT, response TEXT, bias TEXT,
          PRIMARY KEY(slug,model));
        CREATE TABLE IF NOT EXISTS heartbeat(id INTEGER PRIMARY KEY, updated INTEGER, phase TEXT);
    """)
    if not has_bias(db):
        with db:
            db.execute("ALTER TABLE predictions ADD COLUMN bias TEXT")
    return db


def has_bias(db):
    return any(row["name"] == "bias" for row in db.execute("PRAGMA table_info(predictions)"))


METRICS = """
    count(*) total,
    count(CASE WHEN status='ok' THEN 1 END) valid,
    count(CASE WHEN status='ok' AND decision='UP' THEN 1 END) ups,
    count(CASE WHEN status='ok' AND decision='DOWN' THEN 1 END) downs,
    count(CASE WHEN status='ok' AND decision='SKIP' THEN 1 END) skips,
    count(CASE WHEN status NOT IN ('ok','pending') THEN 1 END) errors,
    count(CASE WHEN status='ok' AND winner IS NOT NULL AND decision IN ('UP','DOWN') THEN 1 END) settled,
    count(CASE WHEN status='ok' AND decision=winner THEN 1 END) hits,
    count(CASE WHEN status='ok' AND winner IS NOT NULL AND bias IS NOT NULL THEN 1 END) bias_n,
    count(CASE WHEN status='ok' AND bias=winner THEN 1 END) bias_hits,
    count(CASE WHEN status='ok' AND winner IS NOT NULL AND decision='SKIP' AND bias IS NOT NULL THEN 1 END) skip_n,
    count(CASE WHEN status='ok' AND decision='SKIP' AND bias=winner THEN 1 END) skip_hits
"""


def dashboard(path=DB):
    if not path.exists():
        return dict(phase="尚未启动", stats=[], regimes=[], recent=[])
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        beat = db.execute("SELECT * FROM heartbeat").fetchone()
        # Old read-only deployments may still be waiting for the worker migration.
        bias = "bias" if has_bias(db) else "NULL"
        source = f"""SELECT model,period,version,start,status,decision,winner,{bias} AS bias,slug
                     FROM predictions JOIN markets USING(slug)"""
        stats = db.execute(f"""
            WITH records AS ({source}), runs AS (
                SELECT *, sum(CASE WHEN status='ok' AND decision='SKIP' THEN 0 ELSE 1 END)
                    OVER (PARTITION BY model,period,version ORDER BY start,slug) AS run
                FROM records
            ), streaks AS (
                SELECT *, count(CASE WHEN status='ok' AND decision='SKIP' THEN 1 END)
                    OVER (PARTITION BY model,period,version,run) AS streak FROM runs
            )
            SELECT model,period,version,max(streak) longest_skip,{METRICS}
            FROM streaks GROUP BY model,period,version ORDER BY period,model,version""").fetchall()
        regimes = db.execute(f"""
            WITH records AS ({source}), ranked AS (
                SELECT slug, json_extract(json_extract(prompt,'$[1].content'),
                    CASE period WHEN 'BTC-1H' THEN '$.context.environment.1h.atr_ratio_percentile_30d'
                                ELSE '$.context.environment.4h.atr_ratio_percentile_30d' END) AS pct
                FROM markets WHERE version IN ('btc-v4','btc-v4.1')
            )
            SELECT model,period,version,CASE WHEN pct<25 THEN 0 WHEN pct<75 THEN 1 ELSE 2 END band,
                   {METRICS}
            FROM records JOIN ranked USING(slug) WHERE pct IS NOT NULL
            GROUP BY model,period,version,band ORDER BY period,model,version,band""").fetchall()
        recent = db.execute(f"""
            SELECT start,period,model,version,status,decision,{bias} AS bias,confidence,reason,latency,winner,
                   json_extract(quote,'$.ask') ask
            FROM predictions JOIN markets USING(slug)
            ORDER BY start DESC,period,model LIMIT 80""").fetchall()
        phase = beat["phase"] if beat else "等待心跳"
        if beat and time.time()-beat["updated"] > OPEN_WINDOW_SECONDS + 60:
            phase = "心跳超时"
        return dict(phase=phase, stats=stats, regimes=regimes, recent=recent)
    finally:
        db.close()
