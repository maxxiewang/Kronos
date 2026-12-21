"""Local status dashboard, independent of the model process."""
import json
import sqlite3
import time
from contextlib import closing

from flask import Flask,jsonify,render_template
from nas.storage import DB_PATH

app=Flask(__name__)


def compact(row):
    value=json.loads(row["payload"])
    value.pop("paths",None)
    if value.get("checkpoint"):
        value["checkpoint"].pop("paths",None)
    value.pop("calibration_sample",None)
    value.pop("tokens",None)
    return value


def snapshot():
    now=int(time.time())
    if not DB_PATH.exists():
        return dict(now=now,worker={"phase":"waiting_worker"},assets={},gates={},rounds=[],stats=[])
    with closing(sqlite3.connect(f"file:{DB_PATH}?mode=ro",uri=True,timeout=5)) as connection:
        connection.row_factory=sqlite3.Row
        status={row["key"]:json.loads(row["payload"]) for row in connection.execute("SELECT * FROM status")}
        worker=status.pop("worker",{"phase":"waiting_worker"})
        worker["heartbeat_age"]=now-worker.get("updated",now)
        gates={row["asset"]:json.loads(row["payload"]) for row in connection.execute("SELECT * FROM gates")}
        rounds=[compact(row) for row in connection.execute("SELECT payload FROM rounds ORDER BY start DESC, asset LIMIT 100")]
        stats=[dict(row) for row in connection.execute("""
            SELECT asset,COUNT(*) AS rounds,
              SUM(CASE WHEN json_extract(payload,'$.entered') THEN 1 ELSE 0 END) AS entries,
              SUM(CASE WHEN json_extract(payload,'$.entered') AND done THEN 1 ELSE 0 END) AS settled,
              SUM(CASE WHEN json_extract(payload,'$.exit_price') IS NOT NULL THEN 1 ELSE 0 END) AS exits,
              SUM(CASE WHEN json_extract(payload,'$.entered') AND done AND json_extract(payload,'$.hit') THEN 1 ELSE 0 END) AS hits,
              COALESCE(SUM(json_extract(payload,'$.pnl')),0) AS pnl,
              COALESCE(SUM(json_extract(payload,'$.hold_pnl')),0) AS hold_pnl
            FROM rounds GROUP BY asset ORDER BY asset
        """)]
    return dict(now=now,worker=worker,assets=status,gates=gates,rounds=rounds,stats=stats)


@app.get("/")
@app.get("/status")
def page():
    return render_template("status.html")


@app.get("/api/status")
def api_status():
    try:
        return jsonify(snapshot())
    except sqlite3.Error as error:
        return jsonify(now=int(time.time()),worker={"phase":"database_error","error":str(error)},
                       assets={},gates={},rounds=[],stats=[]),503


@app.get("/health")
def health():
    return jsonify(status="ok")
