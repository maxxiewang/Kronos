"""Read-only status dashboard for the independent BTC 1H and BTC 4H strategies."""
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from flask import Flask,jsonify,render_template,request
from nas.storage import DB_PATH
from nas.strategies import STRATEGIES

app=Flask(__name__)
KEYS=tuple(STRATEGIES)
REPORTS_VERSION = hashlib.sha256((Path(app.static_folder) / "reports.js").read_bytes()).hexdigest()[:16]


@app.template_global()
def predict_link(game):
    start = game["start"]
    if game["period"] == "BTC-1H":
        from nas.predict_live import slug_for
        slug = slug_for(start)
        title = "打开 Predict.fun BTC 1H"
    else:
        offset = start % 14400
        slug = game["info"].get("event_slug") if game["period"] == "PREDICT-BTC-4H" else None
        slug = slug or f"btc-updown-4h-{start-offset}"
        title = "打开 Predict.fun BTC 4H"
        if offset:
            title += f"（比本场早 {offset//3600} 小时开盘）"
    return "https://predict.fun/market/" + slug, title


def compact(row):
    value=json.loads(row["payload"])
    value.pop("paths",None)
    value.pop("tokens",None)
    return value


def snapshot():
    now=int(time.time())
    if not DB_PATH.exists():
        return dict(now=now,worker={"phase":"waiting_worker"},strategies={},gates={},rounds=[],stats=[])
    with closing(sqlite3.connect(f"file:{DB_PATH}?mode=ro",uri=True,timeout=5)) as connection:
        connection.row_factory=sqlite3.Row
        status={row["key"]:json.loads(row["payload"]) for row in connection.execute("SELECT * FROM status")}
        worker=status.pop("worker",{"phase":"waiting_worker"})
        worker["heartbeat_age"]=now-worker.get("updated",now)
        gates={row["asset"]:json.loads(row["payload"]) for row in connection.execute(
            "SELECT * FROM gates WHERE asset IN (?,?)",KEYS)}
        rounds=[]
        for key in KEYS:
            rounds.extend(compact(row) for row in connection.execute("""
                SELECT payload FROM rounds WHERE json_extract(payload,'$.strategy')=?
                ORDER BY start DESC LIMIT 100
            """,(key,)))
        rounds.sort(key=lambda row:row["start"],reverse=True)
        stats=[dict(row) for row in connection.execute("""
            SELECT json_extract(payload,'$.strategy') AS strategy,COUNT(*) AS rounds,
              SUM(CASE WHEN json_extract(payload,'$.entered') THEN 1 ELSE 0 END) AS entries,
              SUM(CASE WHEN json_extract(payload,'$.entered') AND done THEN 1 ELSE 0 END) AS settled,
              SUM(CASE WHEN json_extract(payload,'$.entered') AND done AND json_extract(payload,'$.hit') THEN 1 ELSE 0 END) AS hits,
              COALESCE(SUM(json_extract(payload,'$.pnl')),0) AS pnl
            FROM rounds WHERE json_extract(payload,'$.strategy') IN (?,?)
            GROUP BY strategy ORDER BY strategy
        """,KEYS)]
    by_key={row["strategy"]:row for row in stats}
    stats=[by_key.get(key,dict(strategy=key,rounds=0,entries=0,settled=0,hits=0,pnl=0)) for key in KEYS]
    return dict(now=now,worker=worker,strategies={key:status.get(key,{}) for key in KEYS},
                gates=gates,rounds=rounds,stats=stats)


@app.get("/status")
def page():
    return render_template("status.html", reports_version=REPORTS_VERSION)


@app.get("/api/status")
def api_status():
    try:
        return jsonify(snapshot())
    except sqlite3.Error as error:
        return jsonify(now=int(time.time()),worker={"phase":"database_error","error":str(error)},
                       strategies={},gates={},rounds=[],stats=[]),503


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/")
@app.get("/llm")
def llm_page():
    from nas.llm_store import dashboard
    try:
        return render_template("llm.html", **dashboard(filters=request.args, section="overview"))
    except sqlite3.Error:
        return render_template("llm.html", phase="预测数据库不可用", unavailable=True), 503


@app.get("/llm/regimes")
def llm_regimes():
    from nas.llm_store import dashboard
    report = dashboard(filters=request.args, section="regimes")
    return render_template("llm_results.html", regimes=report["regimes"])


@app.get("/llm/input")
def llm_input():
    from nas.llm_store import market_input
    content = market_input(request.args.get("slug", ""))
    if not content:
        return "", 404
    return app.response_class(content, mimetype="text/plain")
