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
    period = game["period"]
    slug = game["info"].get("event_slug") or game["slug"].removeprefix("predict.fun:")
    return "https://predict.fun/market/" + slug, "打开 Predict.fun BTC " + period[-2:]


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
                AND json_extract(payload,'$.slug') LIKE 'predict.fun:%'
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
              AND json_extract(payload,'$.slug') LIKE 'predict.fun:%'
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


@app.get("/elon")
def elon_page():
    return render_template("elon.html")


@app.get("/elon/snapshot")
def elon_snapshot():
    from nas.elon import snapshot
    from requests import RequestException

    try:
        data = snapshot(request.args.get("market"))
    except (RequestException, ValueError, KeyError, TypeError, IndexError):
        app.logger.exception("Failed to load Elon market data")
        return "实时数据暂不可用", 503
    return render_template("elon_snapshot.html", data=data), 200, {"Cache-Control": "no-store"}
