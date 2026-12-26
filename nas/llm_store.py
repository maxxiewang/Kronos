"""LLM records are separate from the Kronos database."""
import json
import os
from pathlib import Path
import sqlite3
import time

from nas.llm_paper import position
from nas import llm_predict_fun as pf
from nas.llm_limits import OPEN_WINDOW_SECONDS
from nas.llm_response import MAX_REASON_CHARS, historical_error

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


PREDICT_MARKETS = "period IN ('PREDICT-BTC-1H','PREDICT-BTC-4H') AND slug LIKE 'predict.fun:%'"
PAGE_SIZE = 12
GROUPS = """SELECT slug, period, version, start, end, winner,
    count(*) attempts, sum(status='ok') valid,
    sum(status='ok' AND decision='UP') ups, sum(status='ok' AND decision='DOWN') downs,
    sum(status='ok' AND decision='SKIP') skips,
    sum(status NOT IN ('ok','pending')) errors
    FROM records GROUP BY slug"""


def shared_input(prompt):
    messages = json.loads(prompt or "[]")
    if len(messages) > 1:
        return json.dumps(json.loads(messages[1]["content"]), ensure_ascii=False, indent=2)


def market_input(slug, path=DB):
    if not path.exists():
        return None
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    try:
        row = db.execute(f"SELECT prompt FROM markets WHERE {PREDICT_MARKETS} AND slug=?", (slug,)).fetchone()
        return shared_input(row[0]) if row else None
    finally:
        db.close()


def history(db, slugs, bias, include_input=True):
    if not slugs:
        return []
    games = {}
    marks = ",".join("?" for _ in slugs)
    prompt = "prompt" if include_input else "prompt IS NOT NULL AS has_input"
    for row in db.execute(f"""
        SELECT slug,start,end,period,version,winner,market,{prompt} FROM markets
        WHERE slug IN ({marks}) ORDER BY start DESC, period, slug""", slugs):
        game = dict(row)
        game["info"] = json.loads(game.pop("market") or "{}")
        if include_input:
            game["input"] = shared_input(game.pop("prompt"))
        game["models"] = []
        games[row["slug"]] = game
    for row in db.execute(f"""
        SELECT slug,model,status,decision,{bias} AS bias,confidence,reason,latency,received,quote,
            CASE WHEN json_valid(response) THEN json_extract(response,'$.usage.total_tokens') END tokens,
            CASE WHEN status='invalid' AND json_valid(response)
                 THEN json_extract(response,'$.choices[0].message.content') END rejected
        FROM predictions WHERE slug IN ({marks}) ORDER BY model""", slugs):
        result = dict(row)
        content = result.pop("rejected")
        if result["status"] == "invalid" and result["reason"] == "依据为空、格式错误或超过 300 字":
            result["reason"] = historical_error(content) or result["reason"]
        result["long_reason"] = result["status"] == "ok" and len(result["reason"] or "") > MAX_REASON_CHARS
        result["book"] = json.loads(result.pop("quote") or "{}")
        game = games[row["slug"]]
        result["paper"] = position(result["book"].pop("paper", None), game["winner"])
        game["models"].append(result)
    return list(games.values())


def paper_summary(db, conditions, args):
    groups = {}
    rows = db.execute(f"""
        SELECT period, version, model, winner, json_extract(quote,'$.paper') entry
        FROM predictions JOIN markets USING(slug)
        WHERE {' AND '.join(conditions)}
          AND status='ok' AND decision IN ('UP','DOWN') AND quote IS NOT NULL
        ORDER BY period,version,model""", args)
    for period, version, model, winner, raw in rows:
        if not raw:
            continue
        entry = position(json.loads(raw), winner)
        group = groups.setdefault((period,version,model), dict(
            period=period, version=version, model=model, opened=0, rejected=0, partial=0,
            settled=0, shares=0, spent=0, active=0, gross=0, cost=0))
        if entry["status"] == "rejected":
            group["rejected"] += 1
            continue
        group["opened"] += 1
        group["partial"] += entry["status"] == "partial"
        group["spent"] += entry["spent"]
        group["shares"] += entry["shares"]
        if not winner:
            group["active"] += entry["spent"]
            continue
        group["settled"] += 1
        group["gross"] += entry["gross"]
        group["cost"] += entry["spent"]
    return list(groups.values())


def dashboard(path=DB, filters=None, *, section="full"):
    filters = filters or {}
    model = filters.get("model", "")
    period = filters.get("period", "")
    days = filters.get("days", "")
    version = filters.get("version", "")
    if period not in pf.DURATIONS:
        period = ""
    if days not in ("1", "7", "30"):
        days = ""
    views = {"split": "ups>0 AND downs>0", "pending": "winner IS NULL",
             "done": "winner IS NOT NULL", "skip": "skips>0", "error": "errors>0"}
    view = filters.get("view", "")
    if view not in views:
        view = ""
    result = dict(phase="尚未启动", stats=[], regimes=[], paper=[], games=[], totals={}, versions=[], models=[], model="",
                  period=period, days=days, view=view, version="", page=1, pages=1, count=0)
    if not path.exists():
        return result
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN")
        beat = db.execute("SELECT * FROM heartbeat").fetchone()
        result["phase"] = beat["phase"] if beat else "等待心跳"
        if beat and time.time()-beat["updated"] > OPEN_WINDOW_SECONDS + 60:
            result["phase"] = "心跳超时"
        result["versions"] = [r[0] for r in db.execute(f"SELECT DISTINCT version FROM markets WHERE {PREDICT_MARKETS} ORDER BY version DESC")]
        result["models"] = [r[0] for r in db.execute(
            f"""SELECT DISTINCT model FROM predictions JOIN markets USING(slug)
                WHERE {PREDICT_MARKETS} AND model IS NOT NULL ORDER BY model COLLATE NOCASE""")]
        conditions = [PREDICT_MARKETS]
        args = []
        if period:
            conditions.append("period=?")
            args.append(period)
        if version in result["versions"]:
            result["version"] = version
            conditions.append("version=?")
            args.append(version)
        if days:
            conditions.append("start>=?")
            args.append(time.time()-86400*int(days))
        bias = "bias" if has_bias(db) else "NULL"
        source = f"""SELECT model,period,version,start,end,status,decision,winner,{bias} AS bias,slug,latency
                     FROM predictions JOIN markets USING(slug) WHERE {' AND '.join(conditions)}"""
        # Keep the full roster for common trades and disagreements.
        selected = "1"
        if model and model in result["models"]:
            result["model"] = model
            selected = "model=?"
            conditions.append(selected)
            args.append(model)
        if section in ("full", "regimes"):
            result["regimes"] = db.execute(f"""
                WITH records AS ({source} AND {selected}), ranked AS MATERIALIZED (
                    SELECT slug, json_extract(json_extract(prompt,'$[1].content'),
                        CASE period WHEN 'PREDICT-BTC-1H' THEN '$.context.environment.1h.atr_ratio_percentile_30d'
                                    ELSE '$.context.environment.4h.atr_ratio_percentile_30d' END) AS pct
                    FROM markets WHERE version IN ('btc-v4','btc-v4.1','btc-v4.2','btc-v4.3-1h','btc-v4.4-1h','btc-v4.5-1h')
                        AND slug IN (SELECT slug FROM records)
                )
                SELECT model,period,version,CASE WHEN pct<25 THEN 0 WHEN pct<75 THEN 1 ELSE 2 END band,
                       {METRICS}
                FROM records JOIN ranked USING(slug) WHERE pct IS NOT NULL
                GROUP BY model,period,version,band ORDER BY period,version,model,band""", args).fetchall()
            if section == "regimes":
                return result
        result["paper"] = paper_summary(db, conditions, args)
        result["stats"] = db.execute(f"""
            WITH records AS ({source}), games AS ({GROUPS}), roster AS (
                SELECT period,version,count(DISTINCT model) members FROM records GROUP BY period,version
            ), runs AS (
                SELECT *, sum(CASE WHEN status='ok' AND decision='SKIP' THEN 0 ELSE 1 END)
                    OVER (PARTITION BY model,period,version ORDER BY start,slug) AS run
                FROM records WHERE {selected}
            ), streaks AS (
                SELECT *, count(CASE WHEN status='ok' AND decision='SKIP' THEN 1 END)
                    OVER (PARTITION BY model,period,version,run) AS streak FROM runs
            ), compared AS (
                SELECT streaks.*, members>1 AND games.ups+games.downs=members
                    AND games.winner IS NOT NULL AS common
                FROM streaks JOIN games USING(slug) JOIN roster ON
                    roster.period=games.period AND roster.version=games.version
            )
            SELECT model,period,version,max(streak) longest_skip,{METRICS},
                sum(common) common_n, sum(CASE WHEN common AND decision=winner THEN 1 ELSE 0 END) common_hits,
                avg(CASE WHEN status='ok' THEN latency END) latency
            FROM compared GROUP BY model,period,version ORDER BY period,version,model""", args).fetchall()
        if result["model"]:
            result["performance"] = {key: sum(row[key] for row in result["stats"])
                                     for key in ("hits", "settled", "skips", "total")}
        grouped = f"WITH records AS ({source}), games AS ({GROUPS})"
        if result["model"]:
            grouped = f"""WITH records AS ({source}), all_games AS ({GROUPS}), games AS (
                SELECT slug,g.start,g.period,g.winner,ups,downs,1 AS attempts,
                    (status='ok' AND decision='SKIP') AS skips,
                    (status NOT IN ('ok','pending')) AS errors
                FROM all_games g JOIN records USING(slug)
                WHERE {selected})"""
        where = views.get(view, "1")
        result["totals"] = db.execute(grouped+f"""
            SELECT count(*) n,count(winner) done,sum(ups>0 AND downs>0) split,
                   sum(skips=attempts) skipped,sum(errors) errors,sum(attempts) attempts,
                   count(CASE WHEN {where} THEN 1 END) filtered FROM games""", args).fetchone()
        result["count"] = result["totals"]["filtered"]
        result["pages"] = max(1, (result["count"]+PAGE_SIZE-1)//PAGE_SIZE)
        try:
            result["page"] = max(1, min(result["pages"], int(filters.get("page", 1))))
        except ValueError:
            pass
        slugs = db.execute(grouped+f""" SELECT slug FROM games WHERE {where}
            ORDER BY start DESC,period,slug LIMIT ? OFFSET ?""",
            [*args, PAGE_SIZE, PAGE_SIZE*(result["page"]-1)])
        result["games"] = history(db, [r[0] for r in slugs], bias, include_input=section=="full")
        return result
    finally:
        db.close()
