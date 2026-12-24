"""Run one paper prediction per model and market. No credentials by default."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
import time

import requests

from nas.llm_context import MarketFeeds
from nas.llm_input import VERSION, messages_for
from nas.llm_store import encode, open_store

GRACE = 120
MAX_MODELS = 5


def validate(raw):
    # Some gateways wrap an otherwise valid JSON object in one Markdown block.
    if isinstance(raw, str):
        lines = raw.strip().splitlines()
        if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
            raw = "\n".join(lines[1:-1])
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("decision") not in ("UP", "DOWN", "SKIP"):
        raise ValueError("decision")
    score = data.get("confidence")
    if score is not None and (type(score) is not int or not 0 <= score <= 100):
        raise ValueError("confidence")
    reason = data.get("reason")
    if not isinstance(reason, str) or not 0 < len(reason.strip()) <= 160:
        raise ValueError("reason")
    return data["decision"], score, reason.strip()


def predict(model, messages, market):
    start = time.time()
    deadline = market["start"] + GRACE
    if start >= deadline:
        return ("late", None, None, None, start, 0, None, None)
    reply = requests.post(os.environ["LLM_BASE_URL"].rstrip("/")+"/chat/completions",
                          headers={"Authorization": "Bearer "+os.environ["LLM_API_KEY"]},
                          json=dict(model=model, messages=messages), timeout=(5, deadline-start), allow_redirects=False)
    received = time.time()
    reply.raise_for_status()
    status, decision, confidence, reason, quote = "ok", None, None, None, None
    try:
        raw = reply.json()["choices"][0]["message"]["content"]
        decision, confidence, reason = validate(raw)
    except (KeyError, IndexError, ValueError, TypeError):
        status = "invalid"
    if received >= deadline:
        status = "late"
    if status == "ok" and decision != "SKIP":
        try:
            book = MarketFeeds().book(market["tokens"][decision.title()])
            quote = encode(book)
        except Exception as exc:
            logging.warning("quote unavailable: %s", type(exc).__name__)
    return status, decision, confidence, reason, received, round(received-start, 2), quote, reply.text


def reserve(db, market, snapshot, models):
    slug = market["slug"]
    messages = messages_for(market, snapshot)
    # Commit reservations before any network call. A restart never resends a paid request.
    with db:
        inserted = db.execute("INSERT OR IGNORE INTO markets VALUES(?,?,?,?,?,?,?,NULL)",
                              (slug, market["strategy"], market["start"], market["end"],
                               encode(market), encode(messages), VERSION))
        if not inserted.rowcount:
            return
        db.executemany("INSERT INTO predictions(slug,model,status) VALUES(?,?,'pending')",
                       [(slug, model) for model in models])
    return messages


def dispatch(db, batches, models):
    with ThreadPoolExecutor(max_workers=2 * MAX_MODELS) as pool:
        jobs = {pool.submit(predict, model, messages, market): (market["slug"], model)
                for market, messages in batches for model in models}
        for job in as_completed(jobs):
            try:
                result = job.result()
            except Exception as exc:
                status = "late" if isinstance(exc, requests.Timeout) else "error"
                result = (status, None, None, type(exc).__name__, time.time(), None, None, None)
            with db:
                db.execute("""UPDATE predictions SET status=?,decision=?,confidence=?,reason=?,
                           received=?,latency=?,quote=?,response=? WHERE slug=? AND model=?""",
                           (*result, *jobs[job]))


def settle(db, feeds, now):
    rows = db.execute("SELECT * FROM markets WHERE winner IS NULL AND end<=? ORDER BY end DESC", (now,))
    for row in rows.fetchall():
        if int(time.time()) // 3600 > now // 3600:
            break
        try:
            answer = feeds.result(json.loads(row["market"]))
            if answer:
                with db:
                    db.execute("UPDATE markets SET winner=? WHERE slug=?", (answer[0].upper(), row["slug"]))
        except Exception as exc:
            logging.warning("settlement %s: %s", row["slug"], type(exc).__name__)


def tick(db, feeds, models, now):
    if now % 3600 >= GRACE:
        return
    opening = now // 3600 * 3600
    markets = []
    failed = []
    for period in ("BTC-1H", "BTC-4H"):
        if db.execute("SELECT 1 FROM markets WHERE start=? AND period=?", (opening, period)).fetchone():
            continue
        try:
            market = feeds.current_market(period, now)
        except Exception:
            failed.append(period)
            logging.exception("discovery %s", period)
            continue
        if market and market["start"] == opening:
            markets.append(market)
    if markets:
        snapshot = feeds.context(opening)
        batches = []
        for market in markets:
            messages = reserve(db, market, snapshot, models)
            if messages:
                batches.append((market, messages))
        dispatch(db, batches, models)
    if failed:
        return "未能获取市场 · " + ", ".join(failed)


def main():
    models = [m.strip() for m in os.getenv("LLM_MODELS", "").split(",") if m.strip()]
    if not 1 <= len(models) <= MAX_MODELS or len(set(models)) != len(models):
        raise SystemExit("Set LLM_MODELS to 1–5 different model IDs")
    if not os.getenv("LLM_BASE_URL", "").startswith("https://") or not os.getenv("LLM_API_KEY"):
        raise SystemExit("Set HTTPS LLM_BASE_URL and LLM_API_KEY")
    db, feeds = open_store(), MarketFeeds()
    with db:
        db.execute("UPDATE predictions SET status='interrupted' WHERE status='pending'")
    next_check = 0
    while True:
        now = int(time.time())
        phase = "等待开盘"
        try:
            phase = tick(db, feeds, models, now) or phase
        except Exception as exc:
            phase = "行情异常 · "+type(exc).__name__
            logging.exception("market data")
        if now >= next_check and now % 3600 >= GRACE:
            settle(db, feeds, now)
            next_check = now+60
        with db:
            db.execute("INSERT OR REPLACE INTO heartbeat VALUES(1,?,?)", (int(time.time()), phase))
        time.sleep(5)


if __name__ == "__main__":
    main()
