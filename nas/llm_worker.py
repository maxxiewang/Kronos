"""Run one paper prediction per model and market. No credentials by default."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
import time

import requests

from nas import llm_paper, llm_predict_fun as pf
from nas.llm_context import MarketFeeds
from nas.llm_input import VERSIONS, messages_for
from nas.llm_response import ERRORS, validate
from nas.llm_limits import MODEL_TIMEOUT_SECONDS, OPEN_WINDOW_SECONDS
from nas.llm_store import encode, open_store

MAX_MODELS = 5
GATEWAYS = ("LLM", "DASHSCOPE", "CCAPI")


def model_ids(prefix):
    return [m.strip() for m in os.getenv(prefix + "_MODELS", "").split(",") if m.strip()]


def configured_models():
    all_ids = [model for prefix in GATEWAYS for model in model_ids(prefix)]
    if len(all_ids) != len(set(all_ids)):
        raise SystemExit("Duplicate model ID across gateways")
    models = []
    for prefix in GATEWAYS:
        ids = model_ids(prefix)
        if not ids:
            continue
        if not os.getenv(prefix + "_API_KEY", "").strip():
            logging.warning("%s_API_KEY missing, skipping %s", prefix, ids)
            continue
        if not os.getenv(prefix + "_BASE_URL", "").startswith("https://"):
            raise SystemExit(f"Set HTTPS {prefix}_BASE_URL")
        models.extend(ids)
    if not 1 <= len(models) <= MAX_MODELS:
        raise SystemExit("Configure 1–5 unique model IDs across active gateways")
    return models


def read_dashscope(reply, deadline):
    """Collect final text and usage from OpenAI-compatible SSE, excluding reasoning."""
    parts = []
    result = {}
    finished = False
    for line in reply.iter_lines():
        if time.time() >= deadline:
            raise requests.Timeout("market deadline")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError("DashScope stream error")
        for field in ("id", "model", "usage"):
            if event.get(field) is not None:
                result[field] = event[field]
        for choice in event.get("choices", []):
            parts.append(choice.get("delta", {}).get("content") or "")
            if choice.get("finish_reason") == "stop":
                finished = True
    if not finished:
        raise ValueError("incomplete DashScope response")
    result["choices"] = [{"finish_reason": "stop", "message": {"content": "".join(parts)}}]
    return result


def predict(model, messages, market):
    start = time.time()
    deadline = min(start + MODEL_TIMEOUT_SECONDS, market["end"])
    if start >= market["start"] + OPEN_WINDOW_SECONDS or start >= deadline:
        return ("late", None, None, None, start, 0, None, None, None)
    routes = [gateway for gateway in GATEWAYS if model in model_ids(gateway)]
    if len(routes) != 1:
        raise ValueError("Expected one configured gateway for model")
    prefix = routes[0]
    if not os.getenv(prefix+"_API_KEY", "").strip():
        raise ValueError("Missing gateway key")
    aliyun = prefix == "DASHSCOPE"
    body = dict(model=model, messages=messages)
    if aliyun:
        body.update(stream=True, stream_options={"include_usage": True})
    reply = requests.post(os.environ[prefix+"_BASE_URL"].rstrip("/")+"/chat/completions",
                          headers={"Authorization": "Bearer "+os.environ[prefix+"_API_KEY"].strip()},
                          json=body, stream=aliyun, timeout=(min(30, deadline-start), deadline-start),
                          allow_redirects=False)
    status, decision, confidence, reason, quote = "ok", None, None, None, None
    response = bias = None
    try:
        reply.raise_for_status()
        if aliyun:
            data = read_dashscope(reply, deadline)
            response = encode(data)
        else:
            response = reply.text
            data = reply.json()
        raw = data["choices"][0]["message"]["content"]
        decision, confidence, reason, bias = validate(raw)
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        status = "invalid"
        reason = ERRORS.get(str(exc), "响应缺少有效 JSON 或必要字段")
    finally:
        if aliyun:
            reply.close()
    received = time.time()
    if received >= deadline:
        status = "late"
    if status == "ok" and decision != "SKIP":
        book = None
        try:
            book = public_feeds().book(market, decision)
        except Exception as exc:
            logging.warning("quote unavailable: %s", type(exc).__name__)
        if book is not None:
            try:
                entry = llm_paper.simulate(market, decision, received, book)
            except Exception as exc:
                logging.warning("paper entry unavailable: %s", type(exc).__name__)
                entry = dict(status="rejected", reason="模拟配置或盘口异常")
            try:
                quote = encode(dict(book, paper=entry))
            except (TypeError, ValueError):
                logging.warning("invalid quote data")
    return status, decision, confidence, reason, received, round(received-start, 2), quote, response, bias


def reserve(db, market, messages, models, version=None):
    slug = market["slug"]
    if version is None:
        version = VERSIONS[market["strategy"]]
    # Commit reservations before any network call. A restart never resends a paid request.
    with db:
        inserted = db.execute("INSERT OR IGNORE INTO markets VALUES(?,?,?,?,?,?,?,NULL)",
                              (slug, market["strategy"], market["start"], market["end"],
                               encode(market), encode(messages), version))
        if not inserted.rowcount:
            return
        db.executemany("INSERT INTO predictions(slug,model,status) VALUES(?,?,'pending')",
                       [(slug, model) for model in models])
    return messages


def submit(pool, batches, models):
    return {pool.submit(predict, model, messages, market): (market["slug"], model)
            for market, messages in batches for model in models}


def collect(db, jobs, *, wait=False):
    # Only the scheduler thread writes SQLite. Never wait on a slow API in live mode.
    ready = as_completed(jobs) if wait else [job for job in jobs if job.done()]
    for job in ready:
        try:
            result = job.result()
        except Exception as exc:
            status = "late" if isinstance(exc, requests.Timeout) else "error"
            result = (status, None, None, type(exc).__name__, time.time(), None, None, None, None)
        with db:
            db.execute("""UPDATE predictions SET status=?,decision=?,confidence=?,reason=?,
                       received=?,latency=?,quote=?,response=?,bias=? WHERE slug=? AND model=?""",
                       (*result, *jobs[job]))
        del jobs[job]


def settle(db, feeds, now):
    rows = db.execute("""SELECT * FROM markets WHERE winner IS NULL AND end<=?
                       AND period IN (?,?) AND slug LIKE 'predict.fun:%' ORDER BY end DESC""",
                      (now, pf.HOUR, pf.PERIOD))
    for row in rows.fetchall():
        if int(time.time()) // 3600 > now // 3600:
            break
        try:
            market = json.loads(row["market"])
            if (market["strategy"] != row["period"] or market["slug"] != row["slug"]
                    or market["start"] != row["start"] or market["end"] != row["end"]):
                raise ValueError("Stored market identity mismatch")
            answer = feeds.result(market)
            if answer:
                with db:
                    market.update(closed=True, resolved_at=answer[1])
                    db.execute("UPDATE markets SET winner=?,market=? WHERE slug=?",
                               (answer[0].upper(), encode(market), row["slug"]))
        except Exception as exc:
            logging.warning("settlement %s: %s", row["slug"], type(exc).__name__)


def tick(db, feeds, models, now, *, pool=None, jobs=None, predict_fun=True):
    if now % 3600 >= OPEN_WINDOW_SECONDS:
        return
    opening = now // 3600 * 3600
    failed = []
    for period, duration in pf.DURATIONS.items():
        if opening % duration or (period == pf.PERIOD and not predict_fun):
            continue
        if db.execute("SELECT 1 FROM markets WHERE start=? AND period=?", (opening, period)).fetchone():
            continue
        try:
            market = feeds.current_market(period, opening)
            if not market or market["start"] != opening or market["strategy"] != period:
                raise ValueError("Predict.fun round not active")
        except Exception as exc:
            failed.append(period + " 场次")
            logging.warning("discovery %s: %s", period, type(exc).__name__)
            continue
        # The two rounds share a boundary but use different primary markets.
        try:
            context = feeds.context(opening, period=period)
            messages = messages_for(market, context)
        except Exception as exc:
            failed.append(period + " 行情")
            logging.warning("context %s: %s", period, type(exc).__name__)
            continue
        messages = reserve(db, market, messages, models)
        if messages:
            batch = [(market, messages)]
            if pool is None:
                with ThreadPoolExecutor(max_workers=MAX_MODELS) as offline_pool:
                    collect(db, submit(offline_pool, batch, models), wait=True)
            else:
                jobs.update(submit(pool, batch, models))
    if failed:
        return "等待重试 · " + ", ".join(failed)


def public_feeds():
    feeds = MarketFeeds()
    proxy = os.getenv("LLM_FEEDS_PROXY")
    if proxy:
        feeds.session.proxies.update(http=proxy, https=proxy)
    return feeds


def main():
    logging.basicConfig(level=logging.INFO)
    enabled = os.getenv("LLM_PREDICTION_ENABLED", "0").strip() == "1"
    models = configured_models() if enabled else []
    db = open_store()
    with db:
        db.execute("""UPDATE predictions SET status='interrupted' WHERE status='pending'
                      AND slug LIKE 'predict.fun:%'""")
    if not enabled:
        logging.info("LLM 预测已关闭 · LLM_PREDICTION_ENABLED=0")
        while True:
            with db:
                db.execute("INSERT OR REPLACE INTO heartbeat VALUES(1,?,?)",
                           (int(time.time()), "LLM 预测已关闭"))
            time.sleep(30)

    four = f" / 4H {VERSIONS[pf.PERIOD]}" if os.getenv("PREDICT_FUN_4H","1") == "1" else ""
    logging.info("Predict.fun BTC 1H %s%s · depth=%s", VERSIONS[pf.HOUR], four,
                 "enabled" if os.getenv("PREDICT_FUN_API_KEY","").strip() else "disabled")
    feeds = public_feeds()
    with ThreadPoolExecutor(max_workers=2 * MAX_MODELS) as pool:
        run_loop(db, feeds, models, pool)


def run_loop(db, feeds, models, pool):
    jobs = {}
    next_check = 0
    predict_fun = os.getenv("PREDICT_FUN_4H", "1") == "1"
    while True:
        now = int(time.time())
        collect(db, jobs)
        phase = None
        try:
            phase = tick(db, feeds, models, now, pool=pool, jobs=jobs, predict_fun=predict_fun)
        except Exception as exc:
            phase = "行情异常 · "+type(exc).__name__
            logging.exception("market data")
        phase = phase or (f"等待模型返回 · {len(jobs)}" if jobs else "等待开盘")
        if now >= next_check and now % 3600 >= OPEN_WINDOW_SECONDS:
            settle(db, feeds, now)
            next_check = now+60
        with db:
            db.execute("INSERT OR REPLACE INTO heartbeat VALUES(1,?,?)", (int(time.time()), phase))
        time.sleep(5)


if __name__ == "__main__":
    main()
