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


def model_ids(prefix):
    return [m.strip() for m in os.getenv(prefix + "_MODELS", "").split(",") if m.strip()]


def configured_models():
    if set(model_ids("LLM")) & set(model_ids("DASHSCOPE")):
        raise SystemExit("Duplicate model ID across gateways")
    models = []
    for prefix in ("LLM", "DASHSCOPE"):
        ids = model_ids(prefix)
        if not ids:
            continue
        if not os.getenv(prefix + "_API_KEY", "").strip():
            logging.warning("%s_API_KEY missing, skipping %s", prefix, ids)
            continue
        if not os.getenv(prefix + "_BASE_URL", "").startswith("https://"):
            raise SystemExit(f"Set HTTPS {prefix}_BASE_URL")
        models.extend(ids)
    if not 1 <= len(models) <= MAX_MODELS or len(set(models)) != len(models):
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
    aliyun = model in model_ids("DASHSCOPE")
    prefix = "DASHSCOPE" if aliyun else "LLM"
    body = dict(model=model, messages=messages)
    if aliyun:
        body.update(stream=True, stream_options={"include_usage": True})
    reply = requests.post(os.environ[prefix+"_BASE_URL"].rstrip("/")+"/chat/completions",
                          headers={"Authorization": "Bearer "+os.environ[prefix+"_API_KEY"].strip()},
                          json=body, stream=aliyun, timeout=(5, deadline-start), allow_redirects=False)
    status, decision, confidence, reason, quote = "ok", None, None, None, None
    response = None
    try:
        reply.raise_for_status()
        if aliyun:
            data = read_dashscope(reply, deadline)
            response = encode(data)
        else:
            response = reply.text
            data = reply.json()
        raw = data["choices"][0]["message"]["content"]
        decision, confidence, reason = validate(raw)
    except (KeyError, IndexError, ValueError, TypeError):
        status = "invalid"
    finally:
        if aliyun:
            reply.close()
    received = time.time()
    if received >= deadline:
        status = "late"
    if status == "ok" and decision != "SKIP":
        try:
            book = MarketFeeds().book(market["tokens"][decision.title()])
            quote = encode(book)
        except Exception as exc:
            logging.warning("quote unavailable: %s", type(exc).__name__)
    return status, decision, confidence, reason, received, round(received-start, 2), quote, response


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
    models = configured_models()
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
