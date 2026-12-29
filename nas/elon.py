"""Read-only XTracker and Polymarket snapshot for the dashboard."""
import json
import logging
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import requests
from nas import elon_paper

from scripts.download_elon_post_markets import GAMMA, TRACKER, timestamp
from scripts.elon_model import DAY, Posts, bracket_range, probability_no

BEIJING = timezone(timedelta(hours=8))
BOOKS = "https://clob.polymarket.com/books"
_log = logging.getLogger(__name__)


def local_time(tick):
    return datetime.fromtimestamp(tick, BEIJING).strftime("%m/%d %H:%M")


def fetch(url, **params):
    response = requests.get(url, params=params, timeout=8)
    response.raise_for_status()
    return response.json()


def active_windows(now):
    rows = fetch(TRACKER + "/trackings", activeOnly="true")["data"]
    windows = []
    for row in rows:
        start = int(timestamp(row["startDate"]))
        end = int(timestamp(row["endDate"])) + 1
        days = round((end - start) / DAY)
        slug = urlparse(row.get("marketLink") or "").path.rstrip("/").split("/")[-1]
        if slug and days in (2, 7) and start <= now < end:
            windows.append(dict(start=start, end=end, days=days, slug=slug,
                                label=f"{days} 天盘 · {local_time(end)} 截止"))
    return sorted(windows, key=lambda item: item["end"])


def load_posts(now):
    start = datetime.fromtimestamp(now - 62 * DAY, timezone.utc).isoformat()
    rows = fetch(TRACKER + "/posts", startDate=start)["data"]
    model = Posts((r["createdAt"], r["importedAt"]) for r in rows if timestamp(r["importedAt"]) <= now)
    if not model.created or model.created[0] > now - 61 * DAY:
        raise ValueError("Incomplete XTracker history")
    return model


def order_books(tokens):
    if not tokens:
        return {}
    response = requests.post(BOOKS, json=[{"token_id": token} for token in tokens], timeout=8)
    response.raise_for_status()
    return {row["asset_id"]: row for row in response.json()}


def market_rows(window, known, totals, now):
    event = fetch(GAMMA + "/slug/" + window["slug"])
    markets = {}
    for market in event["markets"]:
        index = json.loads(market["outcomes"]).index("No")
        token = json.loads(market["clobTokenIds"])[index]
        markets[token] = market
    try:
        books = order_books([key for key, m in markets.items() if not m["closed"]])
    except (requests.RequestException, ValueError, KeyError, TypeError):
        _log.exception("No order books")
        books = {}
    rows = []
    for token, market in markets.items():
        title = market["groupItemTitle"]
        low, high = bracket_range(title)
        probability = probability_no(totals, low, high)
        book = books.get(token, {})
        rate = float((market.get("feeSchedule") or {}).get("rate", 0))
        quote = elon_paper.quote(book, rate)
        ask = quote["ask"] if quote else None
        edge = None
        if ask is not None:
            limit = quote["limit"]
            edge = probability - limit - rate * limit * (1 - limit)
        if market["closed"]:
            state = "已关闭"
        elif known >= low:
            state = "已越过" if known > high else "当前档"
        elif ask is None:
            state = "暂无卖价"
        elif window["end"] - now > 10800:
            state = "观察中"
        elif probability < 0.9:
            state = "概率偏低"
        elif not 0.8 <= ask < 0.98:
            state = "价格超范围"
        elif edge < 0.02:
            state = "价差不足"
        else:
            state = "符合初筛"
        rows.append(dict(title=title, low=low, passed=known > high, probability=probability, ask=ask,
                         quote=quote, outside=sum(not low <= n <= high for n in totals),
                         edge=edge, state=state, current=low <= known <= high))
    return sorted(rows, key=lambda row: (row["passed"], row["low"]))


def forecast(window, posts, tick):
    remaining = window["end"] - tick
    known = posts.event_count(window["start"], tick)
    samples = posts.samples(tick, remaining)
    totals = [known + value for _, value in samples]
    rows = market_rows(window, known, totals, tick)
    return dict(
        window=window, updated=local_time(tick), known=known, remaining=remaining,
        features=posts.features(tick), rows=rows,
        candidate=elon_paper.candidate(rows, known),
        samples=[(local_time(t), *posts.features(t), count, known + count) for t, count in samples],
        peak=max(rows, key=lambda row: 1 - row["probability"]),
        has_quotes=any(row["ask"] is not None for row in rows),
    )
