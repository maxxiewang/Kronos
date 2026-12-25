"""Predict.fun BTC 1H and 4H public rounds, official results and optional depth."""
from datetime import datetime
import json
import math
import os
import re
import time
from zoneinfo import ZoneInfo

HOUR = "PREDICT-BTC-1H"
PERIOD = "PREDICT-BTC-4H"
INTERVAL = 14400
SOURCE = "https://atlasoracle.io/feeds/1090"
SPOT = "https://www.binance.com/en/trade/BTC_USDT"
DURATIONS = {HOUR: 3600, PERIOD: INTERVAL}
SOURCES = {HOUR: SPOT, PERIOD: SOURCE}


def epoch(value):
    if type(value) is int:
        return value
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.microsecond:
        raise ValueError("Invalid Predict.fun boundary")
    return int(stamp.timestamp())


def event_slug(start, period=PERIOD):
    if start % DURATIONS[period]:
        raise ValueError("Unaligned Predict.fun opening")
    if period == HOUR:
        dt = datetime.fromtimestamp(start, ZoneInfo("America/New_York"))
        return f"bitcoin-up-or-down-{dt:%B}-{dt.day}-{dt.year}-{dt.hour%12 or 12}{dt:%p}-et".lower()
    return f"btc-updown-4h-{start}"


def page_records(html):
    # Decode JSON only. Next.js can split a single query across multiple script tags.
    chunks = re.findall(r'self\.__next_f\.push\(\[1,(".*?")\]\)</script>', html)
    stream = "".join(json.loads(chunk) for chunk in chunks)
    decoder = json.JSONDecoder()
    for match in re.finditer(r'"state":\{"data":(?=\{)', stream):
        record, _ = decoder.raw_decode(stream, match.end())
        yield record


def parse_round(html, start, period=PERIOD):
    slug = event_slug(start, period)
    records = list(page_records(html))
    category, = [x for x in records if x.get("slug") == slug and "marketData" in x]
    data, = category["marketData"]
    market, = [x for x in records if x.get("id") == data["marketId"] and "outcomes" in x]
    end = start + DURATIONS[period]
    rules = category["description"]
    if (epoch(category["startsAt"]) != start or epoch(category["endsAt"]) != end
            or market["category"]["id"] != slug or not str(market["id"]).isdigit()
            or category["marketVariant"] != "CRYPTO_UP_DOWN"
            or data["priceFeedSymbol"] != "BTCUSDT" or SOURCES[period] not in rules
            or "greater than or equal" not in rules):
        raise ValueError("Unexpected Predict.fun round or price source")
    if period == HOUR:
        if (data["priceFeedProvider"] != "BINANCE" or str(data["priceFeedId"]) != "1"
                or "BTC/USDT 1 hour" not in rules or "Binance" not in rules):
            raise ValueError("Unexpected Predict.fun hourly rules")
    elif (category["resolutionProvider"] != "ATLAS" or data["priceFeedProvider"] != "ATLAS"
          or str(data["priceFeedId"]) != "1090"):
        raise ValueError("Unexpected Predict.fun four-hour rules")

    nodes = [edge["node"] for edge in market["outcomes"]["edges"]]
    if (len(nodes) != 2 or {x["name"]:x["index"] for x in nodes} != {"Up":1, "Down":2}
            or not all(x["id"] for x in nodes) or nodes[0]["id"] == nodes[1]["id"]):
        raise ValueError("Unexpected Predict.fun outcomes")
    info = dict(strategy=period, slug="predict.fun:"+slug, event_slug=slug, start=start, end=end,
                asset="BTC", market_id=str(market["id"]), resolution_source=SOURCES[period], rules=rules,
                tokens={x["name"]:x["id"] for x in nodes})
    for key, name, boundary in (("start","priceToBeat",start), ("end","finalPrice",end)):
        price = data.get(key+"Price")
        published = data.get(key+"PricePublishTime")
        # Binance hourly pages have null publish times. These prices are display-only.
        if type(price) not in (int,float) or not math.isfinite(price) or price <= 0:
            continue
        try:
            valid = period == HOUR if published is None else epoch(published) == boundary
        except (TypeError, ValueError, OverflowError):
            continue
        if valid:
            info[name] = price
    active = (category["status"] == "OPEN" and market["status"] in ("REGISTERED","UNPAUSED")
              and market["isTradingEnabled"] is True and not market.get("resolution")
              and data.get("endPrice") is None and all(x.get("status") is None for x in nodes))
    winner = None
    if category["status"] == market["status"] == "RESOLVED":
        resolution = market.get("resolution") or {}
        for node in nodes:
            if (node["status"] == resolution.get("status") == "WON"
                    and node["id"] == resolution["id"] and node["name"] == resolution["name"]
                    and any(x["status"] == "LOST" for x in nodes)):
                winner = node["name"]
    return info, active, winner


def fetch_round(session, start, period=PERIOD):
    response = session.get("https://predict.fun/market/"+event_slug(start, period), timeout=(4, 8))
    response.raise_for_status()
    return parse_round(response.text, start, period)


def result(session, market):
    strategy = market["strategy"]
    period = strategy if strategy in DURATIONS else "PREDICT-"+strategy
    if period not in DURATIONS or market["slug"] != "predict.fun:"+event_slug(market["start"], period):
        raise ValueError("Unknown Predict.fun market")
    info, _, winner = fetch_round(session, market["start"], period)
    for key in ("slug", "market_id", "tokens", "start", "end", "event_slug", "resolution_source"):
        if market[key] != info[key]:
            raise ValueError("Predict.fun settlement market changed")
    if winner:
        market.update(info, strategy=strategy, closed=True)
        return winner, int(time.time())


def book(session, market, decision):
    if decision not in ("UP", "DOWN"):
        raise ValueError("Invalid Predict.fun side")
    key = os.getenv("PREDICT_FUN_API_KEY", "").strip()
    if not key:
        return None
    market_id = market["market_id"]
    response = session.get(f"https://api.predict.fun/v1/markets/{market_id}/orderbook",
                           headers={"x-api-key": key}, timeout=(4, 8), allow_redirects=False)
    response.raise_for_status()
    body = response.json()
    data = body["data"]
    timestamp = int(data["updateTimestampMs"])/1000
    if not body["success"] or str(data["marketId"]) != market_id or not market["start"] <= timestamp < market["end"]:
        raise ValueError("Predict.fun orderbook mismatch")

    def levels(side):
        rows = []
        for price, size in data[side]:
            if not (0 < price < 1 and math.isfinite(size) and size > 0):
                raise ValueError("Invalid Predict.fun level")
            rows.append((price if decision == "UP" else round(1-price, 10), size))
        return sorted(rows)

    # The API always quotes the Yes (Up) side. Down buys consume Up bids.
    bids, asks = levels("bids"), levels("asks")
    if decision == "DOWN":
        bids, asks = asks, bids
    return dict(asks=asks, ask=asks[0][0] if asks else None, bid=bids[-1][0] if bids else None,
                market_id=market_id, side=decision, fetched_at=time.time(), timestamp=timestamp)
