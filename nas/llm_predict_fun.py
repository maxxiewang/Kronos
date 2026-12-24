"""Predict.fun BTC 4H public round data and optional authenticated depth."""
import json
import math
import os
import re
import time

from nas.feeds import epoch

PERIOD = "PREDICT-BTC-4H"
INTERVAL = 14400
SOURCE = "https://atlasoracle.io/feeds/1090"


def event_slug(start):
    if start % INTERVAL:
        raise ValueError("Predict.fun opening must be a UTC four-hour boundary")
    return f"btc-updown-4h-{start}"


def page_records(html):
    # Decode JSON only. Next.js can split a single query across multiple script tags.
    chunks = re.findall(r'self\.__next_f\.push\(\[1,(".*?")\]\)</script>', html)
    stream = "".join(json.loads(chunk) for chunk in chunks)
    decoder = json.JSONDecoder()
    for match in re.finditer(r'"state":\{"data":(?=\{)', stream):
        record, _ = decoder.raw_decode(stream, match.end())
        yield record


def parse_round(html, start):
    slug = event_slug(start)
    records = list(page_records(html))
    category, = [x for x in records if x.get("slug") == slug and "marketData" in x]
    data, = category["marketData"]
    market, = [x for x in records if x.get("id") == data["marketId"] and "outcomes" in x]
    end = start + INTERVAL
    if (epoch(category["startsAt"]) != start or epoch(category["endsAt"]) != end
            or market["category"]["id"] != slug or not str(market["id"]).isdigit()
            or category["marketVariant"] != "CRYPTO_UP_DOWN"
            or category["resolutionProvider"] != "ATLAS" or data["priceFeedProvider"] != "ATLAS"
            or data["priceFeedSymbol"] != "BTCUSDT" or str(data["priceFeedId"]) != "1090"
            or SOURCE not in category["description"] or "greater than or equal" not in category["description"]):
        raise ValueError("Unexpected Predict.fun round or price source")
    nodes = [edge["node"] for edge in market["outcomes"]["edges"]]
    if len(nodes) != 2 or {x["name"]:x["index"] for x in nodes} != {"Up":1, "Down":2}:
        raise ValueError("Unexpected Predict.fun outcomes")
    info = dict(strategy=PERIOD, slug="predict.fun:"+slug, event_slug=slug, start=start, end=end,
                market_id=str(market["id"]), resolution_source=SOURCE, rules=category["description"],
                tokens={x["name"]:x["id"] for x in nodes})
    for key, name, boundary in (("start","priceToBeat",start), ("end","finalPrice",end)):
        price = data.get(key+"Price")
        if (type(price) in (int,float) and math.isfinite(price) and price > 0
                and data.get(key+"PricePublishTime") and epoch(data[key+"PricePublishTime"]) == boundary):
            info[name] = price
    active = (category["status"] == "OPEN" and market["status"] == "REGISTERED"
              and market["isTradingEnabled"] and not market.get("resolution")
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


def fetch_round(session, start):
    response = session.get("https://predict.fun/market/"+event_slug(start), timeout=(4, 8))
    response.raise_for_status()
    return parse_round(response.text, start)


def result(session, market):
    info, _, winner = fetch_round(session, market["start"])
    for key in ("slug", "market_id", "tokens", "start", "end"):
        if market[key] != info[key]:
            raise ValueError("Predict.fun settlement market changed")
    if winner:
        market.update(info)
        return winner, int(time.time())


def book(session, market, decision):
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
                fetched_at=time.time(), timestamp=timestamp)
