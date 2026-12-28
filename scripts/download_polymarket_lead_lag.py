"""Download minute CLOB token price history for aligned crypto Up/Down rounds."""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product

from scripts.public_market_data import ROOT, fetch_json, save_bytes, save_csv, utc


GAMMA = "https://gamma-api.polymarket.com/events/keyset"
HISTORY = "https://data-api.polymarket.com/v2/prices-history"
RAW = ROOT / "data/raw/polymarket/crypto-lead-lag"
PROCESSED = ROOT / "data/processed/polymarket/crypto-lead-lag"
PERIODS = {"15m": 900, "1h": 3600}
SERIES = {
    "BTC": {"15m": 10192, "1h": 10114},
    "ETH": {"15m": 10191, "1h": 10117},
    "SOL": {"15m": 10423, "1h": 10122},
    "XRP": {"15m": 10422, "1h": 10123},
    "DOGE": {"15m": 11328, "1h": 11287},
    "BNB": {"15m": 11330, "1h": 11291},
    "HYPE": {"15m": 11329, "1h": 11289},
}


def epoch(value):
    return int(datetime.fromisoformat(value).timestamp())


def day(value):
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def date_range(start, end):
    if start >= end:
        raise ValueError("The end date must follow the start date")
    return f"{utc(start)[:10]}_{utc(end)[:10]}"


def market_record(market, asset, period, stamp):
    duration = PERIODS[period]
    slug = market["slug"]
    if (slug != f"{asset.lower()}-updown-{period}-{stamp}" or stamp % duration
            or epoch(market["eventStartTime"]) != stamp or epoch(market["endDate"]) != stamp + duration):
        raise ValueError(f"Unexpected Gamma window for {slug}")
    tokens = dict(zip(json.loads(market["outcomes"]), json.loads(market["clobTokenIds"])))
    if set(tokens) != {"Up", "Down"} or not all(tokens.values()):
        raise ValueError(f"Unexpected outcome tokens for {slug}")
    return {
        "asset": asset, "period": period, "market_slug": slug, "start": stamp,
        "end": stamp + duration, "condition_id": market["conditionId"],
        "up_token_id": tokens["Up"], "down_token_id": tokens["Down"],
        "resolution_source": market.get("resolutionSource") or "",
    }


def catalog(task):
    asset, period, start, end = task
    query = {
        "series_id": SERIES[asset][period], "closed": "any", "limit": 100,
        "end_date_min": utc(start), "end_date_max": utc(end),
        "order": "endDate", "ascending": "true",
    }
    markets = {}
    cursors = set()
    prefix = f"{asset.lower()}-updown-{period}-"
    while True:
        result = fetch_json(GAMMA, query)
        for event in result["events"]:
            for market in event.get("markets", []):
                slug = market["slug"]
                suffix = slug.removeprefix(prefix)
                if suffix == slug or not suffix.isdigit():
                    continue
                stamp = int(suffix)
                if not start <= stamp < end:
                    continue
                record = market_record(market, asset, period, stamp)
                if markets.setdefault(stamp, record) != record:
                    raise ValueError(f"Conflicting market metadata for {slug}")
        cursor = result.get("next_cursor")
        if not cursor:
            break
        if cursor in cursors:
            raise ValueError(f"Gamma repeated its cursor for {asset} {period}")
        cursors.add(cursor)
        query["after_cursor"] = cursor
    return markets


def minute_history(market):
    file = RAW / "data-api-v2-60s" / market["period"] / market["asset"] / (
        f"{market['market_slug']}.json.gz"
    )
    start, end, token = market["start"], market["end"], market["up_token_id"]
    if file.exists():
        cached = json.loads(gzip.decompress(file.read_bytes()))
        if cached["token_id"] == token:
            return cached["points"]
    result = fetch_json(HISTORY, {"token_id": token, "start": start, "end": end, "bucket_seconds": 60})
    if result["pagination"].get("next_cursor"):
        raise ValueError(f"Unexpected history pagination for {market['market_slug']}")
    points = result["data"]
    if points:
        payload = {"token_id": token, "points": points}
        save_bytes(file, gzip.compress(json.dumps(payload).encode()))
    return points


def eligible_prices(points, market):
    prices = {}
    for point in points:
        stamp, price = int(point["timestamp"]), float(point["price"])
        if point["resolution_seconds"] != 60 or stamp % 60 or not market["start"] <= stamp < market["end"]:
            continue
        if not 0 <= price <= 1 or prices.setdefault(stamp, price) != price:
            raise ValueError(f"Invalid or conflicting minute price for {market['market_slug']} at {stamp}")
    return sorted(prices.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=day, help="Inclusive UTC date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, type=day, help="Exclusive UTC date (YYYY-MM-DD)")
    parser.add_argument("--assets", nargs="+", choices=SERIES, default=list(SERIES))
    parser.add_argument("--periods", nargs="+", choices=PERIODS, default=list(PERIODS))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.end > datetime.now(timezone.utc).timestamp():
        parser.error("--end must be in the past")
    key = date_range(args.start, args.end)
    dest = PROCESSED / f"data-api-v2-60s_{key}"
    selections = list(product(dict.fromkeys(args.assets), dict.fromkeys(args.periods)))
    tasks = [(asset, period, args.start, args.end) for asset, period in selections]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        catalogs = dict(zip(selections, pool.map(catalog, tasks)))
        markets = [market for group in catalogs.values() for market in group.values()]
        print(f"Gamma: {len(markets)} markets", flush=True)
        jobs = {pool.submit(minute_history, market): market for market in markets}
        histories, errors = {}, []
        for count, job in enumerate(as_completed(jobs), 1):
            market = jobs[job]
            slug = market["market_slug"]
            try:
                histories[slug] = eligible_prices(job.result(), market)
            except Exception as error:
                errors.append((slug, str(error)))
            if count % 300 == 0 or count == len(jobs):
                print(f"History: {count}/{len(jobs)}, {len(errors)} errors", flush=True)
    market_rows, price_rows = [], []
    for (asset, period), group in catalogs.items():
        duration = PERIODS[period]
        for start in range(args.start, args.end, duration):
            market = group.get(start)
            if market is None:
                market_rows.append((asset, period, utc(start), utc(start + duration), "", "", "", "", "",
                                    "missing_market", 0))
                continue
            slug = market["market_slug"]
            prices = histories.get(slug, [])
            status = "ok" if prices else ("empty_history" if slug in histories else "history_error")
            market_rows.append((asset, period, utc(start), utc(start + duration), slug, market["condition_id"],
                                market["up_token_id"], market["down_token_id"], market["resolution_source"],
                                status, len(prices)))
            price_rows.extend((asset, period, utc(start), slug, utc(stamp), utc(stamp + 60), price)
                              for stamp, price in prices)
    save_csv(dest / "markets.csv", ("asset", "period", "window_start_utc", "window_end_utc", "market_slug",
                                   "condition_id", "up_token_id", "down_token_id", "resolution_source",
                                   "status", "minute_points"), market_rows)
    save_csv(dest / "up_prices_1m.csv.gz", ("asset", "period", "window_start_utc", "market_slug",
                                           "timestamp_utc", "available_at_utc", "up_price"), price_rows)
    save_csv(dest / "download_errors.csv", ("market_slug", "error"), sorted(errors))
    print(f"{len(price_rows)} minute prices: {dest.relative_to(ROOT)}", flush=True)
    if errors or not price_rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
