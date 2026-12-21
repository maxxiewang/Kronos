"""Collect Polymarket BTC/ETH/SOL/DOGE/XRP/BNB/HYPE 4h markets, prices and minute trade bars."""
import argparse
import csv
import gzip
import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from functools import partial
from zipfile import ZipFile

from scripts.public_market_data import ASSETS, ROOT, fetch_json, save_bytes, save_csv, save_json, utc


GAMMA = "https://gamma-api.polymarket.com/events/keyset"
DATA = "https://data-api.polymarket.com/v2"
SERIES = dict(zip(ASSETS, (10331, 10332, 10333, 11331, 10327, 11332, 11333)))
DEST = ROOT / "data/processed/polymarket/crypto-4h"
RAW = ROOT / "data/raw/polymarket/crypto-4h"
BTC_ARCHIVE = ROOT / "data/raw/polymarket/btc-4h/polymarket-btc-4h-minute-backtest.zip"
MARKET_COLUMNS = ("market_slug", "condition_id", "window_start_utc", "window_end_utc",
                  "winner", "resolved_at_utc", "up_token_id", "down_token_id",
                  "settlement_source", "official_points", "official_paired_minutes",
                  "trade_minutes", "trade_paired_minutes", "trade_count")
MINUTE_COLUMNS = ("market_slug", "timestamp_utc", "available_at_utc", "minute_from_start")
OFFICIAL_COLUMNS = (*MINUTE_COLUMNS, "up_price", "down_price", "source")
TRADE_COLUMNS = (*MINUTE_COLUMNS, "up_open", "up_high", "up_low", "up_close", "up_trade_count",
                 "up_volume_shares", "up_volume_usd", "down_open", "down_high", "down_low",
                 "down_close", "down_trade_count", "down_volume_shares", "down_volume_usd", "source")


def parse_time(stamp):
    return int(datetime.fromisoformat(stamp).timestamp())


def market_list(coin, cutoff, work):
    catalog = work / coin / "markets.json.gz"
    if catalog.exists():
        return json.loads(gzip.decompress(catalog.read_bytes()))
    markets = {}
    cursor = None
    prefix = f"{coin.lower()}-updown-4h-"
    request = {"series_id": SERIES[coin], "closed": "any", "limit": 100,
               "order": "startTime", "ascending": "true"}
    while True:
        page = fetch_json(GAMMA, request | ({"after_cursor": cursor} if cursor else {}))
        for event in page["events"]:
            for market in event.get("markets", []):
                slug = market["slug"]
                if not slug.startswith(prefix) or not slug[len(prefix):].isdigit():
                    continue
                start, end = int(slug[len(prefix):]), parse_time(market["endDate"])
                if end > cutoff:
                    continue
                sides = json.loads(market["outcomes"])
                token_ids = json.loads(market["clobTokenIds"])
                tokens = dict(zip(sides, token_ids))
                if set(tokens) != {"Up", "Down"}:
                    raise ValueError(f"Missing binary outcome IDs for {slug}")
                payouts = dict(zip(sides, map(float, json.loads(market.get("outcomePrices") or "[]"))))
                winner = next((side for side, payout in payouts.items()
                               if payout == 1 and payouts.get(("Down" if side == "Up" else "Up")) == 0), "")
                if not market.get("closed"):
                    winner = ""
                entry = (slug, market["conditionId"].lower(), start, end, winner,
                         market.get("closedTime") or "", tokens["Up"], tokens["Down"],
                         market.get("resolutionSource") or "")
                markets[slug] = entry
        next_cursor = page.get("next_cursor")
        if not next_cursor:
            break
        if next_cursor == cursor:
            raise ValueError(f"Gamma repeated its cursor for {coin}")
        cursor = next_cursor
    data = sorted(markets.values(), key=lambda market: (market[2], market[0]))
    if not data:
        raise ValueError(f"No Polymarket 4h markets returned for {coin}")
    save_bytes(catalog, gzip.compress(json.dumps(data).encode()))
    print(f"{coin} catalog: {len(data)} markets {utc(data[0][2])} to {utc(data[-1][3])}", flush=True)
    return data


def old_btc_rows():
    if not BTC_ARCHIVE.is_file():
        return set(), [], []
    with ZipFile(BTC_ARCHIVE) as archive:
        with archive.open("markets.csv") as stream:
            examined = {row["market_slug"] for row in csv.DictReader(io.TextIOWrapper(stream, "utf-8"))}
        rows = []
        for name in ("official_prices_1m.csv", "trade_bars_1m.csv"):
            with archive.open(name) as stream:
                rows.append([(*row, "local_btc_archive")
                             for row in list(csv.reader(io.TextIOWrapper(stream, "utf-8")))[1:]])
    return examined, *rows


def minute_fields(market, stamp):
    slug, _, start, *_ = market
    return slug, utc(stamp), utc(stamp+60), (stamp-start)//60


def official_batch(batch, path):
    if path.exists():
        return path
    output = []
    for market in batch:
        _, _, start, end, _, _, up, down, _ = market
        prices = {}
        for side_index, token in enumerate((up, down)):
            response = fetch_json(DATA + "/prices-history", {"token_id": token, "start": start,
                                  "end": end, "bucket_seconds": 60, "limit": 1000})
            if response["pagination"].get("next_cursor"):
                raise ValueError(f"Unexpected extra price history page for {market[0]}")
            for row in response["data"]:
                stamp = row["timestamp"]
                if row["resolution_seconds"] != 60 or not start <= stamp < end or stamp % 60:
                    continue
                row_values = prices.setdefault(stamp, ["", ""])
                row_values[side_index] = row["price"]
        output.extend((*minute_fields(market, stamp), *prices[stamp], "data_api_v2_60s")
                      for stamp in sorted(prices))
    save_csv(path, OFFICIAL_COLUMNS, output)
    return path


def trade_batch(batch, path):
    if path.exists():
        return path
    market_index = {market[1]: market for market in batch}
    earliest = min(market[2] for market in batch)
    params = {"condition": ",".join(market_index), "limit": 1000, "taker_only": "true"}
    bars = {}
    cursor = None
    while True:
        response = fetch_json(DATA + "/trades", params | ({"cursor": cursor} if cursor else {}))
        for row in response["data"]:
            market = market_index[row["condition_id"].lower()]
            ts = row["timestamp"]
            if not market[2] <= ts < market[3]:
                continue
            side = row.get("outcome")
            if side not in ("Up", "Down"):
                side = {market[6]: "Up", market[7]: "Down"}.get(row.get("token_id"))
            if side is None:
                continue
            key = row["condition_id"].lower(), ts//60*60, side
            price, size = row["price"], row["size"]
            if key not in bars:
                bars[key] = [price, price, price, price, 1, size, price*size, ts, ts]
                continue
            bar = bars[key]
            if ts <= bar[7]:
                bar[0], bar[7] = price, ts
            if ts > bar[8]:
                bar[3], bar[8] = price, ts
            bar[1], bar[2] = max(bar[1], price), min(bar[2], price)
            bar[4] += 1
            bar[5] += size
            bar[6] += price*size
        next_cursor = response["pagination"].get("next_cursor")
        if not next_cursor or (response["data"] and response["data"][-1]["timestamp"] < earliest):
            break
        if next_cursor == cursor:
            raise ValueError(f"Trade cursor repeated for {batch[0][0]}")
        cursor = next_cursor
    output = []
    by_market = sorted({(condition, stamp) for condition, stamp, _ in bars},
                       key=lambda key: (market_index[key[0]][2], key[1]))
    for condition, stamp in by_market:
        values = []
        for side in ("Up", "Down"):
            bar = bars.get((condition, stamp, side))
            values.extend(bar[:7] if bar else ("", "", "", "", 0, 0, 0))
        output.append((*minute_fields(market_index[condition], stamp), *values, "data_api_v2_trades"))
    save_csv(path, TRADE_COLUMNS, output)
    return path


def run_batches(catalogs, work, mode, examined, cutoff, workers):
    tasks = {}
    size = 3 if mode == "official" else 12
    fetch_batch = official_batch if mode == "official" else trade_batch
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for coin, markets in catalogs.items():
            selected = [market for market in markets if (market[3] > cutoff if mode == "official"
                        else coin != "BTC" or market[0] not in examined)]
            for index in range(0, len(selected), size):
                batch = selected[index:index+size]
                path = work / coin / mode / f"{batch[0][2]}-{batch[-1][2]}-{len(batch)}.csv.gz"
                tasks[pool.submit(fetch_batch, batch, path)] = (coin, path)
        results = {coin: [] for coin in catalogs}
        failures = []
        for count, job in enumerate(as_completed(tasks), 1):
            coin, path = tasks[job]
            try:
                results[coin].append(job.result())
            except Exception as error:
                failures.append({"asset": coin, "file": str(path.relative_to(ROOT)), "error": str(error)})
                print(f"{mode} {coin} failed {path.name}: {error}", flush=True)
            if count % 40 == 0 or count == len(tasks):
                print(f"{mode}: {count}/{len(tasks)} batches complete, {len(failures)} failed", flush=True)
    return results, failures


def read_batches(paths):
    for path in sorted(paths):
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            stream.readline()
            yield from csv.reader(stream)


def export(coin, markets, version, official, trades):
    destination = DEST / coin.lower()
    market_ids = {market[0] for market in markets}
    market_order = {market[0]: market[2] for market in markets}

    def merge_rows(archived, paths):
        rows = {(row[0], row[1]): row for row in archived if row[0] in market_ids}
        rows.update(((row[0], row[1]), row) for row in read_batches(paths))
        return sorted(rows.values(), key=lambda row: (market_order[row[0]], row[1], row[0]))

    old_official, old_trades = version
    # Fine-grained official history expires upstream. Keep earlier local observations.
    previous_official = destination / "official_prices_1m.csv.gz"
    if previous_official.exists():
        old_official = [*old_official, *read_batches([previous_official])]
    direct = merge_rows(old_official, official)
    fills = merge_rows(old_trades, trades)
    metrics = {market[0]: [0, 0, 0, 0, 0] for market in markets}
    for row in direct:
        totals = metrics[row[0]]
        totals[0] += 1
        totals[1] += bool(row[4] != "" and row[5] != "")
    for row in fills:
        totals = metrics[row[0]]
        totals[2] += 1
        totals[3] += bool(row[7] != "" and row[14] != "")
        totals[4] += int(row[8] or 0)+int(row[15] or 0)
    save_csv(destination / "official_prices_1m.csv.gz", OFFICIAL_COLUMNS, direct)
    save_csv(destination / "trade_bars_1m.csv.gz", TRADE_COLUMNS, fills)
    save_csv(destination / "markets.csv", MARKET_COLUMNS,
             ((market[0], market[1], utc(market[2]), utc(market[3]), *market[4:], *metrics[market[0]])
              for market in markets))
    points = lambda rows: {"rows": len(rows), "markets": len({row[0] for row in rows}),
                          "first_utc": min((row[1] for row in rows), default=None),
                          "last_utc": max((row[1] for row in rows), default=None)}
    summary = {"markets": len(markets), "with_official_winner": sum(bool(market[4]) for market in markets),
               "first_open_utc": utc(markets[0][2]), "last_end_utc": max(utc(market[3]) for market in markets),
               "official_1m": points(direct), "trade_bars_1m": points(fills),
               "trade_fills": sum(row[4] for row in metrics.values())}
    save_json(destination / "coverage.json", summary)
    print(coin, summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", default=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00:00Z"),
                        help="Only collect markets with end time at or before this UTC cutoff")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    end = parse_time(args.until)
    run_id = datetime.fromtimestamp(end, timezone.utc).strftime("%Y%m%dT%H%MZ")
    raw = RAW / run_id
    work = DEST / ".chunks" / run_id
    with ThreadPoolExecutor(max_workers=7) as pool:
        markets = dict(zip(ASSETS, pool.map(partial(market_list, cutoff=end, work=raw), ASSETS)))
    examined, old_official, old_trade = old_btc_rows()
    direct, direct_errors = run_batches(markets, work, "official", examined, end-11*86400, args.workers)
    histories, trade_errors = run_batches(markets, work, "trades", examined, 0, args.workers)
    result = {coin: export(coin, catalog, (old_official, old_trade) if coin=="BTC" else ([], []),
                           direct[coin], histories[coin]) for coin, catalog in markets.items()}
    failures = direct_errors + trade_errors
    save_json(DEST / "coverage.json", {"as_of_utc": utc(end), "assets": result, "failures": failures})
    if failures:
        raise SystemExit(f"{len(failures)} batches failed; restart with --until {args.until} to retry")


if __name__ == "__main__":
    main()
