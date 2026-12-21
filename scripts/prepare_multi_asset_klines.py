"""Download Binance USD-M perpetual and Chainlink TWAP K-lines for seven assets."""
import argparse
import csv
import io
import json
import math
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Lock
from zipfile import ZipFile

from scripts.public_market_data import ASSETS, ROOT, fetch, fetch_json, save_bytes, save_csv, save_json, utc


BINANCE_BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BINANCE_ARCHIVE = "https://data.binance.vision"
BINANCE_DEST = ROOT / "data/processed/binance/usdm"
CHAINLINK_REPO = "MostafaRoohy/Project_CandleFetcher"
CHAINLINK_ARCHIVE = "candleset/polymarket/chainlink_twap_60s"
CHAINLINK_DEST = ROOT / "data/processed/chainlink/twap60/multi-asset"
CHAINLINK_API = "https://polymarket.com/api/chainlink-candles"
CHAINLINK_RATE_LOCK = Lock()
next_chainlink_request = 0.0
CANDLE_COLUMNS = ("timestamps", "open", "high", "low", "close", "volume", "amount",
                  "open_time_ms", "close_time_ms", "available_at_utc", "trade_count")


def binance_keys(freq, symbol, interval, after=None):
    prefix = f"data/futures/um/{freq}/klines/{symbol}/{interval}/"
    if after and freq == "daily":
        after = f"{prefix}{symbol}-{interval}-{after}.zip"
    params = {"list-type": 2, "prefix": prefix}
    if after:
        params["start-after"] = after
    while True:
        listing = ET.fromstring(fetch(BINANCE_BUCKET, params))
        yield from (node.text for node in listing.findall(".//{*}Key") if node.text.endswith(".zip"))
        cursor = listing.findtext("{*}NextContinuationToken")
        if not cursor:
            return
        params["continuation-token"] = cursor


def read_binance_file(item):
    key, step = item
    archive_path = ROOT / "data/raw/binance" / key.removeprefix("data/futures/")
    if not archive_path.exists():
        payload = fetch(f"{BINANCE_ARCHIVE}/{key}")
        with ZipFile(io.BytesIO(payload)) as archive:
            assert archive.testzip() is None, key
        save_bytes(archive_path, payload)
    with ZipFile(archive_path) as archive, archive.open(archive.namelist()[0]) as content:
        for row in csv.reader(io.TextIOWrapper(content, encoding="utf-8")):
            if not row or not row[0].isdigit():
                continue
            start, end = int(row[0]), int(row[6])
            assert end == start + step * 1000 - 1 and start % (step * 1000) == 0, (key, start, end)
            yield start, end, row[1:6], row[7], row[8]


def binance_tail(symbol, interval, start, end):
    target = ROOT / "data/raw/binance/um/rest" / symbol / interval / f"{start}-{end}.json"
    if target.exists():
        return json.loads(target.read_bytes())
    params = {"symbol": symbol, "interval": interval, "startTime": start,
              "endTime": end-1, "limit": 1000}
    errors = []
    for host in ("fapi.binance.com", "www.binance.com"):
        try:
            rows = fetch_json(f"https://{host}/fapi/v1/klines", params)
            if not rows:
                raise ValueError(f"{host} returned no recent candles")
            save_json(target, rows)
            return rows
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(str(error))
    raise RuntimeError("; ".join(errors))


def binance(symbol, interval):
    period = int(interval[:-1]) * 3600
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    monthly = list(binance_keys("monthly", symbol, interval))
    last_month = monthly[-1][-11:-4] if monthly else None
    daily = [key for key in binance_keys("daily", symbol, interval,
                                        f"{last_month}-01" if last_month else None)
             if (last_month is None or key[-14:-7] > last_month) and key[-14:-4] < today]
    candles = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for rows in pool.map(lambda key: list(read_binance_file((key, period))), monthly + daily):
            candles.update((row[0], row) for row in rows)
    stamps = sorted(candles)
    if not stamps:
        raise ValueError(f"No Binance archive files for {symbol} {interval}")
    archived_first = stamps[0]
    previous = ROOT / f"data/binance_{symbol.lower()}_perp_{interval}.csv"
    if previous.is_file():
        with previous.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                start = int(row["open_time_ms"])
                if start < archived_first:
                    candles[start] = (start, int(row["close_time_ms"]),
                                      [row[key] for key in CANDLE_COLUMNS[1:6]],
                                      row["amount"], row["trade_count"])
        stamps = sorted(candles)
    gap_days = {utc(stamp//1000)[:10] for left, right in zip(stamps, stamps[1:])
                for stamp in range(left+period*1000, right, period*1000)}
    for day in sorted(gap_days):
        key = f"data/futures/um/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{day}.zip"
        try:
            for row in read_binance_file((key, period)):
                candles.setdefault(row[0], row)
        except RuntimeError as error:
            if not str(error).startswith("404 "):
                raise
    step = period * 1000
    tail_end = int(datetime.now(timezone.utc).timestamp()*1000)//step*step
    tail_start = stamps[-1] + step
    tail_error = None
    if tail_start < tail_end:
        try:
            rows = binance_tail(symbol, interval, tail_start, tail_end)
            for row in rows:
                start, end = int(row[0]), int(row[6])
                assert tail_start <= start < tail_end and end == start + step - 1
                candles[start] = (start, end, row[1:6], row[7], row[8])
        except (OSError, ValueError, RuntimeError) as error:
            tail_error = str(error)
            print(f"{symbol} {interval} REST tail: {tail_error}", flush=True)
    stamps = sorted(candles)
    missing = sum((right - left) // (period * 1000) - 1 for left, right in zip(stamps, stamps[1:]))
    target = BINANCE_DEST / f"binance_{symbol.lower()}_perp_{interval}.csv"
    save_csv(target, CANDLE_COLUMNS,
             ((utc(start//1000), *ohlcv, quote, start, end, utc((end+1)//1000), count)
              for start, end, ohlcv, quote, count in (candles[t] for t in stamps)))
    result = {"path": str(target.relative_to(ROOT)), "rows": len(stamps), "first_utc": utc(stamps[0]//1000),
              "end_utc": utc(stamps[-1]//1000+period), "missing_candles_between_first_last": missing,
              "monthly_archives": len(monthly), "daily_archives": len(daily), "rest_tail_error": tail_error}
    print(symbol, interval, result, flush=True)
    return result


def prices(row):
    values = tuple(float(row[key]) for key in ("open", "high", "low", "close"))
    assert all(math.isfinite(value) and value > 0 for value in values)
    assert values[1] >= max(values) and values[2] <= min(values), row
    return values


def chainlink_archive(coin, revision, minutes):
    directory = ROOT / "data/raw/chainlink/candlefetcher" / revision
    target = directory / f"{coin}_M{minutes:02}.csv"
    if not target.exists():
        archive = f"https://huggingface.co/datasets/{CHAINLINK_REPO}/resolve/{revision}/{CHAINLINK_ARCHIVE}/{coin}/{target.name}"
        save_bytes(target, fetch(archive))
    with target.open(newline="", encoding="utf-8") as stream:
        return {int(float(row["timestamp"])): prices(row) for row in csv.DictReader(stream)}


def chainlink_page(item):
    global next_chainlink_request
    coin, stamp, minutes = item
    directory = ROOT / f"data/raw/chainlink/polymarket-twap60-{minutes}m" / coin
    cached = directory / f"{stamp}.json"
    if cached.exists():
        page = json.loads(cached.read_bytes())
    else:
        params = {"symbol": coin, "interval": f"{minutes}m", "limit": 30, "twapEnabled": "true",
                  "twapLookbackSeconds": 60, "endTime": stamp*1000 - 1}
        with CHAINLINK_RATE_LOCK:
            delay = next_chainlink_request - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            next_chainlink_request = time.monotonic()+0.8
        page = fetch_json(CHAINLINK_API, params)["candles"]
        save_json(cached, page)
    return {row["time"]: prices(row) for row in page if stamp - 30*minutes*60 <= row["time"] < stamp}


def chainlink(coin, revision, as_of, minutes):
    step = minutes*60
    archive = chainlink_archive(coin, revision, minutes)
    archive_end = max(archive) + step
    end = int(as_of.timestamp()) // step * step
    api_floor = (end - 29 * 86400) // step * step
    begin = max(api_floor, min(end, archive_end) - 6*step)
    tail = {}
    failures = []
    for cutoff in range(end, begin, -30*step):
        try:
            page = chainlink_page((coin, cutoff, minutes))
            tail.update(page)
        except RuntimeError as error:
            failures.append({"cutoff_utc": utc(cutoff), "error": str(error)})
            print(f"{coin} Chainlink {utc(cutoff)}: {error}", flush=True)
            if str(error).startswith("429 "):
                time.sleep(60)
    combined = {stamp: row for stamp, row in (archive | tail).items() if stamp < end}
    if not combined:
        raise ValueError(f"No Chainlink data for {coin}")
    repaired = 0
    if minutes == 15:
        # Some 15-minute pages omit a span that the 5-minute feed still has.
        missing = {stamp for stamp in range(max(min(combined), api_floor), end, step)
                   if stamp not in combined}
        fine = {}
        while missing:
            first = min(missing)
            cutoff = min(end, first + 30*300)
            try:
                fine.update(chainlink_page((coin, cutoff, 5)))
            except RuntimeError as error:
                failures.append({"cutoff_utc": utc(cutoff), "error": str(error)})
            attempted = {stamp for stamp in missing if stamp < cutoff}
            for stamp in sorted(attempted):
                parts = [fine.get(stamp + offset) for offset in range(0, step, 300)]
                if all(part is not None for part in parts):
                    combined[stamp] = (parts[0][0], max(part[1] for part in parts),
                                       min(part[2] for part in parts), parts[-1][3])
                    repaired += 1
            missing.difference_update(attempted)
    counts = {}
    for hours in (None, 1, 4):
        period = step if hours is None else hours * 3600
        groups = {}
        for stamp in sorted(combined):
            groups.setdefault(stamp // period * period, []).append(combined[stamp])
        rows = []
        for stamp, group in groups.items():
            if len(group) != period // step:
                continue
            values = group[0][0], max(x[1] for x in group), min(x[2] for x in group), group[-1][3]
            rows.append((utc(stamp), *values, 0, 0, stamp*1000, (stamp+period)*1000-1,
                         utc(stamp+period), ""))
        interval = f"{minutes}m" if hours is None else f"{hours}h"
        target = CHAINLINK_DEST / f"chainlink_{coin.lower()}usd_twap60_{interval}.csv"
        save_csv(target, CANDLE_COLUMNS, rows)
        counts[interval] = {"path": str(target.relative_to(ROOT)), "rows": len(rows),
                            "first_utc": rows[0][0], "end_utc": rows[-1][9],
                            "missing_candles_between_first_last": (rows[-1][7] - rows[0][7])//(period*1000)+1-len(rows)}
    result = {"input_interval": f"{minutes}m", "archive_first_utc": utc(min(archive)), "archive_through_utc": utc(archive_end),
              "website_first_utc": utc(min(tail)) if tail else None,
              "archive_website_overlap": len(archive.keys() & tail.keys()), "candles": counts,
              "repaired_15m_from_5m": repaired, "failed_pages": failures}
    print(coin, "Chainlink", counts, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("binance", "chainlink"))
    parser.add_argument("--until", help="UTC cutoff for Chainlink downloads")
    parser.add_argument("--chainlink-minutes", type=int, choices=(5, 15), default=15)
    args = parser.parse_args()
    if args.source == "binance":
        data = {}
        for coin in ASSETS:
            data[coin] = {interval: binance(f"{coin}USDT", interval) for interval in ("1h", "4h")}
        save_json(BINANCE_DEST / "coverage.json", {"source": BINANCE_ARCHIVE, "assets": data})
    else:
        revision = fetch_json(f"https://huggingface.co/api/datasets/{CHAINLINK_REPO}")["sha"]
        now = datetime.fromisoformat(args.until) if args.until else datetime.now(timezone.utc)
        with ThreadPoolExecutor(max_workers=2) as pool:
            data = dict(zip(ASSETS, pool.map(lambda coin: chainlink(coin, revision, now, args.chainlink_minutes), ASSETS)))
        save_json(CHAINLINK_DEST / "coverage.json",
                  {"archive": CHAINLINK_REPO, "revision": revision, "website": CHAINLINK_API, "assets": data})


if __name__ == "__main__":
    main()
