"""Cache Dukascopy bid/ask minute candles and selected hours of quote ticks."""

import argparse
import gzip
import json
import lzma
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from scripts.public_market_data import ROOT, save_bytes, save_csv


RAW = ROOT / "data/raw/dukascopy/metals-dollar"
PROCESSED = ROOT / "data/processed/dukascopy/metals-dollar"
FOREXSB_RAW = ROOT / "data/raw/forexsb/dukascopy-metals-1m"
YAHOO_RAW = ROOT / "data/raw/yahoo-finance/minute"
PUBLIC_PANEL = ROOT / "data/processed/forexsb-yahoo/metals-dollar"
FOREXSB_PANEL = ROOT / "data/processed/forexsb/metals"
URL_ROOT = "http://datafeed.dukascopy.com/datafeed"
FOREXSB_URL = "https://data.forexsb.com/datafeed"
INSTRUMENTS = {"gold": "XAUUSD", "silver": "XAGUSD", "dollar": "DOLLARIDXUSD"}
MINUTE_DTYPE = np.dtype([(name, ">f4" if name == "volume" else ">u4")
                         for name in ("offset", "open", "close", "low", "high", "volume")])
TICK_DTYPE = np.dtype([("offset", ">u4"), ("ask", ">u4"), ("bid", ">u4"),
                       ("ask_size", ">f4"), ("bid_size", ">f4")])
# These three instruments use three decimal places in the BI5 files.
PRICE_SCALE = 1000


def date_key(start, end):
    return f"{start}_{end}"


def get_bi5(asset, day, file, dtype):
    instrument = INSTRUMENTS[asset]
    key = f"{instrument}/{day.year:04d}/{day.month - 1:02d}/{day.day:02d}/{file}"
    path = RAW / key

    def decode(data):
        return np.frombuffer(lzma.decompress(data) if data else b"", dtype=dtype)

    if path.exists():
        return decode(path.read_bytes())
    for attempt in range(4):
        try:
            response = requests.get(f"{URL_ROOT}/{key}", timeout=(6, 15))
            if response.status_code == 404:
                return np.empty(0, dtype=dtype)
            if response.status_code in (403, 429):
                break
            response.raise_for_status()
            data = decode(response.content)
            if len(data):
                save_bytes(path, response.content)
            return data
        except (requests.RequestException, lzma.LZMAError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f"Dukascopy request failed for {key}: {error}") from error
            time.sleep(2**attempt)
    raise RuntimeError(f"Dukascopy returned HTTP {response.status_code} for {key}")


def read_minutes(asset, day, side):
    rows = get_bi5(asset, day, f"{side.upper()}_candles_min_1.bi5", MINUTE_DTYPE)
    offsets = rows["offset"].astype(int)
    if (len(offsets) and (offsets[-1] >= 86400 or np.any(offsets % 60)
                         or np.any(np.diff(offsets) <= 0))):
        raise ValueError(f"Invalid minute offsets for {asset} {day} {side}")
    end = pd.Timestamp(day, tz="UTC") + pd.to_timedelta(offsets + 60, unit="s")
    close = rows["close"].astype(float) / PRICE_SCALE
    return pd.Series(close, index=end, name=f"{asset}_{side}").where((rows["volume"] > 0) & (close > 0))


def read_ticks(asset, hour):
    rows = get_bi5(asset, hour.date(), f"{hour.hour:02d}h_ticks.bi5", TICK_DTYPE)
    offsets = rows["offset"].astype(int)
    if len(offsets) and (offsets[-1] >= 3600000 or np.any(np.diff(offsets) < 0)):
        raise ValueError(f"Invalid tick offsets for {asset} {hour}")
    valid = (rows["bid"] > 0) & (rows["ask"] >= rows["bid"])
    index = hour + pd.to_timedelta(offsets[valid], unit="ms")
    return pd.Series((rows["ask"][valid].astype(float) + rows["bid"][valid]) / (2 * PRICE_SCALE),
                     index=index, name=asset)


def download_minutes(start, end, workers):
    days = [start + timedelta(days=i) for i in range((end - start).days)]
    days = [day for day in days if day.weekday() < 5]
    tasks = [(asset, day, side) for day in days for asset in INSTRUMENTS for side in ("bid", "ask")]
    records, errors, series = [], [], {asset: [] for asset in INSTRUMENTS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(read_minutes, asset, day, side): (asset, day, side) for asset, day, side in tasks}
        for count, job in enumerate(as_completed(jobs), 1):
            asset, day, side = jobs[job]
            try:
                values = job.result()
            except (RuntimeError, ValueError) as error:
                errors.append(str(error))
                records.append((day, asset, side, 0, 0, str(error)))
            else:
                records.append((day, asset, side, len(values), values.count(), ""))
                series[asset].append(values)
            if count % 60 == 0 or count == len(jobs):
                print(f"Dukascopy minutes {count}/{len(jobs)} ({len(errors)} request errors)", flush=True)
    dest = PROCESSED / date_key(start, end)
    save_csv(dest / "minute_coverage.csv", ("date", "asset", "side", "bars", "positive_volume_bars", "error"),
             sorted(records))
    columns = []
    for asset, pieces in series.items():
        sides = []
        for side in ("bid", "ask"):
            found = [part for part in pieces if part.name == f"{asset}_{side}" and len(part)]
            if not found:
                raise RuntimeError(f"No {asset} {side} minute data. See {dest.relative_to(ROOT)}/minute_coverage.csv")
            sides.append(pd.concat(found).sort_index())
        quotes = pd.concat(sides, axis=1)
        quotes[asset] = quotes.mean(axis=1, skipna=False).where(quotes.iloc[:, 0] <= quotes.iloc[:, 1])
        columns.append(quotes)
    panel = pd.concat(columns, axis=1).sort_index().rename_axis("available_at_utc")
    save_csv(dest / "midpoints_1m.csv.gz", (panel.index.name, *panel.columns),
             panel.itertuples(index=True, name=None))
    return dest


def forexsb_file(name, route):
    cache = FOREXSB_RAW / name
    if cache.is_file():
        return gzip.decompress(cache.read_bytes())
    response = requests.get(f"{FOREXSB_URL}/{route}", timeout=(8, 30))
    response.raise_for_status()
    body = response.content
    raw = gzip.decompress(body) if body.startswith(b"\x1f\x8b") else body
    save_bytes(cache, gzip.compress(raw))
    return raw


def forexsb_close(asset, scale):
    symbol = INSTRUMENTS[asset]
    file = f"{symbol}1.lb.gz"
    raw = forexsb_file(file, f"data/dukascopy/{file}")
    rows = np.frombuffer(raw, dtype="<i4").reshape(-1, 7)
    stamp = pd.to_datetime(946684800 + 60 * (rows[:, 0].astype("int64") + 1), unit="s", utc=True)
    if stamp.has_duplicates or not stamp.is_monotonic_increasing:
        raise ValueError(f"Invalid ForexSB minute timestamps for {symbol}")
    close = pd.Series(rows[:, 4] / scale, index=stamp, name=asset)
    return close.where((rows[:, 5] > 0) & (close > 0)), pd.Series(rows[:, 6] / scale, index=stamp)


def read_yahoo(symbol, start, end):
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    cache = YAHOO_RAW / symbol / f"{start.date()}_{end.date()}.json.gz"
    if cache.is_file():
        payload = json.loads(gzip.decompress(cache.read_bytes()))
    else:
        response = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"period1": int(start.timestamp()), "period2": int(end.timestamp()), "interval": "1m"},
            timeout=(8, 30), headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        payload = response.json()
    result = payload["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    if result["meta"]["symbol"] != symbol or result["meta"]["dataGranularity"] != "1m":
        raise ValueError(f"Unexpected Yahoo chart metadata for {symbol}")
    ts = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    values = pd.DataFrame(quote, index=ts)
    values = values.loc[(ts >= start) & (ts < end) & (ts == ts.floor("min"))].sort_index()
    if values.empty or values.index.has_duplicates:
        raise ValueError(f"Invalid minute history for {symbol} {start.date()}")
    if not cache.is_file():
        save_bytes(cache, gzip.compress(json.dumps(payload).encode()))
    return values.set_axis(values.index + pd.Timedelta(minutes=1)).rename_axis("available_at_utc")


def yahoo_minutes(symbol, start, end):
    chunks = [(day, min(day + timedelta(days=6), end))
              for day in (start + timedelta(days=6 * i) for i in range(((end - start).days + 5) // 6))]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda pair: read_yahoo(symbol, *pair), chunks))
    bars = pd.concat(results).sort_index()
    if bars.index.has_duplicates:
        raise ValueError(f"Overlapping Yahoo chunks for {symbol}")
    return bars


def download_public_panel(start, end, include_dollar):
    metadata = json.loads(forexsb_file("dukascopy.json.gz", "info/dukascopy.json.gz"))
    closes = []
    for asset in ("gold", "silver"):
        close, spread = forexsb_close(asset, metadata[INSTRUMENTS[asset]]["priceScale"])
        closes.extend([close, spread.rename(f"{asset}_spread")])
    if include_dollar:
        dollar = yahoo_minutes("DX-Y.NYB", start, end)
        closes.append(dollar.close.where(dollar.close.gt(0)).rename("dollar"))
    panel = pd.concat(closes, axis=1).sort_index().rename_axis("available_at_utc")
    panel = panel.loc[(panel.index > pd.Timestamp(start, tz="UTC")) & (panel.index < pd.Timestamp(end, tz="UTC"))]
    required = ["gold", "silver", "dollar"] if include_dollar else ["gold", "silver"]
    if panel[required].dropna().empty:
        raise ValueError("No overlapping minute data for the selected sources")
    dest = (PUBLIC_PANEL if include_dollar else FOREXSB_PANEL) / date_key(start, end)
    save_csv(dest / "closes_1m.csv.gz", (panel.index.name, *panel.columns), panel.itertuples(index=True, name=None))
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="Exclusive UTC date")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--source", choices=("dukascopy", "forexsb-yahoo", "forexsb"), default="dukascopy")
    args = parser.parse_args()
    if args.end <= args.start or args.workers <= 0:
        parser.error("Use an ordered date range and a positive worker count")
    if args.source == "dukascopy":
        dest = download_minutes(args.start, args.end, args.workers)
    else:
        dest = download_public_panel(args.start, args.end, include_dollar=args.source == "forexsb-yahoo")
    print(dest.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
