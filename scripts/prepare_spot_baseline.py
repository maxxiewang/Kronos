"""Download checksum-verified Binance BTCUSDT spot minutes and build UTC close-labelled bars."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from public_market_data import ROOT, fetch, save_bytes

COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
SCALES = {"15m": 15, "1h": 60}
PROCESSED = ROOT / "data/processed/binance/spot"


def monthly(month):
    symbol = "BTCUSDT"
    name = f"{symbol}-1m-{month}.zip"
    path = ROOT / "data/raw/binance/spot/1m" / symbol / name
    url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1m/{name}"
    checksum = path.with_suffix(".zip.CHECKSUM")
    if not checksum.exists():
        save_bytes(checksum, fetch(url + ".CHECKSUM"))
    payload = path.read_bytes() if path.exists() else fetch(url)
    if hashlib.sha256(payload).hexdigest() != checksum.read_text().split()[0]:
        raise ValueError(f"Checksum mismatch: {name}")
    if not path.exists():
        save_bytes(path, payload)
    df = pd.read_csv(path, header=None, usecols=[0, 1, 2, 3, 4, 5, 7])
    df.index = pd.to_datetime(df.pop(0), unit="us" if month.year >= 2025 else "ms")
    df.columns = COLUMNS
    expected = pd.date_range(month.start_time, (month + 1).start_time, freq="min", inclusive="left")
    if not df.index.equals(expected):
        raise ValueError(f"{name}: expected a full month, got {len(df)} minutes from {df.index.min()}")
    if (not np.isfinite(df.values).all() or (df.low <= 0).any()
            or (df.high < df[["open", "close"]].max(axis=1)).any()
            or (df.low > df[["open", "close"]].min(axis=1)).any()
            or (df[["volume", "amount"]] < 0).any().any()):
        raise ValueError(f"Invalid OHLCV: {name}")
    return df


def aggregate(minutes, size):
    groups = minutes.resample(f"{size}min", closed="left", label="right")
    if not groups.size().eq(size).all() or not minutes.index.is_unique:
        raise ValueError("Missing or duplicate minutes")
    return groups.agg(dict(open="first", high="max", low="min", close="last",
                           volume="sum", amount="sum")).rename_axis("datetime")


def bars_path(scale, first, last):
    return PROCESSED / f"BTCUSDT_{scale}_{first}_{last}.csv"


def prepare(months):
    with ThreadPoolExecutor(3) as pool:
        minutes = pd.concat(list(pool.map(monthly, months)))
    for scale, size in SCALES.items():
        aggregate(minutes, size).to_csv(bars_path(scale, months[0], months[-1]))
    print(f"BTCUSDT {months[0]}..{months[-1]}: {len(minutes)} spot minutes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", default="2026-10")
    parser.add_argument("--last", default="2026-11")
    args = parser.parse_args()
    months = pd.period_range(args.first, args.last, freq="M")
    if months.empty:
        parser.error("first must not exceed last")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    prepare(months)
