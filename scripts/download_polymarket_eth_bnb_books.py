"""Extract the ETH/BNB 15m cohort's top of book from Knight Quant Lab's archive."""
import argparse
import gzip
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from scripts.backtest_polymarket_eth_bnb_seconds import minute_cohort
from scripts.download_polymarket_lead_lag import PROCESSED, RAW, date_range, day, epoch
from scripts.public_market_data import fetch_json, save_csv


ARCHIVE = "https://huggingface.co/datasets/knighttrader/polymarket-orderbooks/resolve/main/data/crypto"
SLUG = re.compile(rb'"slug"\s*:\s*"((?:eth|bnb)-updown-15m-\d+)"')
BOOK_FIELDS = ("market_slug", "outcome", "recv_ms", "book_ts_ms", "bid", "bid_size", "ask", "ask_size")
CHUNK_BYTES = 12 * 1024**2


def archive_url(date):
    return f"{ARCHIVE}/{date[:4]}/{date[5:7]}/crypto_{date}.jsonl.gz"


def fetch_range(url, start, end, path):
    """A partial response resumes at the next missing byte in this piece."""
    failures = 0
    while not path.exists() or path.stat().st_size != end - start + 1:
        offset = start + (path.stat().st_size if path.exists() else 0)
        try:
            with requests.get(url, headers={"Range": f"bytes={offset}-{end}"},
                              timeout=(15, 30), stream=True) as response:
                response.raise_for_status()
                part = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status_code != 206 or part is None or (int(part[1]), int(part[2])) != (offset, end):
                    raise ValueError(f"Unexpected archive byte range at {offset}")
                with path.open("ab") as stream:
                    for chunk in response.iter_content(256 * 1024):
                        stream.write(chunk)
                if path.stat().st_size != end - start + 1:
                    raise EOFError(f"Archive response truncated at byte {offset}")
        except (EOFError, requests.RequestException) as error:
            failures += 1
            if failures == 5 or (isinstance(error, requests.HTTPError) and error.response.status_code in (401, 404)):
                raise
            time.sleep(2**failures)


def fetch_archive(date, path, total):
    path.parent.mkdir(parents=True, exist_ok=True)
    url = archive_url(date) + "?download=true"
    prefix = path.stat().st_size if path.exists() else 0
    pieces = [(start, min(start + CHUNK_BYTES, total) - 1, path.with_name(f"{path.name}.{start:09d}"))
              for start in range(prefix, total, CHUNK_BYTES)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(fetch_range, url, start, end, piece) for start, end, piece in pieces]
        for job in as_completed(futures):
            job.result()
    with path.open("ab") as stream:
        for _, _, piece in pieces:
            with piece.open("rb") as source:
                shutil.copyfileobj(source, stream)
            piece.unlink()
    if path.stat().st_size != total:
        raise ValueError(f"Incomplete archive for {date}")


def download_day(date, selected, path, archive_size):
    compressed = path.parent / f"crypto_{date}.jsonl.gz.part"

    def read_rows():
        seen = set()
        with gzip.open(compressed, "rb") as archive:
            for line in archive:
                match = SLUG.search(line)
                if not match:
                    continue
                market = selected.get(match[1])
                if market is None:
                    continue
                record = json.loads(line)
                if not market.start_ms <= record["recv_ms"] < market.end_ms:
                    continue
                token = market.up_token_id if record["outcome"] == "Up" else market.down_token_id
                if record["asset_id"] != token:
                    raise ValueError(f"Wrong token for {market.market_slug}")
                sides = []
                for key in ("bids", "asks"):
                    top = record[key][0] if record[key] else {}
                    sides.extend((top.get("price", ""), top.get("size", "")))
                seen.add(record["recv_ms"])
                yield (market.market_slug, record["outcome"], record["recv_ms"], record["book_ts"], *sides)
        if not seen:
            raise ValueError(f"No ETH/BNB snapshots matched the cohort for {date}")

    if not path.is_file():
        fetch_archive(date, compressed, archive_size)
        try:
            save_csv(path, BOOK_FIELDS, read_rows())
        except Exception:
            path.with_suffix(path.suffix + ".tmp").unlink(missing_ok=True)
            raise
        compressed.unlink()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=day)
    parser.add_argument("--end", required=True, type=day)
    parser.add_argument("--validation-start", required=True, type=day)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not args.start < args.validation_start < args.end or args.workers < 1:
        parser.error("Use ordered dates and a positive worker count")
    key = date_range(args.start, args.end)
    src = PROCESSED / f"data-api-v2-60s_{key}"
    dest = RAW / "knight-quant-2s" / f"eth-bnb-15m_{key}"
    prices = pd.read_csv(src / "up_prices_1m.csv.gz", parse_dates=["window_start_utc", "available_at_utc"])
    events, controls = minute_cohort(prices, pd.Timestamp(args.validation_start, unit="s", tz="UTC"))
    windows = pd.concat([events, controls])["window_start_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").unique()
    markets = pd.read_csv(src / "markets.csv", dtype={"up_token_id": str, "down_token_id": str})
    markets = markets[markets["asset"].isin(["ETH", "BNB"]) & markets["period"].eq("15m")
                      & markets["window_start_utc"].isin(windows)].copy()
    markets["start_ms"] = markets["window_start_utc"].map(epoch).mul(1000)
    markets["end_ms"] = markets["window_end_utc"].map(epoch).mul(1000)
    dates = markets["window_start_utc"].str[:10]
    groups = sorted(markets.groupby(dates), reverse=True)
    monthly_sizes = {}
    for date, _ in groups:
        if (dest / f"crypto_top_of_book_{date}.csv.gz").is_file() or date[:7] in monthly_sizes:
            continue
        tree = f"https://huggingface.co/api/datasets/knighttrader/polymarket-orderbooks/tree/main/data/crypto/{date[:4]}/{date[5:7]}"
        monthly_sizes[date[:7]] = {record["path"].rsplit("/", 1)[-1]: int(record["size"])
                                   for record in fetch_json(tree, {"limit": 100})}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(download_day, date, {row.market_slug.encode(): row for row in group.itertuples(index=False)},
                        dest / f"crypto_top_of_book_{date}.csv.gz",
                        monthly_sizes.get(date[:7], {}).get(f"crypto_{date}.jsonl.gz")): date
            for date, group in groups
        }
        errors = []
        for job in as_completed(jobs):
            try:
                path = job.result()
            except Exception as error:
                errors.append(jobs[job])
                detail = type(error).__name__ if isinstance(error, requests.RequestException) else str(error)
                print(f"Order book {jobs[job]}: {detail}", flush=True)
            else:
                print(f"Order book {jobs[job]}: {path.relative_to(RAW)} ({path.stat().st_size:,} bytes)", flush=True)
        if errors:
            raise SystemExit(f"Failed to download or extract {', '.join(sorted(errors))}")


if __name__ == "__main__":
    main()
