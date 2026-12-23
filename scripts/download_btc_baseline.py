"""Download BTCUSDT USD-M candles for the original BTC backtests, via Binance REST."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from scripts.prepare_multi_asset_klines import BINANCE_DEST, CANDLE_COLUMNS, binance_tail
from scripts.public_market_data import ROOT, fetch_json, save_bytes, save_csv, save_json, utc

SYMBOL = "BTCUSDT"
CUTOFF = int(datetime.fromisoformat("2026-12-18T12:00:00Z").timestamp()) * 1000
ORIGINAL_1H = "db272502abdc1b1e6a7e6e623a5bd34e1eede70206cf82264e755a13fd532514"


def download(hours, now):
    interval = f"{hours}h"
    step = hours * 3_600_000
    first = fetch_json("https://fapi.binance.com/fapi/v1/klines",
                       dict(symbol=SYMBOL, interval=interval, startTime=0, limit=1))[0][0]
    end = now // step * step
    pages = list(range(first, end, 1000 * step))

    def page(start):
        stop = min(end, start + 1000 * step)
        rows = binance_tail(SYMBOL, interval, start, stop)
        if [r[0] for r in rows] != list(range(start, stop, step)):
            raise ValueError(f"{interval} gap or duplicate in page starting {utc(start//1000)}")
        for row in rows:
            if row[6] + 1 != row[0] + step or row[0] % step:
                raise ValueError(f"Invalid {interval} close at {row[0]}")
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = []
        for i, block in enumerate(pool.map(page, pages), 1):
            rows.extend(block)
            if i % 10 == 0 or i == len(pages):
                print(f"{interval} {i}/{len(pages)} pages, {len(rows)} candles", flush=True)

    def format_row(r):
        return (utc(r[0]//1000), *r[1:6], r[7], r[0], r[6], utc((r[6]+1)//1000), r[8])

    name = f"binance_btcusdt_perp_{interval}.csv"
    count = (CUTOFF - first) // step
    if count <= 0 or len(rows) < count or rows[count-1][6]+1 != CUTOFF:
        raise ValueError("Missing last historical candle")
    latest = BINANCE_DEST / name
    save_csv(latest, CANDLE_COLUMNS, map(format_row, rows))
    baseline = BINANCE_DEST / "baseline-20261218T120000Z" / name
    save_csv(baseline, CANDLE_COLUMNS, map(format_row, rows[:count]))
    payload = baseline.read_bytes()
    target = ROOT / "data" / name
    if not target.exists():
        save_bytes(target, payload)
    digest = hashlib.sha256(payload).hexdigest()
    report = dict(first_utc=utc(first//1000), end_utc=utc(end//1000), rows=len(rows),
                  baseline_end_utc=utc(CUTOFF//1000), baseline_rows=count, baseline_sha256=digest,
                  baseline_path=str(baseline.relative_to(ROOT)), latest_path=str(latest.relative_to(ROOT)),
                  legacy_csv_matches_download=target.read_bytes() == payload)
    if hours == 1:
        report["archived_1h_sha256"] = ORIGINAL_1H
        report["matches_archived_1h"] = digest == ORIGINAL_1H
    print(report, flush=True)
    return report


if __name__ == "__main__":
    server_time = fetch_json("https://fapi.binance.com/fapi/v1/time")["serverTime"]
    coverage = {f"{h}h": download(h, server_time) for h in (1, 4)}
    save_json(BINANCE_DEST / "btcusdt-baseline-coverage.json", coverage)
