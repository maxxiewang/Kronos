"""Prepare a Chainlink BTC/USD TWAP sample on the local Binance candle grid."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb

ROOT = Path(__file__).resolve().parents[1]
BINANCE = ROOT / 'data'
RAW = BINANCE / 'raw' / 'chainlink'
SAMPLE = BINANCE / 'processed' / 'chainlink' / 'twap60' / 'sample'
OUTPUTS = ROOT / 'outputs' / 'chainlink'
README = ROOT / 'docs' / 'chainlink-twap60-sample.md'
REPO = 'mileswangs/polymarket-btc-updown-5m-orderbook-tick-data'
SOURCE = f'https://huggingface.co/datasets/{REPO}'
SOURCE_REVISION = 'f846bf0a142e3697b463b28f327542d315ea0d7f'
START = date(2026, 8, 8)
STOP = date(2026, 8, 22)
HOUR = 3_600_000
SCALE = Decimal('1e-18')
OHLC = ('open', 'high', 'low', 'close')
TIME_FIELDS = ('timestamps', 'open_time_ms', 'close_time_ms', 'available_at_utc')


def fetch(url):
    request = Request(url, headers={'User-Agent': 'curl/8.7.1'})
    with urlopen(request, timeout=35) as response:
        return response.read()


def download(directory):
    days = [START + timedelta(days=delta) for delta in range((STOP-START).days)]

    def day_file(day):
        url = f'{SOURCE}/resolve/{SOURCE_REVISION}/chainlink_streams_twap60s/date={day}/BTCUSD.parquet?download=true'
        local = directory / f'{day}.parquet'
        content = fetch(url)
        if content[:4] != b'PAR1' or content[-4:] != b'PAR1':
            raise ValueError(f'Invalid Parquet for {day}')
        local.write_bytes(content)
        return str(local)

    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(day_file, days))


def hourly_prices(parquet_paths):
    with duckdb.connect() as db:
        rows = db.execute("""
            WITH observations AS (
                SELECT observationsTimestamp AS seen,
                       receiveMicrosecondTimestamp AS received,
                       CAST(price AS DECIMAL(38, 0)) AS raw_price,
                       time_bucket(INTERVAL '1 hour', observationsTimestamp) AS bucket
                FROM read_parquet(?)
                WHERE observationsTimestamp >= ?::timestamp
                  AND observationsTimestamp < ?::timestamp
                  AND receiveMicrosecondTimestamp IS NOT NULL
            ), available AS (
                SELECT * FROM observations
                WHERE received < bucket + INTERVAL '1 hour'
                QUALIFY row_number() OVER (
                    PARTITION BY seen ORDER BY received DESC, raw_price DESC
                ) = 1
            )
            SELECT epoch_ms(bucket), arg_min(raw_price, seen), max(raw_price), min(raw_price),
                   arg_max(raw_price, seen), count(*)
            FROM available
            GROUP BY bucket
            ORDER BY bucket
        """, [parquet_paths, START, STOP]).fetchall()
    results = {at: (o*SCALE, high*SCALE, low*SCALE, close*SCALE, count)
               for at, o, high, low, close, count in rows}
    assert len(results) == 24*(STOP-START).days
    assert all(low <= min(o, c) <= max(o, c) <= high and low > 0 and n > 0
               for o, high, low, c, n in results.values())
    return results


def get_binance(hours):
    with (BINANCE / f'binance_btcusdt_perp_{hours}h.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def input_csv(path, headers, grid, quotes, hours):
    count = 0
    min_reports = None
    first = last = None
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        for template in grid:
            start = int(template['open_time_ms'])
            if not START.isoformat() <= template['timestamps'][:10] < STOP.isoformat():
                continue
            candles = [quotes[start + index*HOUR] for index in range(hours)]
            assert int(template['close_time_ms']) == start + hours*HOUR - 1
            output = {name: template[name] for name in TIME_FIELDS}
            prices = (candles[0][0], max(c[1] for c in candles), min(c[2] for c in candles), candles[-1][3])
            output.update({column: format(value, 'f') for column, value in zip(OHLC, prices)})
            output.update(volume='0', amount='0', trade_count='')
            writer.writerow(output)
            count += 1
            reports = sum(candle[4] for candle in candles)
            min_reports = reports if min_reports is None else min(min_reports, reports)
            first = first or output['timestamps']
            last = output['available_at_utc']
    assert count == 24*(STOP-START).days//hours
    return {
        'binance_candles': len(grid), 'binance_first_utc': grid[0]['timestamps'],
        'binance_end_utc': grid[-1]['available_at_utc'], 'matched_sample_candles': count,
        'matched_first_utc': first, 'matched_end_utc': last, 'minimum_report_count_per_candle': min_reports,
    }


def main():
    SAMPLE.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='twap60-', dir=RAW) as folder:
        files = download(Path(folder))
        quotes = hourly_prices(files)
    coverage = {}
    data_files = []
    for hours in (1, 4):
        headers, grid = get_binance(hours)
        output = SAMPLE / f'chainlink_btcusd_twap60_{hours}h.csv'
        coverage[f'{hours}h'] = input_csv(output, headers, grid, quotes, hours)
        data_files.append(output)
    summary = dict(
        source=SOURCE, source_revision=SOURCE_REVISION, source_license='CC BY 4.0',
        price_feed='Chainlink BTC/USD TWAP 60 seconds',
        required_full_calibration_start_utc='2025-07-07T08:00:00Z',
        baseline_polymarket_test_start_utc='2025-10-15T08:00:00Z',
        baseline_polymarket_test_end_utc='2026-12-18T09:00:00Z',
        coverage=coverage,
    )
    report = SAMPLE / 'coverage.json'
    report.write_text(json.dumps(summary, indent=2)+'\n')
    final = OUTPUTS / 'chainlink-btc-twap60-binance-aligned-sample.zip'
    stage = final.with_suffix('.tmp')
    with ZipFile(stage, 'w', compression=ZIP_DEFLATED) as bundle:
        for path in [*data_files, report, Path(__file__)]:
            bundle.write(path, path.name)
        bundle.write(README, 'README.md')
    with ZipFile(stage) as bundle:
        assert bundle.testzip() is None
    stage.replace(final)
    print(json.dumps(summary, indent=2), flush=True)
    print(final, flush=True)


if __name__ == '__main__':
    main()
