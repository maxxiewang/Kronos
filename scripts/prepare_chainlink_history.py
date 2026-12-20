"""Extend archived Polymarket Chainlink 5-minute TWAP candles and aggregate to UTC hours."""
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/chainlink'
ARCHIVE = RAW / 'candlefetcher/BTC_M05.csv'
CACHE = RAW / 'polymarket-twap60-5m'
DEST = ROOT / 'data/processed/chainlink/twap60/history'
SOURCE = 'https://polymarket.com/api/chainlink-candles'
ARCHIVE_REVISION = 'b9cec26e49d9f404a5db4ac28163418ceb46d354'
ARCHIVE_URL = ('https://huggingface.co/datasets/MostafaRoohy/Project_CandleFetcher'
               f'/resolve/{ARCHIVE_REVISION}/candleset/polymarket/chainlink_twap_60s/BTC/BTC_M05.csv')
START = pd.Timestamp('2026-09-07T00:00:00Z')
END = pd.Timestamp('2026-12-18T09:00:00Z')
SECONDS = 300
PAGE = 30 * SECONDS
PRICE = ['open', 'high', 'low', 'close']
request_lock = Lock()
next_request = 0.0


def read_archive():
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(Request(ARCHIVE_URL, headers={'User-Agent': 'curl/8.7.1'}), timeout=20) as remote:
            payload = remote.read()
        stage = ARCHIVE.with_suffix('.tmp')
        stage.write_bytes(payload)
        stage.replace(ARCHIVE)
    frame = pd.read_csv(ARCHIVE)
    time_col = frame.timestamp.to_numpy()
    np.testing.assert_array_equal(time_col, time_col.astype('int64'))
    assert time_col[0] == int(START.timestamp())
    assert (np.diff(time_col) == SECONDS).all()
    return {int(row.timestamp): tuple(getattr(row, column) for column in PRICE) for row in frame.itertuples()}


def page(end):
    global next_request
    cache = CACHE/f'{end}.json'
    if cache.exists():
        rows = json.loads(cache.read_text())
    else:
        params = urlencode(dict(symbol='BTC', interval='5m', limit=30,
                                twapEnabled='true', twapLookbackSeconds=60, endTime=end*1000-1))
        request = Request(f'{SOURCE}?{params}', headers={'User-Agent':'Mozilla/5.0', 'Accept':'application/json'})
        for attempt in range(5):
            with request_lock:
                reserved = max(time.monotonic(), next_request)
                next_request = reserved + .75
            time.sleep(max(0., reserved-time.monotonic()))
            try:
                with urlopen(request, timeout=15) as response:
                    rows = json.load(response)['candles']
                break
            except HTTPError as error:
                detail = error.read(250).decode(errors='replace')
                if error.code not in (408,429,500,502,503,504) or attempt==4:
                    raise RuntimeError(f'Chainlink candle HTTP {error.code} at {end}: {detail}') from error
                delay = error.headers.get('Retry-After','')
                pause = int(delay) if delay.isdigit() else 2**attempt
                if error.code == 429:
                    with request_lock:
                        next_request = max(next_request, time.monotonic()+pause)
                time.sleep(pause)
            except (OSError, URLError):
                if attempt==4:
                    raise
                time.sleep(2**attempt)
        stage = cache.with_suffix('.tmp')
        stage.write_text(json.dumps(rows, separators=(',', ':')))
        stage.replace(cache)
    assert len(rows)<=30
    return {row['time']:tuple(float(row[name]) for name in PRICE)
            for row in rows if end-PAGE<=row['time']<end and row['time']%SECONDS==0}


def tail(archived):
    begin = max(archived)+SECONDS
    end = int(END.timestamp())
    if begin>=end:
        return {}, 0, []
    # The first page overlaps the archived data, so the splice can be checked exactly.
    overlap_end = begin+PAGE//2
    page_ends = list(range(overlap_end, end, PAGE)) + [end]
    quotes = {}
    overlap = 0
    corrected = []

    def merge(rows):
        nonlocal overlap
        for stamp, candle in rows.items():
            original = archived.get(stamp, quotes.get(stamp))
            if original is not None:
                if stamp == begin-SECONDS and not np.allclose(candle,original,rtol=1e-12,atol=1e-7):
                    # The archived last candle was observed during the live close.
                    # Use the later API version after checking the rest of the overlap.
                    corrected.append(dict(start_utc=pd.to_datetime(stamp,unit='s',utc=True).isoformat(),
                                          archived=dict(zip(PRICE,original)), latest=dict(zip(PRICE,candle))))
                    archived[stamp] = candle
                else:
                    np.testing.assert_allclose(candle, original, rtol=1e-12, atol=1e-7)
            if stamp in archived:
                overlap += 1
            else:
                quotes[stamp] = candle

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(page, right) for right in page_ends]
        for count, future in enumerate(as_completed(futures), start=1):
            merge(future.result())
            if count%25==0 or count==len(futures):
                print(f'Polymarket TWAP pages {count}/{len(futures)}', flush=True)
    needed = set(range(begin,end,SECONDS))
    missing = needed-quotes.keys()
    for stamp in sorted(missing):
        if stamp not in quotes:
            merge(page(stamp+SECONDS))
    assert quotes.keys()>=needed and overlap>0
    return {stamp:quotes[stamp] for stamp in sorted(needed)}, overlap, corrected


def aggregate(quotes, hours):
    frame = pd.DataFrame.from_dict(quotes, orient='index', columns=PRICE).sort_index()
    prices = frame.to_numpy()
    assert np.isfinite(prices).all() and (prices>0).all()
    assert frame.high.ge(frame[['open','low','close']].max(axis=1)).all()
    assert frame.low.le(frame[['open','high','close']].min(axis=1)).all()
    expected_index = np.arange(int(START.timestamp()),int(END.timestamp()),SECONDS)
    np.testing.assert_array_equal(frame.index.to_numpy(),expected_index)
    frame.index = pd.to_datetime(frame.index, utc=True, unit='s')
    group = frame.resample(f'{hours}h', origin='epoch')
    count = group.open.count()
    output = group.agg(dict(open='first', high='max', low='min', close='last')).loc[
        count.eq(3600*hours//SECONDS)].copy()
    output['volume'] = 0
    output['amount'] = 0
    output['open_time_ms'] = output.index.map(lambda t: int(t.timestamp()*1000))
    output['close_time_ms'] = output.open_time_ms + 3600*hours*1000-1
    output['available_at_utc'] = (output.index+pd.Timedelta(hours=hours)).strftime('%Y-%m-%dT%H:%M:%SZ')
    output['trade_count'] = ''
    output.index = output.index.strftime('%Y-%m-%dT%H:%M:%SZ')
    output.index.name = 'timestamps'
    output.to_csv(DEST/f'chainlink_btcusd_twap60_{hours}h.csv')
    return {'candles':len(output), 'start_utc':output.index[0], 'end_utc':output.available_at_utc.iloc[-1]}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    historical = read_archive()
    latest, overlap, corrected = tail(historical)
    quotes = historical | latest
    report = {'source':'Polymarket Chainlink BTC/USD 60-second TWAP website candles (5m)',
              'archive_revision':ARCHIVE_REVISION, 'archive_5m':len(historical),'tail_5m':len(latest),
              'archive_api_overlap_checked':overlap, 'archive_last_candle_updates':corrected,
              '1h':aggregate(quotes,1), '4h_native':aggregate(quotes,4)}
    target = DEST/'coverage.json'
    target.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
