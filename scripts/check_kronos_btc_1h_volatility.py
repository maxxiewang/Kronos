"""Evaluate archived Kronos spreads on Binance BTCUSDT USD-M, with no new inference.

Run from the repo root: .venv/bin/python -m scripts.check_kronos_btc_1h_volatility
"""
import hashlib
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.backtest_btc_1h_magnitude import ARCHIVE
from scripts.backtest_btc_4h_magnitude import load_native_forecasts
from scripts.prepare_multi_asset_klines import BINANCE_ARCHIVE, binance_tail, read_binance_file
from scripts.public_market_data import ROOT, fetch, save_bytes

HOURLY = ROOT / 'data/binance_btcusdt_perp_1h.csv'
OUT = ROOT / 'outputs/binance/usdm/kronos_BTCUSDT_1h_volatility_20251015T08_20261218T12'
FIRST = pd.Timestamp('2025-08-16 08:00Z')
STOP = pd.Timestamp('2026-12-18 12:00Z')
FIT, STEP = 60 * 24, 30 * 24
MODELS = ['mini', 'small', 'base']
TARGETS = ['rv5m', 'abs_move', 'range']
SIGNALS = MODELS + ['spread', 'pred_range']


def check_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch: {path}')


def candles():
    """Rebuild each realized hour from 12 complete five-minute candles."""
    check_hash(HOURLY, 'db272502abdc1b1e6a7e6e623a5bd34e1eede70206cf82264e755a13fd532514')
    rows = []
    for m in pd.period_range('2025-08', '2026-11', freq='M'):
        key = f'data/futures/um/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-{m}.zip'
        rows.extend((ts, *prices[:4]) for ts, _, prices, *_ in read_binance_file((key, 300)))
        path = ROOT / 'data/raw/binance' / key.removeprefix('data/futures/')
        checksum = path.with_suffix('.zip.CHECKSUM')
        if not checksum.exists():
            save_bytes(checksum, fetch(f'{BINANCE_ARCHIVE}/{key}.CHECKSUM'))
        check_hash(path, checksum.read_text().split()[0])
    end = int(STOP.timestamp()) * 1000
    for s in range(int(pd.Timestamp('2026-12-01T00:00Z').timestamp()) * 1000, end, 300_000_000):
        for row in binance_tail('BTCUSDT', '5m', s, min(s + 300_000_000, end)):
            assert row[6] == row[0] + 299999
            rows.append(row[:5])
    raw = np.asarray(rows, dtype='float64')
    times = pd.date_range('2025-08-01T00:00Z', STOP, freq='5min', inclusive='left')
    np.testing.assert_array_equal(raw[:, 0], times.asi8 // 1_000_000)
    o, h, l, c = raw[:, 1:].reshape(-1, 12, 4).transpose(2, 0, 1)
    assert (l > 0).all() and (l <= np.minimum(o, c)).all() and (h >= np.maximum(o, c)).all()
    bars = pd.read_csv(HOURLY, parse_dates=['timestamps', 'available_at_utc']).set_index('timestamps')
    bars = bars.loc[times[::12]]
    np.testing.assert_array_equal(bars.available_at_utc, bars.index + pd.Timedelta('1h'))
    np.testing.assert_allclose(bars[['open', 'high', 'low', 'close']],
                               np.c_[o[:, 0], h.max(axis=1), l.min(axis=1), c[:, -1]], rtol=0, atol=1e-7)
    # First five-minute return starts at this hour's open. No prior-hour gap in the target.
    returns = np.diff(np.log(np.c_[o[:, 0], c]), axis=1)
    bars['rv5m'] = np.sqrt((returns ** 2).sum(axis=1)) * 1e4
    bars['abs_move'] = np.abs(np.log(bars.close / bars.open)) * 1e4
    bars['range'] = np.log(bars.high / bars.low) * 1e4
    return bars


def forecasts(bars):
    check_hash(ARCHIVE, '58e632175789c2c076bacb87529d65c5dd859533145de4f6633f0df78a14b8fc')
    native, paths, _ = load_native_forecasts(ARCHIVE, 11740, '1h')
    dates = pd.date_range(FIRST, STOP, freq='h', inclusive='left', name='decision_time_utc')
    np.testing.assert_array_equal(native.decision_time_utc, dates)
    np.testing.assert_array_equal(native.target_bar_end_utc, dates + pd.Timedelta('1h'))
    result = bars.loc[dates, ['open', 'close', *TARGETS]].copy()
    result.index.name = 'decision_time_utc'
    spans = []
    with ZipFile(ARCHIVE) as z, z.open('decisions.csv') as f:
        decisions = pd.read_csv(f, low_memory=False, parse_dates=['decision_time_utc', 'input_last_bar_open_utc'])
    for name in MODELS:
        data = decisions.loc[decisions.model == 'Kronos-' + name]
        np.testing.assert_array_equal(data.decision_time_utc, dates)
        np.testing.assert_array_equal(data.input_last_bar_open_utc, dates - pd.Timedelta('1h'))
        np.testing.assert_array_equal(data.segment.eq('test'), np.arange(len(dates)) >= FIT)
        np.testing.assert_allclose(data[['actual_open', 'actual_close']], result[['open', 'close']], rtol=0, atol=1e-7)
        p = paths[name][:, :, 0, :4].astype(float)
        assert np.isfinite(p).all() and p.min() > 0
        # The SD of log forecast closes is invariant to the known reference price.
        result[name] = np.std(np.log(p[:, :, 3]), axis=1, ddof=1) * 1e4
        # Synthetic OHLC can violate H >= O,C or L <= O,C. Use all four prices for this diagnostic.
        spans.append(np.log(p.max(axis=2) / p.min(axis=2)).mean(axis=1) * 1e4)
    result['spread'] = result[MODELS].mean(axis=1)
    result['pred_range'] = np.mean(spans, axis=0)
    return result


def historical(bars, index, *, hourly_only=False):
    # Only lagged observations and the known UTC calendar enter the benchmark.
    columns = ['abs_move', 'range'] if hourly_only else TARGETS
    past = bars[columns].shift(1)
    inputs = {f'{col}_{n}h': np.log1p(past[col].rolling(n).mean())
              for col in columns for n in (1, 4, 24, 168)}
    x = pd.DataFrame(inputs).loc[index]
    x['weekend'] = index.dayofweek >= 5
    for hour in range(1, 24):
        x[f'utc_{hour}'] = index.hour == hour
    return np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])


def rolling(data, history, hourly_only):
    """Same log-linear calibration and folds for all inputs. All three targets are in bp."""
    y = np.log1p(data[TARGETS].to_numpy())
    designs = {'history': history, 'hourly': hourly_only}
    for signal in SIGNALS:
        column = np.log1p(data[signal].to_numpy())
        designs[signal] = np.c_[np.ones(len(y)), column]
        designs['history+' + signal] = np.c_[history, column]
        if signal in ('base', 'spread'):
            designs['hourly+' + signal] = np.c_[hourly_only, column]
    assert np.isfinite(history).all() and np.isfinite(y).all()
    pieces = []
    for start in range(FIT, len(y), STEP):
        train, test = slice(start - FIT, start), slice(start, start + STEP)
        chunk = data.iloc[test].copy()
        assert data.index[start - 1] + pd.Timedelta('1h') == chunk.index[0]
        chunk['fold'] = 1 + (start - FIT) // STEP
        edges = data.spread.iloc[train].quantile(np.arange(1, 10) / 10).to_numpy()
        chunk['live_decile'] = np.searchsorted(edges, chunk.spread) + 1
        for name, x in designs.items():
            weights = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
            pred = np.maximum(0., np.expm1(x[test] @ weights))
            chunk[[t + '_' + name for t in TARGETS]] = pred
        pieces.append(chunk)
    scored = pd.concat(pieces)
    assert len(scored) == 10300 and np.isfinite(scored.to_numpy()).all()
    return scored, list(designs)


def rho(x, y):
    return x.rank().corr(y.rank())


def paired_ci(deltas, hours=168):
    """Paired circular moving-block bootstrap, positive = lower MAE with signal."""
    n = len(deltas)
    k, rem = divmod(n, hours)
    starts = np.random.default_rng(20261226).integers(n, size=(4000, k + 1))
    sums = np.cumsum(np.r_[0., deltas, deltas[:hours]])
    samples = (sums[starts[:, :k] + hours] - sums[starts[:, :k]]).sum(axis=1)
    samples += sums[starts[:, k] + rem] - sums[starts[:, k]]
    return np.quantile(samples / n, [.025, .975])


def summarize(df, designs, market):
    metrics, groups, monthly = [], [], []
    for target in TARGETS:
        truth = df[target]
        for method in designs:
            reference = 'hourly' if method.startswith('hourly') else 'history'
            error = (df[target + '_' + reference] - truth).abs()
            pred = df[target + '_' + method]
            draw = (pred - truth).abs()
            diff = error - draw
            lo, hi = paired_ci(diff.to_numpy())
            metrics.append(dict(target=target, method=method, reference=reference, mae_bp=draw.mean(), rho=rho(pred, truth),
                                improvement_pct=100 * diff.mean() / error.mean(), saved_bp=diff.mean(),
                                ci_low_bp=lo, ci_high_bp=hi, better_folds=(diff.groupby(df.fold).mean()>0).sum()))
    for name in SIGNALS:
        # Deciles describe the historical ordering, not deployable trade thresholds.
        decile = pd.qcut(df[name].rank(method='first'), 10, labels=False) + 1
        for bucket, rows in df.groupby(decile):
            groups.append(dict(signal=name, decile=bucket, hours=len(rows), mean_signal=rows[name].mean(),
                               **rows[TARGETS].mean().to_dict()))
        for period, rows in [('all', df), *df.groupby(df.index.strftime('%Y-%m'))]:
            record = dict(month=period, signal=name, hours=len(rows))
            for t in TARGETS:
                base = (rows[t] - rows[t + '_history']).abs()
                added = (rows[t] - rows[t + '_history+' + name]).abs()
                record[t + '_rho'] = rho(rows[name], rows[t])
                record[t + '_saved_bp'] = (base - added).mean()
            monthly.append(record)
    for bucket, rows in df.groupby('live_decile'):
        groups.append(dict(signal='spread_past60d', decile=bucket, hours=len(rows),
                           mean_signal=rows.spread.mean(), **rows[TARGETS].mean().to_dict()))
    metrics = pd.DataFrame(metrics)
    groups, monthly = pd.DataFrame(groups), pd.DataFrame(monthly)
    ordered = {name: df[name] for name in SIGNALS}
    for n in (1, 4, 24, 168):
        ordered[f'past_rv_{n}h'] = market.rv5m.shift(1).rolling(n).mean().loc[df.index]
    ranks = pd.DataFrame([dict(signal=name, **{t: rho(s, df[t]) for t in TARGETS})
                          for name, s in ordered.items()])
    OUT.mkdir(exist_ok=True, parents=True)
    for filename, table in [('metrics', metrics), ('deciles', groups), ('monthly', monthly), ('ranks', ranks),
                            ('hourly', df.reset_index())]:
        table.to_csv(OUT / f'{filename}.csv', index=False, float_format='%.9g')
    print(metrics.round(4).to_string(index=False))
    print(groups.loc[groups.signal.eq('spread')].round(3).to_string(index=False))
    print(monthly.loc[monthly.month.eq('all') | monthly.signal.eq('spread')].round(4).to_string(index=False))


if __name__ == '__main__':
    market = candles()
    signals = forecasts(market)
    scored, methods = rolling(signals, historical(market, signals.index),
                              historical(market, signals.index, hourly_only=True))
    summarize(scored, methods, market)
