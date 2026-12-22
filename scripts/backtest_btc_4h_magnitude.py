"""Replay BTC 4h votes and forecast magnitudes at several entry frequency targets."""
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.backtest_crypto_4h_baseline import MODELS, SAMPLES, score
from scripts.compare_chainlink_backtest import ROOT
from scripts.replay_chainlink_midwindow_exit import FIT_WINDOW, TEST_WINDOW, FOUR_HOURS, VOTES, gate, wilson

BASE = ROOT / 'data/backtest/polymarket/btc-4h'
ARCHIVE = BASE / 'forecast_archive'
OUTPUT = ROOT / 'outputs/polymarket/btc-4h-magnitude'
START = pd.Timestamp('2025-10-15T08:00:00Z')
TAIL = pd.Timestamp('2026-08-11T16:00:00Z')
BUDGETS = (.10, .20, .30)
ANCHOR_REFINEMENT_BUDGETS = (.12, .15, .18)
RELAX_FACTORS = (.90, .80, .70)
FAMILIES = {
    'votes_only': None,
    'votes_mean_pct': 'mean_pct',
    'votes_median_pct': 'median_pct',
    'votes_weakest_mean_pct': 'weakest_mean_pct',
    'votes_mean_normalized': 'mean_normalized',
    'votes_q20': 'q20',
    'votes_anchor_mean_pct': 'anchor_mean_pct',
    'votes_anchor_median_pct': 'anchor_median_pct',
    'original_q20_plus_mean_pct': 'mean_pct',
    'original_q20_plus_anchor_median_pct': 'anchor_median_pct',
}
FIXED_THRESHOLDS = (.10, .20, .25, .30, .35, .40, .50, .75, 1.00, 1.50)


def load_native_forecasts(archive_path, count, frequency):
    """Load original 30-path samples with their native Binance timestamps."""
    native_paths = {}
    with ZipFile(archive_path) as archive:
        with archive.open('decisions.csv') as member:
            labels = pd.read_csv(member, usecols=['model', 'decision_time_utc', 'target_bar_end_utc',
                                 'actual_direction', 'predicted_direction', 'up_votes', 'down_votes'],
                                 parse_dates=['decision_time_utc', 'target_bar_end_utc'])
        native = labels.loc[labels.model.eq('Kronos-mini'),
                            ['decision_time_utc', 'target_bar_end_utc', 'actual_direction']].copy()
        native = native.rename(columns={'actual_direction': 'actual'}).reset_index(drop=True)
        native_dates = pd.DatetimeIndex(native.decision_time_utc)
        assert len(native_dates) == count and native_dates.is_unique
        assert native_dates.equals(pd.date_range(native_dates[0], native_dates[-1], freq=frequency))
        for name in MODELS:
            with archive.open(f'{name}_paths.csv') as member:
                rows = pd.read_csv(member, parse_dates=['decision_time_utc'], dtype={'open': np.float32,
                                   'high': np.float32, 'low': np.float32, 'close': np.float32,
                                   'volume': np.float32, 'amount': np.float32})
            np.testing.assert_array_equal(rows.decision_time_utc, np.repeat(native_dates, SAMPLES))
            np.testing.assert_array_equal(rows['sample'], np.tile(np.arange(1, SAMPLES + 1), len(native)))
            native_paths[name] = rows[['open', 'high', 'low', 'close', 'volume', 'amount']].to_numpy().reshape(
                len(native), SAMPLES, 1, 6)
    return native, native_paths, labels


def load_forecasts():
    native, native_paths, _ = load_native_forecasts(ARCHIVE / 'kronos-btc-4h-wfo.zip', 2935, '4h')
    shifted_paths = {}
    for name in MODELS:
        with np.load(ARCHIVE / f'shifted_{name}.npz') as saved:
            dates = pd.to_datetime(saved['starts_ns'], unit='ns', utc=True)
            if shifted_paths:
                np.testing.assert_array_equal(dates, shifted_dates)
            shifted_dates = dates
            shifted_paths[name] = saved['paths'][:, :, None, :]
        assert shifted_paths[name].shape == (len(shifted_dates), SAMPLES, 1, 6)
    assert len(shifted_dates) == 1002 and shifted_dates.is_unique
    assert not shifted_dates.isin(native.decision_time_utc).any()
    return native, native_paths, shifted_dates, shifted_paths


def features(dates, paths, hourly, hours=4):
    """Compute forward-looking forecasts and volatility from closed historical bars."""
    positions = hourly.index.get_indexer(dates)
    assert (positions >= 25).all()
    np.testing.assert_array_equal(hourly.available_at_utc.iloc[positions - 1], dates)
    assert 24 % hours == 0
    closes = hourly.close.to_numpy()[positions[:, None] - 1 - hours * np.arange(24 // hours, -1, -1)]
    typical = np.sqrt(np.square(np.diff(np.log(closes), axis=1)).mean(axis=1))
    assert (typical > 0).all()
    return score_magnitudes(pd.DataFrame({'decision_time_utc': dates, 'typical_move': typical}),
                            paths, closes[:, -1])


def score_magnitudes(marks, paths, anchor):
    """Score directions and magnitudes using the already-observable reference prices."""
    anchor = np.asarray(anchor, dtype=np.float64)
    typical = marks.typical_move.to_numpy()
    assert anchor.shape == (len(marks),) and (anchor > 0).all() and (typical > 0).all()
    frame = score(marks, paths)
    frame['last_observed_close'] = anchor
    sign = np.where(frame.direction.eq('Up'), 1., -1.)
    model_moves = []
    anchor_moves = []
    for name in MODELS:
        sample = paths[name][:, :, 0, :].astype(np.float64)
        assert np.isfinite(sample).all() and (sample[..., :4] > 0).all()
        returns = 100 * (sample[..., 3] / sample[..., 0] - 1)
        frame[f'{name}_mean_return_pct'] = returns.mean(axis=1)
        frame[f'{name}_median_return_pct'] = np.median(returns, axis=1)
        model_moves.append(returns)
        anchor_moves.append(100 * (sample[..., 3] / anchor[:, None] - 1))
    all_moves = np.stack(model_moves, axis=1)
    signed = all_moves * sign[:, None, None]
    frame['mean_return_pct'] = all_moves.mean(axis=(1, 2))
    frame['median_return_pct'] = np.median(all_moves, axis=(1, 2))
    frame['mean_pct'] = signed.mean(axis=(1, 2))
    frame['median_pct'] = np.median(signed, axis=(1, 2))
    frame['weakest_mean_pct'] = signed.mean(axis=2).min(axis=1)
    frame['mean_normalized'] = frame.mean_pct / (100 * typical)
    signed_anchor = np.concatenate(anchor_moves, axis=1) * sign[:, None]
    frame['anchor_mean_pct'] = signed_anchor.mean(axis=1)
    frame['anchor_median_pct'] = np.median(signed_anchor, axis=1)
    return frame


def load_data():
    native, native_paths, shifted_dates, shifted_paths = load_forecasts()
    hourly = pd.read_csv(ROOT / 'data/binance_btcusdt_perp_1h.csv',
                         usecols=['timestamps', 'available_at_utc', 'close'],
                         parse_dates=['timestamps', 'available_at_utc']).set_index('timestamps')
    assert hourly.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()
    native_features = features(pd.DatetimeIndex(native.decision_time_utc), native_paths, hourly)
    shifted_features = features(shifted_dates, shifted_paths, hourly)
    native = native.merge(native_features, on='decision_time_utc', validate='one_to_one')
    signals = pd.read_csv(BASE / 'baseline/baseline_signals.csv', parse_dates=['decision_time_utc'])
    markets = pd.read_csv(BASE / 'baseline/markets.csv', usecols=['market_slug', 'window_start_utc',
                          'winner', 'window_end_utc'], parse_dates=['window_start_utc', 'window_end_utc'])
    market = signals.merge(markets, on='market_slug', validate='one_to_one').rename(columns={'winner': 'actual'})
    assert market.decision_time_utc.equals(market.window_start_utc)
    market = market.merge(pd.concat([native_features, shifted_features]), on='decision_time_utc',
                          validate='one_to_one')
    assert len(market) == 2537 and market.actual.isin(['Up', 'Down']).all()
    np.testing.assert_array_equal(market.unanimous, market.three_model_agreement)
    np.testing.assert_array_equal(market.votes, market.median_votes)
    unanimous = market.unanimous
    np.testing.assert_array_equal(market.loc[unanimous, 'direction'], market.loc[unanimous, 'predicted_direction'])
    np.testing.assert_allclose(market.loc[unanimous, 'q20'], market.loc[unanimous, 'lower_move_quantile'],
                               atol=3e-5, rtol=1e-5)
    market['aligned'] = market.decision_time_utc.dt.hour.mod(4).eq(0)
    return native, market


def candidate_masks(calibration, metric, max_entries, old_config=None):
    """Choose cutoffs near 50%, 75% or 100% of the historical entry cap."""
    minimum = (max_entries + 1) // 2
    if old_config is None:
        vote_gates = [(votes, None) for votes in VOTES]
    else:
        vote_gates = [(old_config['votes'], old_config['gate'])]
    for votes, q20 in vote_gates:
        eligible = gate(calibration, votes, q20)
        if metric is None:
            if minimum <= eligible.sum() <= max_entries:
                yield votes, q20, None, eligible
            continue
        values = calibration[metric].to_numpy()
        # The Q20 score can be negative even when the majority predicts the chosen side.
        floor = -np.inf if metric == 'q20' else 0.
        sorted_values = np.sort(values[eligible & (values >= floor)])[::-1]
        if len(sorted_values) < minimum:
            continue
        counts = (minimum, int(np.ceil(max_entries * .75)), max_entries)
        thresholds = {float(sorted_values[min(n, len(sorted_values)) - 1]) for n in counts}
        for threshold in sorted(thresholds):
            chosen = eligible & (values >= threshold)
            if minimum <= chosen.sum() <= max_entries:
                yield votes, q20, threshold, chosen


def choose(calibration, family, budget, old_config):
    metric = FAMILIES[family]
    cap = int(round(len(calibration) * budget))
    constrained = old_config if family.startswith('original_q20_plus_') else None
    truth = calibration.direction.eq(calibration.actual).to_numpy()
    best = None
    for votes, q20, threshold, chosen in candidate_masks(calibration, metric, cap, constrained):
        entries = int(chosen.sum())
        hits = int((truth & chosen).sum())
        rank = (wilson(hits, entries), entries)
        if best is None or rank > best[0]:
            best = rank, dict(votes=votes, q20=q20, metric=metric, threshold=threshold,
                              calibration_entries=entries, calibration_hits=hits, wilson_lower=rank[0])
    if best is None:
        # The discrete vote cutoff may be unable to meet the specified frequency band.
        return dict(votes=None, q20=None, metric=metric, threshold=None, calibration_entries=0,
                    calibration_hits=0, wilson_lower=None)
    return best[1]


def apply(frame, config):
    if config['votes'] is None:
        return np.zeros(len(frame), dtype=bool)
    chosen = gate(frame, config['votes'], config['q20'])
    if config['threshold'] is not None:
        chosen &= frame[config['metric']].ge(config['threshold']).to_numpy()
    return chosen


def old_folds():
    rows = pd.read_csv(BASE / 'baseline/entry_folds.csv', parse_dates=['start'])
    return {rule: dict(zip(group.start, group.parameters.map(json.loads)))
            for rule, group in rows.groupby('rule')}


def walk_forward(native, market, archived=None, calibration_count=360):
    if archived is None:
        archived = old_folds()
    experiments = [(family, budget) for family in FAMILIES for budget in BUDGETS]
    experiments.extend(('original_q20_plus_anchor_median_pct', budget) for budget in ANCHOR_REFINEMENT_BUDGETS)
    names = ['original_votes', 'original_q20']
    names += [f'{family}_{int(round(budget * 100))}' for family, budget in experiments]
    relaxed = {f'original_q20_plus_anchor_median_pct_relax{int(round((1 - factor) * 100))}': factor
               for factor in RELAX_FACTORS}
    names.extend(relaxed)
    frames = {'binance': native, 'polymarket': market}
    for frame in frames.values():
        for name in names:
            frame[name] = False
    audit = []
    for start in sorted(archived['baseline']):
        calibration = native.loc[native.decision_time_utc.ge(start - FIT_WINDOW)
                                 & native.target_bar_end_utc.le(start)]
        assert len(calibration) == calibration_count and calibration.target_bar_end_utc.max() == start
        configs = {}
        for rule, key in [('original_votes', 'baseline'), ('original_q20', 'joint_q20')]:
            original = archived[key][start]
            configs[rule] = dict(votes=original['votes'], q20=original['gate'], metric=None, threshold=None)
        for family, budget in experiments:
            key = f'{family}_{int(round(budget * 100))}'
            configs[key] = choose(calibration, family, budget, archived['joint_q20'][start])
        strict = configs['original_q20_plus_anchor_median_pct_10']
        for rule, factor in relaxed.items():
            threshold = strict['threshold']
            configs[rule] = dict(votes=strict['votes'], q20=strict['q20'], metric=strict['metric'],
                                 threshold=threshold * factor if threshold is not None else None)
        for rule, config in configs.items():
            row = dict(rule=rule, fold_start_utc=start, fold_end_utc=start + TEST_WINDOW,
                       calibration_start_utc=start - FIT_WINDOW, **config)
            trained = apply(calibration, config)
            row['calibration_entries'] = int(trained.sum())
            row['calibration_hits'] = int((trained & calibration.direction.eq(calibration.actual)).sum())
            row['wilson_lower'] = (wilson(row['calibration_hits'], row['calibration_entries'])
                                   if row['calibration_entries'] else None)
            for source, frame in frames.items():
                mask = frame.decision_time_utc.ge(start) & frame.decision_time_utc.lt(start + TEST_WINDOW)
                sample = frame.loc[mask]
                selected = apply(sample, config)
                frame.loc[mask, rule] = selected
                row[f'{source}_windows'] = len(sample)
                row[f'{source}_entries'] = int(selected.sum())
                row[f'{source}_hits'] = int((selected & sample.direction.eq(sample.actual)).sum())
            audit.append(row)
    np.testing.assert_array_equal(market.original_votes, market.selected_without_amplitude)
    np.testing.assert_array_equal(market.original_q20, market.selected_baseline)
    for rule in names:
        if rule.startswith('original_q20_plus_'):
            assert (market[rule] <= market.original_q20).all()
            assert (native[rule] <= native.original_q20).all()
        if rule in relaxed:
            assert (market.original_q20_plus_anchor_median_pct_10 <= market[rule]).all()
            assert (native.original_q20_plus_anchor_median_pct_10 <= native[rule]).all()
    return names, pd.DataFrame(audit)


def statistics(frame, selected):
    count = int(selected.sum())
    hits = int((selected & frame.direction.eq(frame.actual)).sum())
    return dict(windows=len(frame), entries=count, hits=hits, misses=count - hits,
                accuracy=hits / count if count else np.nan, retention=count / len(frame),
                wilson_lower=wilson(hits, count) if count else np.nan)


def summarize(native, market, names):
    output = []
    for source, frame in [('binance', native.loc[native.decision_time_utc.ge(START)]), ('polymarket', market)]:
        scopes = {'all': frame, 'early': frame.loc[frame.decision_time_utc.lt(TAIL)],
                  'late': frame.loc[frame.decision_time_utc.ge(TAIL)]}
        if source == 'polymarket' and 'aligned' in frame:
            scopes.update(aligned=frame.loc[frame.aligned], shifted=frame.loc[~frame.aligned])
        for scope, sample in scopes.items():
            for rule in names:
                output.append(dict(source=source, scope=scope, rule=rule, **statistics(sample, sample[rule])))
    return pd.DataFrame(output)


def fixed_sweep(market, thresholds=FIXED_THRESHOLDS):
    rows = []
    for rule in ('original_votes', 'original_q20'):
        for metric in ('mean_pct', 'median_pct', 'weakest_mean_pct', 'anchor_mean_pct', 'anchor_median_pct'):
            for threshold in (None, *thresholds):
                for scope, frame in [('all', market), ('early', market.loc[market.decision_time_utc.lt(TAIL)]),
                                     ('late', market.loc[market.decision_time_utc.ge(TAIL)])]:
                    selected = frame[rule].copy()
                    if threshold is not None:
                        selected &= frame[metric].ge(threshold)
                    rows.append(dict(base_rule=rule, metric=metric, threshold_pct=threshold, scope=scope,
                                     **statistics(frame, selected)))
    return pd.DataFrame(rows)


def paired_intervals(folds, names):
    """Resample full 30-day blocks, retaining the shared market windows across rules."""
    starts = sorted(folds.fold_start_utc.unique())
    draws = np.random.default_rng(20261222).integers(0, len(starts), size=(20000, len(starts)))
    rates = {}
    for rule in names:
        subset = folds.loc[folds.rule.eq(rule)].set_index('fold_start_utc').reindex(starts)
        entries = subset.polymarket_entries.to_numpy()[draws].sum(axis=1)
        hits = subset.polymarket_hits.to_numpy()[draws].sum(axis=1)
        rates[rule] = np.divide(hits, entries, out=np.full(len(draws), np.nan), where=entries > 0)
    rows = []
    for rule in names:
        for reference in ('original_votes', 'original_q20'):
            difference = 100 * (rates[rule] - rates[reference])
            low, high = np.nanquantile(difference, [.025, .975])
            rows.append(dict(rule=rule, reference=reference, low_pp=low, high_pp=high))
    return pd.DataFrame(rows)


def write_results(output, native, market, names, folds, thresholds=FIXED_THRESHOLDS):
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(native, market, names)
    native.to_csv(output / 'binance_decisions.csv', index=False)
    market.to_csv(output / 'polymarket_decisions.csv', index=False)
    folds.to_csv(output / 'folds.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)
    fixed_sweep(market, thresholds).to_csv(output / 'fixed_threshold_sweep.csv', index=False)
    paired_intervals(folds, names).to_csv(output / 'paired_intervals.csv', index=False)
    display = summary.loc[summary.source.eq('polymarket') & summary.scope.eq('all')]
    print(display[['rule', 'entries', 'hits', 'accuracy', 'retention', 'wilson_lower']].to_string(index=False))


def main():
    native, market = load_data()
    names, folds = walk_forward(native, market)
    native_test = native.loc[native.decision_time_utc.ge(START)]
    for frame, expected in [(native_test, ((1161, 628), (1006, 550))), (market, ((1150, 613), (1018, 547)))]:
        for rule, (entries, hits) in zip(names, expected):
            assert int(frame[rule].sum()) == entries
            assert int((frame[rule] & frame.direction.eq(frame.actual)).sum()) == hits
    write_results(OUTPUT, native, market, names, folds)


if __name__ == '__main__':
    main()
