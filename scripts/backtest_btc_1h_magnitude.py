"""Apply the BTC 4h vote, Q20 and forecast amplitude entry rules to BTC 1h."""
import numpy as np
import pandas as pd

from scripts.backtest_btc_4h_magnitude import (
    MODELS, ROOT, START, features, fixed_sweep, load_native_forecasts, walk_forward, write_results,
)

BASE = ROOT / 'data/backtest/polymarket/btc-1h'
BASELINE = BASE / 'baseline'
ARCHIVE = BASE / 'forecast_archive/kronos-btc-1h-wfo.zip'
OUTPUT = ROOT / 'outputs/polymarket/btc-1h-magnitude'
FIXED_THRESHOLDS = (.025, .05, .075, .10, .125, .15, .175, .20, .25, .30, .35, .40, .50, .75, 1., 1.5)


def load_data():
    native, paths, labels = load_native_forecasts(ARCHIVE, 11740, '1h')
    hourly = pd.read_csv(ROOT / 'data/binance_btcusdt_perp_1h.csv',
                         usecols=['timestamps', 'available_at_utc', 'close'],
                         parse_dates=['timestamps', 'available_at_utc']).set_index('timestamps')
    assert hourly.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()
    scored = features(pd.DatetimeIndex(native.decision_time_utc), paths, hourly, hours=1)
    native = native.merge(scored, on='decision_time_utc', validate='one_to_one')
    for name in MODELS:
        original = labels.loc[labels.model.eq(f'Kronos-{name}')]
        np.testing.assert_array_equal(native.decision_time_utc, original.decision_time_utc)
        np.testing.assert_array_equal(native[f'{name}_direction'], original.predicted_direction)
        np.testing.assert_array_equal(native[f'{name}_up_votes'], original.up_votes)
        np.testing.assert_array_equal(native[f'{name}_down_votes'], original.down_votes)
        np.testing.assert_array_equal(native.actual, original.actual_direction)
    test = native.loc[native.decision_time_utc.ge(START)].copy()
    assert len(test) == 10300 and test.actual.eq('Flat').sum() == 3

    signals = pd.read_csv(BASELINE / 'kronos_signals_1h.csv', parse_dates=['decision_time_utc', 'target_end_utc'])
    test = test.merge(signals, on='decision_time_utc', validate='one_to_one', suffixes=('', '_archived'))
    assert len(test) == 10300
    np.testing.assert_array_equal(test.target_bar_end_utc, test.target_end_utc)
    np.testing.assert_array_equal(test.unanimous, test.three_model_agreement)
    np.testing.assert_array_equal(test.votes, test.median_supporting_votes)
    np.testing.assert_array_equal(test.actual, test.binance_actual_direction)
    for name in MODELS:
        np.testing.assert_array_equal(test[f'{name}_direction'], test[f'{name}_direction_archived'])

    markets = pd.read_csv(BASELINE / 'markets.csv',
                          usecols=['market_slug', 'window_start_utc', 'window_end_utc', 'winner', 'label_source',
                                   'market_count_same_window'],
                          parse_dates=['window_start_utc', 'window_end_utc'])
    matched = markets.merge(test, left_on=['window_start_utc', 'window_end_utc'],
                            right_on=['decision_time_utc', 'target_bar_end_utc'], validate='many_to_one')
    assert len(matched) == 10290 and matched.decision_time_utc.nunique() == 10275
    market = matched.loc[matched.market_count_same_window.eq(1)].sort_values('decision_time_utc').copy()
    market = market.drop(columns=['actual']).rename(columns={'winner': 'actual'})
    assert len(market) == 10260 and market.market_slug.is_unique and market.decision_time_utc.is_unique
    assert market.actual.isin(['Up', 'Down']).all()
    assert market.window_end_utc.sub(market.window_start_utc).eq(pd.Timedelta(hours=1)).all()
    reference = pd.read_csv(BASELINE / 'direction_decisions.csv', parse_dates=['decision_time_utc'])
    market = market.merge(reference[['market_slug', 'decision_time_utc', 'winner', 'label_source', 'direction',
                                     'unanimous', 'passes_votes', 'passes_amplitude', 'median_votes',
                                     'lower_move_quantile']], on=['market_slug', 'decision_time_utc'],
                          validate='one_to_one', suffixes=('', '_reference'))
    assert len(market) == 10260
    np.testing.assert_array_equal(market.actual, market.winner)
    np.testing.assert_array_equal(market.label_source, market.label_source_reference)
    np.testing.assert_array_equal(market.unanimous, market.unanimous_reference)
    np.testing.assert_array_equal(market.votes, market.median_votes)
    unanimous = market.unanimous
    np.testing.assert_array_equal(market.loc[unanimous, 'direction'], market.loc[unanimous, 'direction_reference'])
    np.testing.assert_allclose(market.loc[unanimous, 'q20'], market.loc[unanimous, 'lower_move_quantile'],
                               atol=3e-5, rtol=1e-5)
    market['selected_without_amplitude'] = market.passes_votes
    market['selected_baseline'] = market.passes_amplitude
    np.testing.assert_array_equal(market.selected_without_amplitude, market.passes_prior_1h_consensus_filter)
    return native, market, signals


def baseline_configs():
    folds = pd.read_csv(BASELINE / 'signal_folds.csv', parse_dates=['test_start_utc'])
    archived = {'baseline': {}, 'joint_q20': {}}
    for row in folds.itertuples():
        key = 'baseline' if row.rule == 'votes' else 'joint_q20'
        archived[key][row.test_start_utc] = dict(votes=int(row.votes_min),
                                                gate=None if pd.isna(row.q20_min) else float(row.q20_min))
    assert all(len(configs) == 15 for configs in archived.values())
    return archived, folds


def verify_baselines(native, market, signals, folds, archived_folds):
    test = native.loc[native.decision_time_utc.ge(START)]
    np.testing.assert_array_equal(test.decision_time_utc, signals.decision_time_utc)
    np.testing.assert_array_equal(test.original_votes, signals.passes_prior_1h_consensus_filter)
    for old_rule, rule in [('votes', 'original_votes'), ('votes_q20', 'original_q20')]:
        archived = archived_folds.loc[archived_folds.rule.eq(old_rule)].set_index('test_start_utc')
        found = folds.loc[folds.rule.eq(rule)].set_index('fold_start_utc').reindex(archived.index)
        np.testing.assert_array_equal(found.calibration_entries, archived.train_selected)
        np.testing.assert_array_equal(found.calibration_hits, archived.train_hits)
        np.testing.assert_array_equal(found.binance_entries, archived.test_selected)
    for rule, expected in [('original_votes', (4804, 2421)), ('original_q20', (4098, 2077))]:
        count = int(market[rule].sum())
        hits = int((market[rule] & market.direction.eq(market.actual)).sum())
        assert (count, hits) == expected


def main():
    native, market, signals = load_data()
    archived, archived_folds = baseline_configs()
    names, folds = walk_forward(native, market, archived=archived, calibration_count=1440)
    verify_baselines(native, market, signals, folds, archived_folds)
    write_results(OUTPUT, native, market, names, folds, thresholds=FIXED_THRESHOLDS)
    fixed_sweep(native.loc[native.decision_time_utc.ge(START)], FIXED_THRESHOLDS).to_csv(
        OUTPUT / 'binance_fixed_threshold_sweep.csv', index=False)


if __name__ == '__main__':
    main()
