"""Compare Chainlink and Binance inputs on paired historical Polymarket BTC 4h rounds."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer
from model.kronos import calc_time_stamps
from scripts.kronos_path_sampling import generate_cached, generate_reference, normalize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
BASELINE = DATA / 'backtest/polymarket/btc-4h/baseline'
CHAINLINK = DATA / 'processed/chainlink/twap60/sample'
OUT = ROOT / 'outputs/chainlink/btc-4h-comparison'
FEATURES = ['open', 'high', 'low', 'close', 'volume', 'amount']
MODELS = ('mini', 'small', 'base')
CASES = ('binance_full_features', 'binance_ohlc_only', 'chainlink_ohlc_only')
SAMPLES = 30
OPENING_LOOKBACK = 48
CHECKPOINT_LOOKBACK = 240
TEST_START = pd.Timestamp('2025-10-15T08:00:00Z')
EXIT_RULE = 'original_stats_and_fresh_mini_small'


def bars(hours, chainlink):
    file = (CHAINLINK / f'chainlink_btcusd_twap60_{hours}h.csv' if chainlink
            else DATA / f'binance_btcusdt_perp_{hours}h.csv')
    frame = pd.read_csv(file, parse_dates=['timestamps', 'available_at_utc']).set_index('timestamps')
    duration = pd.Timedelta(hours=hours)
    assert (frame.index.to_series().diff().dropna() == duration).all()
    assert (frame.available_at_utc == frame.index + duration).all()
    return frame


def holdings():
    signals = pd.read_csv(BASELINE/'baseline_signals.csv', parse_dates=['decision_time_utc'])
    markets = pd.read_csv(BASELINE/'markets.csv', usecols=['market_slug', 'window_start_utc', 'window_end_utc',
                          'winner', 'resolved_at_utc'], parse_dates=['window_start_utc', 'window_end_utc', 'resolved_at_utc'])
    original = signals.merge(markets, on='market_slug', validate='one_to_one')
    assert original.decision_time_utc.equals(original.window_start_utc)
    assert original.decision_time_utc.is_monotonic_increasing
    assert (original.window_end_utc-original.decision_time_utc == pd.Timedelta(hours=4)).all()
    assert len(original)==2537 and original.selected_baseline.sum()==1018
    return original


def sample_opening(original, candles):
    boundary = candles.index[OPENING_LOOKBACK]
    closes = candles.available_at_utc.iloc[-1]
    rows = original.loc[original.decision_time_utc.ge(boundary) & original.window_end_utc.le(closes)].copy()
    return opening_thresholds(rows)


def opening_thresholds(rows):
    folds = pd.read_csv(BASELINE/'entry_folds.csv', parse_dates=['start'])
    folds = folds.loc[folds.rule.eq('joint_q20'), ['start', 'parameters']].reset_index(drop=True)
    config = pd.DataFrame(folds.parameters.map(json.loads).tolist())
    folds = pd.concat((folds[['start']], config[['votes', 'gate']].rename(
        columns={'votes':'vote_threshold', 'gate':'q20_threshold'})), axis=1)
    rows = pd.merge_asof(rows, folds.sort_values('start'), left_on='decision_time_utc', right_on='start')
    assert rows.vote_threshold.notna().all()
    return rows


def sample_checkpoint(original, candles):
    held = original.loc[original.selected_baseline].copy().reset_index(drop=True)
    reference = pd.read_csv(BASELINE/'checkpoint_decisions.csv', parse_dates=['decision_time_utc', 'reevaluation_time_utc',
                            'target_end_utc'])
    assert held.market_slug.equals(reference.market_slug)
    assert held.predicted_direction.equals(reference.predicted_direction)
    assert held.decision_time_utc.equals(reference.decision_time_utc)
    assert held.window_end_utc.equals(reference.target_end_utc)
    assert reference.reevaluation_time_utc.eq(reference.decision_time_utc+pd.Timedelta(hours=1)).all()
    held = held.merge(reference.drop(columns=['predicted_direction','decision_time_utc']), on='market_slug',
                      validate='one_to_one')
    assert held.settlement_payout.eq(held.winner.eq(held.predicted_direction).astype(int)).all()
    kept = (held.reevaluation_time_utc.ge(candles.index[CHECKPOINT_LOOKBACK])
            & held.target_end_utc.le(candles.available_at_utc.iloc[-1]))
    return held, held.loc[kept].copy()


def forecast_data(table, times, lookback, horizon, ohlc_only):
    positions = table.index.get_indexer(times)
    assert np.all(positions>=lookback) and np.all(positions+horizon<=len(table))
    np.testing.assert_array_equal(table.available_at_utc.iloc[positions-1], times)
    prices = table[FEATURES].to_numpy(dtype=np.float32, copy=True)
    if ohlc_only:
        prices[:, 4:] = 0
    x, mean, scale = normalize(prices[positions[:, None]+np.arange(-lookback, 0)])
    stamps = calc_time_stamps(table.index.to_series()).to_numpy(dtype=np.int64)
    dated = stamps[positions[:, None]+np.arange(-lookback, horizon)]
    assert np.isfinite(x).all()
    return x, dated, mean, scale


def path_forecasts(model, tokenizer, data, uniforms, verify=False):
    x, stamps, mean, scale = data
    if verify:
        xx, tt = torch.from_numpy(x[:2]), torch.from_numpy(stamps[:2])
        fixed = uniforms[:, :, :2, :4]
        expected, expected_ids = generate_reference(model, tokenizer, xx, tt, fixed)
        actual, actual_ids = generate_cached(model, tokenizer, xx, tt, fixed)
        for found, target in zip(actual_ids, expected_ids):
            for found_part, target_part in zip(found, target):
                torch.testing.assert_close(found_part, target_part, atol=0, rtol=0)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
    paths = []
    for start in range(0, len(x), 12):
        end = min(len(x), start+12)
        normalized, _ = generate_cached(
            model, tokenizer, torch.from_numpy(x[start:end]), torch.from_numpy(stamps[start:end]),
            uniforms[:, :, start:end],
        )
        paths.append(normalized.numpy()*scale[start:end, None]+mean[start:end, None])
    paths = np.concatenate(paths)
    assert paths.shape == (len(x), SAMPLES, uniforms.shape[0], len(FEATURES))
    assert np.isfinite(paths).all() and (paths[..., :4]>0).all()
    return paths


def infer(opening, held, checkpoint, four, hour):
    native_grid = pd.date_range(TEST_START-pd.Timedelta(days=60), four['binance_full_features'].index[-1], freq='4h')
    positions = native_grid.get_indexer(opening.decision_time_utc)
    assert (positions>=0).all()
    open_uniforms = np.random.default_rng(20261218).random(
        (1, 2, len(native_grid), SAMPLES), dtype=np.float32)[:, :, positions]
    checkpoint_uniforms = np.random.default_rng(20261220).random(
        (3, 2, len(held), SAMPLES), dtype=np.float32)[:, :, checkpoint.index.to_numpy()]
    initial = {case: forecast_data(four[case], opening.decision_time_utc, OPENING_LOOKBACK, 1,
                                   case != 'binance_full_features') for case in CASES}
    refreshed = {case: forecast_data(hour[case], checkpoint.reevaluation_time_utc, CHECKPOINT_LOOKBACK, 3,
                                     case != 'binance_full_features') for case in CASES}
    weights = ROOT/'downloads/pretrained'
    output = {}
    with torch.inference_mode():
        for name in MODELS:
            suffix = '2k' if name == 'mini' else 'base'
            tokenizer = KronosTokenizer.from_pretrained(
                str(weights/f'Kronos-Tokenizer-{suffix}'), local_files_only=True).eval()
            model = Kronos.from_pretrained(str(weights/f'Kronos-{name}'), local_files_only=True).eval()
            for case in CASES:
                output[f'opening_{case}_{name}'] = path_forecasts(
                    model, tokenizer, initial[case], open_uniforms,
                    verify=name == 'base' and case == 'chainlink_ohlc_only')
                if name in ('mini','small'):
                    output[f'checkpoint_{case}_{name}'] = path_forecasts(
                        model, tokenizer, refreshed[case], checkpoint_uniforms,
                        verify=case == 'chainlink_ohlc_only')
            print(f'{name} paths complete', flush=True)
    np.savez_compressed(OUT/'paths.npz', **output)
    return output


def opening_volatility(bars, times):
    positions = bars.index.get_indexer(times)
    assert (positions >= 7).all()
    closes = bars.close.to_numpy()[positions[:, None]+np.arange(-7, 0)]
    typical = np.sqrt(np.square(np.diff(np.log(closes), axis=1)).mean(axis=1))
    assert np.all(typical > 0)
    return typical


def opening_scores(opening, typical_moves, paths, cases=CASES, output=OUT):
    final = opening.drop(columns=['resolved_at_utc']).copy()
    actual = final.winner.to_numpy()
    rows = []
    metrics = []

    def stats(case, rule, forecasts, take):
        wins = int((np.equal(forecasts, actual) & take).sum())
        entries = int(take.sum())
        return dict(case=case, rule=rule, windows=len(actual), entries=entries, hits=wins,
                    accuracy=wins/entries if entries else np.nan, cost_usd=.50*entries,
                    gross_pnl_usd=wins-.50*entries, gross_roi=(wins-.50*entries)/(.50*entries) if entries else np.nan)

    all_cases = np.ones(len(final), bool)
    rows.append(stats('original_binance_240', 'unanimous_wfo_votes_q20',
                      final.predicted_direction, final.selected_baseline))
    rows.append(stats('always_up', 'unfiltered', np.full(len(final), 'Up'), all_cases))
    for case in cases:
        typical = typical_moves[case]
        drawn = np.stack([paths[f'opening_{case}_{name}'][:, :, 0, :] for name in MODELS], axis=1)
        changes = drawn[..., 3]-drawn[..., 0]
        up, down = (changes>0).sum(axis=2), (changes<0).sum(axis=2)
        direction = np.where((up>down) | ((up==down) & (changes.mean(axis=2)>=0)), 'Up', 'Down')
        majority = np.where((direction=='Up').sum(axis=1)>=2, 'Up','Down')
        same = np.all(direction==majority[:, None], axis=1)
        votes = np.sort(np.maximum(up,down),axis=1)[:, 1]
        signed_moves = np.log(drawn[...,3]/drawn[...,0]) * np.where(majority=='Up', 1, -1)[:, None, None]
        q20 = np.quantile(signed_moves.reshape(len(final), -1)/typical[:,None], .20, axis=1)
        entry = same & (votes>=final.vote_threshold.to_numpy()) & (
            final.q20_threshold.isna().to_numpy() | (q20>=final.q20_threshold.to_numpy()))
        for index, name in enumerate(MODELS):
            final[f'{case}_{name}_direction'] = direction[:,index]
            final[f'{case}_{name}_up_votes'] = up[:,index]
            metrics.append(stats(case, name, direction[:,index], all_cases))
        final[f'{case}_direction'] = majority
        final[f'{case}_unanimous'] = same
        final[f'{case}_median_votes'] = votes
        final[f'{case}_q20'] = q20
        final[f'{case}_entry'] = entry
        rows.append(stats(case, 'two_model_majority_unfiltered', majority, all_cases))
        rows.append(stats(case, 'unanimous_wfo_votes_q20', majority, entry))
    final.to_csv(output/'opening_decisions.csv', index=False, float_format='%.10g')
    pd.DataFrame(metrics).to_csv(output/'opening_model_results.csv', index=False, float_format='%.10g')
    return pd.DataFrame(rows)


def logistic(values):
    return 1/(1+np.exp(-np.clip(values, -30, 30)))


def fit_offset(train_price, train_x, outcome, test_price, test_x):
    """Reuse the original exit estimator's penalty and price offset."""
    center, scale = train_x.mean(axis=0), train_x.std(axis=0)
    scale[scale<1e-8] = 1
    design = np.column_stack((np.ones(len(train_x)), np.clip((train_x-center)/scale,-4,4)))
    future = np.column_stack((np.ones(len(test_x)), np.clip((test_x-center)/scale,-4,4)))
    train = np.clip(train_price,.01,.99)
    test = np.clip(test_price,.01,.99)
    offset = np.log(train/(1-train))
    target_offset = np.log(test/(1-test))
    penalty = np.diag([.03]+[.08]*train_x.shape[1])
    weights = np.zeros(design.shape[1])
    for _ in range(25):
        p = logistic(offset+design@weights)
        gradient = design.T@(p-outcome)/len(p)+penalty@weights
        hessian = design.T@((p*(1-p))[:,None]*design)/len(p)+penalty
        update = np.linalg.solve(hessian,gradient)
        weights -= update
        if np.max(abs(update)) < 1e-9:
            break
    return logistic(target_offset+future@weights)


def checkpoint_scores(held, checkpoint, hour, paths):
    final = checkpoint[['market_slug','decision_time_utc','reevaluation_time_utc','target_end_utc',
                        'predicted_direction','winner','settlement_payout','market_reference_exit_price']].copy()
    original_raw = held[['mini_raw_probability_held_side','small_raw_probability_held_side']].to_numpy()
    original_raw = np.rint(original_raw*SAMPLES).sum(axis=1)/(2*SAMPLES)
    indices = checkpoint.index.to_numpy()
    mark = held.market_reference_exit_price.to_numpy()
    result = held.settlement_payout.to_numpy()
    target = result[indices]
    open_direction = checkpoint.predicted_direction.eq('Up').to_numpy()
    forecasts = {}
    for case in CASES:
        first_hour = hour[case].loc[checkpoint.decision_time_utc]
        start_price = first_hour.open.to_numpy()
        final[f'{case}_start_price'] = start_price
        member_count = []
        for name in ('mini','small'):
            close = paths[f'checkpoint_{case}_{name}'][:, :, -1, 3]
            votes = ((close >= start_price[:, None])==open_direction[:, None]).sum(axis=1)
            final[f'{case}_{name}_held_votes'] = votes
            member_count.append(votes)
        forecasts[case] = np.sum(member_count,axis=0)/(2*SAMPLES)
    np.testing.assert_array_equal(forecasts['binance_full_features'], original_raw[indices])

    binance = hour['binance_full_features']
    first_hour = binance.loc[held.decision_time_utc]
    assert np.array_equal(first_hour.available_at_utc.to_numpy(), held.reevaluation_time_utc.to_numpy())
    vol = np.log(binance.close.shift(1)).diff().pow(2).rolling(24).mean().pow(.5)
    past_vol = vol.reindex(held.decision_time_utc).to_numpy()
    known_move = np.where(held.predicted_direction.eq('Up'),1.,-1.)*np.log(
        first_hour.close.to_numpy()/first_hour.open.to_numpy())/past_vol
    old_features = np.column_stack((known_move, held.median_votes, held.lower_move_quantile))
    train_features = np.column_stack((old_features, original_raw))
    test_mark = mark[indices]
    elapsed = (checkpoint.decision_time_utc-TEST_START)//pd.Timedelta(days=30)
    out = {case:np.full(len(checkpoint),np.nan) for case in CASES}
    for fold in elapsed.unique():
        boundary = TEST_START + pd.Timedelta(days=30*int(fold))
        past = (held.decision_time_utc.ge(boundary-pd.Timedelta(days=60))
                & held.resolved_at_utc.le(boundary) & held.decision_time_utc.lt(boundary)).to_numpy()
        train = past & np.isfinite(mark)
        test = elapsed.eq(fold).to_numpy() & np.isfinite(test_mark)
        assert train.sum()>=48 and not train[indices[test]].any()
        for case, raw in forecasts.items():
            feature = np.column_stack((old_features[indices[test]],raw[test]))
            out[case][test] = fit_offset(mark[train],train_features[train],result[train],test_mark[test],feature)
    np.testing.assert_allclose(out['binance_full_features'], checkpoint[f'{EXIT_RULE}_probability'],
                               atol=5e-8, rtol=1e-8, equal_nan=True)
    rows = []
    for case in ('hold', *CASES):
        if case == 'hold':
            sold = np.zeros(len(final),bool)
            accuracy = raw_brier = calibrated_brier = np.nan
        else:
            raw = forecasts[case]
            p = out[case]
            sold = (test_mark-p>=.02)
            valid = np.isfinite(p)
            accuracy = ((raw>=.5)==target).mean()
            raw_brier = np.mean((raw-target)**2)
            calibrated_brier = np.mean((p[valid]-target[valid])**2)
            final[f'{case}_raw_probability_held_side'] = raw
            final[f'{case}_calibrated_probability_held_side'] = p
        pnl = np.where(sold,test_mark,target)-.50
        final[f'{case}_sell'] = sold
        final[f'{case}_pnl_usd'] = pnl
        if case == 'binance_full_features':
            np.testing.assert_array_equal(sold, checkpoint[f'{EXIT_RULE}_sell'])
            np.testing.assert_allclose(pnl, checkpoint[f'{EXIT_RULE}_pnl_usd'], atol=1e-8, rtol=0)
        rows.append(dict(case=case, entries=len(final), early_exits=int(sold.sum()),
                         scored_with_quote=int(np.isfinite(test_mark).sum()), gross_pnl_usd=pnl.sum(),
                         gross_roi=pnl.sum()/(.50*len(final)), raw_path_accuracy=accuracy,
                         raw_brier=raw_brier, calibrated_brier=calibrated_brier))
    final.to_csv(OUT/'checkpoint_decisions.csv', index=False, float_format='%.10g')
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    base_four, base_hour = bars(4, False), bars(1, False)
    four = dict(zip(CASES, (base_four,base_four,bars(4, True))))
    hour = dict(zip(CASES, (base_hour,base_hour,bars(1, True))))
    original = holdings()
    opening = sample_opening(original, four['chainlink_ohlc_only'])
    held, checkpoint = sample_checkpoint(original, hour['chainlink_ohlc_only'])
    print(f'{len(opening)} matched opening windows, {len(checkpoint)} original entries for checkpoint', flush=True)
    paths = infer(opening, held, checkpoint, four, hour)
    typical_moves = {case: opening_volatility(four[case], opening.decision_time_utc) for case in CASES}
    summaries = {'opening_summary': opening_scores(opening, typical_moves, paths),
                 'checkpoint_summary': checkpoint_scores(held, checkpoint, hour, paths)}
    for name, report in summaries.items():
        report.to_csv(OUT/f'{name}.csv', index=False, float_format='%.10g')
        print(report.to_string(index=False), flush=True)
    file = OUT.parent/'chainlink-btc-4h-baseline-comparison.zip'
    stage = file.with_suffix('.tmp')
    with ZipFile(stage,'w',compression=ZIP_DEFLATED) as bundle:
        for name in ['opening_summary.csv','opening_decisions.csv','opening_model_results.csv',
                     'checkpoint_summary.csv','checkpoint_decisions.csv','paths.npz']:
            bundle.write(OUT/name, name)
        bundle.write(ROOT/'docs/chainlink-btc-4h-comparison.md','README.md')
    with ZipFile(stage) as bundle:
        assert bundle.testzip() is None
    stage.replace(file)


if __name__ == '__main__':
    main()
