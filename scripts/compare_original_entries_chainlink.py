"""Reconcile the original 1,018 entries and replay the overlapping Chainlink exits."""
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer
from scripts.compare_chainlink_240 import chainlink_hours
from scripts.compare_chainlink_backtest import (
    BASELINE, DATA, ROOT, SAMPLES, TEST_START, bars, fit_offset, forecast_data, path_forecasts,
)

OUTPUT = ROOT/'outputs/chainlink/btc-4h-original-entry-exit'
REFERENCE = DATA/'backtest/polymarket/btc-4h/chainlink-exit/original_entry_reference_prices.csv'
OLD_RULE = 'original_stats_and_fresh_mini_small'
HOUR = pd.Timedelta(hours=1)
FIT_WINDOW = pd.Timedelta(days=60)
STEP = pd.Timedelta(days=30)
LOOKBACK = 240
EDGE = .02
CASES = ('binance_ohlc_original_fit','chainlink_original_fit','chainlink_refit')


def inputs():
    dates = ['decision_time_utc','reevaluation_time_utc','target_end_utc']
    old = pd.read_csv(BASELINE/'checkpoint_decisions.csv',parse_dates=dates)
    resolved = pd.read_csv(BASELINE/'markets.csv',usecols=['market_slug','winner','resolved_at_utc'],
                           parse_dates=['resolved_at_utc'])
    old = old.merge(resolved,on='market_slug',validate='one_to_one')
    assert len(old)==1018 and old.market_slug.is_unique and old.decision_time_utc.is_monotonic_increasing
    assert old.settlement_payout.eq(old.predicted_direction.eq(old.winner).astype(int)).all()
    assert old.reevaluation_time_utc.eq(old.decision_time_utc+HOUR).all()
    assert old.target_end_utc.eq(old.reevaluation_time_utc+3*HOUR).all()
    flags = pd.read_csv(BASELINE/'baseline_signals.csv',usecols=['market_slug','median_votes','lower_move_quantile',
                        'selected_baseline'])
    assert old.market_slug.equals(flags.loc[flags.selected_baseline,'market_slug'].reset_index(drop=True))
    old = old.merge(flags.drop(columns='selected_baseline'),on='market_slug',validate='one_to_one')
    hourly = chainlink_hours()
    selected = old.reevaluation_time_utc.ge(hourly.index[LOOKBACK]) & old.target_end_utc.le(hourly.available_at_utc.iloc[-1])
    overlap = old.loc[selected].copy()
    refs = pd.read_csv(REFERENCE).set_index('market_slug')
    overlap['official_price_to_beat'] = overlap.market_slug.map(refs.official_price_to_beat)
    return old,overlap,hourly


def features(hourly, labels, reference):
    first = hourly.reindex(labels.decision_time_utc)
    np.testing.assert_array_equal(first.available_at_utc, labels.reevaluation_time_utc)
    past = np.log(hourly.close.shift(1)).diff().pow(2).rolling(24).mean().pow(.5)
    scale = past.reindex(first.index).to_numpy()
    sign = np.where(labels.predicted_direction.eq('Up'),1,-1)
    move = sign*np.log(first.close.to_numpy()/reference)/scale
    stats = np.column_stack((move,labels.median_votes,labels.lower_move_quantile))
    assert np.isfinite(stats).all()
    return stats


def model_features(old, overlap, binance, chainlink):
    start = chainlink.open.reindex(overlap.decision_time_utc).to_numpy()
    official = overlap.official_price_to_beat.to_numpy()
    anchor = np.where(np.isfinite(official),official,start)
    assert np.allclose(anchor,start,rtol=0,atol=1e-7)
    overlap['chainlink_start_reference'] = anchor
    bi = forecast_data(binance,overlap.reevaluation_time_utc,LOOKBACK,3,ohlc_only=True)
    ch = forecast_data(chainlink,overlap.reevaluation_time_utc,LOOKBACK,3,ohlc_only=True)
    np.testing.assert_array_equal(bi[1],ch[1])
    uniforms = np.random.default_rng(20261220).random((3,2,len(old),SAMPLES),dtype=np.float32)
    uniforms = uniforms[:,:,overlap.index.to_numpy()]
    weights = ROOT/'downloads/pretrained'
    held_up = overlap.predicted_direction.eq('Up').to_numpy()[:,None]
    cases = {
        'binance_ohlc': (bi,overlap.binance_start_reference.to_numpy()),
        'chainlink_ohlc': (ch,anchor),
    }
    raw = {case:np.zeros(len(overlap)) for case in cases}
    all_paths = {}
    with torch.inference_mode():
        for name in ('mini','small'):
            suffix = '2k' if name=='mini' else 'base'
            tokenizer = KronosTokenizer.from_pretrained(
                str(weights/f'Kronos-Tokenizer-{suffix}'),local_files_only=True).eval()
            model = Kronos.from_pretrained(str(weights/f'Kronos-{name}'),local_files_only=True).eval()
            for case, (data,initial) in cases.items():
                paths = path_forecasts(model,tokenizer,data,uniforms,verify=case=='chainlink_ohlc')
                votes = ((paths[:,:,-1,3]>=initial[:,None])==held_up).sum(axis=1)
                raw[case] += votes
                overlap[f'{case}_{name}_votes'] = votes
                all_paths[f'{case}_{name}'] = paths
                print(f'{case} {name}: {len(paths)} original entries complete',flush=True)
    np.savez_compressed(OUTPUT/'paths.npz',**all_paths)
    for case,votes in raw.items():
        overlap[f'{case}_raw_probability'] = votes/(2*SAMPLES)
    existing = old[['mini_raw_probability_held_side','small_raw_probability_held_side']].to_numpy()
    old_raw = np.rint(SAMPLES*existing).sum(axis=1)/(2*SAMPLES)
    old_stat = features(binance,old,old.binance_start_reference.to_numpy())
    new_stat = features(chainlink,overlap,anchor)
    return (np.column_stack((old_stat,old_raw)),
            np.column_stack((old_stat[overlap.index],overlap.binance_ohlc_raw_probability)),
            np.column_stack((new_stat,overlap.chainlink_ohlc_raw_probability)))


def replay(old, sample, baseline_x, binance_x, chainlink_x):
    known = old.market_reference_exit_price.notna().to_numpy()
    price = old.market_reference_exit_price.to_numpy()
    payout = old.settlement_payout.to_numpy()
    idx = sample.index.to_numpy()
    results = {key:np.full(len(sample),np.nan) for key in CASES}
    dates = pd.date_range(TEST_START,sample.decision_time_utc.iloc[-1],freq=STEP)
    audit = []
    for boundary in dates:
        past = (old.decision_time_utc.ge(boundary-FIT_WINDOW) & old.decision_time_utc.lt(boundary)
                & old.resolved_at_utc.le(boundary)).to_numpy() & known
        test = (sample.decision_time_utc.ge(boundary) & sample.decision_time_utc.lt(boundary+STEP)).to_numpy()
        test &= known[idx]
        if not test.any():
            continue
        assert past.sum()>=48 and not past[idx[test]].any()
        test_cost = price[idx[test]]
        target = payout[past]
        predicted = fit_offset(price[past],baseline_x[past],target,test_cost,baseline_x[idx[test]])
        np.testing.assert_allclose(predicted,sample.loc[test,f'{OLD_RULE}_probability'],atol=5e-8,rtol=1e-8)
        results[CASES[0]][test] = fit_offset(price[past],baseline_x[past],target,test_cost,binance_x[test])
        results[CASES[1]][test] = fit_offset(price[past],baseline_x[past],target,test_cost,chainlink_x[test])
        local_past = past[idx]
        if local_past.sum()>=48:
            results[CASES[2]][test] = fit_offset(
                price[idx[local_past]],chainlink_x[local_past],payout[idx[local_past]],test_cost,chainlink_x[test])
        audit.append(dict(fold_start_utc=boundary,old_training=int(past.sum()),
                          chainlink_training=int(local_past.sum()),same_sample_priced=int(test.sum()),
                          chainlink_refit=bool(local_past.sum()>=48)))
    valid = sample[f'{OLD_RULE}_probability'].notna().to_numpy()
    assert all(np.array_equal(np.isfinite(results[case]),valid) for case in CASES[:2])
    for name,values in results.items():
        sale = (price[idx]-values)>=EDGE
        sample[f'{name}_probability'] = values
        sample[f'{name}_sell'] = sale
        sample[f'{name}_pnl_usd'] = np.where(sale,price[idx],payout[idx])-.5
    pd.DataFrame(audit).to_csv(OUTPUT/'folds.csv',index=False)


def account(trades, mask, scope, rule, column):
    pnl = trades.loc[mask,column+'_pnl_usd'].to_numpy()
    assert np.isfinite(pnl).all()
    up, down = pnl>1e-9,pnl<-1e-9
    profit,loss = pnl[up].sum(),-pnl[down].sum()
    exits = trades.loc[mask,column+'_sell'].sum()
    net = profit-loss
    return dict(scope=scope,rule=rule,entries=len(pnl),early_exits=int(exits),
                profitable=int(up.sum()),losing=int(down.sum()),breakeven=int((~(up|down)).sum()),
                positive_pnl_usd=profit,negative_pnl_usd=loss,net_pnl_usd=net,
                gross_roi=net/(.50*len(pnl)) if len(pnl) else np.nan)


def summarize(old, overlap):
    rows = []
    original = {'hold':'hold','original_binance_exit':OLD_RULE}
    recalculated = original | {case:case for case in CASES}
    for rule,column in original.items():
        rows.append(account(old,np.ones(len(old),bool),'all_original_entries',rule,column))
    for scope, mask in [('paired_coverage',np.ones(len(overlap),bool)),
                        ('paired_refit_test',overlap.chainlink_refit_probability.notna())]:
        for rule,column in recalculated.items():
            rows.append(account(overlap,mask,scope,rule,column))
    report = pd.DataFrame(rows)
    result = report.loc[report.scope.eq('all_original_entries')&report.rule.eq('original_binance_exit')].iloc[0]
    assert tuple(result[['entries','profitable','losing','breakeven']])==(1018,568,443,7)
    assert round(result.positive_pnl_usd,2)==224.14
    report.to_csv(OUTPUT/'summary.csv',index=False,float_format='%.10g')
    return report


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    old,overlap,chainlink = inputs()
    binance = bars(1,False)
    print(f'Locked original entries {len(old)}; Chainlink input coverage {len(overlap)}.',flush=True)
    baseline_x,binance_x,chainlink_x = model_features(old,overlap,binance,chainlink)
    replay(old,overlap,baseline_x,binance_x,chainlink_x)
    summary = summarize(old,overlap)
    overlap.to_csv(OUTPUT/'paired_decisions.csv',index=False,float_format='%.10g')
    coverage = dict(
        original_entries=len(old), paired_entries=len(overlap), without_chainlink_history=len(old)-len(overlap),
        first_original_entry_paired=overlap.decision_time_utc.iloc[0].isoformat(),
        last_original_settlement_paired=overlap.target_end_utc.iloc[-1].isoformat(),
        priced_checkpoints=int(overlap.market_reference_exit_price.notna().sum()),
        official_chainlink_anchors=int(overlap.official_price_to_beat.notna().sum()),
    )
    (OUTPUT/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    path = OUTPUT.parent/'chainlink-original-1018-entry-exit-comparison.zip'
    stage = path.with_suffix('.tmp')
    with ZipFile(stage,'w',compression=ZIP_DEFLATED) as archive:
        for file in ('summary.csv','paired_decisions.csv','folds.csv','paths.npz','coverage.json'):
            archive.write(OUTPUT/file,file)
        archive.write(ROOT/'docs/chainlink-original-entries-audit.md','README.md')
    with ZipFile(stage) as archive:
        assert archive.testzip() is None
    stage.replace(path)
    print(summary.to_string(index=False))
    print(json.dumps(coverage,indent=2))
    print(path)


if __name__=='__main__':
    main()
