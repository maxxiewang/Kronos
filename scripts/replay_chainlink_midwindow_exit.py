"""Replay the Polymarket BTC 4h early-exit strategy with Chainlink price inputs."""
import csv
import json
from io import TextIOWrapper
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer
from scripts.compare_chainlink_240 import LOOKBACK, OUTPUT as OPENING_OUTPUT, chainlink_hours, resample
from scripts.compare_chainlink_backtest import (
    BASELINE, DATA, MODELS, ROOT, SAMPLES, TEST_START,
    fit_offset, forecast_data, opening_volatility, path_forecasts,
)

OUT = ROOT/'outputs/chainlink/btc-4h-midwindow-exit'
REFERENCE = DATA/'backtest/polymarket/btc-4h/chainlink-exit/official_reference_prices.csv'
MINUTES = DATA/'raw/polymarket/btc-4h/polymarket-btc-4h-minute-backtest.zip'
FIT_WINDOW = pd.Timedelta(days=60)
TEST_WINDOW = pd.Timedelta(days=30)
HOUR = pd.Timedelta(hours=1)
FOUR_HOURS = 4*HOUR
EDGE = .02
VOTES = (0,17,18,20,21,23,24,26,27)
Q20 = (None,-.25,0.,.1,.25)
OLD_EXIT = 'original_stats_and_fresh_mini_small'


def read_opening():
    fields = ['decision_time_utc','window_end_utc']
    base = pd.read_csv(OPENING_OUTPUT/'opening_decisions.csv', parse_dates=fields)
    labels = pd.read_csv(BASELINE/'markets.csv', usecols=['market_slug','resolved_at_utc'],
                         parse_dates=['resolved_at_utc'])
    refs = pd.read_csv(REFERENCE)
    base = base.merge(labels,on='market_slug',validate='one_to_one')
    base = base.merge(refs,on='market_slug',how='left',validate='one_to_one')
    assert base.market_slug.is_unique and base.decision_time_utc.is_monotonic_increasing
    base['direction'] = base.chainlink_ohlc_only_direction
    base['votes'] = base.chainlink_ohlc_only_median_votes
    base['q20'] = base.chainlink_ohlc_only_q20
    base['unanimous'] = base.chainlink_ohlc_only_unanimous
    base['checkpoint_utc'] = base.decision_time_utc+HOUR
    base['payout'] = base.direction.eq(base.winner).astype(int)
    return base


def checkpoint_marks(opening):
    slugs = set(opening.market_slug)
    marks = {'up':{},'down':{}}
    with ZipFile(MINUTES) as archive, archive.open('trade_bars_1m.csv') as stream:
        for row in csv.DictReader(TextIOWrapper(stream,encoding='utf-8')):
            slug = row['market_slug']
            if slug not in slugs or not 60<=int(row['minute_from_start'])<65:
                continue
            for name, sides in marks.items():
                price = row[f'{name}_close']
                if price and slug not in sides:
                    sides[slug] = (float(price),row['available_at_utc'])

    for side in marks:
        observations = pd.DataFrame.from_dict(marks[side],orient='index',columns=['price','available'])
        opening[side+'_exit_price'] = opening.market_slug.map(observations.price)
        opening[side+'_exit_available_at'] = pd.to_datetime(opening.market_slug.map(observations.available),utc=True)
    up = opening.direction.eq('Up')
    opening['exit_price'] = opening.up_exit_price.where(up,opening.down_exit_price)
    opening['exit_available_at'] = opening.up_exit_available_at.where(up,opening.down_exit_available_at)
    timed = opening.loc[opening.exit_price.notna()]
    assert timed.exit_available_at.gt(timed.checkpoint_utc).all()
    assert timed.exit_available_at.le(timed.checkpoint_utc+pd.Timedelta(minutes=5)).all()
    old = pd.read_csv(BASELINE/'checkpoint_decisions.csv')
    match = opening.merge(old[['market_slug','market_reference_exit_price']],on='market_slug')
    held_mark = match.up_exit_price.where(match.predicted_direction.eq('Up'),match.down_exit_price)
    np.testing.assert_allclose(held_mark,match.market_reference_exit_price,atol=1e-8,rtol=1e-8,equal_nan=True)


def native_calibration_table(hourly, opening):
    native = resample(hourly,0)
    first = native.index[LOOKBACK]
    cut = first+FIT_WINDOW
    dates = native.index[(native.index>=first) & (native.index+FOUR_HOURS<=cut)]
    assert len(dates)==360 and dates[-1]+FOUR_HOURS==cut
    native_rows = pd.DataFrame(index=dates)
    candles = native.loc[dates]
    actual = np.sign(candles.close.to_numpy()-candles.open.to_numpy())
    native_rows['actual'] = np.select((actual>0,actual<0),('Up','Down'),default='Flat')
    native_rows['typical_move'] = opening_volatility(native,dates)
    overlap = pd.Index(opening.decision_time_utc).get_indexer(dates)
    missing = overlap<0
    context = forecast_data(native,dates[missing],LOOKBACK,1,ohlc_only=True)
    seed = np.random.default_rng(20261218)
    uniforms = seed.random((1,2,len(dates),SAMPLES),dtype=np.float32)[:,:,missing]
    return cut, native_rows, overlap, missing, context, uniforms


def infer(hourly, opening, native_rows, overlap, missing, native_data, native_uniforms):
    checkpoint_data = forecast_data(hourly,opening.checkpoint_utc,LOOKBACK,3,ohlc_only=True)
    uniforms = np.random.default_rng(20261220).random((3,2,len(opening),SAMPLES),dtype=np.float32)
    directory = ROOT/'downloads/pretrained'
    fits, refreshed = {}, {}
    with np.load(OPENING_OUTPUT/'paths.npz') as saved, torch.inference_mode():
        for name in MODELS:
            suffix = '2k' if name=='mini' else 'base'
            tokenizer = KronosTokenizer.from_pretrained(
                str(directory/f'Kronos-Tokenizer-{suffix}'),local_files_only=True).eval()
            model = Kronos.from_pretrained(str(directory/f'Kronos-{name}'),local_files_only=True).eval()
            novel = path_forecasts(model,tokenizer,native_data,native_uniforms,verify=name=='base')[:,:,0]
            combined = np.empty((len(native_rows),SAMPLES,novel.shape[-1]),dtype=novel.dtype)
            combined[missing] = novel
            combined[~missing] = saved[f'opening_chainlink_ohlc_only_{name}'][overlap[~missing],:,0]
            fits[name] = combined
            print(f'{name}: {missing.sum()} additional Chainlink native calibration forecasts',flush=True)
            if name != 'base':
                refreshed[name] = path_forecasts(model,tokenizer,checkpoint_data,uniforms,verify=True)
                print(f'{name}: {len(opening)} Chainlink one-hour checkpoints forecast',flush=True)
    np.savez_compressed(OUT/'paths.npz', **{f'native_{k}':v for k,v in fits.items()},
                        **{f'checkpoint_{k}':v for k,v in refreshed.items()})
    return fits,refreshed


def native_features(native, fits):
    samples = np.stack([fits[name] for name in MODELS],axis=1)
    moves = samples[...,3]-samples[...,0]
    up, down = (moves>0).sum(axis=2),(moves<0).sum(axis=2)
    directions = np.where((up>down)|((up==down)&(moves.mean(axis=2)>=0)), 'Up','Down')
    sign = np.where(directions[:,0]=='Up',1.,-1.)
    normalized = np.log(samples[...,3]/samples[...,0]).reshape(len(native),-1)
    native['direction'] = directions[:,0]
    native['unanimous'] = np.all(directions==directions[:,0,None],axis=1)
    native['votes'] = np.sort(np.maximum(up,down),axis=1)[:,1]
    native['q20'] = np.quantile(normalized*(sign/native.typical_move.to_numpy())[:,None],.20,axis=1)
    native.index.name = 'decision_time_utc'
    native.to_csv(OUT/'native_entry_calibration.csv',float_format='%.10g')


def gate(frame, votes, q20):
    passed = frame.unanimous & frame.votes.ge(votes)
    if q20 is not None:
        passed &= frame.q20.ge(q20)
    return passed.to_numpy()


def wilson(wins, count):
    z=1.96
    ratio=wins/count
    return (ratio+z*z/(2*count)-z*np.sqrt(ratio*(1-ratio)/count+z*z/(4*count*count)))/(1+z*z/count)


def choose_gate(native):
    outcomes = native.direction.eq(native.actual).to_numpy()
    best = None
    for q20 in Q20:
        for votes in VOTES:
            chosen = gate(native,votes,q20)
            count = int(chosen.sum())
            if count>=72:
                wins = int((chosen & outcomes).sum())
                score = wilson(wins,count),count
                if best is None or score>best[0]:
                    best = (score,dict(votes=votes,q20=q20,calibration_count=len(native),
                                       calibration_entries=count,calibration_hits=wins,wilson_lower=score[0]))
    assert best is not None
    return best[1]


def statistical_features(hourly, opening, refreshed):
    first = hourly.loc[opening.decision_time_utc]
    np.testing.assert_array_equal(first.available_at_utc,opening.checkpoint_utc)
    anchor = opening.official_price_to_beat.fillna(pd.Series(first.open.to_numpy(),index=opening.index))
    opening['chainlink_anchor'] = anchor
    opening['anchor_source'] = np.where(opening.official_price_to_beat.notna(),'polymarket_price_to_beat',
                                        'same_chainlink_stream_hour_open')
    opening['observed_first_hour_close'] = first.close.to_numpy()
    vol = np.log(hourly.close.shift(1)).diff().pow(2).rolling(24).mean().pow(.5).reindex(first.index).to_numpy()
    up = opening.direction.eq('Up').to_numpy()
    opened = anchor.to_numpy()
    move = np.where(up,1.,-1.)*np.log(first.close.to_numpy()/opened)/vol
    signals = []
    for name, paths in refreshed.items():
        direction = paths[:,:,-1,3]>=opened[:,None]
        count = (direction==up[:,None]).sum(axis=1)
        opening[f'{name}_held_side_votes'] = count
        signals.append(count)
    raw = np.sum(signals,axis=0)/(2*SAMPLES)
    opening['raw_reforecast_probability'] = raw
    old = np.column_stack((move,opening.votes,opening.q20))
    assert np.isfinite(old).all()
    return old,np.column_stack((old,raw))


def fit_exits(opening, features, entry, at, regime):
    time = opening.decision_time_utc
    price = opening.exit_price.to_numpy()
    y = opening.payout.to_numpy()
    predictions = {mode:np.full(len(opening),np.nan) for mode in features}
    audit = []
    for boundary in at:
        train = (entry & time.ge(boundary-FIT_WINDOW).to_numpy() & time.lt(boundary).to_numpy()
                 & opening.resolved_at_utc.le(boundary).to_numpy() & np.isfinite(price))
        testing = entry & time.ge(boundary).to_numpy() & time.lt(boundary+TEST_WINDOW).to_numpy()
        priced = testing & np.isfinite(price)
        assert not (train & testing).any()
        fitted = train.sum()>=48 and priced.any()
        if fitted:
            for name, matrix in features.items():
                predictions[name][priced] = fit_offset(price[train],matrix[train],y[train],price[priced],matrix[priced])
        audit.append(dict(regime=regime, boundary=boundary.isoformat(),
                          first_calibration_entry_utc=time[train].min(), last_calibration_entry_utc=time[train].max(),
                          train_known=int(train.sum()), test_entries=int(testing.sum()), test_priced=int(priced.sum()),
                          fitted=bool(fitted)))
    return predictions,audit


def pnl_row(regime, scope, policy, candidates, entries, sell, payouts, price):
    count = int(entries.sum())
    exits = int((entries & sell).sum())
    assert not (sell & ~np.isfinite(price)).any()
    hold = np.where(entries,payouts-.50,0)
    pnl = np.where(entries,np.where(sell,price,payouts)-.50,0)
    gain = float(pnl.sum())
    gross = .50*count
    held = entries & ~sell
    assert np.isclose(gain-hold.sum(), (price[entries&sell]-payouts[entries&sell]).sum())
    return dict(regime=regime,scope=scope,rule=policy,candidates=int(candidates.sum()),entries=count,
                early_exits=exits,settled=int(held.sum()),held_wins=int((held & (payouts==1)).sum()),
                settled_wins_if_all_hold=int((entries & (payouts==1)).sum()),
                profitable=int(((pnl>0)&entries).sum()), losing=int(((pnl<0)&entries).sum()),
                gross_pnl_usd=gain,gross_roi=gain/gross if gross else np.nan,
                delta_vs_hold_usd=gain-float(hold.sum()),
                pnl_after_1c_per_exit=gain-.01*exits,pnl_after_2c_per_exit=gain-.02*exits)


def summarize(opening, entry, variables, scored, regime):
    quotes = opening.exit_price.to_numpy()
    y = opening.payout.to_numpy()
    predictions = variables['stats_plus_mini_small']
    usable = np.isfinite(predictions)
    assert np.array_equal(usable,np.isfinite(variables['stats']))
    options = {'hold':np.zeros(len(opening), bool)}
    rows = []
    for rule,p in variables.items():
        options[rule] = usable & (quotes-p>=EDGE)
        opening[f'{regime}_{rule}_probability'] = np.where(scored,p,np.nan)
        opening[f'{regime}_{rule}_exit'] = options[rule] & scored
    opening[f'{regime}_entered'] = entry & scored
    for scope,subset in [('all_test',scored),('test_with_exit_estimate',scored&usable)]:
        for name,sold in options.items():
            rows.append(pnl_row(regime,scope,name,subset,entry&subset,sold,y,quotes))
    return rows


def old_comparison(opening):
    old = pd.read_csv(BASELINE/'checkpoint_decisions.csv')
    match = opening[['market_slug']].merge(old,on='market_slug',validate='one_to_one')
    n = len(match)
    gross = match[f'{OLD_EXIT}_pnl_usd'].sum()
    hold = match.hold_pnl_usd.sum()
    return dict(entries=n,early_exits=int(match[f'{OLD_EXIT}_sell'].sum()),gross_hold_usd=hold,
                gross_best_exit_usd=gross,gross_best_exit_roi=gross/(n*.50),delta_vs_hold_usd=gross-hold)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    opening = read_opening()
    hourly = chainlink_hours()
    checkpoint_marks(opening)
    native_cut,native,overlap,missing,native_data,native_uniforms = native_calibration_table(hourly,opening)
    native_paths,fresh_paths = infer(hourly,opening,native,overlap,missing,native_data,native_uniforms)
    native_features(native,native_paths)
    strict = choose_gate(native)
    old,fresh = statistical_features(hourly,opening,fresh_paths)
    features = {'stats':old,'stats_plus_mini_small':fresh}
    all_windows = np.ones(len(opening),bool)
    t = opening.decision_time_utc
    dates = [date for date in pd.date_range(TEST_START,t.iloc[-1],freq='30D') if date+TEST_WINDOW>t.iloc[0]]
    fixed_entry = opening.chainlink_ohlc_only_entry.to_numpy()
    fixed_p,audit = fit_exits(opening,features,fixed_entry,dates,'original_entry_gates')
    rows = summarize(opening,fixed_entry,fixed_p,all_windows,'original_entry_gates')
    refit_entry = gate(opening,strict['votes'],strict['q20'])
    full_sample = t.ge(native_cut).to_numpy()
    strict_p,strict_audit = fit_exits(opening,features,refit_entry,[native_cut],'chainlink_entry_refit')
    rows.extend(summarize(opening,refit_entry,strict_p,full_sample,'chainlink_entry_refit'))
    results = pd.DataFrame(rows)
    results.to_csv(OUT/'summary.csv',index=False,float_format='%.10g')
    opening.to_csv(OUT/'decisions.csv',index=False,float_format='%.10g')
    pd.DataFrame(audit+strict_audit).to_csv(OUT/'exit_folds.csv',index=False)
    info = dict(
        total_markets=len(opening),official_anchors=int(opening.official_price_to_beat.notna().sum()),
        official_anchor_matches_twap_open=int(np.isclose(
            opening.official_price_to_beat,hourly.open.reindex(t),rtol=0,atol=1e-7).sum()),
        first_full_chainlink_fold=native_cut.isoformat(),
        all_chainlink_gate=strict,all_chainlink_candidates=int(full_sample.sum()),
        old_binance_same_market_dates=old_comparison(opening),
    )
    (OUT/'audit.json').write_text(json.dumps(info,indent=2)+'\n')
    zip_path = OUT.parent/'chainlink-btc-4h-midwindow-exit.zip'
    stage = zip_path.with_suffix('.tmp')
    with ZipFile(stage,'w',compression=ZIP_DEFLATED) as bundle:
        for name in ('summary.csv','decisions.csv','exit_folds.csv','audit.json','native_entry_calibration.csv','paths.npz'):
            bundle.write(OUT/name,name)
        bundle.write(ROOT/'docs/chainlink-btc-4h-midwindow-exit.md','README.md')
    with ZipFile(stage) as bundle:
        assert bundle.testzip() is None
    stage.replace(zip_path)
    print(results.to_string(index=False))
    print(json.dumps(info,indent=2))
    print(zip_path)


if __name__=='__main__':
    main()
