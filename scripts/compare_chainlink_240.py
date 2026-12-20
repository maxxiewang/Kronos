"""Match 240-candle Chainlink and Binance Kronos predictions on the same BTC 4h markets."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer
from scripts.compare_chainlink_backtest import (
    DATA, FEATURES, MODELS, ROOT, SAMPLES, bars, forecast_data, holdings,
    opening_scores, opening_thresholds, opening_volatility, path_forecasts,
)

LOOKBACK = 240
CASES = ('binance_ohlc_only','chainlink_ohlc_only')
HISTORY = DATA/'processed/chainlink/twap60/history'
OUTPUT = ROOT/'outputs/chainlink/btc-4h-240-ohlc-comparison'
SEED = 20261218


def chainlink_hours():
    frame = pd.read_csv(HISTORY/'chainlink_btcusd_twap60_1h.csv',
                        parse_dates=['timestamps','available_at_utc']).set_index('timestamps')
    assert (frame.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all()
    assert (frame.available_at_utc==frame.index+pd.Timedelta(hours=1)).all()
    return frame


def resample(hours, phase):
    grouped = hours.resample('4h', origin='epoch', offset=pd.Timedelta(hours=int(phase)))
    complete = grouped.open.count().eq(4)
    result = grouped.agg(dict(open='first',high='max',low='min',close='last',
                              volume='sum',amount='sum')).loc[complete].copy()
    result['available_at_utc'] = result.index+pd.Timedelta(hours=4)
    assert (result.index.to_series().diff().dropna()==pd.Timedelta(hours=4)).all()
    assert (result.index.hour%4==phase).all()
    return result


def make_inputs(opening, streams):
    phases = (opening.decision_time_utc.dt.hour%4).to_numpy()
    batch_inputs, scale = {}, {}
    for source, hourly in streams.items():
        boxes = []
        ordering = []
        vol = []
        for phase in np.unique(phases):
            locations = np.flatnonzero(phases==phase)
            labels = opening.decision_time_utc.iloc[locations]
            phased = resample(hourly, phase)
            boxes.append(forecast_data(phased, labels, LOOKBACK, 1, ohlc_only=True))
            vol.append(opening_volatility(phased, labels))
            ordering.append(locations)
        order = np.argsort(np.concatenate(ordering))
        batch_inputs[source] = tuple(np.concatenate(arrays, axis=0)[order] for arrays in zip(*boxes))
        scale[source] = np.concatenate(vol)[order]
        assert batch_inputs[source][0].shape == (len(opening),LOOKBACK,len(FEATURES))
        assert np.all(batch_inputs[source][0][...,4:]==0)
    np.testing.assert_array_equal(batch_inputs[CASES[0]][1],batch_inputs[CASES[1]][1])
    return batch_inputs, scale


def infer(batch_inputs, uniforms):
    weights = ROOT/'downloads/pretrained'
    samples = {}
    with torch.inference_mode():
        for name in MODELS:
            suffix = '2k' if name=='mini' else 'base'
            tokenizer = KronosTokenizer.from_pretrained(
                str(weights/f'Kronos-Tokenizer-{suffix}'),local_files_only=True).eval()
            model = Kronos.from_pretrained(str(weights/f'Kronos-{name}'),local_files_only=True).eval()
            for case in CASES:
                name_in_zip = f'opening_{case}_{name}'
                samples[name_in_zip] = path_forecasts(
                    model,tokenizer,batch_inputs[case],uniforms,
                    verify=(case=='chainlink_ohlc_only'))
                print(f'{case} {name}: {len(samples[name_in_zip])} forecasts complete',flush=True)
    return samples


def metric_differences(rows):
    truth = rows.winner.to_numpy()
    raw_hits = [rows[f'{case}_direction'].eq(truth).to_numpy() for case in CASES]
    trading = [rows[f'{case}_entry'].to_numpy() for case in CASES]
    gains = [(hits.astype(float)-.50)*entries for hits,entries in zip(raw_hits,trading)]
    net = gains[1]-gains[0]
    delta = raw_hits[1].astype(int)-raw_hits[0].astype(int)
    common = trading[0] & trading[1]
    weeks = (rows.decision_time_utc-rows.decision_time_utc.iloc[0])//pd.Timedelta(days=7)
    totals = pd.DataFrame(dict(bucket=weeks,hits=delta,pnl=net,n=1)).groupby('bucket').sum()
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0,len(totals),size=(20000,len(totals)))
    qty = totals.n.to_numpy()[draws].sum(axis=1)
    delta_pp = 100*totals.hits.to_numpy()[draws].sum(axis=1)/qty
    delta_cents = 100*totals.pnl.to_numpy()[draws].sum(axis=1)/qty
    return dict(windows=len(rows), first_utc=rows.decision_time_utc.iloc[0].isoformat(),
                last_end_utc=rows.window_end_utc.iloc[-1].isoformat(),
                chainlink_only_raw_hits=int((delta==1).sum()),
                binance_only_raw_hits=int((delta==-1).sum()),
                delta_raw_hits=int(delta.sum()), delta_raw_accuracy_pp=100*float(delta.mean()),
                chainlink_only_entries=int((trading[1]&~trading[0]).sum()),
                binance_only_entries=int((trading[0]&~trading[1]).sum()),
                both_entries=int(common.sum()),
                common_entry_binance_hits=int((raw_hits[0]&common).sum()),
                common_entry_chainlink_hits=int((raw_hits[1]&common).sum()),
                delta_gross_pnl_usd=float(net.sum()),
                delta_gross_pnl_cents_per_candidate=100*float(net.mean()),
                block_bootstrap_weeks=len(totals),
                delta_raw_accuracy_pp_95=np.quantile(delta_pp,[.025,.975]).tolist(),
                delta_pnl_cents_per_candidate_95=np.quantile(delta_cents,[.025,.975]).tolist())


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    original = holdings()
    chainlink = chainlink_hours()
    binance = bars(1,False).loc[chainlink.index[0]:chainlink.index[-1]]
    assert chainlink.index.equals(binance.index)
    assert chainlink.available_at_utc.equals(binance.available_at_utc)
    start = chainlink.index[0]+pd.Timedelta(hours=4*LOOKBACK)
    stop = chainlink.available_at_utc.iloc[-1]
    eligible = original.decision_time_utc.ge(start) & original.window_end_utc.le(stop)
    opening = opening_thresholds(original.loc[eligible].copy())
    assert opening.market_slug.is_unique
    data, volatility = make_inputs(opening, dict(zip(CASES,(binance,chainlink))))
    archive_indices = original.index[eligible].to_numpy()
    rnd = np.random.default_rng(SEED).random((1,2,len(original),SAMPLES),dtype=np.float32)
    print(f'{len(opening)} matched rounds from {opening.decision_time_utc.iloc[0]} to {opening.window_end_utc.iloc[-1]}',flush=True)
    samples = infer(data,rnd[:,:,archive_indices])
    np.savez_compressed(OUTPUT/'paths.npz',**samples)
    summary = opening_scores(opening,volatility,samples,cases=CASES,output=OUTPUT)
    summary.to_csv(OUTPUT/'opening_summary.csv',index=False,float_format='%.10g')
    decisions = pd.read_csv(OUTPUT/'opening_decisions.csv',parse_dates=['decision_time_utc','window_end_utc'])
    paired = metric_differences(decisions)
    (OUTPUT/'paired_metrics.json').write_text(json.dumps(paired,indent=2)+'\n')
    file = OUTPUT.parent/'chainlink-btc-4h-240-ohlc-comparison.zip'
    stage = file.with_suffix('.tmp')
    with ZipFile(stage,'w',compression=ZIP_DEFLATED) as bundle:
        for result in ('opening_summary.csv','opening_decisions.csv','opening_model_results.csv',
                       'paths.npz','paired_metrics.json'):
            bundle.write(OUTPUT/result,result)
        bundle.write(HISTORY/'coverage.json','input_coverage.json')
        bundle.write(ROOT/'docs/chainlink-btc-4h-240-ohlc.md','README.md')
    with ZipFile(stage) as bundle:
        assert bundle.testzip() is None
    stage.replace(file)
    print(summary.to_string(index=False))
    print(json.dumps(paired,indent=2))


if __name__=='__main__':
    main()
