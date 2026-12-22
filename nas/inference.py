"""Reuse the same sampler, feature order, voting and gate selection as the backtests."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Kronos,KronosTokenizer
from model.kronos import calc_time_stamps
from nas.strategies import STRATEGIES,fit_gate
from scripts.backtest_btc_4h_magnitude import score_magnitudes
from scripts.compare_chainlink_240 import resample
from scripts.compare_chainlink_backtest import FEATURES,MODELS,SAMPLES,forecast_data,path_forecasts
from scripts.kronos_path_sampling import normalize,generate_cached

LOOKBACK=240
PERIOD=30*86400


def seed_for(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],"little")


def opening_features(candles, positions, paths, hours):
    """Use completed 24-hour volatility and the last known Binance closing price."""
    positions=np.asarray(positions)
    closes=candles.close.to_numpy()[positions[:,None]-1-np.arange(24//hours,-1,-1)]
    typical=np.sqrt(np.square(np.diff(np.log(closes),axis=1)).mean(axis=1))
    if not np.isfinite(typical).all() or not (typical>0).all():
        raise ValueError("Invalid recent volatility")
    return score_magnitudes(pd.DataFrame({"typical_move":typical}),paths,closes[:,-1])


class Models:
    def __init__(self,weights=None):
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","4")))
        torch.set_num_interop_threads(1)
        home=Path(weights or os.getenv("KRONOS_WEIGHTS","/weights"))
        self.tokenizers={name:KronosTokenizer.from_pretrained(str(home/f"Kronos-Tokenizer-{name}"),
                           local_files_only=True).eval() for name in ("2k","base")}
        self.models={name:Kronos.from_pretrained(str(home/f"Kronos-{name}"),
                     local_files_only=True).eval() for name in MODELS}

    def tokenizer(self,name):
        return self.tokenizers["2k" if name=="mini" else "base"]

    @torch.inference_mode()
    def live(self,candles,horizon,names,key):
        if len(candles)!=LOOKBACK:
            raise ValueError("Exactly 240 closed candles are needed")
        times=candles.index
        interval=times[-1]-times[-2]
        forecast_times=pd.date_range(times[-1]+interval,periods=horizon,freq=interval)
        stamps=calc_time_stamps(pd.Series(times.append(forecast_times))).to_numpy(np.int64)[None]
        values=candles[FEATURES].to_numpy(np.float32)[None]
        x,mean,scale=normalize(values)
        uniforms=np.random.default_rng(seed_for(key)).random((horizon,2,1,SAMPLES),dtype=np.float32)
        result={}
        for name in names:
            normalized,_=generate_cached(self.models[name],self.tokenizer(name),torch.from_numpy(x),
                                         torch.from_numpy(stamps),uniforms)
            paths=normalized.numpy()*scale[:,None]+mean[:,None]
            if not np.isfinite(paths).all() or not (paths[...,:4]>0).all():
                raise ValueError(f"{name} generated invalid prices")
            result[name]=paths
        return result

    def opening(self,feeds,round_):
        strategy=STRATEGIES[round_["strategy"]]
        asset,start=round_["asset"],round_["start"]
        if round_["end"]-start!=strategy.hours*3600 or start%3600:
            raise ValueError("Market window is not aligned with the strategy")
        if strategy.hours==1 or start%14400==0:
            candles=feeds.candles(asset,strategy.interval,start,LOOKBACK)
        else:
            # Four complete hours per bar, anchored to this market rather than UTC midnight.
            hourly=feeds.candles(asset,"1h",start,LOOKBACK*4)
            candles=resample(hourly,(start//3600)%4)
        if len(candles)!=LOOKBACK or int(candles.available_at_utc.iloc[-1].timestamp())!=start:
            raise ValueError("Opening input is not aligned")
        paths=self.live(candles,1,MODELS,f"{strategy.key}:{start}:open")
        result=opening_features(candles,[len(candles)],paths,strategy.hours).iloc[0]
        return dict(direction=result.direction,unanimous=bool(result.unanimous),votes=int(result.votes),
                    q20=float(result.q20),last_input_close=start,
                    anchor_median_pct=float(result.anchor_median_pct),
                    reference_price=float(result.last_observed_close),
                    models={name:dict(direction=result[f"{name}_direction"],up=int(result[f"{name}_up_votes"]),
                                      down=int(result[f"{name}_down_votes"])) for name in MODELS},
                    paths={name:value[0].tolist() for name,value in paths.items()})

    def calibration_steps(self,feeds,strategy_key,start):
        strategy=STRATEGIES[strategy_key]
        n=strategy.calibration_windows
        candles=feeds.candles("BTC",strategy.interval,start,LOOKBACK+n)
        times=candles.index[LOOKBACK:]
        context=forecast_data(candles,times,LOOKBACK,1,False)
        uniforms=np.random.default_rng(seed_for(f"{strategy_key}:{start}:wfo")).random((1,2,n,SAMPLES),dtype=np.float32)
        paths={}
        # Yield between batches so the same model instances can serve new markets.
        for name in MODELS:
            parts=[]
            for begin in range(0,n,24):
                end=min(begin+24,n)
                with torch.inference_mode():
                    parts.append(path_forecasts(self.models[name],self.tokenizer(name),
                                 tuple(data[begin:end] for data in context),uniforms[:,:,begin:end]))
                yield
            paths[name]=np.concatenate(parts)
        marks=opening_features(candles,np.arange(LOOKBACK,len(candles)),paths,strategy.hours)
        actual=candles.loc[times]
        marks["actual"]=np.select((actual.close>actual.open,actual.close<actual.open),("Up","Down"),default="Flat")
        return fit_gate(strategy,marks)
