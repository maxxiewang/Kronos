"""Reuse the same sampler, feature order, voting and gate selection as the backtests."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Kronos,KronosTokenizer
from model.kronos import calc_time_stamps
from scripts.backtest_crypto_4h_baseline import score,select,Q20
from scripts.compare_chainlink_240 import resample
from scripts.compare_chainlink_backtest import FEATURES,MODELS,SAMPLES,forecast_data,opening_volatility,path_forecasts,fit_offset
from scripts.kronos_path_sampling import normalize,generate_cached

LOOKBACK=240
FIT_DAYS=60
PERIOD=30*86400


def seed_for(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],"little")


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
        asset,start=round_["asset"],round_["start"]
        if start%14400==0:
            candles=feeds.candles(asset,"4h",start,LOOKBACK)
        else:
            # Four complete hours per bar, anchored to this market rather than UTC midnight.
            hourly=feeds.candles(asset,"1h",start,LOOKBACK*4)
            candles=resample(hourly,(start//3600)%4)
        if len(candles)!=LOOKBACK or int(candles.available_at_utc.iloc[-1].timestamp())!=start:
            raise ValueError("Opening input is not aligned")
        paths=self.live(candles,1,MODELS,round_["slug"]+":open")
        typical=float(np.sqrt(np.square(np.diff(np.log(candles.close.to_numpy()[-7:]))).mean()))
        if typical<=0:
            raise ValueError("Invalid recent volatility")
        result=score(pd.DataFrame({"typical_move":[typical]}),paths).iloc[0]
        return dict(direction=result.direction,unanimous=bool(result.unanimous),votes=int(result.votes),
                    q20=float(result.q20),last_input_close=start,
                    models={name:dict(direction=result[f"{name}_direction"],up=int(result[f"{name}_up_votes"]),
                                      down=int(result[f"{name}_down_votes"])) for name in MODELS},
                    paths={name:value[0].tolist() for name,value in paths.items()})

    def reestimate(self,feeds,round_):
        checkpoint=round_["start"]+3600
        candles=feeds.candles(round_["asset"],"1h",checkpoint,LOOKBACK)
        paths=self.live(candles,3,("mini","small"),round_["slug"]+":checkpoint")
        anchor=float(candles.open.iloc[-1])
        close=float(candles.close.iloc[-1])
        vol=float(np.sqrt(np.square(np.diff(np.log(candles.close.to_numpy()[-26:-1]))).mean()))
        if vol<=0:
            raise ValueError("Invalid hourly volatility")
        held=round_["direction"]=="Up"
        votes={name:int(((value[0,:,-1,3]>=anchor)==held).sum()) for name,value in paths.items()}
        raw=sum(votes.values())/(2*SAMPLES)
        move=(1 if held else -1)*float(np.log(close/anchor))/vol
        return dict(features=[move,round_["votes"],round_["q20"],raw],raw_probability=raw,
                    reference=anchor,first_hour_close=close,held_votes=votes,last_input_close=checkpoint,
                    paths={name:value[0].tolist() for name,value in paths.items()})

    @torch.inference_mode()
    def calibrate(self,feeds,asset,start):
        end=start
        n=360
        candles=feeds.candles(asset,"4h",end,LOOKBACK+n)
        times=candles.index[LOOKBACK:]
        context=forecast_data(candles,times,LOOKBACK,1,False)
        uniforms=np.random.default_rng(seed_for(f"{asset}:{start}:wfo")).random((1,2,n,SAMPLES),dtype=np.float32)
        paths={name:path_forecasts(self.models[name],self.tokenizer(name),context,uniforms) for name in MODELS}
        marks=score(pd.DataFrame({"typical_move":opening_volatility(candles,times)}),paths)
        actual=candles.loc[times]
        marks["actual"]=np.select((actual.close>actual.open,actual.close<actual.open),("Up","Down"),default="Flat")
        selected=select(marks,Q20)
        return selected


def calibrated_probability(observations,price,features):
    if len(observations)<48:
        return None
    train=np.asarray([sample["features"] for sample in observations],float)
    marks=np.asarray([sample["price"] for sample in observations],float)
    outcomes=np.asarray([sample["payout"] for sample in observations],int)
    estimate=fit_offset(marks,train,outcomes,np.array([price]),np.asarray([features],float))
    return float(estimate[0])
