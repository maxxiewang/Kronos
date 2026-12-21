"""Export the latest validated entry folds and historical exit calibration observations."""
import json

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer
from scripts.compare_chainlink_backtest import ROOT, SAMPLES, forecast_data, path_forecasts
from scripts.public_market_data import ASSETS, save_json


OUTPUT = ROOT / "nas" / "seed.json"
BACKTEST = ROOT / "outputs/polymarket/crypto-4h-baseline"
BTC = ROOT / "data/backtest/polymarket/btc-4h/baseline"
DATA = ROOT / "data/processed"
SINCE = pd.Timestamp("2026-09-20T00:00:00Z")


def timestamps(frame, *columns):
    for column in columns:
        frame[column] = pd.to_datetime(frame[column], utc=True, format="mixed")
    return frame


def entry_config(coin):
    if coin == "BTC":
        rows = pd.read_csv(BTC / "entry_folds.csv")
        row = rows.loc[rows.rule.eq("joint_q20")].iloc[-1]
        config = json.loads(row.parameters)
        start = pd.Timestamp(row.start)
        return dict(start=start.isoformat(), end=(start+pd.Timedelta(days=30)).isoformat(),
                    votes=config["votes"], q20=config["gate"])
    rows = pd.read_csv(BACKTEST / coin.lower() / "folds.csv")
    row = rows.loc[rows.rule.eq("unanimous_wfo_votes_q20")].iloc[-1]
    return dict(start=pd.Timestamp(row.fold_start_utc).isoformat(),
                end=pd.Timestamp(row.fold_end_utc).isoformat(), votes=int(row.votes),
                q20=None if pd.isna(row.q20) else float(row.q20))


def samples(coin):
    folder = DATA / "polymarket/crypto-4h" / coin.lower()
    hourly = pd.read_csv(DATA / "binance/usdm" / f"binance_{coin.lower()}usdt_perp_1h.csv",
                         parse_dates=["timestamps", "available_at_utc"]).set_index("timestamps")
    if coin == "BTC":
        rows = timestamps(pd.read_csv(BTC/"checkpoint_decisions.csv"),"decision_time_utc")
        labels = timestamps(pd.read_csv(BTC/"markets.csv",usecols=["market_slug","resolved_at_utc"]),
                            "resolved_at_utc")
        signals = pd.read_csv(BTC/"baseline_signals.csv",usecols=["market_slug","median_votes","lower_move_quantile"])
        rows = rows.merge(labels,on="market_slug",validate="one_to_one").merge(signals,on="market_slug",validate="one_to_one")
        rows = rows.rename(columns={"predicted_direction":"direction","median_votes":"votes",
                                    "lower_move_quantile":"q20","settlement_payout":"payout","market_reference_exit_price":"price"})
        rows["raw_probability"] = (rows.mini_raw_probability_held_side+rows.small_raw_probability_held_side)/2
    else:
        rows = timestamps(pd.read_csv(BACKTEST/coin.lower()/"market_decisions.csv"),
                          "decision_time_utc","resolved_at_utc")
        rows = rows.loc[rows.unanimous_wfo_votes_q20].copy()
        rows["payout"] = rows.direction.eq(rows.actual).astype(int)
        bars = pd.read_csv(folder/"trade_bars_1m.csv.gz")
        bars = bars.loc[bars.minute_from_start.between(60,64)].sort_values(["market_slug","minute_from_start"])
        for side in ("up","down"):
            marks = bars.dropna(subset=[f"{side}_close"]).groupby("market_slug")[f"{side}_close"].first()
            rows[f"{side}_price"] = rows.market_slug.map(marks)
        rows["price"] = rows.up_price.where(rows.direction.eq("Up"),rows.down_price)
    rows = rows.loc[rows.decision_time_utc.ge(SINCE)&rows.price.notna()&rows.resolved_at_utc.notna()].copy()
    first = hourly.loc[rows.decision_time_utc]
    start = first.open.to_numpy()
    volatility = np.log(hourly.close.shift(1)).diff().pow(2).rolling(24).mean().pow(.5).reindex(first.index).to_numpy()
    rows["move"] = np.where(rows.direction.eq("Up"),1.,-1.)*np.log(first.close.to_numpy()/start)/volatility
    return rows, hourly, start


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assets = {}
    tasks = {}
    for coin in ASSETS:
        rows, hourly, anchor = samples(coin)
        assets[coin] = {"gate": entry_config(coin)}
        tasks[coin] = (rows,hourly,anchor)
    weights = ROOT/"downloads/pretrained"
    with torch.inference_mode():
        for name in ("mini","small"):
            suffix = "2k" if name=="mini" else "base"
            tokenizer = KronosTokenizer.from_pretrained(str(weights/f"Kronos-Tokenizer-{suffix}"),local_files_only=True).eval()
            model = Kronos.from_pretrained(str(weights/f"Kronos-{name}"),local_files_only=True).eval()
            for coin,(rows,hourly,anchor) in tasks.items():
                if coin=="BTC" or rows.empty:
                    continue
                checkpoints = pd.DatetimeIndex(rows.decision_time_utc+pd.Timedelta(hours=1))
                context = forecast_data(hourly,checkpoints,240,3,False)
                uniforms = np.random.default_rng(20261220).random((3,2,len(rows),SAMPLES),dtype=np.float32)
                paths = path_forecasts(model,tokenizer,context,uniforms)
                held = rows.direction.eq("Up").to_numpy()
                rows[f"{name}_probability"] = ((paths[:,:,-1,3]>=anchor[:,None])==held[:,None]).mean(axis=1)
                print(coin,name,len(rows),flush=True)
    for coin,(rows,_,_) in tasks.items():
        if coin!="BTC" and not rows.empty:
            rows["raw_probability"] = (rows.mini_probability+rows.small_probability)/2
        items = []
        for row in rows.itertuples():
            features = [float(row.move),float(row.votes),float(row.q20),float(row.raw_probability)]
            assert np.isfinite(features).all()
            items.append(dict(slug=row.market_slug,decision=row.decision_time_utc.isoformat(),
                              resolved=row.resolved_at_utc.isoformat(),price=float(row.price),
                              payout=int(row.payout),features=features))
        assets[coin]["exit_samples"] = items
        print(coin,"seed",len(items),assets[coin]["gate"],flush=True)
    save_json(OUTPUT,{"history_start":SINCE.isoformat(),"assets":assets})


if __name__=="__main__":
    main()
