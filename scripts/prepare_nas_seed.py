"""Export the latest validated fold for each of the two BTC live strategies."""
import pandas as pd

from nas.strategies import STRATEGIES,fit_gate
from scripts.compare_chainlink_backtest import ROOT
from scripts.public_market_data import save_json

OUTPUT=ROOT/"nas/seed.json"
BACKTEST=ROOT/"outputs/polymarket"


def entry_config(strategy):
    folder=BACKTEST/f"btc-{strategy.interval}-magnitude"
    folds=pd.read_csv(folder/"folds.csv",parse_dates=["fold_start_utc","fold_end_utc","calibration_start_utc"])
    rule="original_q20" if strategy.fixed_magnitude_pct is not None else "original_q20_plus_anchor_median_pct_10"
    latest=folds.loc[folds.rule.eq(rule)].sort_values("fold_start_utc").iloc[-1]
    history=pd.read_csv(folder/"binance_decisions.csv",parse_dates=["decision_time_utc","target_bar_end_utc"])
    calibration=history.loc[history.decision_time_utc.ge(latest.calibration_start_utc)
                            & history.target_bar_end_utc.le(latest.fold_start_utc)]
    gate=fit_gate(strategy,calibration)
    assert gate["votes"]==int(latest.votes)
    assert gate["q20"]==(None if pd.isna(latest.q20) else float(latest.q20))
    if strategy.fixed_magnitude_pct is None:
        assert abs(gate["magnitude_pct"]-latest.threshold)<1e-12
    return dict(start=latest.fold_start_utc.isoformat(),end=latest.fold_end_utc.isoformat(),**gate)


def main():
    strategies={key:{"gate":entry_config(strategy)} for key,strategy in STRATEGIES.items()}
    save_json(OUTPUT,{"strategies":strategies})
    for key,config in strategies.items():
        print(key,config["gate"],flush=True)


if __name__=="__main__":
    main()
