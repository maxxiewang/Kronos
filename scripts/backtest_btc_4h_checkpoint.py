"""Pair BTC 4H rolling-10 entries with Binance one-hour forecasts and Polymarket exits."""
import numpy as np
import pandas as pd

from scripts.backtest_btc_4h_magnitude import OUTPUT, START, TAIL
from scripts.compare_chainlink_backtest import BASELINE, SAMPLES, bars, holdings
from scripts.compare_original_entries_chainlink import OLD_RULE, STEP, features
from scripts.replay_chainlink_midwindow_exit import EDGE, fit_exits

RULE = "original_q20_plus_anchor_median_pct_10"
OUT = OUTPUT.parent / "btc-4h-checkpoint-20251015-20261218"


def inputs():
    market = holdings()
    dates = ["decision_time_utc", "reevaluation_time_utc", "target_end_utc"]
    archive = pd.read_csv(BASELINE / "checkpoint_decisions.csv", parse_dates=dates)
    base = market.loc[market.selected_baseline].merge(
        archive, on=["market_slug", "decision_time_utc", "predicted_direction"], validate="one_to_one")
    current = pd.read_csv(OUTPUT / "polymarket_decisions.csv", parse_dates=["decision_time_utc"],
                          usecols=["market_slug", "decision_time_utc", "direction", "actual", RULE])
    selected = current.loc[current[RULE]]
    base["entered"] = base.market_slug.isin(selected.market_slug)
    subset = base.loc[base.entered]
    assert len(base) == 1018 and len(subset) == len(selected) == 230
    for a, b in [("market_slug", "market_slug"), ("decision_time_utc", "decision_time_utc"),
                 ("predicted_direction", "direction"), ("winner", "actual")]:
        np.testing.assert_array_equal(subset[a], selected[b])
    assert base.reevaluation_time_utc.eq(base.decision_time_utc + pd.Timedelta(hours=1)).all()
    assert base.target_end_utc.eq(base.window_end_utc).all()
    base["payout"] = base.predicted_direction.eq(base.winner).astype(int)
    assert base.payout.eq(base.settlement_payout).all()
    base["exit_price"] = base.market_reference_exit_price
    hourly = bars(1, False)
    anchor = hourly.open.reindex(base.decision_time_utc).to_numpy()
    stats = features(hourly, base, anchor)
    raw = base[["mini_raw_probability_held_side", "small_raw_probability_held_side"]].to_numpy()
    votes = np.rint(raw * SAMPLES).sum(axis=1)
    return base, np.column_stack((stats, votes / (2 * SAMPLES)))


def summarize(rows, pool, scope):
    sold = rows.sold
    gain = rows.delta_usd.sum()
    return dict(pool=pool, scope=scope, entries=len(rows), hits=rows.payout.sum(),
                priced=rows.exit_price.count(), estimated=rows.probability.count(),
                sold=sold.sum(), sold_losers=(sold & rows.payout.eq(0)).sum(),
                sold_winners=(sold & rows.payout.eq(1)).sum(),
                saved_usd=rows.delta_usd.clip(lower=0).sum(),
                forgone_usd=-rows.delta_usd.clip(upper=0).sum(),
                hold_usd=rows.hold_pnl_usd.sum(), review_usd=rows.review_usd.sum(),
                delta_usd=gain, delta_after_1c=gain-.01*sold.sum(), delta_after_2c=gain-.02*sold.sum())


def main():
    base, matrix = inputs()
    boundaries = pd.date_range(START, base.decision_time_utc.max(), freq=STEP)
    OUT.mkdir(parents=True, exist_ok=True)
    summaries, audits = [], []
    for pool, train in [("current", base.entered.to_numpy()), ("baseline", np.ones(len(base), bool))]:
        predictions, audit = fit_exits(base, {"review": matrix}, train, boundaries, pool)
        audits.extend(audit)
        base["probability"] = predictions["review"]
        base["sold"] = base.exit_price - base.probability >= EDGE
        base["review_usd"] = base.exit_price.where(base.sold, base.payout) - .5
        base["delta_usd"] = base.review_usd - base.hold_pnl_usd
        if pool == "baseline":
            np.testing.assert_allclose(base.probability, base[OLD_RULE+"_probability"], atol=5e-8)
            assert base.sold.eq(base[OLD_RULE+"_sell"]).all()
            np.testing.assert_allclose(base.review_usd, base[OLD_RULE+"_pnl_usd"], atol=1e-8)
        cols = ["market_slug", "decision_time_utc", "reevaluation_time_utc", "predicted_direction",
                "winner", "payout", "exit_price", "probability", "sold", "hold_pnl_usd", "review_usd", "delta_usd"]
        rows = base.loc[base.entered, cols]
        rows.to_csv(OUT / f"{pool}_decisions.csv", index=False)
        early = rows.decision_time_utc < TAIL
        for scope, sample in [("all", rows), ("early", rows[early]), ("late", rows[~early])]:
            summaries.append(summarize(sample, pool, scope))
    folds = pd.DataFrame(audits)
    folds.to_csv(OUT / "folds.csv", index=False)
    summary = pd.DataFrame(summaries).round(6)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(folds.groupby("regime").agg({"train_known": "max", "fitted": "sum"}))


if __name__ == "__main__":
    main()
