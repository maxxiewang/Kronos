"""Isolate the Q20 screen and its calibration effect on BTC 1H/4H Polymarket entries."""
import numpy as np
import pandas as pd

from scripts.backtest_btc_4h_magnitude import ROOT, TAIL, choose

SOURCE = ROOT / "outputs/polymarket"
OUT = SOURCE / "btc-1h-4h-q20-20251015-20261218"
FAMILY = "original_q20_plus_anchor_median_pct"
RULE = FAMILY + "_10"
VARIANTS = ["current", "skip_q20", "refit_without_q20", "blocked", "base_joint", "base_votes"]


def replay(hours):
    folder = SOURCE / f"btc-{hours}h-magnitude"
    dates = ["fold_start_utc", "fold_end_utc", "calibration_start_utc"]
    folds = pd.read_csv(folder / "folds.csv", parse_dates=dates)
    votes = folds.loc[folds.rule.eq("original_votes")].set_index("fold_start_utc").votes
    native = pd.read_csv(folder / "binance_decisions.csv", parse_dates=["decision_time_utc", "target_bar_end_utc"])
    market = pd.read_csv(folder / "polymarket_decisions.csv", parse_dates=["decision_time_utc"])
    parts = []
    for f in folds.loc[folds.rule.eq("original_q20" if hours == 1 else RULE)].itertuples():
        start = f.fold_start_utc
        rows = market.loc[market.decision_time_utc.between(start, f.fold_end_utc, inclusive="left")].copy()
        rows["fold"] = start
        rows["votes_min"] = f.votes
        rows["q20_min"] = f.q20
        rows["amplitude_min"] = .2 if hours == 1 else f.threshold
        base = rows.unanimous & rows.votes.ge(f.votes)
        passed = base & (pd.isna(f.q20) | rows.q20.ge(f.q20))
        np.testing.assert_array_equal(passed, rows.original_q20)
        rows["skip_q20"] = base & rows.anchor_median_pct.ge(rows.amplitude_min)
        rows["current"] = passed & rows.skip_q20
        rows["blocked"] = rows.skip_q20 & ~rows.current
        if hours == 4:
            np.testing.assert_array_equal(rows.current, rows[RULE])
        rows["base_joint"] = passed
        rows["base_votes"] = rows.unanimous & rows.votes.ge(votes[start])
        np.testing.assert_array_equal(rows.base_votes, rows.original_votes)
        rows["refit_votes"] = votes[start]
        cutoff = .2
        if hours == 4:
            train = native.loc[native.decision_time_utc.ge(f.calibration_start_utc)
                               & native.target_bar_end_utc.le(start)]
            assert len(train) == 360 and train.target_bar_end_utc.max() == start
            config = choose(train, FAMILY, .10, {"votes": votes[start], "gate": None})
            cutoff = config["threshold"] if config["threshold"] is not None else np.nan
        rows["refit_amplitude"] = cutoff
        rows["refit_without_q20"] = rows.base_votes & rows.anchor_median_pct.ge(cutoff)
        parts.append(rows)
    frame = pd.concat(parts)
    assert len(frame) == len(market) and frame.market_slug.is_unique
    frame["period"] = f"{hours}H"
    frame["hit"] = frame.direction.eq(frame.actual)
    assert (frame.current.sum(), (frame.current & frame.hit).sum()) == {1: (623, 350), 4: (230, 138)}[hours]
    return frame[["period", "market_slug", "decision_time_utc", "fold", "direction", "actual", "hit",
                  "votes", "votes_min", "q20", "q20_min", "anchor_median_pct", "amplitude_min",
                  "refit_votes", "refit_amplitude", *VARIANTS]]


def summarize(frame, period, scope):
    for variant in VARIANTS:
        chosen = frame[variant]
        count = chosen.sum()
        hits = (frame.hit & chosen).sum()
        yield dict(period=period, scope=scope, variant=variant, entries=count, hits=hits,
                   misses=count-hits, accuracy_pct=100*hits/count if count else np.nan,
                   pnl_usd=hits-.5*count)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.concat([replay(1), replay(4)], ignore_index=True)
    data.to_csv(OUT / "decisions.csv", index=False)
    summaries, folds = [], []
    for key, frame in [*data.groupby("period"), ("both", data)]:
        early = frame.decision_time_utc.lt(TAIL)
        for scope, sample in [("all", frame), ("early", frame[early]), ("late", frame[~early])]:
            summaries.extend(summarize(sample, key, scope))
        for start, sample in frame.groupby("fold"):
            folds.extend(summarize(sample, key, start))
    summary = pd.DataFrame(summaries).round(5)
    summary.to_csv(OUT / "summary.csv", index=False)
    audit = pd.DataFrame(folds)
    audit.to_csv(OUT / "folds.csv", index=False)
    print(summary.query("scope=='all' or (period=='both' and variant in ['current','skip_q20','refit_without_q20'])").to_string(index=False))
    # Resample paired calendar blocks, keeping overlapping 1H and 4H positions together.
    for key, group in audit.groupby("period"):
        draws = np.random.default_rng(20261218).integers(0, 15, (20000, 15))
        rates = {}
        for variant in ["current", "skip_q20", "refit_without_q20"]:
            rows = group.loc[group.variant.eq(variant)].sort_values("scope")
            assert len(rows) == 15
            rates[variant] = 100*rows.hits.to_numpy()[draws].sum(1)/rows.entries.to_numpy()[draws].sum(1)
        for variant in ["skip_q20", "refit_without_q20"]:
            print(key, variant, np.quantile(rates["current"]-rates[variant], [.025, .975]))


if __name__ == "__main__":
    main()
