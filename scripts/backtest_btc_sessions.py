"""BTC 1H/4H Polymarket opening-time comparison, using archived strategy decisions."""
import numpy as np
import pandas as pd

from scripts.compare_btc_1h_4h_mixed import SOURCE, load_market

OUT = SOURCE / "btc-1h-4h-sessions-20251015-20261218"


def prepare(hours, source=SOURCE):
    market, options = load_market(hours, source)
    market["entry"] = options["fixed_0.200%" if hours == 1 else "rolling_10"]
    market["period"] = f"{hours}H"
    opened = market.decision_time_utc
    local = opened.dt.tz_convert("Asia/Shanghai")
    ny = opened.dt.tz_convert("America/New_York")
    market["beijing_open"] = local
    market["new_york_open"] = ny
    market["ny_hour"] = ny.dt.hour
    market["hour"] = local.dt.hour
    market["session"] = np.select(
        [market.hour.between(8, 15), market.hour.between(16, 21)],
        ["08-16", "16-22"], default="22-08")
    market["session_date"] = (local - pd.Timedelta(hours=8)).dt.date
    market["midday"] = market.hour.between(11, 13)
    market["evening"] = market.hour.between(20, 21)
    market["ny_weekday_window"] = (ny.dt.weekday < 5) & (ny.dt.hour * 60 + ny.dt.minute).between(570, 959)
    market["ny_09_to_19"] = ny.dt.hour.between(9, 18)
    market["weekend"] = local.dt.weekday >= 5
    market["week"] = (local.dt.normalize() - pd.to_timedelta(local.dt.weekday, unit="D")).dt.date
    market["pnl_usd"] = market.hit.astype(float).sub(.5).where(market.entry, 0)
    if source == SOURCE:
        assert (market.entry.sum(), market.pnl_usd.sum()) == {1: (623, 38.5), 4: (230, 23)}[hours]
    return market


def metrics(frame):
    n = frame.entry.sum()
    wins = (frame.entry & frame.hit).sum()
    return dict(markets=len(frame), entries=n, hits=wins, misses=n-wins,
                hit_pct=100*wins/n if n else np.nan, pnl_usd=frame.pnl_usd.sum(),
                roi_pct=100*(2*wins/n-1) if n else np.nan)


def comparison(frame, key):
    for scope, part in [("all", frame), ("early", frame[frame.early]), ("late", frame[~frame.early])]:
        yield dict(period=key, scope=scope, group="total", bucket="all", **metrics(part))
        for field in ["session", "hour", "ny_hour", "midday", "evening", "ny_weekday_window", "ny_09_to_19", "weekend"]:
            for label, subset in part.groupby(field):
                yield dict(period=key, scope=scope, group=field, bucket=label, **metrics(subset))
        if key == "both":
            for field in ["midday", "evening"]:
                kept = part.loc[~(part.period.eq("1H") & part[field])]
                yield dict(period=key, scope=scope, group="exclude_1h", bucket=field, **metrics(kept))


def weekly_intervals(frame, key):
    # Keep all trades in a calendar week together, including overlapping contracts.
    weeks = sorted(frame.week.unique())
    draws = np.random.default_rng(20261223).integers(len(weeks), size=(20000, len(weeks)))
    for field, value in [("session", "08-16"), ("session", "16-22"), ("session", "22-08"),
                         ("midday", True), ("evening", True), ("ny_weekday_window", True), ("weekend", True)]:
        def rates(mask):
            stats = frame.loc[frame.entry & mask].groupby("week").hit.agg(["sum", "size"]).reindex(weeks, fill_value=0)
            hits, count = stats.to_numpy()[draws].sum(axis=1).T
            return np.divide(100*hits, count, out=np.full(len(count), np.nan), where=count>0)
        selected = frame[field].eq(value)
        diff = rates(selected) - rates(~selected)
        lower, upper = np.nanquantile(diff, [.025, .975])
        yield dict(period=key, group=field, bucket=value, lower_pp=lower, upper_pp=upper)


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    one, four = prepare(1, source), prepare(4, source)
    both = pd.concat([one, four]).sort_values("decision_time_utc")
    both.loc[both.entry].to_csv(output / "entries.csv", index=False)
    summaries, intervals = [], []
    for name, frame in [("1H", one), ("4H", four), ("both", both)]:
        summaries.extend(comparison(frame, name))
        intervals.extend(weekly_intervals(frame, name))
    summary = pd.DataFrame(summaries).round(3)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(intervals).round(3).to_csv(output / "weekly_intervals.csv", index=False)
    print(summary.query("group=='exclude_1h' or (scope=='all' and group=='session')").to_string(index=False))
    return both


def main():
    run(SOURCE, OUT)


if __name__ == "__main__":
    main()
