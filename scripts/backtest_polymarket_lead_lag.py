"""Measure directed lead/lag in Polymarket crypto Up token minute prices."""
import argparse
from itertools import permutations

import numpy as np
import pandas as pd

from scripts.download_polymarket_lead_lag import PERIODS, PROCESSED, date_range, day
from scripts.public_market_data import ROOT, save_csv, save_json, utc


HORIZONS = (1, 2, 3)
FOLLOW_CENTS = 5
MATCH = ["elapsed_minute", "price_band", "move_band"]
GROUP_COLUMNS = ["period", "leader", "follower", "direction", "trigger_cents", "sample"]


def price_grid(prices, period):
    rows = prices[prices["period"].eq(period)]
    grid = rows.pivot(index=["window_start_utc", "available_at_utc"], columns="asset", values="up_price")
    starts = grid.index.get_level_values("window_start_utc").unique()
    elapsed = np.arange(1, PERIODS[period] // 60)
    available = starts.to_numpy(dtype="datetime64[ns]")[:, None] + np.timedelta64(1, "m") * elapsed
    minutes = pd.MultiIndex.from_arrays([
        np.repeat(starts, len(elapsed)),
        pd.to_datetime(available.ravel(), utc=True),
    ], names=grid.index.names)
    return grid.reindex(minutes).mul(100).round(6)


def pair_observations(grid, leader, follower, lookback):
    rounds = grid.groupby(level="window_start_utc", sort=False)
    current = grid[follower]
    change = (grid[[leader, follower]] - rounds[[leader, follower]].shift(lookback)).round(6)
    frame = pd.DataFrame({
        "leader_change": change[leader], "follower_change": change[follower], "follower_price": current,
    }).reset_index()
    elapsed = (frame["available_at_utc"] - frame["window_start_utc"]).dt.total_seconds().div(60)
    frame["elapsed_minute"] = elapsed.astype(int)
    frame["price_band"] = np.floor(frame["follower_price"] / 20)
    frame["move_band"] = np.sign(frame["follower_change"]) * frame["follower_change"].abs().ge(2.5)
    for horizon in HORIZONS:
        frame[f"move_after_{horizon}m"] = (rounds[follower].shift(-horizon) - current).round(6).to_numpy()
    return frame


def jump_activity(grid, period, thresholds, lookback):
    """Count price jumps without applying any cross-market or future-path filters."""
    moves = grid.groupby(level="window_start_utc", sort=False).diff(lookback).round(6)
    elapsed = (grid.index.get_level_values("available_at_utc")
               - grid.index.get_level_values("window_start_utc")).total_seconds() / 60
    stages = {
        "full_round": moves,
        "first_10m": moves[elapsed <= 10],
        "last_5m": moves[elapsed >= PERIODS[period] // 60 - 5],
    }
    for stage, sample in stages.items():
        observed = sample.notna()
        market_counts = observed.groupby(level="window_start_utc").any().sum()
        for threshold in thresholds:
            up, down = sample.ge(threshold), sample.le(-threshold)
            for name, jumps in (("up", up), ("down", down), ("either", up | down)):
                counts = pd.DataFrame({
                    "observed_intervals": observed.sum(),
                    "jump_intervals": jumps.sum(),
                    "observed_markets": market_counts,
                    "markets_with_jump": jumps.groupby(level="window_start_utc").any().sum(),
                })
                counts.loc["ALL"] = counts.sum()
                yield counts.reset_index(names="asset").assign(
                    period=period, stage=stage, direction=name, trigger_cents=threshold,
                    lookback_minutes=lookback,
                    jump_interval_rate=counts["jump_intervals"].div(counts["observed_intervals"]).to_numpy(),
                    market_with_jump_rate=counts["markets_with_jump"].div(counts["observed_markets"]).to_numpy(),
                )


def first_jumps(rows, direction, threshold):
    change = rows["leader_change"]
    trigger = change.abs() if direction == 0 else change.mul(direction)
    jumps = rows[trigger.ge(threshold)].drop_duplicates("window_start_utc")
    return jumps.assign(signal_sign=np.sign(jumps["leader_change"]))


def follow_eligibility(rows):
    flat = rows["follower_change"].abs().lt(FOLLOW_CENTS) & rows["follower_price"].between(5, 95)
    move_columns = [f"move_after_{horizon}m" for horizon in HORIZONS]
    complete_path = rows[move_columns].notna().all(axis=1)
    return flat, complete_path


def summarize(rows, jumps, direction):
    flat, complete_path = follow_eligibility(rows)
    move_columns = [f"move_after_{horizon}m" for horizon in HORIZONS]
    events = jumps[flat.loc[jumps.index] & complete_path.loc[jumps.index]].copy()
    controls = rows[flat & complete_path & rows["leader_change"].abs().lt(FOLLOW_CENTS)].copy()
    # A pooled control is evaluated in the same direction as the event it matches.
    signs = (-1, 1) if direction == 0 else (direction,)
    controls = pd.concat([controls.assign(signal_sign=sign) for sign in signs])
    match_columns = [*MATCH, "signal_sign"]
    events["first_follow_minute"] = np.nan
    signed_event_moves = events[move_columns].mul(events["signal_sign"], axis=0)
    signed_control_moves = controls[move_columns].mul(controls["signal_sign"], axis=0)
    for horizon, column in zip(HORIZONS, move_columns):
        hit = signed_event_moves[column].ge(FOLLOW_CENTS)
        events.loc[hit & events["first_follow_minute"].isna(), "first_follow_minute"] = horizon
    counts = {
        "first_leader_jumps": len(jumps),
        "follower_observed_at_jump": int(jumps["follower_change"].notna().sum()),
        "same_minute_follow_count": int(jumps["follower_change"].mul(jumps["signal_sign"]).ge(FOLLOW_CENTS).sum()),
        "follower_flat_at_jump": int(flat.loc[jumps.index].sum()),
        "events_with_complete_path": len(events),
    }
    results = []
    for horizon in HORIZONS:
        cols = move_columns[:horizon]
        events["hit"] = events["first_follow_minute"].le(horizon)
        controls["hit"] = signed_control_moves[cols].ge(FOLLOW_CENTS).any(axis=1)
        controls["signed_end_move"] = signed_control_moves[cols[-1]]
        reference = controls.groupby(match_columns, sort=False).agg(
            control_count=("hit", "size"), baseline_hit=("hit", "mean"),
            baseline_end_move=("signed_end_move", "mean"),
        )
        matched = events.join(reference, on=match_columns).dropna(subset=["control_count"])
        event_rate = matched["hit"].mean()
        baseline = matched["baseline_hit"].mean()
        matched_moves = signed_event_moves.loc[matched.index, cols]
        event_move = matched_moves[cols[-1]].mean()
        peak = matched_moves.max(axis=1)
        delays = matched.loc[matched["hit"], "first_follow_minute"]
        results.append({
            **counts, "horizon_minutes": horizon, "matched_events": len(matched),
            "matched_hit_count": int(matched["hit"].sum()),
            "matched_distinct_control_rows": int(
                matched[MATCH + ["control_count"]].drop_duplicates(MATCH)["control_count"].sum()
            ),
            "all_event_follow_rate": events["hit"].mean(),
            "matched_event_follow_rate": event_rate, "matched_baseline_follow_rate": baseline,
            "follow_rate_lift_pp": (event_rate - baseline) * 100,
            "matched_end_move_cents": event_move,
            "end_move_lift_cents": event_move - matched["baseline_end_move"].mean(),
            "median_peak_move_cents": peak.median(),
            "median_minutes_to_follow_matched": delays.median() if not delays.empty else np.nan,
        })
    return results, events.drop(columns="hit")


def analyze(prices, split, thresholds, lookback):
    summary, all_events, activity = [], [], []
    for period in prices["period"].unique():
        grid = price_grid(prices, period)
        activity.extend(jump_activity(grid, period, thresholds, lookback))
        for leader, follower in permutations(sorted(grid.columns), 2):
            pair = pair_observations(grid[[leader, follower]], leader, follower, lookback)
            # All horizons share a signal cutoff, with one full minute left before expiry.
            pair = pair[pair["elapsed_minute"].le(PERIODS[period] // 60 - max(HORIZONS) - 1)]
            for direction, name in ((1, "up"), (-1, "down"), (0, "either")):
                for threshold in thresholds:
                    for sample, rows in pair.groupby(np.where(pair["window_start_utc"] < split,
                                                              "exploration", "validation")):
                        jumps = first_jumps(rows, direction, threshold)
                        labels = dict(zip(GROUP_COLUMNS, (period, leader, follower, name, threshold, sample)))
                        results, events = summarize(rows, jumps, direction)
                        summary.extend(labels | result for result in results)
                        if not events.empty:
                            all_events.append(events.assign(**labels))
    return pd.DataFrame(summary), all_events, pd.concat(activity, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=day)
    parser.add_argument("--end", required=True, type=day)
    parser.add_argument("--validation-start", required=True, type=day)
    parser.add_argument("--trigger-cents", type=float, nargs="+", default=[10, 15])
    parser.add_argument("--lookback-minutes", type=int, default=1)
    args = parser.parse_args()
    if not args.start < args.validation_start < args.end:
        parser.error("--validation-start must be strictly between --start and --end")
    if (args.lookback_minutes < 1 or args.lookback_minutes >= min(PERIODS.values()) // 60 - max(HORIZONS) - 1
            or not all(FOLLOW_CENTS < value < 100 for value in args.trigger_cents)):
        parser.error("Use a lookback of 1 to 10 minutes and trigger sizes above 5 and below 100 cents")
    key = date_range(args.start, args.end)
    data = PROCESSED / f"data-api-v2-60s_{key}"
    out = ROOT / "outputs/polymarket/crypto-lead-lag" / (
        f"data-api-v2-60s_{key}_validation-{utc(args.validation_start)[:10]}_{args.lookback_minutes}m"
    )
    prices = pd.read_csv(data / "up_prices_1m.csv.gz", parse_dates=["window_start_utc", "available_at_utc"])
    markets = pd.read_csv(data / "markets.csv")
    if prices["asset"].nunique() < 2:
        parser.error("At least two assets with price history are needed")
    summary, events, activity = analyze(prices, pd.Timestamp(args.validation_start, unit="s", tz="UTC"),
                                        sorted(set(args.trigger_cents)), args.lookback_minutes)
    if summary.empty:
        parser.error("No aligned windows with at least two assets")
    price_coverage = markets.groupby(["period", "asset", "status"])["minute_points"].agg(
        market_count="size", minute_points="sum",
    ).reset_index()
    for name, frame in (("coverage.csv", price_coverage), ("pair_summary.csv", summary),
                        ("jump_activity.csv", activity)):
        save_csv(out / name, frame.columns, frame.fillna("").itertuples(index=False, name=None))
    event_frame = pd.concat(events, ignore_index=True) if events else pd.DataFrame(
        columns=GROUP_COLUMNS + ["window_start_utc", "available_at_utc", "first_follow_minute"]
    )
    save_csv(out / "events.csv.gz", event_frame.columns, event_frame.fillna("").itertuples(index=False, name=None))
    save_json(out / "manifest.json", {
        "source": "Polymarket Data API v2 /prices-history",
        "assets": sorted(markets["asset"].unique()), "periods": sorted(markets["period"].unique()),
        "window_start_utc": utc(args.start), "window_end_utc_exclusive": utc(args.end),
        "validation_start_utc": utc(args.validation_start),
        "lookback_minutes": args.lookback_minutes, "triggers_cents": sorted(set(args.trigger_cents)),
        "follow_move_cents": FOLLOW_CENTS, "horizons_minutes": HORIZONS,
        "input": str(data.relative_to(ROOT)), "minute_price_rows": len(prices),
        "summary_rows": len(summary), "event_rows": len(event_frame), "activity_rows": len(activity),
    })
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
