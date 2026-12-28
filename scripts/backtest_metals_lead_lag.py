"""Measure gold/silver shocks and quote ordering around dollar-index drops."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from itertools import permutations

import numpy as np
import pandas as pd

from scripts.download_metals_quotes import FOREXSB_PANEL, INSTRUMENTS, PROCESSED, PUBLIC_PANEL, date_key, read_ticks
from scripts.public_market_data import ROOT, save_csv, save_json


ASSETS = list(INSTRUMENTS)
HORIZONS = (1, 5, 15)
SPLITS = ("all", "exploration", "validation")
OUT = ROOT / "outputs/metals-lead-lag"
BACKTEST = ROOT / "data/backtest/metals-lead-lag"
GOLD_SHOCK = 0.002
MIN_GAP = pd.Timedelta(minutes=15)
START_HOUR, END_HOUR = 7, 20
MAX_SPREAD_BPS = {"gold": 15, "silver": 45, "dollar": 12}


def write_frame(file, frame, index=False):
    columns = (frame.index.name, *frame.columns) if index else frame.columns
    save_csv(file, columns, frame.itertuples(index=index, name=None))


def load_panel(start, end, split, source):
    key = date_key(start, end)
    directories = {"dukascopy": PROCESSED, "forexsb-yahoo": PUBLIC_PANEL, "forexsb": FOREXSB_PANEL}
    file = directories[source] / key / ("midpoints_1m.csv.gz" if source == "dukascopy" else "closes_1m.csv.gz")
    data = pd.read_csv(file, index_col="available_at_utc", parse_dates=["available_at_utc"])
    grid = pd.date_range(start, end, freq="min", inclusive="left", tz="UTC", name=data.index.name)
    data = data.reindex(grid)
    session = (grid.dayofweek < 5) & (grid.hour >= START_HOUR) & (grid.hour < END_HOUR)
    assets = [asset for asset in ASSETS if asset in data]
    for asset in assets:
        if source == "dukascopy":
            spread = data[f"{asset}_ask"] - data[f"{asset}_bid"]
        else:
            spread = data.get(f"{asset}_spread", pd.Series(0, index=grid))
        good_spread = (spread / data[asset] * 10_000).between(0, MAX_SPREAD_BPS[asset])
        data[asset] = data[asset].where(session & good_spread)
    returns = data[assets].div(data[assets].shift(1)).sub(1)
    panel = data[assets].copy()
    panel["day"] = grid.normalize()
    panel["hour"] = grid.hour
    panel["sample"] = np.where(grid < pd.Timestamp(split, tz="UTC"), "exploration", "validation")
    for asset in assets:
        panel[f"{asset}_r"] = returns[asset]
        for h in HORIZONS:
            full_path = panel[asset].notna().rolling(h + 1).sum().shift(-h).eq(h + 1)
            panel[f"{asset}_f{h}"] = panel[asset].shift(-h).div(panel[asset]).sub(1).where(full_path)
    return panel.loc[session]


def spaced(index, gap=MIN_GAP):
    selected = []
    for stamp in index.sort_values():
        if not selected or stamp - selected[-1] >= gap:
            selected.append(stamp)
    return pd.DatetimeIndex(selected, tz="UTC", name=index.name)


def subsets(frame):
    yield "all", frame
    for sample in SPLITS[1:]:
        yield sample, frame.loc[frame["sample"].eq(sample)]


def block_ci(values, days):
    if len(values) < 2:
        return np.nan, np.nan
    blocks = pd.Series(np.asarray(values)).groupby(np.asarray(days)).agg(["sum", "count"]).to_numpy()
    if len(blocks) < 5:
        return np.nan, np.nan
    draw = np.random.default_rng(20261228).integers(len(blocks), size=(2000, len(blocks)))
    sampled = blocks[draw].sum(axis=1)
    return np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975])


def gold_events(panel):
    triggers = panel.loc[spaced(panel.index[panel.gold_r.ge(GOLD_SHOCK)])].copy()
    quiet = panel.gold_r.abs().lt(0.0005)
    if len(triggers):
        # Exclude controls within 15 minutes on either side of any selected shock.
        left = triggers.index.searchsorted(panel.index - MIN_GAP, side="right")
        right = triggers.index.searchsorted(panel.index + MIN_GAP, side="left")
        quiet &= left == right
    features = [field for field in ("silver_r", "dollar_r") if field in panel]
    controls = {key: group for key, group in panel.loc[quiet].groupby(["day", "hour"])}
    scale = panel.loc[panel["sample"].eq("exploration"), features].std().clip(lower=1e-6)
    detail = []
    for stamp, event in triggers.iterrows():
        candidates = controls.get((event["day"], event["hour"]))
        if candidates is not None and event[features].notna().all():
            proximity = candidates[features].sub(event[features]).div(scale).abs().sum(axis=1, min_count=len(features))
            candidates = candidates.loc[proximity.dropna().sort_values().index]
        else:
            candidates = panel.iloc[:0]
        for h in HORIZONS:
            target = f"silver_f{h}"
            matched = candidates[target].dropna().head(10)
            detail.append({
                "available_at_utc": stamp, "sample": event["sample"], "day": event["day"], "horizon_minutes": h,
                "gold_shock_bps": event["gold_r"] * 10_000, "silver_same_minute_bps": event["silver_r"] * 10_000,
                "silver_future_bps": event[target] * 10_000, "matched_controls": len(matched),
                "control_up_rate": (matched > 0).mean() if len(matched) else np.nan,
                "controls_utc": "|".join(stamp.isoformat() for stamp in matched.index),
            })
    detail = pd.DataFrame(detail, columns=["available_at_utc", "sample", "day", "horizon_minutes", "gold_shock_bps",
                                           "silver_same_minute_bps", "silver_future_bps", "matched_controls",
                                           "control_up_rate", "controls_utc"])
    summary = []
    for sample, cohort in subsets(detail):
        for h in HORIZONS:
            rows = cohort.loc[cohort.horizon_minutes.eq(h)].dropna(subset=["silver_future_bps"])
            up = rows.silver_future_bps.gt(0)
            up_low, up_high = block_ci(up, rows.day)
            matched = rows.dropna(subset=["control_up_rate"])
            delta = matched.silver_future_bps.gt(0) - matched.control_up_rate
            delta_low, delta_high = block_ci(delta, matched.day)
            summary.append({
                "sample": sample, "horizon_minutes": h, "shocks": len(cohort.loc[cohort.horizon_minutes.eq(h)]),
                "eligible": len(rows), "days": rows.day.nunique(), "up": int(up.sum()), "up_rate": up.mean(),
                "up_ci_low": up_low, "up_ci_high": up_high, "median_future_bps": rows.silver_future_bps.median(),
                "same_minute_up_rate": rows.silver_same_minute_bps.dropna().gt(0).mean(),
                "matched_shocks": len(matched), "matched_event_up_rate": matched.silver_future_bps.gt(0).mean(),
                "matched_control_up_rate": matched.control_up_rate.mean(), "matched_delta": delta.mean(),
                "delta_ci_low": delta_low, "delta_ci_high": delta_high,
            })
    return detail, pd.DataFrame(summary)


def lead_lag(panel):
    data = panel[["day", "sample", "hour"]].copy()
    assets = [asset for asset in ASSETS if asset in panel]
    for asset in assets:
        series = panel[f"{asset}_r"] * 10_000
        for lag in range(5):
            # Time-based shifts preserve the gaps between sessions.
            data[f"{asset}_{lag}"] = series.shift(lag, freq="min")
    hour = pd.get_dummies(data.hour, prefix="hour", drop_first=True, dtype=float)
    data = data.join(hour)
    data["intercept"] = 1.0
    records, correlations = [], []
    for leader, follower in permutations(("gold", "silver")):
        factors = [asset for asset in (follower, "dollar") if asset in assets]
        basic = ["intercept", *hour.columns, *[f"{a}_{lag}" for a in factors for lag in range(5)]]
        extended = [*basic, *[f"{leader}_{lag}" for lag in range(5)]]
        for lag in range(-5, 6):
            comparison = pd.DataFrame({
                "leader": panel[f"{leader}_r"],
                "follower": panel[f"{follower}_r"].shift(-lag, freq="min"),
                "sample": panel["sample"],
            })
            for sample, rows in subsets(comparison.dropna()):
                correlations.append((leader, follower, lag, sample, len(rows), rows.leader.corr(rows.follower)))
        for h in HORIZONS:
            frame = data.assign(y=panel[f"{follower}_f{h}"] * 10_000).dropna(subset=[*extended, "y"])
            train = frame.loc[frame["sample"].eq("exploration")]
            test = frame.loc[frame["sample"].eq("validation")]
            if train.empty or test.empty:
                continue
            predictions = []
            for fields in (basic, extended):
                coef = np.linalg.lstsq(train[fields], train.y, rcond=None)[0]
                predictions.append(test[fields].to_numpy() @ coef)
            y = test.y.to_numpy()
            error_basic, error_extended = [(y - pred) ** 2 for pred in predictions]
            loss = error_basic - error_extended
            delta_low, delta_high = block_ci(loss, test.day)
            base_mse = error_basic.mean()
            records.append({
                "leader": leader, "follower": follower, "horizon_minutes": h, "train_n": len(train),
                "validation_n": len(test), "validation_days": test.day.nunique(), "baseline_rmse_bps": np.sqrt(base_mse),
                "extended_rmse_bps": np.sqrt(error_extended.mean()), "relative_mse_gain": loss.mean() / base_mse,
                "gain_ci_low": delta_low / base_mse, "gain_ci_high": delta_high / base_mse,
            })
    return pd.DataFrame(records), pd.DataFrame(correlations, columns=[
        "leader", "follower", "follower_lag_minutes", "sample", "observations", "correlation"])


def download_event_hours(events, workers):
    hours = {hour for stamp in events for hour in pd.date_range(
        (stamp - pd.Timedelta(seconds=75)).floor("h"),
        (stamp + pd.Timedelta(minutes=3)).floor("h"), freq="h")}
    ticks, audit = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(read_ticks, asset, hour): (asset, hour) for hour in hours for asset in ASSETS}
        for count, job in enumerate(as_completed(tasks), 1):
            asset, hour = tasks[job]
            try:
                ticks[asset, hour] = job.result()
            except (RuntimeError, ValueError) as error:
                audit.append((asset, hour, 0, str(error)))
            else:
                audit.append((asset, hour, len(ticks[asset, hour]), ""))
            if count % 60 == 0 or count == len(tasks):
                print(f"Dukascopy ticks {count}/{len(tasks)}", flush=True)
    return ticks, pd.DataFrame(sorted(audit), columns=["asset", "hour_utc", "ticks", "error"])


def event_path(ticks, asset, start, end):
    hours = pd.date_range((start - pd.Timedelta(seconds=15)).floor("h"), end.floor("h"), freq="h")
    parts = [ticks[asset, hour] for hour in hours if (asset, hour) in ticks]
    if len(parts) != len(hours):
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    return pd.concat([part.loc[start - pd.Timedelta(seconds=15):end] for part in parts]).sort_index(kind="stable")


def last_quote(path, stamp):
    left = path.index.searchsorted(stamp, side="left") - 1
    if left < 0 or stamp - path.index[left] > pd.Timedelta(seconds=15):
        return np.nan
    return path.iloc[left]


def first_crossing(path, start, end, price, threshold, side):
    candidate = path.loc[start:end]
    hits = candidate.loc[(candidate / price - 1) * side >= threshold]
    return hits.index[0] if len(hits) else pd.NaT


def dollar_setup(panel):
    train = panel.loc[panel["sample"].eq("exploration")]
    cutoff = min(train.dollar_r.quantile(0.01), -0.0002)
    # Volatility thresholds are estimated once on the exploration period.
    move = train[["gold_r", "silver_r"]].abs().quantile(0.75)
    events = spaced(panel.index[panel.dollar_r.le(cutoff)])
    settings = {"dollar_threshold_bps": -cutoff * 10_000, "gold_response_bps": move.gold_r * 10_000,
                "silver_response_bps": move.silver_r * 10_000}
    return cutoff, move, events, settings


def dollar_minute_reactions(panel):
    _, move, events, settings = dollar_setup(panel)
    horizon = 3
    offsets = np.arange(horizon + 1)
    columns = ["minute_close_utc", "sample", "dollar_minute_return_bps", "eligible",
               "gold_first_move_minute", "silver_first_move_minute"]
    records = []
    for stamp in events:
        grid = stamp + pd.to_timedelta(np.arange(-1, horizon + 1), unit="min")
        path = panel[["gold", "silver"]].reindex(grid)
        valid = path.notna().all().all()
        gains = path.iloc[1:].div(path.iloc[0]).sub(1)
        crossed = gains.ge(move.rename({"gold_r": "gold", "silver_r": "silver"}))
        first = [offsets[crossed[asset].to_numpy()][0] if valid and crossed[asset].any() else np.nan
                 for asset in ("gold", "silver")]
        records.append((stamp, panel.at[stamp, "sample"], panel.at[stamp, "dollar_r"] * 10_000, valid, *first))
    detail = pd.DataFrame(records, columns=columns)
    summary = []
    for sample, group in subsets(detail):
        used = group.loc[group.eligible.astype(bool)]
        gold, silver = used.gold_first_move_minute, used.silver_first_move_minute
        both = gold.notna() & silver.notna()
        summary.append({
            "sample": sample, "minute_shocks": len(group), "eligible": len(used), "gold_same_minute": gold.eq(0).sum(),
            "silver_same_minute": silver.eq(0).sum(), "both_same_shock_minute": (gold.eq(0) & silver.eq(0)).sum(),
            "both_hit": both.sum(), "gold_earlier_minute": (both & gold.lt(silver)).sum(),
            "silver_earlier_minute": (both & silver.lt(gold)).sum(), "same_minute": (both & gold.eq(silver)).sum(),
            "gold_only": (gold.notna() & silver.isna()).sum(), "silver_only": (silver.notna() & gold.isna()).sum(),
            "neither": (gold.isna() & silver.isna()).sum(),
        })
    return detail, pd.DataFrame(summary), settings


def dollar_follow_through(panel):
    cutoff, move, _, _ = dollar_setup(panel)
    minute = pd.Timedelta(minutes=1)
    raw_shocks = panel.index[panel.dollar_r.abs().ge(-cutoff)]
    quiet = panel.dollar_r.abs().le(0.00005)
    quiet &= (raw_shocks.searchsorted(panel.index + MIN_GAP, side="left")
              == raw_shocks.searchsorted(panel.index - MIN_GAP, side="right"))
    train = panel.loc[panel["sample"].eq("exploration")]
    records = []
    for asset in ("gold", "silver"):
        close = panel[asset]
        current = panel[f"{asset}_r"]
        previous = current.shift(1, freq="min").reindex(panel.index)
        reference = close.shift(1, freq="min").reindex(panel.index)
        future = pd.DataFrame({lag: close.shift(-lag, freq="min") for lag in range(4)}).reindex(panel.index)
        scale = train[f"{asset}_r"].std()
        threshold = move[f"{asset}_r"]
        for direction, sign in (("dollar_down", 1), ("dollar_up", -1)):
            shocks = spaced(panel.index[(-sign * panel.dollar_r).ge(-cutoff)])
            from_open = (future.div(reference, axis=0) - 1) * sign
            from_close = (future.div(close, axis=0) - 1) * sign
            available = from_open.notna().all(axis=1)
            same_minute = from_open[0].ge(threshold)
            response_open = from_open[[1, 2, 3]].ge(threshold)
            response_close = from_close[[1, 2, 3]].ge(threshold)
            controls = panel[["day", "hour"]].assign(
                current=current, previous=previous, follow_open=response_open.any(axis=1),
                follow_close=response_close.any(axis=1), same_minute_hit=same_minute,
            ).loc[quiet & available].dropna()
            pools = dict(tuple(controls.groupby(["day", "hour", "same_minute_hit"])))
            for stamp in shocks[available.reindex(shocks).to_numpy()]:
                already = bool(same_minute.at[stamp])
                ids = pd.DatetimeIndex([], tz="UTC")
                if np.isfinite(previous.at[stamp]):
                    candidates = pools.get((panel.at[stamp, "day"], stamp.hour, already))
                    if candidates is not None:
                        distance = (candidates.current.sub(current.at[stamp]).abs()
                                    + 0.5 * candidates.previous.sub(previous.at[stamp]).abs()) / scale
                        ids = distance.loc[distance.le(2)].nsmallest(10).index
                open_hits = response_open.loc[stamp]
                close_hits = response_close.loc[stamp]
                matched = len(ids) >= 3
                records.append({
                    "shock_utc": stamp, "day": stamp.normalize(), "sample": panel.at[stamp, "sample"],
                    "dollar_direction": direction, "asset": asset, "dollar_move_bps": panel.at[stamp, "dollar_r"] * 10_000,
                    "metal_signed_same_minute_bps": from_open.at[stamp, 0] * 10_000,
                    "same_minute_hit": already,
                    "pre_shock_reference_first_lag": open_hits.index[open_hits][0] if open_hits.any() else np.nan,
                    "signal_close_reference_first_lag": close_hits.index[close_hits][0] if close_hits.any() else np.nan,
                    "controls": len(ids) if matched else 0,
                    "control_pre_shock_reference_rate": controls.loc[ids, "follow_open"].mean() if matched else np.nan,
                    "control_signal_close_reference_rate": controls.loc[ids, "follow_close"].mean() if matched else np.nan,
                    "matched_times_utc": "|".join(stamp.isoformat() for stamp in ids) if matched else "",
                })
    fields = ["shock_utc", "day", "sample", "dollar_direction", "asset", "dollar_move_bps",
              "metal_signed_same_minute_bps", "same_minute_hit", "pre_shock_reference_first_lag",
              "signal_close_reference_first_lag", "controls", "control_pre_shock_reference_rate",
              "control_signal_close_reference_rate", "matched_times_utc"]
    detail = pd.DataFrame(records, columns=fields)
    summary = []
    for sample, cohort in subsets(detail):
        for asset, rows in cohort.groupby("asset"):
            directions = [*rows.groupby("dollar_direction"), ("both", rows)]
            for direction, events in directions:
                unreacted = events.loc[~events.same_minute_hit]
                analyses = [
                    ("all", "signal_close_reference", events),
                    ("unreacted", "signal_close_reference", unreacted),
                    ("unreacted", "pre_shock_reference", unreacted),
                ]
                for scope, anchor, eligible in analyses:
                    lag = eligible[f"{anchor}_first_lag"]
                    matched = eligible.loc[eligible.controls.ge(3)]
                    follow = matched[f"{anchor}_first_lag"].notna()
                    baseline = matched[f"control_{anchor}_rate"]
                    uplift = follow - baseline
                    low, high = block_ci(uplift, matched.day)
                    summary.append({
                        "sample": sample, "asset": asset, "dollar_direction": direction, "cohort": scope, "anchor": anchor,
                        "shocks": len(events), "same_minute_hit": events.same_minute_hit.sum(),
                        "same_minute_expected_direction": events.metal_signed_same_minute_bps.gt(0).sum(),
                        "eligible_after": len(eligible), "hit_next_1m": lag.eq(1).sum(),
                        "hit_next_2m": lag.eq(2).sum(), "hit_next_3m": lag.eq(3).sum(),
                        "median_first_hit_minutes": lag.median(), "matched_shocks": len(matched),
                        "matched_follow_rate": follow.mean(), "matched_control_rate": baseline.mean(),
                        "excess_rate": uplift.mean(), "excess_ci_low": low, "excess_ci_high": high,
                    })
    return detail, pd.DataFrame(summary)


def dollar_reactions(panel, workers):
    cutoff, move, events, settings = dollar_setup(panel)
    ticks, coverage = download_event_hours(events, workers)
    records = []
    for t in events:
        start = t - pd.Timedelta(minutes=1)
        end = t + pd.Timedelta(minutes=3)
        paths = {asset: event_path(ticks, asset, start, end) for asset in ASSETS}
        opening = {asset: last_quote(path, start) for asset, path in paths.items()}
        shock = first_crossing(paths["dollar"], start, t, opening["dollar"], -cutoff, -1)
        record = {"minute_close_utc": t, "sample": panel.at[t, "sample"],
                  "dollar_minute_return_bps": panel.at[t, "dollar_r"] * 10_000, "dollar_cross_utc": shock}
        for h in (60, 180):
            for asset in ("gold", "silver"):
                end_at = shock + pd.Timedelta(seconds=h)
                price = opening[asset]
                path = paths[asset]
                observable = (pd.notna(shock) and np.isfinite(price)
                              and np.isfinite(last_quote(path, end_at)))
                hit = first_crossing(path, start, end_at, price, move[f"{asset}_r"], 1) if observable else pd.NaT
                record[f"{asset}_hit_{h}s_utc"] = hit
                record[f"{asset}_lag_{h}s"] = (hit - shock).total_seconds() if pd.notna(hit) else np.nan
                record[f"{asset}_observed_{h}s"] = observable
        records.append(record)
    detail = pd.DataFrame(records, columns=["minute_close_utc", "sample", "dollar_minute_return_bps", "dollar_cross_utc",
        *[f"{asset}_{field}" for h in (60, 180) for asset in ("gold", "silver")
          for field in (f"hit_{h}s_utc", f"lag_{h}s", f"observed_{h}s")]])
    summary = []
    for sample, rows in subsets(detail):
        for h in (60, 180):
            used = rows.loc[rows[f"gold_observed_{h}s"].astype(bool) & rows[f"silver_observed_{h}s"].astype(bool)]
            gold, silver = used[f"gold_lag_{h}s"], used[f"silver_lag_{h}s"]
            both = gold.notna() & silver.notna()
            ordered = both & gold.ge(0) & silver.ge(0)
            delay = silver - gold
            summary.append({
                "sample": sample, "horizon_seconds": h, "minute_shocks": len(rows),
                "recreated_shocks": rows.dollar_cross_utc.notna().sum(), "eligible": len(used),
                "gold_before_dollar": gold.lt(0).sum(), "silver_before_dollar": silver.lt(0).sum(),
                "either_before_dollar": (gold.lt(0) | silver.lt(0)).sum(),
                "gold_only_after": (gold.ge(0) & silver.isna()).sum(),
                "silver_only_after": (silver.ge(0) & gold.isna()).sum(),
                "neither": (gold.isna() & silver.isna()).sum(), "both_after": ordered.sum(),
                "gold_first_after": (ordered & delay.gt(1)).sum(),
                "silver_first_after": (ordered & delay.lt(-1)).sum(),
                "within_one_second_after": (ordered & delay.abs().le(1)).sum(),
                "median_silver_minus_gold_s_after": delay.loc[ordered].median(),
            })
    return detail, pd.DataFrame(summary), settings, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--validation-start", required=True, type=date.fromisoformat)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--source", choices=("dukascopy", "forexsb-yahoo", "forexsb"), default="dukascopy")
    parser.add_argument("--ticks", action="store_true", help="Also replay Dukascopy quote ticks around dollar shocks")
    args = parser.parse_args()
    if not args.start < args.validation_start < args.end or args.workers < 1:
        parser.error("Use ordered dates and a positive worker count")
    if args.ticks and args.source != "dukascopy":
        parser.error("Tick replay requires all three trigger series to use Dukascopy quotes")
    key = date_key(args.start, args.end)
    dest = OUT / f"{args.source}_1m_{key}"
    panel = load_panel(args.start, args.end, args.validation_start, args.source)
    write_frame(BACKTEST / f"{args.source}_{key}" / "signals_and_labels_1m.csv.gz", panel, index=True)
    assets = [asset for asset in ASSETS if asset in panel]
    write_frame(dest / "coverage_by_day.csv", panel.groupby("day")[assets].count().rename_axis("day_utc"), index=True)
    detail, summary = gold_events(panel)
    write_frame(dest / "gold_shock_events.csv", detail)
    write_frame(dest / "gold_shock_summary.csv", summary)
    models, correlation = lead_lag(panel)
    write_frame(dest / "gold_silver_oos.csv", models)
    write_frame(dest / "gold_silver_lag_correlations.csv", correlation)
    settings = {}
    if "dollar" in panel:
        detail, summary, settings = dollar_minute_reactions(panel)
        write_frame(dest / "dollar_shock_events.csv", detail)
        write_frame(dest / "dollar_shock_summary.csv", summary)
        detail, summary = dollar_follow_through(panel)
        write_frame(dest / "dollar_directional_follow_events.csv", detail)
        write_frame(dest / "dollar_directional_follow_summary.csv", summary)
    if args.ticks:
        tick_detail, tick_summary, _, coverage = dollar_reactions(panel, args.workers)
        write_frame(dest / "dollar_tick_events.csv", tick_detail)
        write_frame(dest / "dollar_tick_summary.csv", tick_summary)
        write_frame(dest / "dollar_tick_coverage.csv", coverage)
    save_json(dest / "settings.json", {**settings, "start": str(args.start), "end_exclusive": str(args.end),
        "source": args.source, "validation_start": str(args.validation_start), "session_utc": [START_HOUR, END_HOUR],
        "gold_threshold_bps": GOLD_SHOCK * 10_000, "max_spread_bps": MAX_SPREAD_BPS})
    print(f"Results written to {dest.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
