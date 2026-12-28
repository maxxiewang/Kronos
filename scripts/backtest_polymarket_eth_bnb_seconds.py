"""Replay the ETH-to-BNB 15m downside cohort with Polymarket public trade timestamps."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from scripts.backtest_polymarket_lead_lag import (
    FOLLOW_CENTS, HORIZONS, MATCH, first_jumps, follow_eligibility, pair_observations, price_grid, summarize,
)
from scripts.download_polymarket_lead_lag import PERIODS, PROCESSED, RAW, date_range, day, epoch
from scripts.public_market_data import ROOT, fetch_json, save_csv, save_json, utc


TRADES = "https://data-api.polymarket.com/v2/trades"
SECONDS = (1, 3, 5, 10, 15, 30, 60, 120, 180)
TRIGGER_CENTS = 10
MAX_REFERENCE_AGE = 30
TRADE_FIELDS = ("timestamp", "outcome", "price", "size")


def minute_cohort(prices, split):
    grid = price_grid(prices[prices["asset"].isin(["ETH", "BNB"])], "15m")
    pair = pair_observations(grid[["ETH", "BNB"]], "ETH", "BNB", 1)
    pair = pair[pair["elapsed_minute"].le(PERIODS["15m"] // 60 - max(HORIZONS) - 1)]
    event_groups, control_groups = [], []
    for sample, rows in pair.groupby(np.where(pair["window_start_utc"] < split, "exploration", "validation")):
        jumps = first_jumps(rows, -1, TRIGGER_CENTS)
        _, events = summarize(rows, jumps, -1)
        flat, complete = follow_eligibility(rows)
        controls = rows[flat & complete & rows["leader_change"].abs().lt(FOLLOW_CENTS)]
        events = events.merge(controls[MATCH].drop_duplicates(), on=MATCH, how="inner")
        controls = controls.merge(events[MATCH].drop_duplicates(), on=MATCH, how="inner")
        event_groups.append(events.assign(sample=sample))
        control_groups.append(controls.assign(sample=sample))
    return pd.concat(event_groups, ignore_index=True), pd.concat(control_groups, ignore_index=True)


def market_trades(market):
    path = RAW / "data-api-v2-trades" / "15m" / market.asset / f"{market.market_slug}.csv.gz"
    if path.is_file():
        return pd.read_csv(path)
    start, end = epoch(market.window_start_utc), epoch(market.window_end_utc)
    expected = {market.up_token_id: "Up", market.down_token_id: "Down"}
    params = {"condition": market.condition_id, "limit": 1000, "taker_only": "true"}
    rows, cursors = [], set()
    last_stamp = float("inf")
    while True:
        response = fetch_json(TRADES, params)
        for trade in response["data"]:
            stamp = int(trade["timestamp"])
            if stamp > last_stamp or trade["condition_id"].lower() != market.condition_id.lower():
                raise ValueError(f"Unexpected trade ordering or condition for {market.market_slug}")
            last_stamp = stamp
            if not start <= stamp < end:
                continue
            side = expected[trade["token_id"]]
            price, size = float(trade["price"]), float(trade["size"])
            if not 0 <= price <= 1 or size <= 0:
                raise ValueError(f"Invalid fill for {market.market_slug} at {stamp}")
            rows.append((stamp, side, price, size))
        cursor = response["pagination"].get("next_cursor")
        if not cursor or last_stamp < start:
            break
        if cursor in cursors or not response["data"]:
            raise ValueError(f"Trade pagination stalled for {market.market_slug}")
        cursors.add(cursor)
        params["cursor"] = cursor
    if rows:
        save_csv(path, TRADE_FIELDS, sorted(rows))
    return pd.DataFrame(rows, columns=TRADE_FIELDS)


def load_trades(markets, events, controls, workers):
    sample_times = set(events["window_start_utc"])
    bnb_times = sample_times | set(controls["window_start_utc"])
    wanted = {("ETH", utc(t.timestamp())) for t in sample_times}
    wanted |= {("BNB", utc(t.timestamp())) for t in bnb_times}
    selected = [row for row in markets.itertuples(index=False) if (row.asset, row.window_start_utc) in wanted
                and row.period == "15m" and isinstance(row.market_slug, str)]
    if len(selected) != len(wanted):
        raise ValueError(f"Missing 15m market metadata: {wanted - {(row.asset, row.window_start_utc) for row in selected}}")
    trades = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(market_trades, row): row for row in selected}
        for count, job in enumerate(as_completed(jobs), 1):
            row = jobs[job]
            trades[(row.asset, epoch(row.window_start_utc))] = job.result()
            if count % 100 == 0 or count == len(jobs):
                print(f"Trade histories: {count}/{len(jobs)}", flush=True)
    return trades


def second_prices(trades, up_only=False):
    if trades.empty:
        return pd.Series(dtype=float, index=pd.Index([], dtype=int))
    ticks = trades[trades["outcome"].eq("Up")] if up_only else trades
    prices = ticks["price"].where(ticks["outcome"].eq("Up"), 1 - ticks["price"])
    return prices.mul(100).groupby(ticks["timestamp"], sort=True).median().round(6)


def prior_price(prices, anchor):
    """Use completed trade seconds strictly before the signal second."""
    pos = prices.index.searchsorted(anchor) - 1
    if pos < 0 or anchor - prices.index[pos] > MAX_REFERENCE_AGE:
        return np.nan, np.nan
    return float(prices.iloc[pos]), int(anchor - prices.index[pos])


def first_drop(prices, start, end, reference, cents):
    part = prices.loc[start:end]
    hits = part[part.le(round(reference - cents, 6))]
    return int(hits.index[0]) if not hits.empty else None


def follow_response(prices, anchor, same_second_allowed):
    reference, age = prior_price(prices, anchor)
    after = anchor if same_second_allowed else anchor + 1
    future = prices.loc[after:anchor + SECONDS[-1]]
    hit = first_drop(prices, after, anchor + SECONDS[-1], reference, FOLLOW_CENTS)
    return {
        "reference_cents": reference, "reference_age_seconds": age,
        "first_print_seconds": int(future.index[0] - anchor) if not future.empty else None,
        "follow_seconds": hit - anchor if hit is not None else None,
    }


def trigger_minute_order(eth, bnb, anchor):
    minute_start = anchor - 60
    eth_ref, _ = prior_price(eth, minute_start)
    bnb_ref, _ = prior_price(bnb, minute_start)
    eth_hit = first_drop(eth, minute_start, anchor - 1, eth_ref, TRIGGER_CENTS)
    if eth_hit is None:
        status = "no_fresh_eth_reference" if np.isnan(eth_ref) else "eth_threshold_not_reproduced"
        return {"status": status}
    info = {"eth_trigger_utc": utc(eth_hit), "seconds_before_minute_end": anchor - eth_hit}
    if np.isnan(bnb_ref):
        return info | {"status": "no_fresh_bnb_minute_reference"}
    bnb_hit = first_drop(bnb, minute_start, eth_hit, bnb_ref, FOLLOW_CENTS)
    if bnb_hit is not None:
        return info | {"status": "bnb_earlier" if bnb_hit < eth_hit else "same_trade_second",
                       "bnb_first_minute_drop_offset_seconds": bnb_hit - eth_hit}
    response = follow_response(bnb, eth_hit, same_second_allowed=False)
    at_trigger = response["reference_cents"]
    if np.isnan(at_trigger):
        status = "no_fresh_bnb_trigger_reference"
    elif not 5 <= at_trigger <= 95 or abs(round(at_trigger - bnb_ref, 6)) >= FOLLOW_CENTS:
        status = "bnb_already_moved_or_at_price_boundary"
    else:
        status = "eligible_after_eth_trade_trigger"
    return info | response | {"status": status}


def second_replay(events, controls, trades, up_only):
    prices = {key: second_prices(rows, up_only) for key, rows in trades.items()}
    confirmed, ordered = [], []
    for kind, rows in (("event", events), ("control", controls)):
        for row in rows.to_dict("records"):
            start = int(row["window_start_utc"].timestamp())
            minute_end = int(row["available_at_utc"].timestamp())
            anchor = minute_end - 60
            bnb = prices["BNB", start]
            record = {"kind": kind, "sample": row["sample"], "window_start_utc": utc(start),
                      "chart_timestamp_utc": utc(anchor), "modeled_minute_end_utc": utc(minute_end),
                      **{name: row[name] for name in MATCH}}
            response = follow_response(bnb, anchor, same_second_allowed=True)
            if kind == "event":
                record["original_follow_minute"] = row["first_follow_minute"]
                ordered.append(record | trigger_minute_order(prices["ETH", start], bnb, anchor))
            confirmed.append(record | response)
    return pd.DataFrame(confirmed), pd.DataFrame(ordered)


def rate_table(records, horizons=SECONDS):
    rows = []
    markets = records[records["kind"].eq("event")].copy()
    possible_controls = records[records["kind"].eq("control") & records["reference_cents"].notna()].copy()
    match = ["sample", *MATCH]
    for horizon in horizons:
        possible_controls["hit"] = possible_controls["follow_seconds"].le(horizon)
        reference = possible_controls.groupby(match)["hit"].mean().rename("baseline")
        events = markets[markets["reference_cents"].notna()].join(reference, on=match).dropna(subset=["baseline"])
        for sample, full in markets.groupby("sample"):
            subset = events[events["sample"].eq(sample)]
            rate = subset["follow_seconds"].le(horizon).mean()
            baseline = subset["baseline"].mean()
            rows.append({
                "sample": sample, "horizon_seconds": horizon, "original_events": len(full),
                "matched_replay_events": len(subset),
                "events_with_trade_by_horizon": int(subset["first_print_seconds"].le(horizon).sum()),
                "hits": int(subset["follow_seconds"].le(horizon).sum()), "follow_rate": rate,
                "baseline_follow_rate": baseline, "follow_rate_lift_pp": (rate - baseline) * 100,
            })
    return pd.DataFrame(rows)


def timing_table(ordered, horizons=SECONDS, eligible_status="eligible_after_eth_trade_trigger"):
    rows = []
    eligible = ordered[ordered["status"].eq(eligible_status)].reindex(
        columns=["sample", "follow_seconds", "first_print_seconds"]
    )
    for sample in ordered["sample"].unique():
        group = eligible[eligible["sample"].eq(sample)]
        left = 0
        for right in horizons:
            rows.append({
                "sample": sample, "first_follow_after_seconds": left, "first_follow_through_seconds": right,
                "eligible": len(group), "new_hits": int(group["follow_seconds"].between(left, right, inclusive="right").sum()),
                "cumulative_hits": int(group["follow_seconds"].le(right).sum()),
                "events_with_trade_by_horizon": int(group["first_print_seconds"].le(right).sum()),
            })
            left = right
    return pd.DataFrame(rows)


def export(path, frame):
    save_csv(path, frame.columns, frame.fillna("").itertuples(index=False, name=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=day)
    parser.add_argument("--end", required=True, type=day)
    parser.add_argument("--validation-start", required=True, type=day)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not args.start < args.validation_start < args.end or args.workers < 1:
        parser.error("Use ordered dates and a positive worker count")
    key = date_range(args.start, args.end)
    src = PROCESSED / f"data-api-v2-60s_{key}"
    out = ROOT / "outputs/polymarket/crypto-lead-lag" / (
        f"eth-bnb-15m-trades-1s_{key}_validation-{utc(args.validation_start)[:10]}"
    )
    prices = pd.read_csv(src / "up_prices_1m.csv.gz", parse_dates=["window_start_utc", "available_at_utc"])
    markets = pd.read_csv(src / "markets.csv", dtype={"up_token_id": str, "down_token_id": str})
    events, controls = minute_cohort(prices, pd.Timestamp(args.validation_start, unit="s", tz="UTC"))
    print(f"Minute cohort: {len(events)} matched events and {len(controls)} control anchors", flush=True)
    trades = load_trades(markets, events, controls, args.workers)
    export(out / "trade_coverage.csv", pd.DataFrame([
        {"asset": asset, "window_start_utc": utc(start), "rows": len(frame), "seconds": frame["timestamp"].nunique()}
        for (asset, start), frame in sorted(trades.items())
    ]))
    for up_only, suffix in ((False, ""), (True, "_up_only")):
        confirmed, ordered = second_replay(events, controls, trades, up_only)
        export(out / f"minute_confirmation_detail{suffix}.csv", confirmed)
        export(out / f"minute_confirmation_summary{suffix}.csv", rate_table(confirmed))
        export(out / f"trade_trigger_detail{suffix}.csv", ordered)
        export(out / f"trade_trigger_timing{suffix}.csv", timing_table(ordered))
    save_json(out / "manifest.json", {
        "trade_source": TRADES, "trade_timestamp_unit": "seconds", "taker_only": True,
        "chart_signal_clock": "timestamp_utc, one minute before the original conservative available_at_utc",
        "minute_cohort_source": str(src.relative_to(ROOT)), "validation_start_utc": utc(args.validation_start),
        "lead_trigger_cents": TRIGGER_CENTS, "follow_move_cents": FOLLOW_CENTS,
        "reference_age_limit_seconds": MAX_REFERENCE_AGE, "horizons_seconds": SECONDS,
        "event_count": len(events), "control_anchors": len(controls),
        "market_count": len(trades), "fill_rows": sum(len(frame) for frame in trades.values()),
    })
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
