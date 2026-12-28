"""Replay ETH-to-BNB 15m events on archived two-second CLOB snapshots."""
import argparse

import numpy as np
import pandas as pd

from scripts.backtest_polymarket_eth_bnb_seconds import (
    FOLLOW_CENTS, MATCH, TRIGGER_CENTS, export, minute_cohort, rate_table, timing_table,
)
from scripts.download_polymarket_eth_bnb_books import ARCHIVE
from scripts.download_polymarket_lead_lag import PROCESSED, RAW, date_range, day
from scripts.public_market_data import ROOT, save_json, utc


HORIZONS = (2, 5, 10, 15, 30, 60, 120, 180)
SNAPSHOT_MS = 2000
MAX_AGE_MS = 10_000
MAX_SPREAD = 10
ELIGIBLE = "eligible_after_eth_book_trigger"


def asof(prices, anchor):
    i = prices.index.searchsorted(anchor) - 1
    if i < 0 or anchor - prices.index[i] > MAX_AGE_MS:
        return np.nan, np.nan
    return float(prices.iloc[i]), (anchor - prices.index[i]) / 1000


def quote_series(books):
    quotes = {}
    for (slug, outcome), group in books.groupby(["market_slug", "outcome"], sort=False):
        table = group.drop_duplicates("recv_ms", keep="last").set_index("recv_ms").sort_index()
        bid, ask = table["bid"].mul(100).round(6), table["ask"].mul(100).round(6)
        spread = (ask - bid).round(6)
        usable = (spread.between(0, MAX_SPREAD) & bid.between(0, 100) & ask.between(0, 100)
                  & table["bid_size"].gt(0) & table["ask_size"].gt(0))
        quotes[slug, outcome] = pd.DataFrame({
            "mid": ((bid + ask) / 2).round(6), "bid": bid, "ask": ask,
        }).where(usable, axis=0)
    return quotes


def market_quotes(quotes, asset, start, outcome):
    slug = f"{asset.lower()}-updown-15m-{start}"
    return quotes.get((slug, outcome), pd.DataFrame(index=pd.Index([], dtype=int), columns=["mid", "bid", "ask"],
                                                  dtype=float))


def first_cross(prices, start, end, reference, cents, sign):
    sample = prices.loc[start:end]
    hits = (sample - reference).round(6).mul(sign).ge(cents)
    return int(hits.index[hits][0]) if hits.any() else None


def minute_reference(prices, minute_start, market_start):
    price, _ = asof(prices, minute_start)
    if np.isnan(price) and minute_start == market_start:
        opening = prices.loc[minute_start:minute_start + SNAPSHOT_MS + 500].dropna()
        if not opening.empty:
            return float(opening.iloc[0]), int(opening.index[0])
    return price, minute_start


def quote_response(reference_prices, forward_prices, anchor, sign, delay_ms=0):
    reference, age = asof(reference_prices, anchor)
    end = anchor + HORIZONS[-1] * 1000
    start = anchor + delay_ms
    future = forward_prices.loc[start:end].dropna()
    hit = first_cross(forward_prices, start, end, reference, FOLLOW_CENTS, sign)
    end_price, _ = asof(forward_prices, end + 1)
    return {
        "reference_cents": reference, "reference_age_seconds": age,
        "first_print_seconds": (int(future.index[0]) - anchor) / 1000 if not future.empty else None,
        "follow_seconds": (hit - anchor) / 1000 if hit is not None else None, "follow_recv_ms": hit,
        "favorable_end_change_180s_cents": round((end_price - reference) * sign, 6),
    }


def order_within_minute(eth, bnb, down, anchor, market_start):
    minute_start = anchor - 60_000
    eth_ref, eth_start = minute_reference(eth, minute_start, market_start)
    bnb_ref, bnb_start = minute_reference(bnb, minute_start, market_start)
    eth_hit = first_cross(eth, eth_start, anchor, eth_ref, TRIGGER_CENTS, -1)
    if eth_hit is None:
        return {"status": "no_fresh_eth_reference" if np.isnan(eth_ref) else "eth_threshold_not_reproduced"}
    info = {"eth_trigger_recv_ms": eth_hit, "eth_trigger_utc": pd.Timestamp(eth_hit, unit="ms", tz="UTC").isoformat(),
            "seconds_before_chart_timestamp": (anchor - eth_hit) / 1000}
    if np.isnan(bnb_ref):
        return info | {"status": "no_fresh_bnb_minute_reference"}
    # A two-second archive cannot reliably order two moves within one polling interval.
    bnb_hit = first_cross(bnb, bnb_start, eth_hit + SNAPSHOT_MS, bnb_ref, FOLLOW_CENTS, -1)
    if bnb_hit is not None:
        offset = (bnb_hit - eth_hit) / 1000
        return info | {"status": "bnb_earlier" if offset < -2 else "within_two_seconds",
                       "bnb_first_minute_drop_offset_seconds": offset}
    response = quote_response(bnb, bnb, eth_hit, -1, delay_ms=SNAPSHOT_MS + 1)
    at_trigger = response["reference_cents"]
    if np.isnan(at_trigger):
        status = "no_fresh_bnb_trigger_reference"
    elif not 5 <= at_trigger <= 95 or abs(round(at_trigger - bnb_ref, 6)) >= FOLLOW_CENTS:
        status = "bnb_already_moved_or_at_price_boundary"
    else:
        status = ELIGIBLE
    crossing = quote_response(down["ask"], down["bid"], eth_hit, 1, delay_ms=SNAPSHOT_MS + 1)
    return info | response | {
        "status": status,
        "down_ask_reference_cents": crossing["reference_cents"],
        "down_gross_follow_seconds": crossing["follow_seconds"],
    }


def replay(events, controls, quotes):
    confirmed, executable, ordered, delayed = [], [], [], []
    for kind, pool in (("event", events), ("control", controls)):
        for row in pool.to_dict("records"):
            start = int(row["window_start_utc"].timestamp())
            minute_end = int(row["available_at_utc"].timestamp() * 1000)
            anchor = minute_end - 60_000
            bnb = market_quotes(quotes, "BNB", start, "Up")["mid"]
            down = market_quotes(quotes, "BNB", start, "Down")
            record = {"kind": kind, "sample": row["sample"], "window_start_utc": utc(start),
                      "chart_timestamp_utc": utc(anchor / 1000), "modeled_minute_end_utc": utc(minute_end / 1000),
                      **{name: row[name] for name in MATCH}}
            if kind == "event":
                record["original_follow_minute"] = row["first_follow_minute"]
                eth = market_quotes(quotes, "ETH", start, "Up")["mid"]
                ordered.append(record | order_within_minute(eth, bnb, down, anchor, start * 1000))
            confirmed.append(record | quote_response(bnb, bnb, anchor, -1))
            executable.append(record | quote_response(down["ask"], down["bid"], anchor, 1))
            delayed.append(record | quote_response(bnb, bnb, minute_end, -1))
    return pd.DataFrame(confirmed), pd.DataFrame(executable), pd.DataFrame(ordered), pd.DataFrame(delayed)


def alignment_audit(prices, quotes):
    eligible_slugs = {slug for slug, side in quotes if side == "Up"}
    selected = prices[prices["market_slug"].isin(eligible_slugs)]
    rows = []
    for asset, group in selected.groupby("asset"):
        for offset in (-60, -30, -5, -2, 0, 2, 5, 30, 60):
            errors = []
            for row in group.itertuples(index=False):
                stamp = int((row.timestamp_utc.timestamp() + offset) * 1000)
                price, _ = asof(quotes[row.market_slug, "Up"]["mid"], stamp)
                errors.append(abs(price - row.up_price * 100))
            errors = pd.Series(errors).dropna()
            rows.append({"asset": asset, "seconds_from_chart_timestamp": offset,
                         "pairs": len(errors), "mae_cents": errors.mean(), "median_abs_error_cents": errors.median()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=day)
    parser.add_argument("--end", required=True, type=day)
    parser.add_argument("--validation-start", required=True, type=day)
    args = parser.parse_args()
    if not args.start < args.validation_start < args.end:
        parser.error("Use ordered start, validation and end dates")
    key = date_range(args.start, args.end)
    src = PROCESSED / f"data-api-v2-60s_{key}"
    archive = RAW / "knight-quant-2s" / f"eth-bnb-15m_{key}"
    out = ROOT / "outputs/polymarket/crypto-lead-lag" / (
        f"eth-bnb-15m-books-2s_{key}_validation-{utc(args.validation_start)[:10]}"
    )
    prices = pd.read_csv(src / "up_prices_1m.csv.gz",
                         parse_dates=["window_start_utc", "timestamp_utc", "available_at_utc"])
    events, controls = minute_cohort(prices, pd.Timestamp(args.validation_start, unit="s", tz="UTC"))
    dates = pd.concat([events, controls])["window_start_utc"].dt.strftime("%Y-%m-%d").unique()
    books = pd.concat([pd.read_csv(archive / f"crypto_top_of_book_{date}.csv.gz") for date in sorted(dates)])
    quotes = quote_series(books)
    confirmed, executable, ordered, delayed = replay(events, controls, quotes)
    counts = ordered.groupby(["sample", "status"]).size().rename("events").reset_index()
    pending = timing_table(ordered, HORIZONS, eligible_status=ELIGIBLE)
    for name, frame in (
        ("minute_confirmation_midpoint_detail.csv", confirmed),
        ("minute_confirmation_midpoint_summary.csv", rate_table(confirmed, HORIZONS)),
        ("minute_confirmation_down_quote_detail.csv", executable),
        ("minute_confirmation_down_quote_summary.csv", rate_table(executable, HORIZONS)),
        ("one_minute_delayed_midpoint_summary.csv", rate_table(delayed, HORIZONS)),
        ("chart_timestamp_alignment.csv", alignment_audit(prices, quotes)),
        ("quote_trigger_detail.csv", ordered),
        ("quote_trigger_status.csv", counts),
        ("quote_trigger_timing.csv", pending),
    ):
        export(out / name, frame.rename(columns={"first_print_seconds": "first_quote_update_seconds",
                                                 "events_with_trade_by_horizon": "events_with_quote_by_horizon"}))
    save_json(out / "manifest.json", {
        "archive": ARCHIVE, "timestamp": "recv_ms", "archive_snapshot_interval_ms": SNAPSHOT_MS,
        "chart_signal_clock": "timestamp_utc, one minute before the original conservative available_at_utc",
        "max_reference_age_ms": MAX_AGE_MS, "max_spread_cents": MAX_SPREAD,
        "horizons_seconds": HORIZONS, "cohort_events": len(events), "control_anchors": len(controls),
        "archive_rows": len(books), "quote_series": len(quotes),
    })
    print(out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
