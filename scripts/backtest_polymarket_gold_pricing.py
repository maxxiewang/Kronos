"""Compare minute XAU/USD, GCG27 and Gold Up/Down prices around gold shocks."""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import numpy as np
import pandas as pd

from scripts.backtest_metals_lead_lag import GOLD_SHOCK, OUT, block_ci, load_panel, spaced, write_frame
from scripts.download_metals_quotes import date_key, yahoo_minutes
from scripts.public_market_data import ROOT, fetch_json, save_bytes, utc


POLY_RAW = ROOT / "data/raw/polymarket/gold-pricing"
FUTURES_PROCESSED = ROOT / "data/processed/yahoo-finance/gold-futures-1m"
GAMMA = "https://gamma-api.polymarket.com/events/slug"
DATA = "https://data-api.polymarket.com/v2"
FUTURES_SYMBOL = "GCG27.CMX"
PERIODS = {"15m": 15, "1h": 60}
WINDOW = pd.Timedelta(minutes=1)


def futures_prices(start, end):
    bars = yahoo_minutes(FUTURES_SYMBOL, start, end)
    write_frame(FUTURES_PROCESSED / f"{FUTURES_SYMBOL}_{date_key(start, end)}.csv.gz", bars, index=True)
    return bars.close.where(bars.volume.gt(0) & bars.close.gt(0)).rename("futures")


def spot_futures(panel, futures, shocks):
    future_ret = futures.div(futures.shift(1, freq="min")).sub(1)
    records = []
    for lag in range(-5, 6):
        joined = panel[["gold_r", "day"]].assign(futures_r=future_ret.shift(-lag, freq="min")).dropna()
        records.append({"futures_lag_minutes": lag, "paired_minutes": len(joined),
                        "days": joined.day.nunique(), "correlation": joined.gold_r.corr(joined.futures_r)})
    triplet = panel[["gold_r", "day"]].assign(futures_before=future_ret.shift(1, freq="min"),
                                            futures_after=future_ret.shift(-1, freq="min")).dropna()
    standardized = triplet[["gold_r", "futures_before", "futures_after"]]
    standardized = (standardized - standardized.mean()) / standardized.std(ddof=0)
    increment = standardized.gold_r * (standardized.futures_before - standardized.futures_after)
    low, high = block_ci(increment, triplet.day)
    lead = {"paired_minutes": len(triplet), "days": triplet.day.nunique(),
            "futures_prior_minus_next_corr": increment.mean(), "ci_low": low, "ci_high": high}
    detail = []
    for stamp, row in shocks.iterrows():
        side = np.sign(row.gold_r)
        path = future_ret.reindex(pd.date_range(stamp - 3 * WINDOW, stamp + 3 * WINDOW, freq="min"))
        valid = path.notna().all()
        hits = path.index[(side * path).ge(GOLD_SHOCK)]
        offset = (hits[0] - stamp) / WINDOW if valid and len(hits) else np.nan
        detail.append({"shock_utc": stamp, "spot_bps": row.gold_r * 10_000,
                       "same_minute_futures_bps": path.loc[stamp] * 10_000,
                       "futures_path_complete": valid, "futures_first_same_direction_20bp_minute": offset})
    return pd.DataFrame(records), pd.DataFrame([lead]), pd.DataFrame(detail)


def cached_json(path, endpoint, params=None):
    if path.is_file():
        return json.loads(gzip.decompress(path.read_bytes()))
    payload = fetch_json(endpoint, params)
    save_bytes(path, gzip.compress(json.dumps(payload).encode()))
    return payload


def download_market(period, stamp):
    begin = int(stamp.timestamp())
    end = begin + PERIODS[period] * 60
    slug = f"xau-updown-{period}-{begin}"
    location = POLY_RAW / period / slug
    event = cached_json(location / "gamma.json.gz", f"{GAMMA}/{slug}")
    market, = event["markets"]
    if (market["slug"] != slug or pd.Timestamp(market["eventStartTime"]) != stamp
            or pd.Timestamp(market["endDate"]) != pd.Timestamp(end, unit="s", tz="UTC")
            or "data.chain.link/streams/xau-usd" not in market["resolutionSource"]):
        raise ValueError(f"Mismatched Gold Up/Down contract {slug}")
    tokens = dict(zip(json.loads(market["outcomes"]), json.loads(market["clobTokenIds"])))
    payload = cached_json(location / "minute_prices.json.gz", f"{DATA}/prices-history",
                          {"token_id": tokens["Up"], "start": begin, "end": end, "bucket_seconds": 60})
    if payload["pagination"].get("next_cursor"):
        raise ValueError(f"Unexpected price history pagination for {slug}")
    prices = {}
    for item in payload["data"]:
        t, p = int(item["timestamp"]), float(item["price"])
        if item["resolution_seconds"] != 60 or not begin <= t < end or t % 60:
            continue
        if not 0 <= p <= 1 or prices.setdefault(t, p) != p:
            raise ValueError(f"Invalid price history for {slug} {utc(t)}")
    result = pd.Series(prices, dtype=float)
    result.index = pd.to_datetime(result.index, unit="s", utc=True)
    return result.sort_index(), market["conditionId"]


def read_trades(period, stamp, condition):
    begin = int(stamp.timestamp())
    end = begin + PERIODS[period] * 60
    slug = f"xau-updown-{period}-{begin}"
    trades, cursor, seen = [], None, set()
    for page in range(100):
        params = {"condition": condition, "start": begin, "end": end, "limit": 1000, "taker_only": "true"}
        if cursor:
            params["cursor"] = cursor
        result = cached_json(POLY_RAW / period / slug / f"trades_{page}.json.gz", f"{DATA}/trades", params)
        for fill in result["data"]:
            stamp = int(fill["timestamp"])
            if begin <= stamp < end and fill["condition_id"].lower() == condition.lower():
                outcome, price = fill["outcome"], float(fill["price"])
                if outcome not in ("Up", "Down") or not 0 <= price <= 1:
                    raise ValueError(f"Unexpected fill for {slug} at {utc(stamp)}")
                trades.append((stamp, price if outcome == "Up" else 1 - price))
        cursor = result["pagination"].get("next_cursor")
        if not cursor:
            frame = pd.DataFrame(trades, columns=["timestamp", "up_price"])
            frame["timestamp"] = pd.to_datetime(frame.timestamp, unit="s", utc=True)
            return frame.sort_values("timestamp", kind="stable").set_index("timestamp").up_price
        if cursor in seen or not result["data"]:
            raise ValueError(f"Trade pagination stalled at {slug}")
        seen.add(cursor)
    raise ValueError(f"Trade pagination exceeded 100 pages at {slug}")


def market_key(stamp, period):
    return period, (stamp - WINDOW).floor(f"{PERIODS[period]}min")


def trade_response(fills, stamp, direction):
    if fills is None:
        return {"taker_fills_in_shock_minute": np.nan, "taker_fills_in_next_5m": np.nan}
    start = stamp - WINDOW
    reference = fills.loc[(fills.index < start) & (fills.index >= start - 2 * WINDOW)]
    shock = fills.loc[(fills.index >= start) & (fills.index < stamp)]
    after = fills.loc[(fills.index >= stamp) & (fills.index < stamp + 5 * WINDOW)]
    observed = pd.concat([shock, after]).groupby(level=0).median()
    ref_time = reference.index.max()
    price = reference.loc[reference.index == ref_time].median() if pd.notna(ref_time) else np.nan
    moves = (observed - price) * direction
    hits = moves.loc[moves.ge(0.05 - 1e-10)]
    return {
        "taker_fills_in_shock_minute": len(shock), "taker_fills_in_next_5m": len(after),
        "first_post_close_fill_s": (after.index[0] - stamp).total_seconds() if len(after) else np.nan,
        "pre_shock_fill_reference": price,
        "pre_shock_fill_reference_age_s": (start - ref_time).total_seconds() if pd.notna(ref_time) else np.nan,
        "first_reported_5c_fill_change_s": (hits.index[0] - stamp).total_seconds() if len(hits) else np.nan,
    }


def responses(panel, shocks, workers):
    jobs, contexts = {}, []
    quiet = panel.loc[panel.gold_r.abs().lt(GOLD_SHOCK / 4)]
    for stamp, row in shocks.iterrows():
        for period, minutes in PERIODS.items():
            key = market_key(stamp, period)
            offset = int((stamp - key[1]) / WINDOW)
            if not 2 <= offset <= minutes - 6:
                continue
            opening = panel.gold.get(key[1], np.nan)
            pre = panel.gold.get(stamp - WINDOW, np.nan)
            if not np.isfinite(opening) or not np.isfinite(pre):
                continue
            distance = pre / opening - 1
            jobs[key] = True
            candidates = quiet.loc[(quiet.index.hour == stamp.hour) & (quiet.index.minute == stamp.minute)]
            control_starts = candidates.index - offset * WINDOW
            control_refs = panel.gold.reindex(control_starts).to_numpy()
            control_pre = panel.gold.reindex(candidates.index - WINDOW).to_numpy()
            moneyness = pd.Series(control_pre / control_refs - 1, index=candidates.index)
            eligible = (moneyness - distance).abs().loc[moneyness.index < stamp.normalize()].dropna().nsmallest(4)
            controls = eligible.index[eligible.le(0.0015)]
            for control in controls:
                jobs.setdefault(market_key(control, period), False)
            contexts.append((stamp, period, key, offset, distance, np.sign(row.gold_r), controls))
    prices, trades, errors = {}, {}, []

    def load(key, with_trades):
        history, condition = download_market(*key)
        if not with_trades:
            return history, None, ""
        try:
            fills = read_trades(*key, condition)
        except (RuntimeError, ValueError, OSError) as error:
            return history, None, str(error)
        return history, fills, ""

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(load, key, with_trades): key for key, with_trades in jobs.items()}
        for count, task in enumerate(as_completed(pending), 1):
            key = pending[task]
            try:
                prices[key], trades[key], error = task.result()
            except (RuntimeError, ValueError, OSError) as error:
                errors.append((*key, "market_or_prices", str(error)))
            else:
                if error:
                    errors.append((*key, "trades", error))
            if count % 50 == 0 or count == len(pending):
                print(f"Polymarket markets {count}/{len(pending)} ({len(errors)} errors)", flush=True)

    detail = []
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    for stamp, period, key, offset, distance, direction, controls in contexts:
        history = prices.get(key, empty)
        fills = trades.get(key)
        ref = history.get(stamp - WINDOW, np.nan)
        related = [prices.get(market_key(control, period), empty) for control in controls]
        fill_stats = trade_response(fills, stamp, direction)
        for lag in (0, 1, 3, 5):
            mid = history.get(stamp + lag * WINDOW, np.nan)
            matched = []
            for control, path in zip(controls, related):
                ref_control = path.get(control - WINDOW, np.nan)
                p = path.get(control + lag * WINDOW, np.nan)
                if np.isfinite(p) and abs(ref_control - ref) <= 0.15:
                    matched.append((p - ref_control) * direction * 100)
            detail.append({
                "shock_utc": stamp, "period": period, "market_start_utc": key[1], "shock_direction": direction,
                "spot_shock_bps": panel.at[stamp, "gold_r"] * 10_000, "spot_moneyness_before_bps": distance * 10_000,
                "minutes_remaining": PERIODS[period] - offset, "lag_minutes": lag, "reference_price": ref,
                "history_price": mid, "signed_change_cents": (mid - ref) * direction * 100,
                "matched_controls": len(matched), "matched_control_change_cents": np.mean(matched) if matched else np.nan,
                **fill_stats,
            })
    audit = pd.DataFrame([{"period": key[0], "market_start_utc": key[1], "event_market": wanted,
                           "minute_points": len(prices.get(key, empty)),
                           "taker_fills": len(trades[key]) if trades.get(key) is not None else np.nan}
                          for key, wanted in sorted(jobs.items())])
    return pd.DataFrame(detail), audit, pd.DataFrame(errors, columns=["period", "start_utc", "endpoint", "error"])


def summarize_responses(detail):
    out = []
    if detail.empty:
        return pd.DataFrame(out, columns=["period", "lag_minutes", "eligible_shocks"])
    for (period, lag), data in detail.groupby(["period", "lag_minutes"]):
        # Baseline must leave room for an adjustment in either direction.
        used = data.loc[data.reference_price.between(0.1, 0.9)].dropna(subset=["signed_change_cents"])
        matched = used.dropna(subset=["matched_control_change_cents"])
        delta = matched.signed_change_cents - matched.matched_control_change_cents
        low, high = block_ci(delta, matched.shock_utc.dt.normalize())
        out.append({"period": period, "lag_minutes": lag, "candidate_shocks": len(data), "eligible_shocks": len(used),
                    "same_direction_move_5c_rate": used.signed_change_cents.ge(5 - 1e-8).mean(),
                    "median_signed_change_cents": used.signed_change_cents.median(), "matched_shocks": len(matched),
                    "mean_excess_over_controls_cents": delta.mean(), "excess_ci_low": low, "excess_ci_high": high})
    return pd.DataFrame(out)


def summarize_trades(detail):
    out = []
    if detail.empty:
        return pd.DataFrame(out, columns=["period", "shocks"])
    for period, data in detail.loc[detail.lag_minutes.eq(0)].groupby("period"):
        usable = data.loc[data.taker_fills_in_next_5m.notna()]
        after = usable.loc[usable.taker_fills_in_next_5m.gt(0)]
        reference = usable.loc[usable.pre_shock_fill_reference.between(0.1, 0.9)]
        move = reference.first_reported_5c_fill_change_s
        out.append({
            "period": period, "shocks": len(data), "with_trades_data": len(usable),
            "post_close_5m_with_trade": len(after), "median_first_post_close_fill_s": after.first_post_close_fill_s.median(),
            "fresh_10to90c_references": len(reference),
            "same_minute_5c_fill_changes": move.lt(0).sum(), "post_close_5c_fill_changes": move.ge(0).sum(),
            "without_observed_5c_fill_change": move.isna().sum(),
        })
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--validation-start", type=date.fromisoformat, required=True)
    parser.add_argument("--futures-start", type=date.fromisoformat, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--source", choices=("dukascopy", "forexsb-yahoo"), default="dukascopy")
    args = parser.parse_args()
    if not args.start <= args.futures_start < args.end or not args.start < args.validation_start < args.end:
        parser.error("Date ranges must be ordered")
    if args.workers < 1:
        parser.error("Use a positive worker count")
    key = date_key(args.start, args.end)
    dest = OUT / f"gold_pricing_{args.source}_1m_{key}"
    panel = load_panel(args.start, args.end, args.validation_start, args.source)
    shocks = panel.loc[spaced(panel.index[panel.gold_r.abs().ge(GOLD_SHOCK)])]
    futures = futures_prices(args.futures_start, args.end)
    correlations, lead, futures_events = spot_futures(panel, futures, shocks.loc[shocks.index >= futures.index[0]])
    write_frame(dest / "spot_futures_lag_correlations.csv", correlations)
    write_frame(dest / "spot_futures_lead_difference.csv", lead)
    write_frame(dest / "spot_futures_shock_events.csv", futures_events)
    print(f"Spot/futures results written to {dest.relative_to(ROOT)}", flush=True)
    detail, coverage, errors = responses(panel, shocks, args.workers)
    if not detail.empty and not futures_events.empty:
        detail = detail.merge(futures_events.drop(columns="spot_bps"), on="shock_utc", how="left", validate="many_to_one")
    write_frame(dest / "polymarket_gold_shock_events.csv", detail)
    write_frame(dest / "polymarket_gold_response.csv", summarize_responses(detail))
    write_frame(dest / "polymarket_gold_trades_response.csv", summarize_trades(detail))
    write_frame(dest / "polymarket_gold_market_coverage.csv", coverage)
    write_frame(dest / "polymarket_gold_errors.csv", errors)


if __name__ == "__main__":
    main()
