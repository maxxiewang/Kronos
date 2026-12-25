"""Replay the NAS BTC strategies with their saved gates and public settled markets."""
import argparse
import gzip
import json
from datetime import datetime, timezone

import pandas as pd

from nas.feeds import Feeds, epoch
from nas.inference import LOOKBACK, Models
from nas.strategies import STRATEGIES, entry_reason
from scripts.public_market_data import ROOT, fetch_json, save_bytes, save_json, utc


def cached(path, url, params):
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    data = fetch_json(url, params)
    save_bytes(path, gzip.compress(json.dumps(data).encode()))
    return data


GAMMA = "https://gamma-api.polymarket.com"
SERIES = {"BTC-1H":10114, "BTC-4H":10331}


class HistoricalMarkets:
    def market_data(self, raw, strategy_key, event=None):
        strategy=STRATEGIES[strategy_key]
        slug=raw["slug"]
        prefix=f"btc-updown-{strategy.interval}-"
        timestamp_slug=slug.startswith(prefix)
        legacy_hourly=strategy.hours==1 and slug.startswith("bitcoin-up-or-down-")
        if not timestamp_slug and not legacy_hourly:
            raise ValueError(f"Unexpected market {slug}")
        sides=dict(zip(json.loads(raw["outcomes"]),json.loads(raw["clobTokenIds"])))
        if set(sides)!={"Up","Down"}:
            raise ValueError(f"Unexpected outcome tokens: {slug}")
        reported_start=raw.get("eventStartTime") or (event or {}).get("startTime")
        if legacy_hourly and not reported_start:
            raise ValueError(f"{slug}: missing opening time")
        start=epoch(reported_start) if reported_start else int(slug.removeprefix(prefix))
        if timestamp_slug and int(slug.removeprefix(prefix))!=start:
            raise ValueError(f"{slug}: opening metadata conflicts with slug")
        if (event or {}).get("startTime") and epoch(event["startTime"])!=start:
            raise ValueError(f"{slug}: event and market opening times differ")
        end=epoch(raw["endDate"])
        if (event or {}).get("endDate") and epoch(event["endDate"])!=end:
            raise ValueError(f"{slug}: event and market ending times differ")
        if end-start!=strategy.hours*3600 or start%3600:
            raise ValueError(f"{slug} does not have an aligned {strategy.interval} window")
        event_slug = (event or {}).get("slug") or slug
        return dict(slug=slug,event_slug=event_slug,asset="BTC",strategy=strategy_key,start=start,end=end,condition=raw["conditionId"],
                    tokens=sides,resolution_source=raw.get("resolutionSource"),closed=bool(raw.get("closed")))


class BinanceCache(Feeds):
    """Keep the live client's pagination and candle checks when fetching history."""

    def __init__(self, raw):
        super().__init__()
        self.raw = raw

    def get(self, url, params=None):
        interval, count = params["interval"], params["limit"]
        end = (params["endTime"] + 1) // 1000
        path = self.raw / f"binance-usdm-btcusdt-{interval}-{end}-{count}.json.gz"
        if path.exists():
            return json.loads(gzip.decompress(path.read_bytes()))
        rows = super().get(url, params)
        step = int(pd.Timedelta(interval).total_seconds())
        self.closed_candles(rows, "BTC", interval, end, count, step)
        save_bytes(path, gzip.compress(json.dumps(rows).encode()))
        return rows


def settled_markets(raw, key, start, end):
    params = dict(series_id=SERIES[key], closed="true", limit=100, order="startTime",
                  ascending="true", start_time_min=utc(start), start_time_max=utc(end))
    feeds = HistoricalMarkets()
    windows = {}
    seen = set()
    while True:
        page = cached(raw / f"gamma-{key}-{len(seen)}.json.gz", GAMMA + "/events/keyset", params)
        for event in page["events"]:
            for market in event["markets"]:
                row = feeds.market_data(market, key, event)
                if row["start"] < start or row["end"] > end or not row["closed"]:
                    continue
                prices = dict(zip(json.loads(market["outcomes"]), map(float, json.loads(market["outcomePrices"]))))
                if sorted(prices.values()) != [0., 1.]:
                    continue
                row["winner"] = max(prices, key=prices.get)
                windows.setdefault(row["start"], {})[row["slug"]] = row
        cursor = page.get("next_cursor")
        if not cursor:
            break
        if cursor in seen:
            raise ValueError("Repeated Gamma cursor")
        seen.add(cursor)
        params["after_cursor"] = cursor
    # As in the historical replay, exclude all markets sharing a window.
    unique = [next(iter(group.values())) for _, group in sorted(windows.items()) if len(group) == 1]
    print(f"{key}: {len(unique)} settled markets, {len(windows)-len(unique)} duplicate windows", flush=True)
    return unique


class HistoricalFeeds:
    def __init__(self, raw, markets):
        self.bars = {}
        client = BinanceCache(raw)
        groups = {"1h": [], "4h": []}
        for m in markets:
            aligned = m["strategy"] == "BTC-4H" and m["start"] % 14400 == 0
            groups["4h" if aligned else "1h"].append(m["start"])
        for interval, starts in groups.items():
            if not starts:
                continue
            step = int(pd.Timedelta(interval).total_seconds())
            end = max(starts)
            count = (end - min(starts)) // step + LOOKBACK * (14400 // step)
            self.bars[interval] = client.candles("BTC", interval, end, count)

    def candles(self, asset, interval, end, count):
        frame = self.bars[interval]
        return frame.loc[frame.available_at_utc <= pd.Timestamp(end, unit="s", tz="UTC")].tail(count)


def summarize(decisions):
    summary = decisions.groupby("strategy").agg(markets=("slug", "size"), entries=("entry", "sum"), hits=("hit", "sum"))
    summary.loc["both"] = summary.sum()
    summary["hit_pct"] = 100 * summary.hits / summary.entries
    return summary


def write_results(out, decisions):
    decisions.to_csv(out / "decisions.csv", index=False)
    summary = summarize(decisions)
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())
    # Keep any 4H contract spanning the old report cutoff out of both comparisons.
    cutoff = "2026-12-18T12:00:00Z"
    spans = pd.Series("crossing", index=decisions.index)
    spans[decisions.end <= cutoff] = "original_period"
    spans[decisions.start >= cutoff] = "after_cutoff"
    parts = {name: summarize(group) for name, group in decisions.groupby(spans)}
    pd.concat(parts, names=["period", "strategy"]).to_csv(out / "periods.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", required=True, help="Last permitted settlement, ISO 8601 UTC")
    args = parser.parse_args()
    gates = {k: v["gate"] for k, v in json.loads((ROOT / "nas/seed.json").read_text())["strategies"].items()}
    start = max(epoch(g["start"]) for g in gates.values())
    if pd.Timestamp(args.end).tzinfo is None:
        parser.error("Use a timestamp with an explicit UTC offset")
    end = epoch(args.end)
    if not start < end <= min(epoch(g["end"]) for g in gates.values()) or end > datetime.now(timezone.utc).timestamp():
        parser.error("End must be in the saved calibration period and in the past")
    tag = "btc-1h-4h-nas-" + "-".join(utc(t).replace("-", "").replace(":", "") for t in (start, end))
    raw = ROOT / "data/raw/polymarket" / tag
    out = ROOT / "outputs/polymarket" / tag
    markets = [m for key in STRATEGIES for m in settled_markets(raw, key, start, end)]
    if {m["strategy"] for m in markets} != set(STRATEGIES):
        raise ValueError("Missing settled markets for one or both strategies")
    feeds = HistoricalFeeds(raw, markets)
    models = Models(ROOT / "downloads/pretrained")
    save_json(out / "gates.json", gates)
    records = []
    temporary = out / "forecasts.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        for i, market in enumerate(markets, 1):
            key = market["strategy"]
            signal = models.opening(feeds, {k: market[k] for k in ("strategy", "asset", "start", "end")})
            reason = entry_reason(signal, gates[key])
            record = dict(strategy=key, slug=market["slug"], start=utc(market["start"]), end=utc(market["end"]),
                          winner=market["winner"], reason=reason, entry=reason == "passed",
                          hit=reason == "passed" and signal["direction"] == market["winner"], **signal)
            print(json.dumps(record, allow_nan=False), file=stream)
            records.append({k: v for k, v in record.items() if k not in ("paths", "models")})
            if i == 1 or i % 25 == 0:
                print(f"{i}/{len(markets)} {key} {record['start']}", flush=True)
    temporary.replace(out / "forecasts.jsonl")
    write_results(out, pd.DataFrame(records))


if __name__ == "__main__":
    main()
