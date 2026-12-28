"""Replay the Burst-No decision frequency and probability-edge thresholds."""

import csv
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from elon_model import Posts, bracket_range, probability_no
from typing import NamedTuple

import numpy as np

from download_elon_post_markets import RAW, ROOT, read_json, timestamp


OUTPUT = ROOT / "outputs/elon-posts-2026-03-23_2026-12-26"
REPORT = ROOT / "马斯克密集发帖模型 No｜策略设计与完整回测报告.md"
CUT = int(timestamp("2026-10-01T00:00:00Z"))
FILL_SECONDS = 300
MIN_CASH = 10.0
FREQUENCIES = (15, 5, 1)
EDGE_CENTS = (2, 3, 4, 5, 6, 8, 9, 10)
BASELINE = (15, 2)


class Bracket(NamedTuple):
    title: str
    low: int
    high: float
    rate: float
    token: str
    no_won: bool


def load_brackets(event):
    rows = read_json(RAW / "gamma" / f"{event['slug']}.json.gz")
    metadata = next(row for row in rows if int(row["id"]) == event["id"])
    brackets = []
    for market in metadata["markets"]:
        prices = json.loads(market["outcomePrices"])
        no_index = json.loads(market["outcomes"]).index("No")
        if float(prices[no_index]) not in (0.0, 1.0):
            raise ValueError(f"Unresolved bracket in {event['slug']}: {market['groupItemTitle']}")
        title = market["groupItemTitle"]
        low, high = bracket_range(title)
        rate = float((market.get("feeSchedule") or {}).get("rate", 0))
        token = json.loads(market["clobTokenIds"])[no_index]
        brackets.append(Bracket(title, low, high, rate, token, float(prices[no_index]) == 1))
    return brackets


def load_buys(event):
    by_token = defaultdict(list)
    for tick, token, price, quantity in read_json(RAW / "trades" / f"{event['id']}.json.gz")["rows"]:
        cash = price * quantity
        if cash >= MIN_CASH - 1e-7:
            by_token[token].append((tick, float(price), cash))
    for rows in by_token.values():
        rows.sort()
    return {token: ([row[0] for row in rows], rows) for token, rows in by_token.items()}


def event_candidates(event, posts):
    start, end = event["start"], event["end"]
    final = posts.event_count(start, end, visible=False)
    brackets = load_brackets(event)
    winners = [bracket for bracket in brackets if not bracket.no_won]
    if len(winners) != 1 or not winners[0].low <= final <= winners[0].high:
        raise ValueError(f"Official settlement and reconstructed count differ: {event['slug']}, count {final}")
    buys = load_buys(event)
    candidates = []
    for left_minutes in range(180, 4, -1):
        tick = end - 60 * left_minutes
        active = []
        for bracket in brackets:
            if bracket.token not in buys:
                continue
            times, rows = buys[bracket.token]
            # Reference buys precede the tick. A buy timestamped at the tick
            # is eligible for simulated execution, never as the reference price.
            latest = bisect_left(times, tick) - 1
            if latest < 0 or times[latest] < tick - FILL_SECONDS:
                continue
            price = rows[latest][1]
            if 0.8 - 1e-9 <= price < 0.98 - 1e-9:
                active.append((bracket, price, times, rows, latest))
        if not active:
            continue
        known = posts.event_count(start, tick)
        totals = [known + count for count in posts.increments(tick, end - tick)]
        best = None
        for bracket, price, times, rows, latest in active:
            if known > bracket.high:
                continue
            probability = probability_no(totals, bracket.low, bracket.high)
            if probability < 0.9:
                continue
            limit = min(0.9999, price + 0.01)
            cost = limit + bracket.rate * limit * (1 - limit)
            advantage = probability - cost
            if advantage < 0.02 - 1e-12 or (best is not None and advantage <= best["advantage"]):
                continue
            stop = bisect_right(times, min(tick + FILL_SECONDS, end - 1))
            flow = sum(row[2] for row in rows[latest + 1:stop] if row[1] < limit - 1e-12)
            best = {
                "slug": event["slug"], "days": event["days"], "end": end, "tick": tick,
                "left_minutes": left_minutes, "bracket": bracket.title, "known": known,
                "final": final, "price": price, "cost": cost, "model_no": probability,
                "advantage": advantage, "future_cash": flow, "won": bracket.no_won,
                "pnl": MIN_CASH / cost - MIN_CASH if bracket.no_won else -MIN_CASH,
            }
        if best is not None:
            candidates.append(best)
    return candidates


def replay(candidates, frequency, edge_cents, comparable_grid):
    available_at = -math.inf
    for row in candidates:
        remaining = row["left_minutes"]
        if remaining % frequency or (comparable_grid and remaining < 15):
            continue
        if row["tick"] < available_at or row["advantage"] < edge_cents / 100 - 1e-12:
            continue
        if row["future_cash"] >= MIN_CASH - 1e-7:
            return row
        # Keep one pending order for the entire five-minute confirmation window.
        available_at = row["tick"] + FILL_SECONDS
    return None


def week_key(tick):
    iso = datetime.fromtimestamp(tick, timezone.utc).isocalendar()
    return (iso.year, iso.week)


def split(event):
    if event["end"] < CUT:
        return "development"
    if event["start"] >= CUT:
        return "late"
    return "crossing"


def bootstrap_draws(events):
    weeks = sorted({week_key(event["end"]) for event in events})
    draws = np.random.default_rng(118).integers(len(weeks), size=(10000, len(weeks)))
    return {week: index for index, week in enumerate(weeks)}, draws


def stats(trades, events, bootstrap):
    weeks, draws = bootstrap
    totals = np.zeros((len(weeks), 2))
    for row in trades:
        index = weeks[week_key(row["end"])]
        totals[index] += (row["pnl"], MIN_CASH)
    sampled = totals[draws].sum(axis=1)
    simulated_roi = np.divide(sampled[:, 0], sampled[:, 1], where=sampled[:, 1] > 0, out=np.full(len(sampled), np.nan))
    pnl = sum(row["pnl"] for row in trades)
    wins = sum(row["won"] for row in trades)
    result = {
        "events": len(events), "trades": len(trades), "wins": wins, "losses": len(trades) - wins,
        "entry_rate": len(trades) / len(events), "pnl": pnl,
        "roi": pnl / (len(trades) * MIN_CASH) if trades else None,
        "weekly_roi_p05": float(np.nanquantile(simulated_roi, 0.05)) if trades else None,
        "weekly_roi_95": np.nanquantile(simulated_roi, [0.025, 0.975]).tolist() if trades else None,
        "roi_extra_cost_1c": sum(MIN_CASH / (row["cost"] + 0.01) - MIN_CASH if row["won"] else -MIN_CASH for row in trades) / (len(trades) * MIN_CASH) if trades else None,
    }
    return result, simulated_roi


def appendix_comparison(trades):
    local_time = timezone.utc
    report = {}
    for match in re.finditer(r"^\| (\d{2}/\d{2} \d{2}:\d{2}) \| ([\d-]+) \|.*\| ([+-][\d.]+) \|$", REPORT.read_text(), re.MULTILINE):
        report[(match[1], match[2])] = float(match[3])
    rebuilt = {}
    for row in trades:
        beijing = datetime.fromtimestamp(row["tick"] + 8 * 3600, local_time).strftime("%m/%d %H:%M")
        rebuilt[(beijing, row["bracket"])] = row["pnl"]
    return {
        "matched": len(report.keys() & rebuilt.keys()),
        "report_only": [[*key, report[key]] for key in sorted(report.keys() - rebuilt.keys())],
        "replay_only": [[*key, rebuilt[key]] for key in sorted(rebuilt.keys() - report.keys())],
    }


def main():
    events = read_json(RAW / "events.json.gz")
    posts = Posts(read_json(RAW / "xtracker-post-times.json.gz"))
    events_by_split = {name: [event for event in events if split(event) == name] for name in ("development", "late", "crossing")}
    groups = dict(events_by_split, all=events)
    for days in (2, 7):
        for name, rows in [*events_by_split.items(), ("all", events)]:
            groups[f"{days}d_{name}"] = [event for event in rows if event["days"] == days]
    bootstraps = {name: bootstrap_draws(rows) for name, rows in groups.items() if rows}
    opportunities = {event["slug"]: event_candidates(event, posts) for event in events}
    print(f"Validated {len(events)} markets against settlement; splits {dict(Counter(map(split, events)))}", flush=True)
    experiments = []
    baseline_samples = {}
    baseline_trades = []
    for comparable in (True, False):
        for frequency in FREQUENCIES:
            if not comparable and frequency == 15:
                continue
            for edge in EDGE_CENTS:
                trades = [trade for event in events if (trade := replay(opportunities[event["slug"]], frequency, edge, comparable)) is not None]
                counts = {}
                for name, group in groups.items():
                    if not group:
                        continue
                    slugs = {event["slug"] for event in group}
                    taken = [row for row in trades if row["slug"] in slugs]
                    counts[name], samples = stats(taken, group, bootstraps[name])
                    if (frequency, edge) == BASELINE:
                        baseline_samples[name] = samples
                        if name == "all":
                            baseline_trades = trades
                    paired = samples - baseline_samples[name]
                    counts[name]["weekly_delta_roi_95"] = np.nanquantile(paired, [0.025, 0.975]).tolist() if np.isfinite(paired).any() else None
                experiments.append({"frequency": frequency, "edge_cents": edge, "common_last_15": comparable, "stats": counts, "trades": trades})

    comparison = appendix_comparison(baseline_trades)
    print(f"Baseline vs. report: {comparison}", flush=True)
    eligible = [case for case in experiments if case["common_last_15"] and case["stats"]["development"]["trades"] >= 20]
    ranked = sorted(eligible, key=lambda item: item["stats"]["development"]["weekly_roi_p05"], reverse=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    payload = {"event_counts_by_days": dict(Counter(event["days"] for event in events)), "appendix_comparison": comparison,
               "development_ranking": [[case["frequency"], case["edge_cents"]] for case in ranked], "experiments": experiments}
    (OUTPUT / "frequency-edge-replay.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (OUTPUT / "frequency-edge-summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["interval_minutes", "edge_cents", "common_last_15", "split", "events", "trades", "wins", "losses", "entry_rate", "pnl", "roi", "roi_extra_cost_1c", "weekly_roi_p05", "weekly_roi_95_low", "weekly_roi_95_high", "weekly_delta_roi_95_low", "weekly_delta_roi_95_high"])
        for case in experiments:
            for name, result in case["stats"].items():
                values = [result[key] for key in ("events", "trades", "wins", "losses", "entry_rate", "pnl", "roi", "roi_extra_cost_1c", "weekly_roi_p05")]
                writer.writerow([case["frequency"], case["edge_cents"], case["common_last_15"], name, *values, *(result["weekly_roi_95"] or (None, None)), *(result["weekly_delta_roi_95"] or (None, None))])
    print(OUTPUT / "frequency-edge-summary.csv", flush=True)


if __name__ == "__main__":
    main()
