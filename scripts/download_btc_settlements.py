"""Fetch and audit BTC hourly and four-hour Gamma settlements for the local replay."""
import gzip
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from scripts.public_market_data import ROOT, fetch_json, save_bytes, save_csv, save_json, utc

TAG = "btc-1h-4h-local-20251015-20261218"
RAW = ROOT / "data/raw/polymarket" / TAG
INPUT = ROOT / "data/backtest/polymarket" / TAG
OUTPUT = ROOT / "outputs/polymarket" / TAG
GAMMA = "https://gamma-api.polymarket.com/events/keyset"
START = "2025-10-15T08:00:00Z"
END = "2026-12-18T12:00:00Z"


def epoch(value):
    return int(datetime.fromisoformat(value).timestamp())


def pages(hours):
    # Early hourly events have no event.startTime. Filter on endDate instead.
    params = dict(series_id={1: 10114, 4: 10331}[hours], closed="any", limit=100,
                  order="endDate", ascending="true", end_date_min=utc(epoch(START)+1), end_date_max=END)
    seen = set()
    while True:
        path = RAW / f"gamma-{hours}h-{len(seen):04d}.json.gz"
        if path.exists():
            page = json.loads(gzip.decompress(path.read_bytes()))
        else:
            page = fetch_json(GAMMA, params)
            save_bytes(path, gzip.compress(json.dumps(page).encode()))
        if len(seen) % 10 == 0:
            print(hours, "h page", len(seen)+1, flush=True)
        yield from page["events"]
        cursor = page.get("next_cursor")
        if not cursor:
            break
        if cursor in seen:
            raise ValueError("Repeated Gamma cursor")
        seen.add(cursor)
        params["after_cursor"] = cursor


def download(hours):
    markets = {}
    excluded = []
    for event in pages(hours):
        for m in event["markets"]:
            slug = m["slug"]
            prefix = f"btc-updown-{hours}h-"
            if not (slug.startswith(prefix) or (hours == 1 and slug.startswith("bitcoin-up-or-down-"))):
                excluded.append((slug, "other_market"))
                continue
            end = epoch(m["endDate"])
            opened = m.get("eventStartTime") or event.get("startTime")
            if not opened and not slug.startswith(prefix):
                excluded.append((slug, "missing_start"))
                continue
            start = epoch(opened) if opened else int(slug[len(prefix):])
            if start < epoch(START) or end > epoch(END) or start % 3600 or end-start != hours*3600:
                excluded.append((slug, "window"))
                continue
            if slug.startswith(prefix) and int(slug[len(prefix):]) != start:
                raise ValueError(f"Conflicting open time {slug}")
            payouts = dict(zip(json.loads(m["outcomes"]), map(float, json.loads(m.get("outcomePrices") or "[]"))))
            if not m["closed"] or set(payouts) != {"Up", "Down"} or sorted(payouts.values()) != [0., 1.]:
                excluded.append((slug, "unsettled"))
                continue
            row = (slug, utc(start), utc(end), max(payouts, key=payouts.get), "gamma", m["conditionId"])
            if markets.setdefault(slug, row) != row:
                raise ValueError(f"Conflicting result {slug}")
    counts = Counter(row[1] for row in markets.values())
    rows = []
    for row in sorted(markets.values(), key=lambda r: r[1]):
        if counts[row[1]] > 1:
            excluded.append((row[0], "duplicate_window"))
        else:
            rows.append(row)
    if not rows:
        raise ValueError(f"Missing {hours}h labels")
    save_csv(INPUT / f"markets-{hours}h.csv", ("market_slug", "window_start_utc", "window_end_utc",
             "winner", "label_source", "condition_id"), rows)
    save_csv(INPUT / f"excluded-{hours}h.csv", ("market_slug", "reason"), excluded)
    report = dict(included=len(rows), excluded=dict(Counter(r[1] for r in excluded)),
                  first=rows[0][1], last_end=rows[-1][2],
                  shifted=sum(epoch(row[1]) % (hours*3600) != 0 for row in rows))
    save_json(INPUT / f"coverage-{hours}h.json", report)
    print(hours, report, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, (4, 1)))
