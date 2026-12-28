"""Cache XTracker windows and Polymarket taker buys for the Burst-No replay."""

import argparse
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/polymarket/elon-posts-2026-03-23_2026-12-26"
TRACKER = "https://xtracker.polymarket.com/api/users/elonmusk"
GAMMA = "https://gamma-api.polymarket.com/events"
TRADES = "https://data-api.polymarket.com/v2/trades"
FIRST_DAY = "2026-03-23"
LAST_DAY = "2026-12-26"


def get_json(url, **params):
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=25)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as error:
            if error.response.status_code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)


def read_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def target_windows(trackings):
    result = {}
    for row in trackings:
        if not row.get("marketLink"):
            continue
        start, end = timestamp(row["startDate"]), timestamp(row["endDate"]) + 1
        day = datetime.fromtimestamp(end, timezone.utc).date().isoformat()
        duration_days = round((end - start) / 86400)
        if not FIRST_DAY <= day <= LAST_DAY or duration_days not in (2, 7):
            continue
        slug = urlparse(row["marketLink"]).path.rstrip("/").split("/")[-1]
        if slug in result:
            raise ValueError(f"Duplicate XTracker window for {slug}")
        result[slug] = {"slug": slug, "start": int(start), "end": int(end), "days": duration_days}
    return result


def get_market(window):
    slug = window["slug"]
    path = RAW / "gamma" / f"{slug}.json.gz"
    matches = read_json(path) if path.exists() else get_json(GAMMA, slug=slug)
    if not matches:
        try:
            matches = [get_json(f"{GAMMA}/slug/{slug}")]
        except requests.exceptions.HTTPError as error:
            if error.response.status_code != 404:
                raise
    if matches and (not path.exists() or not read_json(path)):
        save_json(path, matches)
    event = next((row for row in matches if row["slug"] == slug and row.get("markets")), None)
    if event is None or not all(market["closed"] for market in event["markets"]):
        return None
    return dict(window, id=int(event["id"]))


def get_trades(event):
    path = RAW / "trades" / f"{event['id']}.json.gz"
    if path.exists():
        return len(read_json(path)["rows"])
    params = {"event_id": event["id"], "limit": 1000, "side": "BUY", "taker_only": "true"}
    earliest = event["end"] - 3 * 3600 - 300
    rows = []
    pages = 0
    last_timestamp = float("inf")
    seen_cursors = set()
    while True:
        reply = get_json(TRADES, **params)
        pages += 1
        page = reply["data"]
        for row in page:
            at = int(row["timestamp"])
            if at > last_timestamp or row["event_slug"] != event["slug"] or row["side"] != "BUY":
                raise ValueError(f"Unexpected trade feed order or filter for {event['slug']}")
            last_timestamp = at
            if earliest <= at < event["end"] and row["outcome"] == "No":
                rows.append([at, row["token_id"], row["price"], row["size"]])
        cursor = reply["pagination"].get("next_cursor")
        if not cursor or last_timestamp < earliest:
            break
        if cursor in seen_cursors:
            raise ValueError(f"Repeated trade cursor for {event['slug']}")
        seen_cursors.add(cursor)
        params["cursor"] = cursor
    save_json(path, {"rows": rows, "pages": pages, "oldest_seen": last_timestamp if last_timestamp != float("inf") else None})
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    posts = RAW / "xtracker-post-times.json.gz"
    trackings = RAW / "xtracker-trackings.json.gz"
    if not posts.exists():
        reply = get_json(TRACKER + "/posts", startDate="2025-11-19T00:00:00Z", endDate="2026-12-27T23:59:59Z")
        save_json(posts, [[row["createdAt"], row["importedAt"]] for row in reply["data"]])
    if not trackings.exists():
        save_json(trackings, get_json(TRACKER + "/trackings")["data"])
    windows = target_windows(read_json(trackings))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        events = [event for event in pool.map(get_market, windows.values()) if event is not None]
        events.sort(key=lambda event: (event["end"], event["slug"]))
        save_json(RAW / "events.json.gz", events)
        print(f"{len(windows)} windows, {len(events)} settled events, {len(read_json(posts))} posts", flush=True)
        futures = {pool.submit(get_trades, event): event for event in events}
        row_count = 0
        failed = []
        for index, task in enumerate(as_completed(futures), start=1):
            try:
                row_count += task.result()
            except Exception as error:
                failed.append(futures[task]["slug"])
                print(f"{failed[-1]}: {error}", flush=True)
            if index % 25 == 0 or index == len(events):
                print(f"Trades: {index}/{len(events)} events, {row_count} retained No buys", flush=True)
        if failed:
            raise SystemExit(f"{len(failed)} events need a download retry")


if __name__ == "__main__":
    main()
