"""Record public crypto market WebSocket frames and local receipt times."""
import argparse
import asyncio
import gzip
import json
import signal
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from uuid import uuid4

from scripts.download_polymarket_lead_lag import PERIODS, RAW, SERIES, market_record
from scripts.public_market_data import fetch_json


WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
GAMMA_SLUG = "https://gamma-api.polymarket.com/events/slug/"


class Capture:
    def __init__(self):
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = RAW / "market-ws" / f"{started}_{uuid4().hex[:8]}"
        self.hour = None
        self.stream = None
        self.counts = Counter()
        self.pending = []
        self.last_flush = time.monotonic()

    def write(self, kind, connection_id, payload, received_ns=None):
        stamp = time.time_ns() if received_ns is None else received_ns
        hour = datetime.fromtimestamp(stamp // 1_000_000_000, timezone.utc).strftime("%Y%m%dT%H0000Z")
        if hour != self.hour:
            self.close()
            self.path.mkdir(parents=True, exist_ok=True)
            self.stream = (self.path / f"{hour}.jsonl.gz").open("ab")
            self.hour = hour
        record = {"kind": kind, "connection_id": connection_id, "received_unix_ns": stamp, "payload": payload}
        self.pending.append(json.dumps(record, separators=(",", ":")) + "\n")
        self.counts[kind] += 1
        if len(self.pending) >= 256 or time.monotonic() - self.last_flush >= 1:
            self.flush()

    def flush(self):
        if self.pending:
            self.stream.write(gzip.compress("".join(self.pending).encode(), compresslevel=3))
            self.stream.flush()
            self.pending.clear()
        self.last_flush = time.monotonic()

    def close(self):
        if self.stream is not None:
            self.flush()
            self.stream.close()
            self.stream = None


def fetch_market(key):
    asset, period, stamp = key
    slug = f"{asset.lower()}-updown-{period}-{stamp}"
    event = fetch_json(GAMMA_SLUG + slug)
    market, = [market for market in event["markets"] if market["slug"] == slug]
    return market_record(market, asset, period, stamp)


def active_keys(selections, now):
    keys = set()
    for asset, period in selections:
        duration = PERIODS[period]
        start = now // duration * duration
        keys.add((asset, period, start))
        if start + duration - now <= 60:
            keys.add((asset, period, start + duration))
        if now - start < 10:
            keys.add((asset, period, start - duration))
    return keys


async def update_subscriptions(socket, capture, connection_id, selections, cache):
    subscribed = set()
    initialized = False
    while True:
        keys = active_keys(selections, int(time.time()))
        missing = sorted(keys - cache.keys())
        results = await asyncio.gather(*(asyncio.to_thread(fetch_market, key) for key in missing),
                                       return_exceptions=True)
        for key, result in zip(missing, results):
            if isinstance(result, Exception):
                capture.write("market_lookup_error", connection_id, {"market": key, "error": str(result)})
            else:
                cache[key] = result
        markets = [cache[key] for key in sorted(keys & cache.keys())]
        desired = {market[side] for market in markets for side in ("up_token_id", "down_token_id")}
        additions = sorted(desired - subscribed)
        if additions:
            request = {"custom_feature_enabled": True, "assets_ids": additions}
            request.update({"operation": "subscribe"} if initialized else {"type": "market"})
            capture.write("subscribe", connection_id, {"request": request, "markets": markets})
            await socket.send(json.dumps(request))
            initialized = True
        removals = sorted(subscribed - desired)
        if removals:
            request = {"operation": "unsubscribe", "assets_ids": removals}
            capture.write("unsubscribe", connection_id, request)
            await socket.send(json.dumps(request))
        subscribed = desired
        for key in list(cache.keys() - keys):
            del cache[key]
        await asyncio.sleep(5)


async def heartbeats(socket):
    while True:
        await asyncio.sleep(10)
        await socket.send("PING")


async def read_frames(socket, capture, connection_id):
    while True:
        raw = await socket.recv()
        received = time.time_ns()
        if raw == "PONG":
            capture.write("pong", connection_id, None, received)
            continue
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeError):
            capture.write("non_json_frame", connection_id, str(raw), received)
            continue
        capture.write("frame", connection_id, payload, received)
        for event in payload if isinstance(payload, list) else [payload]:
            if isinstance(event, dict) and "event_type" in event:
                capture.counts[event["event_type"]] += 1


async def collect(capture, selections, seconds):
    from websockets.asyncio.client import connect
    from websockets.exceptions import WebSocketException

    cache = {}
    try:
        async with asyncio.timeout(seconds):
            while True:
                connection_id = uuid4().hex
                try:
                    async with connect(WS, open_timeout=10, close_timeout=3, max_size=4_194_304) as socket:
                        capture.write("connected", connection_id, WS)
                        try:
                            async with asyncio.TaskGroup() as tasks:
                                tasks.create_task(update_subscriptions(socket, capture, connection_id, selections, cache))
                                tasks.create_task(heartbeats(socket))
                                tasks.create_task(read_frames(socket, capture, connection_id))
                        finally:
                            capture.write("connection_end", connection_id, None)
                except (WebSocketException, OSError, TimeoutError, ExceptionGroup) as error:
                    details = error.exceptions if isinstance(error, ExceptionGroup) else (error,)
                    capture.write("disconnect", connection_id, [str(item) for item in details])
                    print(f"WebSocket disconnected: {details}", flush=True)
                    await asyncio.sleep(3)
    except TimeoutError:
        pass


async def run(capture, selections, seconds):
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(collect(capture, selections, seconds))
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await task
    except asyncio.CancelledError:
        pass
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", nargs="+", choices=SERIES, default=list(SERIES))
    parser.add_argument("--periods", nargs="+", choices=PERIODS, default=list(PERIODS))
    parser.add_argument("--seconds", type=int, help="Stop after this many seconds")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds < 1:
        parser.error("--seconds must be positive")
    capture = Capture()
    selections = list(product(dict.fromkeys(args.assets), dict.fromkeys(args.periods)))
    print(capture.path, flush=True)
    try:
        asyncio.run(run(capture, selections, args.seconds))
    except KeyboardInterrupt:
        pass
    finally:
        capture.close()
    print(json.dumps(capture.counts, sort_keys=True), flush=True)
    if not capture.counts["frame"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
