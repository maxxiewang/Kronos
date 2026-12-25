"""Replay the BTC opening input pipeline, UTC 2026-08-15 through 2026-08-21.
Only public data downloads are allowed. Model calls are intercepted in memory.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
import requests

from nas.llm_context import MarketFeeds
from nas.llm_input import OBJECTIVE, INSTRUCTIONS, validated_task
from nas.llm_store import encode, open_store
from nas.llm_worker import reserve, collect, submit

VERSION = "btc-v4.1"

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/binance/um"
OUT = ROOT / "outputs/llm" / f"binance_polymarket_BTC_1h_4h_20260815_20260821_{VERSION}"
BEGIN = int(pd.Timestamp("2026-08-15", tz="UTC").timestamp())
END = BEGIN + 7*86400


def archive(name):
    path = RAW / (name + ".zip")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get("https://data.binance.vision/data/futures/um/"+name+".zip", timeout=30)
        response.raise_for_status()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(response.content)
        with ZipFile(tmp) as z:
            if z.testzip():
                raise ValueError(name)
        tmp.replace(path)
    return pd.read_csv(path)


class Replay(MarketFeeds):
    def __init__(self):
        self.candles_by_interval = {}
        for interval, months in (("1h", ("06", "07", "08")), ("15m", ("08",)), ("5m", ("08",))):
            frames = [archive(f"monthly/klines/BTCUSDT/{interval}/BTCUSDT-{interval}-2026-{m}") for m in months]
            self.candles_by_interval[interval] = pd.concat(frames).sort_values("close_time")
        metrics = pd.concat([archive(f"daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-08-{day}")
                             for day in range(14, 22)])
        self.oi = pd.DataFrame(dict(timestamp=pd.to_datetime(metrics.create_time, utc=True).astype("int64")//10**6,
                                    sumOpenInterest=metrics.sum_open_interest)).sort_values("timestamp")
        rates = archive("monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-08")
        self.rates = rates.rename(columns={"calc_time":"fundingTime", "last_funding_rate":"fundingRate"})
        self.markets, self.labels = {}, {}
        sources = {}
        for path in sorted((ROOT/"data/raw/polymarket/crypto-4h").glob("*/BTC/markets.json.gz")):
            with gzip.open(path) as file:
                sources.update({row[0]: row[8] for row in json.load(file)})
        for key in ("1h", "4h"):
            path = ROOT/f"data/backtest/polymarket/btc-{key}/baseline/markets.csv"
            for row in pd.read_csv(path).itertuples():
                start = int(pd.Timestamp(row.window_start_utc).timestamp())
                if not BEGIN <= start < END:
                    continue
                period = "BTC-"+key.upper()
                if (period, start) in self.markets or row.winner not in ("Up", "Down"):
                    raise ValueError(row.market_slug)
                self.markets[period, start] = dict(slug=row.market_slug, strategy=period,
                    start=start, end=int(pd.Timestamp(row.window_end_utc).timestamp()),
                    resolution_source=sources.get(row.market_slug))
                self.labels[row.market_slug] = row.winner

    def futures(self, path, **params):
        end = params["endTime"]
        if path.endswith("/klines"):
            bars = self.candles_by_interval[params["interval"]]
            return bars[bars.close_time <= end].tail(params["limit"]).values.tolist()
        if path.endswith("/openInterestHist"):
            return self.oi[self.oi.timestamp <= end].tail(params["limit"]).to_dict("records")
        if path.endswith("/fundingRate"):
            return self.rates[self.rates.fundingTime.between(params["startTime"], end)].to_dict("records")
        raise ValueError(path)

    def current_market(self, period, now):
        return self.markets.get((period, now))

    def result(self, market):
        return self.labels[market["slug"]], market["end"]


def gateway(url, *, json, **kwargs):
    if url != "https://offline.invalid/v1/chat/completions" or json["model"] != "offline":
        raise ValueError("unexpected gateway")
    response = requests.Response()
    response.status_code = 200
    content = '{"bias":"DOWN","decision":"SKIP","confidence":null,"reason":"offline schema check"}'
    response._content = encode({"choices": [{"message": {"content": content}}]}).encode()
    return response


def replay(db, feeds):
    with patch.dict("os.environ", LLM_BASE_URL="https://offline.invalid/v1", LLM_API_KEY="offline", LLM_MODELS="offline"), \
            patch("nas.llm_worker.requests.post", side_effect=gateway) as post:
        # Reproduce the archived v4.1 dataset without sending its venue
        # or labels through the Predict.fun scheduler and settlement path.
        system = OBJECTIVE + "以 Polymarket 官方规则结算。" + INSTRUCTIONS
        with ThreadPoolExecutor(2) as pool:
            for now in range(BEGIN, END, 3600):
                snapshot = feeds.context(now)
                batch = []
                for period, duration in (("BTC-1H",3600), ("BTC-4H",14400)):
                    market = feeds.current_market(period,now)
                    if not market:
                        continue
                    task = validated_task(market,snapshot,duration)
                    messages = [dict(role="system",content=system),
                                dict(role="user",content=encode(dict(task=task,context=snapshot)))]
                    if reserve(db,market,messages,["offline"],VERSION):
                        batch.append((market,messages))
                with patch("nas.llm_worker.time.time", return_value=now+5):
                    collect(db,submit(pool,batch,["offline"]),wait=True)
        with db:
            db.executemany("UPDATE markets SET winner=? WHERE slug=?",
                           [(winner.upper(),slug) for slug,winner in feeds.labels.items()])
        if post.call_count != len(feeds.markets):
            raise ValueError("unexpected model request count")
    records = []
    contexts = {}
    for row in db.execute("SELECT * FROM markets JOIN predictions USING(slug) ORDER BY start,period"):
        messages = json.loads(row["prompt"])
        payload = json.loads(messages[1]["content"])
        context = payload["context"]
        start = row["start"]
        if (row["status"] != "ok" or row["decision"] != "SKIP" or row["bias"] != "DOWN" or row["winner"] != feeds.labels[row["slug"]].upper()
                or context != contexts.setdefault(start, context)
                or set(payload["task"]) != {"start","end","slug","strategy","resolution_source","horizon_hours"}
                or context["funding_asof_ms"] > start*1000 or context["oi_asof_ms"] > start*1000):
            raise ValueError(row["slug"])
        bars = context["bars_oldest_first"]
        if len({series[-1][3] for series in bars.values()}) != 1:
            raise ValueError("inconsistent close across intervals")
        if start == BEGIN:
            (OUT/f'{row["period"]}_request.json').write_text(json.dumps(
                {"model":"offline", "messages":messages}, ensure_ascii=False, indent=2))
        records.append(dict(slug=row["slug"], period=row["period"], start_utc=payload["task"]["start"],
                            bars=sum(map(len, bars.values())), bytes_utf8=len(row["prompt"].encode()),
                            oi_asof_ms=context["oi_asof_ms"], funding_asof_ms=context["funding_asof_ms"],
                            mock_status=row["status"], mock_bias=row["bias"], mock_decision=row["decision"], official_winner=row["winner"]))
    counts = {k:sum(r["period"] == k for r in records) for k in ("BTC-1H","BTC-4H")}
    if counts != {"BTC-1H":168,"BTC-4H":42}:
        raise ValueError(counts)
    with (OUT/"audit.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    summary = dict(version=VERSION, mock_gateway=True, paid_requests=0, valid=counts,
                   shared_snapshots=len(contexts), max_bytes=max(r["bytes_utf8"] for r in records))
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        db = open_store(Path(tmp)/"offline.sqlite3")
        try:
            replay(db, Replay())
        finally:
            db.close()
