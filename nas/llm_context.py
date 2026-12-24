"""BTC perpetual features. Every series ends at the requested market opening boundary."""
import logging
import math

import numpy as np
import pandas as pd

from nas.feeds import BINANCE, BINANCE_FALLBACK, GAMMA, Feeds

COUNTS = {"5m": 12, "15m": 16, "1h": 24, "4h": 18}


def percentile(series):
    return round(100 * series.rank(pct=True).iloc[-1], 2)


OFFSETS = ("T-3", "T-2", "T-1", "T")
FIELDS = ("ema20", "ema50", "rsi14", "macd", "signal", "histogram", "atr14", "relative_volume")


def latest_cross(fast, slow):
    prev, now = fast[-2]-slow[-2], fast[-1]-slow[-1]
    if prev <= 0 < now:
        return "up"
    if prev >= 0 > now:
        return "down"
    return "none"


def rising_lows(rows):
    """Count consecutive increases ending at the last candle, within visible OHLCV."""
    count = 0
    for i in range(len(rows)-1, 0, -1):
        if rows[i][2] <= rows[i-1][2]:
            break
        count += 1
    return count


def indicators(frame):
    c, h, low = frame.close, frame.high, frame.low
    delta = c.diff()
    ema = lambda x, n: x.ewm(span=n, adjust=False).mean()
    smooth = lambda x: x.ewm(alpha=1/14, adjust=False).mean()
    macd = ema(c, 12) - ema(c, 26)
    atr = smooth(pd.concat([h, c.shift()], axis=1).max(axis=1)
                 - pd.concat([low, c.shift()], axis=1).min(axis=1))
    signal = ema(macd, 9)
    scale = smooth(delta.abs())
    rsi = (100 * smooth(delta.clip(lower=0)) / scale).mask(scale == 0, 50)
    # Calculate on the full warm-up history, then retain the last four closed bars.
    values = dict(ema20=ema(c, 20), ema50=ema(c, 50), rsi14=rsi,
                  macd=macd, signal=signal, histogram=macd-signal, atr14=atr,
                  relative_volume=frame.volume / frame.volume.shift(1).rolling(20).mean())
    history = {k: v.tail(len(OFFSETS)).round(5).tolist() for k, v in values.items()}
    history["ema20_cross_ema50_at_T"] = latest_cross(history["ema20"], history["ema50"])
    history["macd_cross_signal_at_T"] = latest_cross(history["macd"], history["signal"])
    return history, atr / c


def build(frames, oi, funding):
    result = {"source": "Binance USD-M BTCUSDT", "columns": "open high low close volume",
              "bars_oldest_first": {}, "indicator_offsets": list(OFFSETS),
              "indicators": {}, "environment": {}}
    for key, count in COUNTS.items():
        frame = frames[key]
        result["bars_oldest_first"][key] = frame[["open", "high", "low", "close", "volume"]].tail(count).values.tolist()
        history, atr_ratio = indicators(frame)
        history["consecutive_higher_lows"] = rising_lows(result["bars_oldest_first"][key])
        result["indicators"][key] = history
        if key in ("1h", "4h"):
            prices = frame.close.tail(13)
            distance = prices.diff().abs().sum()
            result["environment"][key] = dict(
                er12=round(float(abs(prices.iloc[-1]-prices.iloc[0])/distance), 4) if distance else 0,
                atr_ratio_percentile_30d=percentile(atr_ratio.tail(720 if key == "1h" else 180)))
    hourly = frames["1h"]
    result["environment"]["volume_percentile_1h_30d"] = percentile(hourly.volume.tail(720))
    result["range_position_pct"] = {}
    for n in (4, 24):
        window = hourly.tail(n)
        lo, hi = window.low.min(), window.high.max()
        result["range_position_pct"][f"{n}h"] = round(100*(window.close.iloc[-1]-lo)/(hi-lo), 2) if hi > lo else 50
    day = hourly.tail(24)
    result["vwap_deviation_24h_pct"] = round(100*(day.close.iloc[-1]*day.volume.sum()/day.amount.sum()-1), 4)
    result["taker_buy_pct"] = {}
    for name, n in (("15m", 3), ("1h", 12), ("4h", 48)):
        bars = frames["5m"].tail(n)
        result["taker_buy_pct"][name] = round(100*bars.buy.sum()/bars.volume.sum(), 2)
    result.update(oi_change_pct=oi, last_settled_funding_pct=round(funding.iloc[-1]*100, 6),
                  funding_percentile_7d=percentile(funding))
    return result


def event_details(event):
    details = {}
    metadata = event.get("eventMetadata") or {}
    if isinstance(metadata, dict):
        for key in ("priceToBeat", "finalPrice"):
            try:
                price = float(metadata.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(price) and price > 0:
                details[key] = price
    if event.get("description"):
        details["rules"] = event["description"]
    return details


class MarketFeeds(Feeds):
    @staticmethod
    def parse_book(raw):
        return dict(Feeds.parse_book(raw), condition=raw.get("market"), asset_id=raw.get("asset_id"),
                    book_hash=raw.get("hash"))

    def market_data(self, raw, strategy_key, event=None):
        market = super().market_data(raw, strategy_key, event)
        market.update(event_details(event or raw))
        schedule = raw.get("feeSchedule") or {}
        rate = schedule.get("rate") if isinstance(schedule, dict) else None
        if raw.get("feesEnabled") is False:
            market["taker_rate"] = 0
        elif type(rate) in (int, float) and 0 <= rate <= 1 and schedule.get("exponent") == 1:
            market["taker_rate"] = rate
        if raw.get("description"):
            market["rules"] = raw["description"]
        return market

    def result(self, market):
        answer = super().result(market)
        if answer:
            # Only enrich the audit record. A metadata outage must not veto a payout.
            slug = market.get("event_slug") or market["slug"]
            try:
                event = self.get(f"{GAMMA}/events/slug/{slug}")
                if event["slug"] == slug and any(
                    m.get("conditionId") == market["condition"] and m["slug"] == market["slug"]
                    for m in event["markets"]
                ):
                    for key, value in event_details(event).items():
                        market.setdefault(key, value)
            except Exception as exc:
                logging.warning("event details %s: %s", slug, type(exc).__name__)
        return answer

    def futures(self, path, **params):
        for host in dict.fromkeys((self.binance_host, BINANCE, BINANCE_FALLBACK)):
            try:
                rows = self.get(host + path, dict(symbol="BTCUSDT", **params))
            except (OSError, ValueError):
                continue
            self.binance_host = host
            return rows
        raise RuntimeError("Binance unavailable")

    def bars(self, key, end, count):
        step = {"5m": 300, "15m": 900, "1h": 3600}[key]
        rows = self.futures("/fapi/v1/klines", interval=key, endTime=end*1000-1, limit=count)
        frame = self.closed_candles(rows, "BTC", key, end, count, step)
        frame["buy"] = [float(r[9]) for r in rows]
        values = frame[["open", "high", "low", "close", "volume", "amount", "buy"]]
        if (not np.isfinite(values.to_numpy()).all() or (values < 0).any().any()
                or (frame.low <= 0).any() or (frame.buy > frame.volume).any()
                or (frame.low > frame[["open", "close"]].min(axis=1)).any()
                or (frame.high < frame[["open", "close"]].max(axis=1)).any()):
            raise ValueError(f"invalid {key} Binance bar")
        return frame

    def context(self, end):
        # Aggregate 4h backwards from this actual opening, including shifted ET sessions.
        hourly = pd.concat([self.bars("1h", end-720*3600, 720), self.bars("1h", end, 720)])
        four = hourly.groupby(pd.RangeIndex(len(hourly)) // 4).agg(
            dict(open="first", high="max", low="min", close="last", volume="sum"))
        frames = {"5m": self.bars("5m", end, 200), "15m": self.bars("15m", end, 200),
                  "1h": hourly, "4h": four}
        rows = self.futures("/futures/data/openInterestHist", period="5m", endTime=end*1000, limit=55)
        history = {int(r["timestamp"]): float(r["sumOpenInterest"]) for r in rows}
        latest = max(t for t in history if t <= end*1000)
        if end*1000-latest > 300000:
            raise ValueError("stale OI")
        oi = {key: round(100*(history[latest]/history[latest-ms]-1), 4)
              for key, ms in (("15m", 900000), ("1h", 3600000), ("4h", 14400000))}
        rows = self.futures("/fapi/v1/fundingRate", startTime=(end-604800)*1000, endTime=end*1000)
        rates = {int(r["fundingTime"]): float(r["fundingRate"]) for r in rows
                 if (end-604800)*1000 <= int(r["fundingTime"]) <= end*1000}
        if not rates:
            raise ValueError("missing funding history")
        funding = pd.Series(rates).sort_index()
        return dict(build(frames, oi, funding), oi_asof_ms=latest,
                    funding_asof_ms=max(rates), bars_end_utc=end)
