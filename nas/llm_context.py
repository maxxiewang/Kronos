"""BTC perpetual features. Every series ends at the Polymarket opening boundary."""
import numpy as np
import pandas as pd

from nas.feeds import BINANCE, BINANCE_FALLBACK, Feeds

COUNTS = {"5m": 12, "15m": 16, "1h": 24, "4h": 18}


def percentile(series):
    return round(100 * series.rank(pct=True).iloc[-1], 2)


def indicators(frame):
    c, h, low = frame.close, frame.high, frame.low
    delta = c.diff()
    ema = lambda x, n: x.ewm(span=n, adjust=False).mean()
    smooth = lambda x: x.ewm(alpha=1/14, adjust=False).mean()
    macd = ema(c, 12) - ema(c, 26)
    atr = smooth(pd.concat([h, c.shift()], axis=1).max(axis=1)
                 - pd.concat([low, c.shift()], axis=1).min(axis=1))
    scale = smooth(delta.abs()).iloc[-1]
    values = dict(ema20=ema(c, 20).iloc[-1], ema50=ema(c, 50).iloc[-1],
                  rsi14=100 * smooth(delta.clip(lower=0)).iloc[-1] / scale if scale else 50,
                  macd=macd.iloc[-1], signal=ema(macd, 9).iloc[-1], atr14=atr.iloc[-1],
                  relative_volume=frame.volume.iloc[-1] / frame.volume.iloc[-21:-1].mean())
    return {k: round(float(v), 5) for k, v in values.items()}, atr / c


def build(frames, oi, funding):
    result = {"source": "Binance USD-M BTCUSDT", "columns": "open high low close volume",
              "bars_oldest_first": {}, "latest": {}, "environment": {}}
    for key, count in COUNTS.items():
        frame = frames[key]
        result["bars_oldest_first"][key] = frame[["open", "high", "low", "close", "volume"]].tail(count).values.tolist()
        result["latest"][key], atr_ratio = indicators(frame)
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


class MarketFeeds(Feeds):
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
