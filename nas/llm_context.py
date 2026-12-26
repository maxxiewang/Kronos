"""Binance spot and perpetual features ending at the market opening boundary."""

import numpy as np
import pandas as pd

from nas import llm_predict_fun as pf
from nas.feeds import BINANCE, BINANCE_FALLBACK, Feeds

SPOT_HOSTS = ("https://data-api.binance.vision", "https://api.binance.com")
SPOT_SOURCE = "Binance Spot BTCUSDT"
PERP_SOURCE = "Binance USD-M BTCUSDT"
HOURLY_COUNTS = {"15m": 16, "1h": 24, "4h": 12}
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


def candle_features(frame, count):
    rows = frame[["open", "high", "low", "close", "volume"]].tail(count).values.tolist()
    history, atr_ratio = indicators(frame)
    history["consecutive_higher_lows"] = rising_lows(rows)
    return rows, history, atr_ratio


def taker_buy_pct(frame, *, bars_per_15m):
    ratios = {}
    for name, quarters in (("15m", 1), ("1h", 4), ("4h", 16)):
        bars = frame.tail(quarters * bars_per_15m)
        ratios[name] = round(100*bars.buy.sum()/bars.volume.sum(), 2)
    return ratios


def build(frames, oi, funding, *, period):
    spot = period == pf.HOUR
    counts = HOURLY_COUNTS if spot else COUNTS
    result = {"source": SPOT_SOURCE if spot else PERP_SOURCE, "columns": "open high low close volume",
              "bars_oldest_first": {}, "indicator_offsets": list(OFFSETS),
              "indicators": {}, "environment": {}}
    for key, count in counts.items():
        frame = frames[key]
        rows, history, atr_ratio = candle_features(frame, count)
        result["bars_oldest_first"][key] = rows
        result["indicators"][key] = history
        if key in ("1h", "4h"):
            env = {}
            if not spot:
                prices = frame.close.tail(13)
                distance = prices.diff().abs().sum()
                env["er12"] = round(float(abs(prices.iloc[-1]-prices.iloc[0])/distance), 4) if distance else 0
            env["atr_ratio_percentile_30d"] = percentile(atr_ratio.tail(720 if key == "1h" else 180))
            result["environment"][key] = env
    hourly = frames["1h"]
    result["environment"]["volume_percentile_1h_30d"] = percentile(hourly.volume.tail(720))
    result["range_position_pct"] = {}
    for n in (4, 24):
        window = hourly.tail(n)
        lo, hi = window.low.min(), window.high.max()
        result["range_position_pct"][f"{n}h"] = round(100*(window.close.iloc[-1]-lo)/(hi-lo), 2) if hi > lo else 50
    day = hourly.tail(24)
    result["vwap_deviation_24h_pct"] = round(100*(day.close.iloc[-1]*day.volume.sum()/day.amount.sum()-1), 4)
    if spot:
        result["spot_taker_buy_pct"] = taker_buy_pct(frames["15m"], bars_per_15m=1)
        result["perp_source"] = PERP_SOURCE
        result["perp_taker_buy_pct"] = taker_buy_pct(frames["perp_15m"], bars_per_15m=1)
    else:
        result["taker_buy_pct"] = taker_buy_pct(frames["5m"], bars_per_15m=3)
    result.update(oi_change_pct=oi, last_settled_funding_pct=round(funding.iloc[-1]*100, 6))
    if not spot:
        result["funding_percentile_7d"] = percentile(funding)
    return result


class MarketFeeds(Feeds):
    spot_host = SPOT_HOSTS[0]

    def futures(self, path, **params):
        for host in dict.fromkeys((self.binance_host, BINANCE, BINANCE_FALLBACK)):
            try:
                rows = self.get(host + path, dict(symbol="BTCUSDT", **params))
            except (OSError, ValueError):
                continue
            self.binance_host = host
            return rows
        raise RuntimeError("Binance unavailable")

    def _closed_bars(self, rows, key, end, count):
        step = {"5m": 300, "15m": 900, "1h": 3600}[key]
        if end % step or any(int(r[0]) % (step*1000) or int(r[6]) != int(r[0])+step*1000-1 for r in rows):
            raise ValueError(f"misaligned {key} Binance bar")
        frame = self.closed_candles(rows, "BTC", key, end, count, step)
        frame["buy"] = [float(r[9]) for r in rows]
        values = frame[["open", "high", "low", "close", "volume", "amount", "buy"]]
        if (not np.isfinite(values.to_numpy()).all() or (values < 0).any().any()
                or (frame.low <= 0).any() or (frame.buy > frame.volume).any()
                or (frame.low > frame[["open", "close"]].min(axis=1)).any()
                or (frame.high < frame[["open", "close"]].max(axis=1)).any()):
            raise ValueError(f"invalid {key} Binance bar")
        return frame

    def bars(self, key, end, count):
        rows = self.futures("/fapi/v1/klines", interval=key, endTime=end*1000-1, limit=count)
        return self._closed_bars(rows, key, end, count)

    def spot_bars(self, key, end, count):
        params = dict(symbol="BTCUSDT", interval=key, endTime=end*1000-1, limit=count)
        # Both hosts serve spot. Never fall back to a perpetual candle for a missing spot bar.
        last_error = None
        for host in dict.fromkeys((self.spot_host, *SPOT_HOSTS)):
            try:
                rows = self.get(host + "/api/v3/klines", params)
                frame = self._closed_bars(rows, key, end, count)
            except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
                last_error = exc
                continue
            self.spot_host = host
            return frame
        raise RuntimeError(f"Binance spot {key} unavailable") from last_error

    def context(self, end, *, period=pf.PERIOD):
        """Default to the original perpetual format for archived replays."""
        if period not in pf.DURATIONS:
            raise ValueError("Unknown Predict.fun period")
        spot = period == pf.HOUR
        primary = self.spot_bars if spot else self.bars
        # Aggregate 4h backwards from the Predict.fun opening boundary.
        hourly = pd.concat([primary("1h", end-720*3600, 720), primary("1h", end, 720)])
        four = hourly.groupby(pd.RangeIndex(len(hourly)) // 4).agg(
            dict(open="first", high="max", low="min", close="last", volume="sum"))
        frames = {"15m": primary("15m", end, 200), "1h": hourly, "4h": four}
        if spot:
            # An exchange may still be finalizing the hour when the scheduler first polls.
            last = frames["15m"].tail(4)
            merged = [last.open.iloc[0], last.high.max(), last.low.min(), last.close.iloc[-1], last.volume.sum()]
            candle = hourly[["open", "high", "low", "close", "volume"]].iloc[-1]
            if not np.allclose(merged, candle, rtol=0, atol=1e-7):
                raise ValueError("inconsistent spot 15m and 1h candles")
            frames["perp_15m"] = self.bars("15m", end, 16)
        else:
            frames["5m"] = self.bars("5m", end, 200)
        rows = self.futures("/futures/data/openInterestHist", period="5m", endTime=end*1000, limit=55)
        history = {int(r["timestamp"]): float(r["sumOpenInterest"]) for r in rows}
        latest = max(t for t in history if t <= end*1000)
        if end*1000-latest > 300000:
            raise ValueError("stale OI")
        oi = {key: round(100*(history[latest]/history[latest-ms]-1), 4)
              for key, ms in (("15m", 900000), ("1h", 3600000), ("4h", 14400000))}
        since = (end - (8*3600 if spot else 7*86400))*1000
        rows = self.futures("/fapi/v1/fundingRate", startTime=since, endTime=end*1000)
        rates = {int(r["fundingTime"]): float(r["fundingRate"]) for r in rows
                 if since <= int(r["fundingTime"]) <= end*1000}
        if not rates:
            raise ValueError("missing funding history")
        funding = pd.Series(rates).sort_index()
        return dict(build(frames, oi, funding, period=period), oi_asof_ms=latest,
                    funding_asof_ms=max(rates), bars_end_utc=end)
