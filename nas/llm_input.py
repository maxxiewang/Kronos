"""Shared production and offline Chat Completions input contract."""
from datetime import datetime, timezone
import math

from nas.llm_context import COUNTS
from nas.llm_store import encode

VERSION = "btc-v2"
SYSTEM = """你只判断本场 BTC 合约结束时相对于本场开盘的方向。以 Polymarket 官方规则结算。
UP 表示涨或持平，DOWN 表示跌。证据不足、方向冲突或缺少关键数据时可选 SKIP。
Binance 永续只提供行情背景，不能当作官方开盘价。所有 K 线已收盘，按旧到新排列，
4h K 线从本场开盘向前划分。根据目标周期权衡短期动量和较长趋势，避免重复计算相关信号。
主动买入占比按成交量计算。OI 变化相对 oi_asof_ms 向前计算。资金费率为最近一次已结算值。
pct 为百分数，分位数和区间位置范围为 0 到 100，ER12 为最近12根的趋势效率，范围为 0 到 1。
只输出一个 JSON 对象，decision 为 UP、DOWN 或 SKIP，confidence 为 0 到 100 的整数或 null，
reason 为不超过 160 字的简短中文依据。"""


def check_values(record, keys, lower=-math.inf, upper=math.inf):
    for key in keys:
        value = record[key]
        if not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"invalid feature: {key}")


def messages_for(market, snapshot):
    start, end = market["start"], market["end"]
    duration = {"BTC-1H": 3600, "BTC-4H": 14400}[market["strategy"]]
    if start % 3600 or end-start != duration or snapshot["bars_end_utc"] != start:
        raise ValueError("market and bars misaligned")
    if not 0 <= start*1000-snapshot["oi_asof_ms"] <= 300000:
        raise ValueError("OI not aligned")
    if not 0 <= start*1000-snapshot["funding_asof_ms"] <= 8*3600000:
        raise ValueError("funding not aligned")
    for key, count in COUNTS.items():
        rows = snapshot["bars_oldest_first"][key]
        if len(rows) != count or any(len(row) != 5 for row in rows):
            raise ValueError(f"unexpected OHLCV shape: {key}")
        check_values(snapshot["latest"][key], ("ema20", "ema50", "rsi14", "macd", "signal", "atr14", "relative_volume"))
    windows = ("15m", "1h", "4h")
    check_values(snapshot["taker_buy_pct"], windows, 0, 100)
    check_values(snapshot["oi_change_pct"], windows, -100)
    check_values(snapshot, ("last_settled_funding_pct", "vwap_deviation_24h_pct"))
    check_values(snapshot, ("funding_percentile_7d",), 0, 100)
    check_values(snapshot["range_position_pct"], ("4h", "24h"), 0, 100)
    env = snapshot["environment"]
    check_values(env, ("volume_percentile_1h_30d",), 0, 100)
    for key in ("1h", "4h"):
        check_values(env[key], ("er12",), 0, 1)
        check_values(env[key], ("atr_ratio_percentile_30d",), 0, 100)
    task = {k: market[k] for k in ("slug", "strategy", "resolution_source")}
    for key in ("start", "end"):
        task[key] = datetime.fromtimestamp(market[key], timezone.utc).isoformat()
    task["horizon_hours"] = duration // 3600
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": encode(dict(task=task, context=snapshot))}]
