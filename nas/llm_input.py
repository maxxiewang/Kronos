"""Shared production and offline Chat Completions input contract."""
from datetime import datetime, timezone
import math

from nas.llm_context import COUNTS, FIELDS, OFFSETS, latest_cross, rising_lows
from nas.llm_store import encode

VERSION = "btc-v3"
SYSTEM = """你只判断本场 BTC 合约结束时相对于本场开盘的方向。以 Polymarket 官方规则结算。
UP 表示涨或持平，DOWN 表示跌。证据不足、方向冲突或缺少关键数据时可选 SKIP。
Binance 永续只提供行情背景，不能当作官方开盘价。所有 K 线已收盘，按旧到新排列，
4h K 线从本场开盘向前划分。各周期 T 是本场开盘前最后一根已收盘 K 线，其开盘价属于上一根，不能用作本场开盘价。
indicators 各数组按 indicator_offsets 顺序对齐各周期最后四根 K 线。histogram = MACD − signal。
均线上下位置只说明当前状态。只有对应的 *_cross_*_at_T 字段为 up/down 才能说最新一根上穿/下穿，none 表示未发生。
判断动量变化应对比相邻数值，区分 MACD 线方向和柱值变化。负柱向零收缩不等于动量继续走弱。
consecutive_higher_lows 为截至 T 连续低点抬高的次数，不能把总体回升说成持续抬高。
根据目标周期权衡短期动量和较长趋势，避免重复计算相关信号。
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
    if snapshot["indicator_offsets"] != list(OFFSETS):
        raise ValueError("invalid indicator order")
    for key, count in COUNTS.items():
        rows = snapshot["bars_oldest_first"][key]
        if len(rows) != count or any(len(row) != 5 for row in rows):
            raise ValueError(f"unexpected OHLCV shape: {key}")
        history = snapshot["indicators"][key]
        for field in FIELDS:
            series = history[field]
            if len(series) != len(OFFSETS) or not all(math.isfinite(x) for x in series):
                raise ValueError(f"invalid {key} {field} history")
        for fast, slow in (("ema20", "ema50"), ("macd", "signal")):
            if history[f"{fast}_cross_{slow}_at_T"] != latest_cross(history[fast], history[slow]):
                raise ValueError(f"inconsistent {key} {fast} crossover")
        if history["consecutive_higher_lows"] != rising_lows(rows):
            raise ValueError(f"inconsistent {key} higher lows")
        for line, signal, hist in zip(history["macd"], history["signal"], history["histogram"]):
            if abs(line - signal - hist) > 0.00002:
                raise ValueError(f"inconsistent {key} histogram")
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
