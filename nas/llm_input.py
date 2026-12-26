"""Shared production and offline Chat Completions input contract."""
from datetime import datetime, timezone
import math

from nas import llm_predict_fun as pf
from nas.llm_context import COUNTS, FIELDS, OFFSETS, SHARED_COUNTS, latest_cross, rising_lows
from nas.llm_response import MAX_REASON_CHARS
from nas.llm_store import encode

VERSIONS = {pf.HOUR: "btc-v4.4-1h", pf.PERIOD: "btc-v4.2"}
HOURLY_BACKGROUND_BARS = 12
OBJECTIVE = "你只判断本场 BTC 合约结束时相对于本场开盘的方向。"
INSTRUCTIONS = f"""
UP 表示涨或持平，DOWN 表示跌。先判断方向倾向 bias，再独立判断是否值得给出方向信号 decision。
bias 必须在 UP 与 DOWN 中二选一，放弃时也要记录方向倾向。
若有行情数据支持、与目标周期相符的方向优势，decision 可选 bias。即使优势较小或有局部反向信号，只要依据可靠也可出手，无需所有指标一致。
若缺乏可靠的方向依据、多空证据基本平衡，或判断主要依靠猜测，decision 选 SKIP。
结合目标周期判断支持与反对证据的相对重要性，区分局部回调和足以改变方向判断的反证。
由同一段价格变化派生的多个指标不能当作多份独立证据。说明短线信号为何与目标周期有关。
判断方向而非涨跌幅。缺少大跌证据不能推出上涨，缺少大涨证据也不能推出下跌。
低波动、低成交量或周期冲突不单独决定是否放弃。无持平概率依据时，不得给 UP 额外优势。
每场独立判断，不刻意追求出手率或命中率，不用自报置信度作为出手门槛。
Binance 永续只提供行情背景，不能当作官方开盘价。所有 K 线已收盘，按旧到新排列，
4h K 线从本场开盘向前划分。各周期 T 是本场开盘前最后一根已收盘 K 线，本场官方开盘价未提供，不得用历史开盘价或收盘价代替。
indicators 各数组按 indicator_offsets 顺序对齐各周期最后四根 K 线。histogram = MACD − signal。
均线上下位置只说明当前状态。只有对应的 *_cross_*_at_T 字段为 up/down 才能说最新一根上穿/下穿，none 表示未发生。
判断动量变化应对比相邻数值，区分 MACD 线方向和柱值变化。负柱向零收缩不等于动量继续走弱。
consecutive_higher_lows 为截至 T 连续低点抬高的次数，不能把总体回升说成持续抬高。
根据目标周期权衡短期动量和较长趋势，避免重复计算相关信号。
主动买入占比按成交量计算。OI 变化相对 oi_asof_ms 向前计算。资金费率为最近一次已结算值。
pct 为百分数，分位数和区间位置范围为 0 到 100，ER12 为最近12根的趋势效率，范围为 0 到 1。
只输出一个 JSON 对象，包含以下四个字段：
bias 为 UP 或 DOWN；decision 与 bias 相同或为 SKIP；confidence 为对 bias 的自报置信度（0 到 100 的整数或 null）；
reason 为不超过{MAX_REASON_CHARS}字的中文依据，指出主要证据与反证，解释为何足以出手或为何放弃。"""
HOURLY_SYSTEM = (OBJECTIVE + "以 Predict.fun 官方规则结算。比较本场 Binance 现货 BTC/USDT 1 小时 K 线的收盘价与开盘价。" + INSTRUCTIONS)
PREDICT_SYSTEM = (OBJECTIVE + "以 Predict.fun 官方规则结算。比较起止时刻 Atlas BTC/USDT 报价，"
                  "按 UTC 划分四小时场次。" + INSTRUCTIONS)


def check_values(record, keys, lower=-math.inf, upper=math.inf):
    for key in keys:
        value = record[key]
        if not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"invalid feature: {key}")


def validated_task(market, snapshot, duration):
    start, end = market["start"], market["end"]
    if start % 3600 or end-start != duration or snapshot["bars_end_utc"] != start:
        raise ValueError("market and bars misaligned")
    if not 0 <= start*1000-snapshot["oi_asof_ms"] <= 300000:
        raise ValueError("OI not aligned")
    if not 0 <= start*1000-snapshot["funding_asof_ms"] <= 8*3600000:
        raise ValueError("funding not aligned")
    if snapshot["indicator_offsets"] != list(OFFSETS):
        raise ValueError("invalid indicator order")
    counts = SHARED_COUNTS if market["strategy"] == pf.HOUR else COUNTS
    for key, count in counts.items():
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
    return task


def messages_for(market, snapshot):
    period = market["strategy"]
    if period not in pf.DURATIONS:
        raise ValueError("Unknown Predict.fun period")
    task = validated_task(market, snapshot, pf.DURATIONS[period])
    slug = pf.event_slug(market["start"], period)
    if (market["slug"] != "predict.fun:"+slug or market["event_slug"] != slug
            or market["resolution_source"] != pf.SOURCES[period] or not str(market["market_id"]).isdigit()):
        raise ValueError("Predict.fun task mismatch")
    task.update(slug=slug, platform="Predict.fun", market_id=market["market_id"])
    if period == pf.HOUR:
        # Limit the visible history without shortening indicator warm-up or changing 4H.
        snapshot = snapshot.copy()
        for field in ("bars_oldest_first", "indicators"):
            snapshot[field] = {key: snapshot[field][key] for key in SHARED_COUNTS}
        background = snapshot["bars_oldest_first"]["4h"][-HOURLY_BACKGROUND_BARS:]
        snapshot["bars_oldest_first"]["4h"] = background
        snapshot["indicators"]["4h"] = dict(snapshot["indicators"]["4h"],
                                             consecutive_higher_lows=rising_lows(background))
    system = HOURLY_SYSTEM if period == pf.HOUR else PREDICT_SYSTEM
    return [{"role": "system", "content": system},
            {"role": "user", "content": encode(dict(task=task, context=snapshot))}]
