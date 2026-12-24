"""Replay KiT-L on the archived 853 BTC entries, without reselecting markets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

import setup_kit
from public_market_data import ROOT, save_bytes, save_json
from spot_predictors import KiTL, future_times

SPAN = "20251015-20261218"
ENTRIES = ROOT / f"outputs/polymarket/btc-1h-4h-sessions-{SPAN}/entries.csv"
BARS = ROOT / "data/binance_btcusdt_perp_1h.csv"
SEED, LENGTH, PATHS = 20261218, 240, 30
FIELDS = ["market_slug", "period", "decision_time_utc", "window_end_utc", "actual", "direction", "hit"]


def inputs():
    rows = pd.read_csv(ENTRIES, parse_dates=FIELDS[2:4])
    if not rows.entry.all() or not rows.market_slug.is_unique or not rows.hit.equals(rows.direction == rows.actual):
        raise ValueError("Inconsistent archived entries")
    for h, n, hits in [(1, 623, 350), (4, 230, 138)]:
        subset = rows[rows.period == f"{h}H"]
        if len(subset) != n or subset.hit.sum() != hits:
            raise ValueError("Archive differs from the 488/853 baseline")
        markets = pd.read_csv(ROOT / f"data/backtest/polymarket/btc-{h}h/baseline/markets.csv",
                              usecols=["market_slug", "window_start_utc", "window_end_utc", "winner"],
                              parse_dates=["window_start_utc", "window_end_utc"])
        official = markets.set_index("market_slug").loc[subset.market_slug]
        if not (np.array_equal(subset.actual, official.winner)
                and np.array_equal(subset.decision_time_utc, official.window_start_utc)
                and np.array_equal(subset.window_end_utc, official.window_end_utc)
                and (subset.window_end_utc - subset.decision_time_utc).eq(pd.Timedelta(hours=h)).all()):
            raise ValueError("Market settlement mismatch")
    if len(rows) != 853 or rows.decision_time_utc.nunique() != 832:
        raise ValueError("Expected 853 contracts at 832 opening times")
    bars = pd.read_csv(BARS, parse_dates=["timestamps", "available_at_utc"])
    dt = pd.Timedelta(hours=1)
    if not ((bars.timestamps + dt).equals(bars.available_at_utc)
            and bars.available_at_utc.diff().dropna().eq(dt).all()):
        raise ValueError("Invalid Binance UTC availability")
    bars.index = bars.available_at_utc.dt.tz_convert(None).rename("datetime")
    bars = bars[["open", "high", "low", "close", "volume", "amount"]]
    rows = rows[FIELDS].copy()
    rows["anchor"] = rows.decision_time_utc.dt.tz_convert(None)
    if bars.index.get_indexer(rows.anchor).min() < LENGTH - 1 or not np.isfinite(bars.values).all():
        raise ValueError("Incomplete input windows")
    return rows.sort_values("anchor"), bars


@torch.inference_mode()
def predict(kit, history, seed, steps, chunk=10):
    from kit_v1.infer import denormalize_paths, flow_sample, paths_to_ohlcv, prepare_inference_window

    data = kit.cfg.data
    horizon = data.window_for("1h")[1]
    future = future_times(history, "1h", horizon)
    days = pd.date_range(history.index[0].normalize() - pd.Timedelta(days=1),
                         future[-1].normalize() + pd.Timedelta(days=1), freq="D")
    win = prepare_inference_window(
        history.reset_index(), "crypto", "1h", Lc=LENGTH, Lh=horizon,
        stats=kit.stats, soft_clip_c=data.soft_clip_c, half_life_days=data.vol_ema_half_life_days,
        inst_id=kit.inst["vocab_index"], sector_id=kit.inst["sector"],
        trading_days=days.to_numpy("datetime64[D]"))
    if len(history) != LENGTH or win["n_pad"] or not win["future_timestamps"].equals(future):
        raise ValueError("Wrong context length or forecast times")
    samples = flow_sample(kit.model, win["x_ctx"], win["cond"], Lh=horizon, n_paths=PATHS,
                          steps=steps, generator=torch.Generator().manual_seed(seed), chunk_size=chunk)
    feats = denormalize_paths(samples, "crypto", "1h", kit.stats, c=data.soft_clip_c)[0]
    pred = paths_to_ohlcv(feats, win["prev_close"], win["prev_ema"], win["half_life_bars"])
    return np.column_stack([pred["open"][:, 0], pred["close"][:, :4]])


def vote(paths, h):
    if paths.shape != (PATHS, 5) or not np.isfinite(paths).all() or (paths <= 0).any():
        raise ValueError("Invalid KiT path prices")
    changes = paths[:, h] - paths[:, 0]
    up, down = int((changes > 0).sum()), int((changes < 0).sum())
    direction = "Up" if up > down or (up == down and changes.mean() >= 0) else "Down"
    return direction, up, down


def order(rows):
    # A fixed permutation gives an interim sample spread over the whole period.
    times = rows.anchor.drop_duplicates().to_list()
    seeds = np.random.SeedSequence(SEED).generate_state(len(times))
    return [(times[i], int(seeds[i])) for i in np.random.default_rng(SEED).permutation(len(times))]


def score_group(group, item):
    paths = np.asarray(item["paths"])
    result = []
    for r in group.itertuples():
        direction, up, down = vote(paths, int(r.period[0]))
        result.append(dict(market_slug=r.market_slug, period=r.period, opened_utc=r.decision_time_utc,
                           end_utc=r.window_end_utc, actual=r.actual, kronos=r.direction,
                           kronos_hit=r.hit, kit=direction, kit_hit=direction == r.actual,
                           up_votes=up, down_votes=down, seed=item["seed"],
                           after_cutoff=r.anchor >= pd.Timestamp("2026-01-01")))
    return result


def publish(out, results, state, durations, current=None):
    paired = pd.DataFrame(results)
    seconds = float(np.median(durations)) if durations else None
    progress = dict(state=state, pid=os.getpid(), updated_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                    current=current, paired=len(results), total=853, anchors=len(durations), planned=832,
                    median_seconds=seconds, remaining_hours=(832-len(durations))*seconds/3600 if seconds else None)
    title = "已完成" if state == "complete" else f"未完成 · {len(results)}/853 场"
    lines = [f"# KiT 与 Kronos 同场方向对照 · {title}", "",
             "固定原策略的 623 场 1H 和 230 场 4H，Kronos 全部命中 488/853（57.21%）。"
             "下表仅统计双方都已有预测的场次。", "",
             "| 范围 | 周期 | 场数 | Kronos 命中 | KiT 命中 | KiT 多命中 | 命中率差（百分点） |",
             "|---|---|---:|---:|---:|---:|---:|"]
    if results:
        if paired.market_slug.duplicated().any():
            raise ValueError("Duplicate contract")
        paired = paired.sort_values(["opened_utc", "period"])
        groups = []
        for label, frame in [("全部", paired), ("2026 年", paired[paired.after_cutoff])]:
            for period in ["1H", "4H", "合计"]:
                g = frame if period == "合计" else frame[frame.period == period]
                n = len(g)
                if not n:
                    continue
                a, b = int(g.kronos_hit.sum()), int(g.kit_hit.sum())
                groups.append(dict(scope=label, period=period, n=n, kronos_hits=a, kit_hits=b,
                                   kronos_pct=100*a/n, kit_pct=100*b/n, delta_pp=100*(b-a)/n,
                                   only_kit=int((g.kit_hit & ~g.kronos_hit).sum()),
                                   only_kronos=int((g.kronos_hit & ~g.kit_hit).sum())))
                lines.append(f"| {label} | {period} | {n} | {a}（{a/n:.2%}） | {b}（{b/n:.2%}） | "
                             f"{b-a:+d} | {100*(b-a)/n:+.2f} |")
        if state == "complete":
            if len(paired) != 853 or paired.kronos_hit.sum() != 488 or paired.after_cutoff.sum() != 695:
                raise ValueError("Incomplete final comparison")
            wins = int(paired.kit_hit.sum())
            verdict = "更高" if wins > 488 else "更低" if wins < 488 else "相同"
            lines.insert(1, f"\n**KiT 命中 {wins}/853（{wins/853:.2%}），相对 Kronos 的命中率{verdict}，差值为 {100*(wins-488)/853:+.2f} 个百分点。**")
        save_bytes(out / "paired.csv", paired.to_csv(index=False).encode())
        save_bytes(out / "summary.csv", pd.DataFrame(groups).to_csv(index=False).encode())
    lines.extend(["", "按 Polymarket 归档结算。两周期均用 Binance BTCUSDT 永续开盘前已收盘的 240 根小时线。"
                  "KiT 每个时点采样 30 条路径，以首根预测开盘与第 1 或第 4 根预测收盘的价差投票。"
                  "同票按平均价差裁决，零判涨。4H 的原 Kronos 输入为 240 根四小时线，KiT 没有这一粒度。", "",
                  "场次由原 Kronos 策略筛选，KiT 不重新选场。158 场位于 KiT 训练期内，另列训练截止后的 695 场。"
                  "未完成时请勿将部分命中率和全量 57.21% 直接比较。", "",
                  "最后更新 " + progress["updated_utc"]])
    save_bytes(out / "对照结果.md", ("\n".join(lines) + "\n").encode())
    save_json(out / "progress.json", progress)
