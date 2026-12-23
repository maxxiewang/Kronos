"""Compare original Kronos-base and KiT-L on strictly forward Binance BTCUSDT spot bars."""
import argparse
import hashlib
import json
import os
import time
import zlib
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

import setup_kit
from prepare_spot_baseline import ROOT, SCALES, bars_path
from public_market_data import save_bytes, save_json
from spot_predictors import KiTL, KronosBase

MODELS = {"kronos": KronosBase, "kit": KiTL}
NATIVE = {"kronos": {"1h": 512, "15m": 512}, "kit": {"1h": 400, "15m": 800}}
HOUR = pd.Timedelta(hours=1)


def load_bars(scale, first, last):
    path = bars_path(scale, first, last)
    bars = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
    grid = pd.date_range(first.start_time, (last + 1).start_time, freq=f"{SCALES[scale]}min",
                         inclusive="right")
    if not bars.index.equals(grid) or not np.isfinite(bars.values).all():
        raise ValueError(f"Invalid or incomplete UTC bars: {path}")
    return bars


def cases(bars, start, end, stride):
    if start < pd.Timestamp("2026-01-01") or end < start + 4 * HOUR:
        raise ValueError("Specify at least four hours after the KiT training cutoff")
    if any(t != t.floor("h") or t.tzinfo is not None for t in (start, end)):
        raise ValueError("Use whole hours in UTC without a timezone suffix")
    if start - 4 * HOUR < bars.index[0] or end > bars.index[-1]:
        raise ValueError("Insufficient BTC history or targets")
    for t in pd.date_range(start, end - 4 * HOUR, freq=f"{stride}h"):
        for h in (1, 4):
            price = float(bars.at[t, "close"])
            target = float(bars.at[t + h * HOUR, "close"])
            yield dict(utc=str(t), hours=h, price=price, target=target, up=int(target > price),
                       trend_up=int(price > bars.at[t - h * HOUR, "close"]))


def history_at(bars, anchor, window):
    history = bars.loc[:anchor].tail(window)
    if len(history) != window or history.index[-1] != anchor:
        raise ValueError(f"Need {window} completed bars at {anchor}")
    return history


def score(predictions, case, scale, threshold):
    index = case["hours"] * 60 // SCALES[scale] - 1
    terminal = predictions[:, index]
    if not np.isfinite(terminal).all() or (terminal <= 0).any():
        raise ValueError("Invalid predicted price")
    price = case["price"]
    p = float((terminal > price).mean())
    mean = float(terminal.mean())
    up = int(p > .5 or (p == .5 and mean > price))
    actual_return = np.log(case["target"] / price)
    return dict(**case, p_up=p, pred_up=up, pred_close=mean, hit=int(up == case["up"]),
                high=max(p, 1 - p) >= threshold, brier=(p - case["up"])**2,
                price_mae=abs(mean - case["target"]),
                pred_abs_return=float(np.abs(np.log(terminal / price)).mean()),
                abs_return=abs(actual_return))


def save_table(frame, path):
    payload = frame.to_csv(index=False).encode("utf-8")
    try:
        save_bytes(path, payload)
    except PermissionError:
        # Excel may hold the previous CSV open on Windows. Preserve the new snapshot.
        if not path.exists():
            raise
        fallback = path.with_suffix(".latest.csv")
        save_bytes(fallback, payload)
        print(f"{path.name} is locked. Updated {fallback.name} instead.", flush=True)


def references(labels):
    frame = pd.DataFrame(labels)
    frame["trend_hit"] = frame.trend_up.eq(frame.up)
    ref = frame.groupby("hours").agg(n=("up", "size"), up_rate=("up", "mean"),
                                     trend_accuracy=("trend_hit", "mean")).reset_index()
    ref["fair_coin_expected_accuracy"] = .5
    ref["constant_half_brier"] = .25
    return ref


def summarize(rows, out, model_count):
    df = pd.DataFrame(rows)
    save_table(df, out / "forecasts.csv")
    # Publish comparisons only for the intersection of completed model runs.
    keys = ["scale", "context", "utc", "hours"]
    if df.duplicated(keys + ["model"]).any():
        raise ValueError("Duplicate prediction")
    df = df.loc[df.groupby(keys).model.transform("nunique") == model_count].copy()
    if df.empty:
        return 0
    groups = ["model", "scale", "context", "bars", "hours"]
    df["high_hit"] = df.hit.where(df.high)
    df["trend_hit"] = df.trend_up.eq(df.up)
    df["vol_mae"] = (df.pred_abs_return - df.abs_return).abs()
    summary = df.groupby(groups).agg(
        n=("hit", "size"), accuracy=("hit", "mean"), high_n=("high", "sum"),
        high_accuracy=("high_hit", "mean"), coverage=("high", "mean"), brier=("brier", "mean"),
        price_mae_usdt=("price_mae", "mean"), abs_return_mae=("vol_mae", "mean"),
        trend_accuracy=("trend_hit", "mean"))
    summary["fair_coin_expected_accuracy"] = 0.5
    summary["constant_half_brier"] = .25
    save_table(summary.reset_index(), out / "summary.csv")
    df["bin"] = pd.cut(df.p_up, np.linspace(0, 1, 11), include_lowest=True)
    calibration = df.groupby(groups + ["bin"], observed=True).agg(
        n=("up", "size"), mean_p=("p_up", "mean"), actual_up_rate=("up", "mean")
    )
    save_table(calibration.reset_index(), out / "calibration.csv")
    return len(df) // (2 * model_count)


def execute(args, frames, labels, out):
    # Alternate models in small groups so paired results arrive throughout the run.
    configs = list(product(args.scales, args.windows))
    total = len(labels) // 2 * len(configs)
    rows = []
    paired = 0
    predictor = None
    loaded = None

    def status(state, current=None):
        save_json(out / "progress.json", dict(
            state=state, pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(),
            current=current, completed=len(rows)//2, planned=total*len(args.models),
            paired=paired, paired_total=total))

    for scale, context in configs:
        bars = frames[scale]
        for begin in range(0, len(labels), 12):
            for name in args.models:
                window = NATIVE[name][scale] if context == "native" else int(context)
                for i in range(begin, min(begin + 12, len(labels)), 2):
                    anchor = pd.Timestamp(labels[i]["utc"])
                    key = f"{name}_{scale}_{context}_{anchor:%Y%m%dT%H}"
                    cached = out / "cases" / f"{key}.json"
                    if not cached.exists():
                        paired = summarize(rows, out, len(args.models)) if rows else 0
                        if (out / "PAUSE").exists():
                            status("paused")
                            return
                        status("running", key)
                        if loaded != name:
                            del predictor
                            predictor = MODELS[name](args.device)
                            loaded = name
                        history = history_at(bars, anchor, window)
                        seed = zlib.crc32(f"{args.seed}|{anchor}|{scale}|{context}".encode())
                        tick = time.perf_counter()
                        if name == "kit" and context == "native":
                            # Warm the causal volume EMA using earlier bars, as in KiT's demo.
                            history = bars.loc[:anchor]
                        paths = predictor.predict(history, scale, args.paths, seed, args.steps,
                                                  native=context == "native")
                        seconds = time.perf_counter() - tick
                        if paths.shape != (args.paths, 240 // SCALES[scale]):
                            raise ValueError(f"Unexpected forecast shape: {paths.shape}")
                        records = [dict(model=name, scale=scale, context=context, bars=window,
                                        seed=seed, **score(paths, label, scale, args.threshold))
                                   for label in labels[i:i+2]]
                        save_json(cached, dict(records=records, seconds=seconds,
                                               close_paths=paths.tolist()))
                        print(f"{key} {seconds:.1f}s", flush=True)
                    records = json.loads(cached.read_text(encoding="utf-8"))["records"]
                    if len(records) != 2 or any(
                        r["model"] != name or r["context"] != context or r["scale"] != scale
                        or any(r[k] != v for k, v in label.items())
                        for r, label in zip(records, labels[i:i+2])
                    ):
                        raise ValueError(f"Mismatched cached records: {cached}")
                    rows.extend(records)
    paired = summarize(rows, out, len(args.models))
    if paired != total:
        raise ValueError("Incomplete paired forecasts")
    status("complete")
    print((out / "summary.csv").read_text(encoding="utf-8"))


def run(args):
    first, last = (pd.Period(x, freq="M") for x in [args.first, args.last])
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    frames = {s: load_bars(s, first, last) for s in set(args.scales) | {"1h"}}
    hourly = frames["1h"]
    for df in frames.values():
        if not df.loc[hourly.index, "close"].equals(hourly.close):
            raise ValueError("Cross-scale close mismatch")
    labels = list(cases(hourly, start, end, args.stride))
    span = f"BTCUSDT_{start:%Y%m%dT%H}_{end:%Y%m%dT%H}_s{args.stride}h"
    inputs = ROOT / "data/backtest/binance/spot" / span
    inputs.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(labels).to_csv(inputs / "targets.csv", index=False)
    signature = dict(**vars(args), kit_revision=setup_kit.REVISION, kit_source=setup_kit.COMMIT,
                     kit_sha256=setup_kit.SHA256, kronos_weights={
                         "Kronos-base": "abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83",
                         "Kronos-Tokenizer-base": "59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee"},
                     code={s: hashlib.sha256((ROOT / "scripts" / s).read_bytes()).hexdigest()
                           for s in ("backtest_btc_spot.py", "spot_predictors.py",
                                     "../model/kronos.py", "../model/module.py")},
                     torch_version=torch.__version__,
                     data={s: hashlib.sha256(bars_path(s, first, last).read_bytes()).hexdigest()
                           for s in frames})
    tag = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    out = ROOT / "outputs/binance/spot" / f"{span}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    print(out, flush=True)
    with FileLock(str(out / "worker.lock"), timeout=0):
        if "kronos" in args.models:
            for name, sha in signature["kronos_weights"].items():
                setup_kit.verify(ROOT / "downloads/pretrained" / name / "model.safetensors", sha)
        save_json(out / "run.json", signature)
        save_table(references(labels), out / "references.csv")
        try:
            execute(args, frames, labels, out)
        except Exception as exc:
            save_json(out / "progress.json", dict(state="failed", error=str(exc),
                                                   updated_utc=datetime.now(timezone.utc).isoformat()))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", default="2026-10")
    parser.add_argument("--last", default="2026-11")
    parser.add_argument("--start", default="2026-11-01")
    parser.add_argument("--end", default="2026-11-01T04", help="latest allowed target, UTC")
    parser.add_argument("--stride", type=int, default=4, help="hours between anchors")
    parser.add_argument("--scales", nargs="+", choices=SCALES, default=["1h", "15m"])
    parser.add_argument("--windows", nargs="+", choices=["native", "128", "256", "512"], default=["native"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--paths", type=int, default=16)
    parser.add_argument("--steps", type=int, default=32, help="KiT Euler integration steps")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for items in (args.windows, args.models, args.scales):
        if len(items) != len(set(items)):
            parser.error("repeated model, scale or window")
    if min(args.stride, args.steps, args.paths) < 1 or not 0.5 < args.threshold <= 1:
        parser.error("positive stride, steps, paths and a threshold in (0.5, 1] are required")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    run(args)
