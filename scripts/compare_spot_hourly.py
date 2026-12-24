"""Re-score a completed paired BTCUSDT hourly run, including four-bar volatility."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_btc_spot import HOUR, cases, load_bars, score
from prepare_spot_baseline import ROOT, bars_path
from public_market_data import save_bytes


def volatility(closes):
    """Sample standard deviation within each path, then average across paths."""
    return np.diff(np.log(closes), axis=-1).std(axis=-1, ddof=1).mean()


def paired_pvalue(a, b):
    """Exact two-sided McNemar test on the two discordant counts."""
    n = a + b
    tail = sum(math.comb(n, k) for k in range(min(a, b) + 1))
    return min(1., 2 * tail / 2**n)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_pair(out, cfg, bars, t):
    labels = list(cases(bars, t, t + 4 * HOUR, 4))
    closes = bars.close.loc[t - 24 * HOUR:t + 4 * HOUR].to_numpy()
    if len(closes) != 29 or not (closes > 0).all():
        raise ValueError(f"Need 24 prior and 4 future hourly closes at {t}")
    rows = []
    for model in ("kronos", "kit"):
        path = out / "cases" / f"{model}_1h_native_{t:%Y%m%dT%H}.json"
        case = read_json(path)
        samples = np.asarray(case["close_paths"])
        if (samples.shape != (cfg["paths"], 4) or not np.isfinite(samples).all()
                or (samples <= 0).any() or len(case["records"]) != 2):
            raise ValueError(f"Bad paths or records in {path}")
        for label, saved in zip(labels, case["records"]):
            row = score(samples, label, "1h", cfg["threshold"])
            if (saved["model"] != model or saved["scale"] != "1h" or saved["context"] != "native"
                    or any(saved[k] != v for k, v in label.items())
                    or any(not math.isclose(saved[k], row[k], abs_tol=1e-10)
                           for k in ("p_up", "pred_up", "hit", "pred_close", "high", "brier"))):
                raise ValueError(f"Forecast does not match inputs, paths or label in {path}")
            if label["hours"] == 4:
                paths = np.column_stack((np.full(len(samples), label["price"]), samples))
                row.update(vol_pred=volatility(paths), vol_real=volatility(closes[-5:]),
                           vol_trailing=volatility(closes[:25]))
            rows.append(dict(**row, model=model, seconds=case["seconds"], seed=saved["seed"]))
    if len({row["seed"] for row in rows}) != 1:
        raise ValueError(f"Different seeds at {t}")
    return rows


def summarize(frame):
    metrics, pairs = [], []
    for hours, block in frame.groupby("hours"):
        hits = block.pivot(index="utc", columns="model", values="hit")
        if set(hits.columns) != {"kit", "kronos"} or hits.isna().any().any():
            raise ValueError("Unpaired forecasts")
        k = int((hits.kronos > hits.kit).sum())
        d = int((hits.kit > hits.kronos).sum())
        pairs.append(dict(hours=hours, n=len(hits), only_kronos=k, only_kit=d,
                          both_hit=int(hits.min(axis=1).sum()), both_miss=int((1-hits.max(axis=1)).sum()),
                          mcnemar_p=paired_pvalue(k, d)))
        for model, g in block.groupby("model"):
            high = g[g.high]
            result = dict(model=model, hours=hours, n=len(g), hits=g.hit.sum(), accuracy=g.hit.mean(),
                          high_n=len(high), high_hits=high.hit.sum(), high_accuracy=high.hit.mean(),
                          up_accuracy=g.up.mean(), down_accuracy=1-g.up.mean(),
                          trend_accuracy=g.up.eq(g.trend_up).mean(), brier=g.brier.mean(),
                          price_mae=g.price_mae.mean(), flat_mae=(g.target-g.price).abs().mean(),
                          move_mae_bp=(g.pred_abs_return-g.abs_return).abs().mean()*1e4,
                          median_seconds=g.seconds.median())
            if hours == 4:
                result.update(vol_mae_bp=(g.vol_pred-g.vol_real).abs().mean()*1e4,
                              trailing_mae_bp=(g.vol_trailing-g.vol_real).abs().mean()*1e4)
            metrics.append(result)
    return pd.DataFrame(metrics), pd.DataFrame(pairs)


def compare(out):
    cfg = read_json(out / "run.json")
    if (set(cfg["models"]) != {"kit", "kronos"} or "1h" not in cfg["scales"]
            or "native" not in cfg["windows"] or read_json(out / "progress.json")["state"] != "complete"):
        raise ValueError("Expected a completed KiT and Kronos run with native hourly inputs")
    first, last = (pd.Period(cfg[key], freq="M") for key in ("first", "last"))
    if hashlib.sha256(bars_path("1h", first, last).read_bytes()).hexdigest() != cfg["data"]["1h"]:
        raise ValueError("Hourly data changed since inference")
    bars = load_bars("1h", first, last)
    anchors = pd.date_range(cfg["start"], pd.Timestamp(cfg["end"]) - 4 * HOUR,
                            freq=f"{cfg['stride']}h")
    frame = pd.DataFrame(row for t in anchors for row in read_pair(out, cfg, bars, t))
    metrics, pairs = summarize(frame)
    for name, table in (("hourly_scores", frame), ("hourly_metrics", metrics), ("hourly_pairs", pairs)):
        save_bytes(out / f"{name}.csv", table.to_csv(index=False).encode())
    print(metrics.to_string(index=False), pairs.to_string(index=False), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory under outputs/binance/spot")
    compare(ROOT / parser.parse_args().run)
