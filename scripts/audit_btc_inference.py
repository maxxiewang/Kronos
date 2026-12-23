"""Read-only checks of BTCUSDT 1h benchmark inputs. No invocation of run() or execute()."""
import argparse
import hashlib
import json
from datetime import timedelta

import numpy as np
import pandas as pd
import torch

from backtest_btc_spot import cases, history_at, load_bars, score
from benchmark_btc_inference import ANCHOR, OUT, SEED, SIZES
from public_market_data import ROOT, save_json
from spot_predictors import KiTL, KronosBase, future_times

SPAN = "BTCUSDT_20261101T00_20261201T00_s4h"
PAUSED = ROOT / "outputs/binance/spot" / (SPAN + "_3e08aa98a502")
SMOKE = ROOT / "outputs/binance/spot/BTCUSDT_20261101T00_20261101T04_s4h_0ef70bf76013"
T = pd.Timestamp(ANCHOR)
FIRST = pd.Period("2026-10")
LAST = pd.Period("2026-11")
H = pd.Timedelta(hours=1)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_raw():
    # Independently rebuild a bar by position, without pandas resample.
    run = read(PAUSED / "run.json")
    for name, expected in run["code"].items():
        assert hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == expected
    for name, expected in run["kronos_weights"].items():
        with (ROOT / "downloads/pretrained" / name / "model.safetensors").open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    chunks = []
    for m in (FIRST, LAST):
        path = ROOT / f"data/raw/binance/spot/1m/BTCUSDT/BTCUSDT-1m-{m}.zip"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == path.with_suffix(".zip.CHECKSUM").read_text().split()[0]
        chunks.append(pd.read_csv(path, header=None))
    df = pd.concat(chunks, ignore_index=True)
    grid = pd.date_range(FIRST.start_time, (LAST + 1).start_time, freq="min", inclusive="left")
    assert pd.DatetimeIndex(pd.to_datetime(df[0], unit="us")).equals(grid)
    assert (df[6] == df[0] + 60_000_000 - 1).all()
    closes = pd.Series(df[4].to_numpy(), index=grid + timedelta(minutes=1))
    frames = {}
    for scale, n in (("1h", 60), ("15m", 15)):
        x = df[[1, 2, 3, 4, 5, 7]].to_numpy().reshape(-1, n, 6)
        ref = np.column_stack((x[:, 0, 0], x[:, :, 1].max(1), x[:, :, 2].min(1),
                               x[:, -1, 3], x[:, :, 4].sum(1), x[:, :, 5].sum(1)))
        bars = frames[scale] = load_bars(scale, FIRST, LAST)
        assert bars.index.equals(closes.index[n-1::n])
        np.testing.assert_allclose(bars.to_numpy(), ref, rtol=1e-12, atol=1e-9)
        np.testing.assert_array_equal(bars.close, ref[:, 3])
    labels = pd.read_csv(ROOT / "data/backtest/binance/spot" / SPAN / "targets.csv")
    actual = pd.DataFrame(cases(frames["1h"], T, (LAST+1).start_time, 4))
    pd.testing.assert_frame_equal(labels, actual, check_exact=True)
    anchors = pd.date_range(T, (LAST+1).start_time, freq="4h", inclusive="left")
    assert len(labels) == 360 and len(anchors) == 180
    for i, t in enumerate(anchors):
        for k, h in enumerate((1, 4)):
            r = labels.iloc[2*i+k]
            assert pd.Timestamp(r.utc) == t and r.hours == h
            assert r.price == closes[t] and r.target == closes[t+h*H]
            assert r.up == int(closes[t+h*H] > closes[t])
            assert r.trend_up == int(closes[t] > closes[t-h*H])
        for scale, bars in frames.items():
            for n in (512, 400 if scale == "1h" else 800):
                hist = history_at(bars, t, n)
                assert hist.index.max() == t and hist.close.iloc[-1] == closes[t]
            unit = 1 if scale == "1h" else 4
            future = future_times(hist, scale, 4*unit)
            for h in (1, 4):
                assert future[unit*h-1] == t+h*H
                prices = np.array([[closes[u] for u in future]])
                result = score(prices, labels.iloc[2*i+(h == 4)].to_dict(), scale, .70)
                assert result["price_mae"] == 0 and result["hit"] == 1
    assert (PAUSED / "PAUSE").exists() and read(PAUSED / "progress.json")["state"] == "paused"
    checked = 0
    for path in (PAUSED / "cases").glob("*.json"):
        item = read(path)
        for rec in item["records"]:
            t, h = pd.Timestamp(rec["utc"]), rec["hours"]
            assert rec["price"] == closes[t] and rec["target"] == closes[t+h*H]
            y = int(closes[t+h*H] > closes[t])
            terminal = np.array(item["close_paths"])[:, h-1]
            p = sum(float(v) > closes[t] for v in terminal)/16
            pred = int(p > .5 or (p == .5 and terminal.mean() > closes[t]))
            assert (rec["up"], rec["p_up"], rec["pred_up"], rec["hit"]) == (y, p, pred, int(pred == y))
            assert rec["high"] == (max(p,1-p) >= .7) and rec["brier"] == (p-y)**2
            checked += 1
    assert checked == 8
    return dict(minutes=len(df), hourly=len(frames["1h"]), quarter_hourly=len(frames["15m"]),
                source_hashes_matched=True, kronos_weights_matched=True,
                anchors=len(anchors), labels=len(labels), paused_records=checked,
                flat=int((labels.price == labels.target).sum()), first=labels.head(2).to_dict("records"),
                last=labels.tail(2).to_dict("records"))


def check_replay():
    results = {}
    for model in ("kronos", "kit"):
        replay = read(OUT / f"{model}_k02.json")
        old = read(SMOKE / "cases" / f"{model}_1h_native_20261101T00.json")
        for r in old["records"]:
            assert r["seed"] == SEED
            x = np.array(replay["close_paths"])[:, r["hours"]-1]
            assert np.mean(x > r["price"]) == r["p_up"]
            np.testing.assert_allclose(x.mean(), r["pred_close"], rtol=0, atol=1e-8)
        results[model + "_k02_smoke"] = "matched"
    earlier = read(PAUSED / "cases/kronos_1h_native_20261101T00.json")
    current = read(OUT / "kronos_k16.json")
    assert earlier["close_paths"] == current["close_paths"]
    results["kronos_k16_exact_prices"] = 64
    return results


def check_measurements():
    rows = []
    for name in ["kronos", "kit"]:
        meta = read(OUT / f"{name}_load.json")
        assert meta["all_eval"] and meta["devices"] == ["cpu"] and meta["threads"] == 4
        for n in SIZES:
            x = read(OUT / f"{name}_k{n:02}.json")
            assert x["pid"] == meta["pid"] and x["paths"] == n
            assert x["modes"] == [[False, False, True]]
            if name == "kit":
                assert x["calls"] == {f"backbone ({min(4,n)}, 420, 5)": 32*((n+3)//4)}
            else:
                assert x["calls"] == {f"backbone ({n}, 512, 832)": 4,
                                       f"encoder ({n}, 512, 256)": 1,
                                       f"decoder ({n}, 512, 256)": 1}
            assert np.array(x["close_paths"]).shape == (n, 4)
            rows.append(dict(model=name, paths=n, wall_s=x["seconds"], sec_per_path=x["seconds"]/n,
                             rss_before_mib=x["rss_before"]/2**20, rss_peak_mib=x["rss_peak"]/2**20,
                             private_peak_mib=x["private_peak"]/2**20, cpu_s=x["cpu_seconds"],
                             backbone_calls=sum(v for k,v in x["calls"].items() if k.startswith("backbone")),
                             max_path_batch=n if name=="kronos" else min(n,4),
                             started_utc=x["started"]))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "performance.csv", index=False, float_format="%.4f")
    return dict(completed=len(rows), paired_model_hours_at_180=float(table[table.paths==16].wall_s.sum()/20))


@torch.inference_mode()
def check_apis():
    """Tiny shape probes only. Non-native outputs never enter the score tables."""
    torch.set_num_threads(4)
    bars = load_bars("1h", FIRST, LAST)
    changed = bars.copy()
    changed.loc[changed.index > T, :] *= 7
    hist = history_at(bars, T, 512)
    pd.testing.assert_frame_equal(history_at(changed, T, 512), hist)
    pd.testing.assert_frame_equal(changed.loc[:T], bars.loc[:T])
    kronos = KronosBase("cpu")
    after = kronos.predict(history_at(changed, T, 512), "1h", 1, SEED, 32, True)
    np.testing.assert_array_equal(after, read(OUT / "kronos_k01.json")["close_paths"])
    histories = [hist, history_at(bars, T+4*H, 512)]
    batch = kronos.predictor.predict_batch(
        histories, [pd.Series(h.index) for h in histories],
        [pd.Series(future_times(h, "1h", 4)) for h in histories],
        pred_len=4, sample_count=1, verbose=False)
    assert len(batch) == 2 and all(np.isfinite(x.close).all() for x in batch)
    assert all(x.index.equals(future_times(h, "1h", 4)) for x,h in zip(batch,histories))
    del kronos

    kit = KiTL("cpu")
    from kit_v1.infer import prepare_inference_window, flow_sample

    def prep(source, end, horizon):
        cal = pd.date_range("2026-09-30", "2026-12-03").to_numpy("datetime64[D]")
        return prepare_inference_window(
            source.reset_index(), "crypto", "1h", 400, horizon, kit.stats,
            soft_clip_c=kit.cfg.data.soft_clip_c, half_life_days=kit.cfg.data.vol_ema_half_life_days,
            end_ts=end, inst_id=kit.inst["vocab_index"], sector_id=kit.inst["sector"], trading_days=cal)

    a = prep(bars.loc[:T], T, 20)
    b = prep(changed, T, 20)
    assert torch.equal(a["x_ctx"], b["x_ctx"])
    assert all(torch.equal(v, b["cond"][k]) for k,v in a["cond"].items())
    for k in ("prev_close", "prev_ema", "n_pad"):
        assert a[k] == b[k]
    assert a["future_timestamps"].equals(future_times(hist, "1h", 20))
    for t in pd.date_range(T, (LAST+1).start_time, freq="4h", inclusive="left"):
        win = prep(bars.loc[:t], t, 20)
        assert not win["n_pad"] and win["ctx_timestamps"][-1] == t
        assert win["future_timestamps"].equals(future_times(bars.loc[:t], "1h", 20))

    shapes = {}
    for horizon in (20, 4):
        windows = [prep(bars.loc[:t], t, horizon) for t in [T, T + 4*H]]
        inputs = torch.cat([w["x_ctx"] for w in windows])
        cond = {k: torch.cat([w["cond"][k] for w in windows]) for k in a["cond"]}
        out = flow_sample(kit.model, inputs, cond, Lh=horizon, steps=1, n_paths=1,
                          generator=torch.Generator().manual_seed(SEED))
        assert list(out.shape) == [2, 1, horizon, 5] and torch.isfinite(out).all()
        shapes[str(horizon)] = list(out.shape)
    return dict(kronos_batch=len(batch), kronos_changed_future_exact=True,
                kit_future_features_equal=True, kit_crypto_calendars=180, kit_one_step_shapes=shapes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", nargs="+", choices=["raw", "replay", "apis", "measurements"])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable all assertions")
    for key in args.checks:
        report = {"raw": check_raw, "replay": check_replay, "apis": check_apis,
                  "measurements": check_measurements}[key]()
        print(key, report, flush=True)
        save_json(OUT / f"audit_{key}.json", report)
