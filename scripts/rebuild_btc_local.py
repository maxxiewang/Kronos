"""Regenerate the original BTC 1h/4h experiment from public data, independently of Mac outputs."""
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer
from scripts.compare_chainlink_backtest import MODELS, SAMPLES, bars, forecast_data, path_forecasts
from scripts.compare_chainlink_240 import resample
from scripts.download_btc_settlements import INPUT, OUTPUT, END
from scripts.backtest_btc_4h_magnitude import START, FIT_WINDOW, TEST_WINDOW
from scripts.public_market_data import ROOT, save_json

END_TIME = pd.Timestamp(END)
WEIGHTS = ROOT / "downloads/pretrained"
CHUNK = 48


def labels(hours):
    markets = pd.read_csv(INPUT / f"markets-{hours}h.csv", parse_dates=["window_start_utc", "window_end_utc"])
    markets = markets.rename(columns={"window_start_utc": "decision_time_utc", "winner": "actual"})
    assert markets.market_slug.is_unique and markets.decision_time_utc.is_unique
    assert markets.decision_time_utc.is_monotonic_increasing and markets.actual.isin(["Up", "Down"]).all()
    assert (markets.window_end_utc - markets.decision_time_utc).eq(pd.Timedelta(hours=hours)).all()
    assert markets.decision_time_utc.min() >= START and markets.window_end_utc.max() <= END_TIME
    return markets


def windows(group):
    if group == "shifted":
        markets = labels(4)
        times = pd.DatetimeIndex(markets.decision_time_utc)
        times = times[times.hour % 4 != 0]
        assert set(times.hour % 4) == {1}
        return resample(bars(1, False), 1), times, 20261219
    times = pd.date_range(START - FIT_WINDOW, END_TIME, freq=group, inclusive="left")
    assert len(times) == {"1h": 11740, "4h": 2935}[group]
    return bars(int(group[0]), False), times, 20261218


def fingerprint(group, times, seed):
    digest = hashlib.sha256(times.asi8.tobytes())
    digest.update(f"{group}-{seed}-240-30-0.8-0.85-{torch.__version__}-{np.__version__}".encode())
    sources = [ROOT / "data" / f"binance_btcusdt_perp_{'4h' if group == '4h' else '1h'}.csv",
               ROOT / "scripts/kronos_path_sampling.py", ROOT / "model/kronos.py", ROOT / "model/module.py"]
    for folder in sorted(WEIGHTS.glob("Kronos-*")):
        sources.extend([folder / "config.json", folder / "model.safetensors"])
    for path in sources:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(2**20), b""):
                digest.update(block)
    return digest.hexdigest()


def checkpoint(folder, name, start, stop):
    return folder / f"{name}-{start:05d}-{stop:05d}.npz"


def read_chunk(path, times):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["starts_ns"], times.asi8)
        values = data["paths"]
    assert values.shape == (len(times), SAMPLES, 1, 6)
    assert np.isfinite(values).all() and (values[..., :4] > 0).all()
    return values


@torch.inference_mode()
def generate(group, limit=None):
    candles, times, seed = windows(group)
    n = len(times)
    key = fingerprint(group, times, seed)
    folder = INPUT / "forecast_archive" / group / key[:16]
    save_json(folder / "metadata.json", dict(group=group, fingerprint=key, seed=seed, samples=SAMPLES,
              lookback=240, temperature=.8, top_p=.85, windows=n, first=str(times[0]), last=str(times[-1]),
              torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads()))
    draws = np.random.default_rng(seed).random((1, 2, n, SAMPLES), dtype=np.float32)
    started = time.monotonic()
    fresh = 0
    results = {}
    for model_index, name in enumerate(MODELS):
        model = tokenizer = None
        parts = []
        for start in range(0, n, CHUNK):
            stop = min(start + CHUNK, n)
            path = checkpoint(folder, name, start, stop)
            if not path.exists():
                if model is None:
                    suffix = "2k" if name == "mini" else "base"
                    tokenizer = KronosTokenizer.from_pretrained(str(WEIGHTS / f"Kronos-Tokenizer-{suffix}"),
                                                               local_files_only=True).eval()
                    model = Kronos.from_pretrained(str(WEIGHTS / f"Kronos-{name}"), local_files_only=True).eval()
                data = forecast_data(candles, times[start:stop], 240, 1, False)
                paths = path_forecasts(model, tokenizer, data, draws[:, :, start:stop], verify=start == 0)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream, starts_ns=times[start:stop].asi8, paths=paths)
                read_chunk(tmp, times[start:stop])
                tmp.replace(path)
                fresh += stop-start
                elapsed = time.monotonic()-started
                progress = dict(group=group, model=name, windows=stop, total=n,
                                model_windows_done=model_index*n+stop, model_windows_total=3*n,
                                fresh_windows=fresh, seconds=round(elapsed, 1))
                save_json(OUTPUT / f"progress-{group}.json", progress)
                print(time.strftime("%H:%M:%S"), group, name, f"{stop}/{n}", f"{elapsed:.1f}s", flush=True)
            parts.append(read_chunk(path, times[start:stop]))
            if limit and stop >= limit:
                break
        results[name] = np.concatenate(parts)
        del model, tokenizer
    return candles, times, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=["1h", "4h", "shifted"], default=["4h", "shifted", "1h"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    for group in args.groups:
        generate(group, CHUNK if args.smoke else None)


if __name__ == "__main__":
    main()
