"""Isolated Windows CPU benchmarks for the two production BTC spot adapters.

This entry point never calls the backtest runner. Each model has its own
process, one load, and five measured calls for the very same hourly anchor.
"""
import argparse
from collections import Counter
import ctypes as ct
from datetime import datetime, timezone
import gc
import os
import platform
import subprocess
import sys
import threading
import time

from public_market_data import ROOT, save_json

ANCHOR = "2026-11-01 00:00:00"
SEED = 2241453585
OUT = ROOT / "outputs/diagnostics/BTCUSDT_spot_1h_20261101T00_cpu"
SIZES = (1, 2, 4, 8, 16)


class Counters(ct.Structure):
    _fields_ = [("cb", ct.c_uint32), ("faults", ct.c_uint32)] + [
        (name, ct.c_size_t) for name in ("peak_ws", "ws", "peak_paged", "paged",
                                         "peak_np", "np", "pagefile", "pagefile_peak", "private")]


def memory():
    x = Counters()
    x.cb = ct.sizeof(x)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(x), x.cb):
        raise ct.WinError()
    return x.ws, x.private, x.peak_ws


def measure(fn):
    gc.collect()
    baseline = memory()
    peak = list(baseline)
    done = threading.Event()

    def poll():
        while not done.wait(.02):
            peak[:] = map(max, peak, memory())

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    start = time.perf_counter()
    cpu = time.process_time()
    try:
        value = fn()
        elapsed = time.perf_counter() - start
        cpu_seconds = time.process_time() - cpu
    finally:
        done.set()
        thread.join()
    peak[:] = map(max, peak, memory())
    return value, dict(seconds=elapsed, cpu_seconds=cpu_seconds, rss_before=baseline[0],
                       rss_peak=peak[0], private_peak=peak[1], lifetime_rss_peak=peak[2])


def benchmark(name):
    import numpy as np
    import pandas as pd
    import torch
    from backtest_btc_spot import load_bars, history_at, MODELS
    torch.set_num_threads(4)
    bars = load_bars("1h", pd.Period("2026-10"), pd.Period("2026-11"))
    t = pd.Timestamp(ANCHOR)
    hist = history_at(bars, t, 512) if name == "kronos" else bars.loc[:t]
    obj, cost = measure(lambda: MODELS[name]("cpu"))
    if name == "kronos":
        p = obj.predictor
        roots = [p.model, p.tokenizer]
        sites = dict(encoder=p.tokenizer.encoder[0], backbone=p.model.transformer[0],
                     decoder=p.tokenizer.decoder[0])
        config = dict(context=p.max_context, horizon=4, temperature=1., top_p=.9)
    else:
        roots = [obj.model]
        sites = dict(backbone=obj.model)
        cfg = obj.cfg.data
        config = dict(window=cfg.window_for("1h"), window_15m=cfg.window_for("15m"),
                      steps=32, solver="euler", chunk_size=4,
                      train_end=str(cfg.train_end))
    meta = dict(model=name, pid=os.getpid(), anchor=ANCHOR, seed=SEED, config=config,
                torch=torch.__version__, python=platform.python_version(), threads=torch.get_num_threads(),
                devices=sorted({str(p.device) for m in roots for p in m.parameters()}),
                dtypes=sorted({str(p.dtype) for m in roots for p in m.parameters()}),
                all_eval=all(not child.training for root in roots for child in root.modules()),
                parameters=[sum(p.numel() for p in m.parameters()) for m in roots], load=cost)
    save_json(OUT / f"{name}_load.json", meta)
    print(meta, flush=True)
    calls = Counter()
    modes = set()

    def observe(site):
        def hook(module, inputs):
            calls[(site, tuple(inputs[0].shape))] += 1
            modes.add((module.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        return hook

    handles = [module.register_forward_pre_hook(observe(site)) for site, module in sites.items()]
    for size in SIZES:
        calls.clear()
        modes.clear()
        started = datetime.now(timezone.utc).isoformat()
        print(started, "start", name, size, flush=True)
        paths, perf = measure(lambda: obj.predict(hist, "1h", size, SEED, 32, native=True))
        assert paths.shape == (size, 4) and np.isfinite(paths).all()
        result = dict(model=name, pid=os.getpid(), paths=size, started=started, **perf,
                      modes=sorted(modes), calls={f"{k} {shape}": v for (k, shape), v in calls.items()},
                      close_paths=paths.tolist())
        save_json(OUT / f"{name}_k{size:02}.json", result)
        print(name, size, perf, result["calls"], result["modes"], flush=True)
    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("kronos", "kit"))
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("This probe uses Windows process memory counters.")
    if args.model:
        benchmark(args.model)
    else:
        for name in ("kronos", "kit"):
            subprocess.run([sys.executable, "-u", __file__, "--model", name], check=True, cwd=ROOT)
