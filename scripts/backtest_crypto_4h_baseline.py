"""Run the BTC 240-bar opening-only WFO baseline on any supported Polymarket asset."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import Kronos, KronosTokenizer
from scripts.compare_chainlink_240 import resample
from scripts.compare_chainlink_backtest import FEATURES, MODELS, ROOT, SAMPLES, forecast_data, opening_volatility, path_forecasts
from scripts.public_market_data import ASSETS, save_json
from scripts.replay_chainlink_midwindow_exit import LOOKBACK, FIT_WINDOW, TEST_WINDOW, VOTES, Q20, gate, wilson


DATA = ROOT / "data/processed"
OUTPUT = ROOT / "outputs/polymarket/crypto-4h-baseline"
FOUR_HOURS = pd.Timedelta(hours=4)
CANDIDATE_RULES = ("majority", "unanimous", "unanimous_wfo_votes", "unanimous_wfo_votes_q20")


def read_candles(asset, interval):
    path = DATA / "binance/usdm" / f"binance_{asset.lower()}usdt_perp_{interval}.csv"
    candles = pd.read_csv(path, parse_dates=["timestamps", "available_at_utc"]).set_index("timestamps")
    duration = pd.Timedelta(interval)
    assert candles.index.is_unique and candles.index.is_monotonic_increasing
    assert candles.index.to_series().diff().dropna().eq(duration).all()
    assert (candles.available_at_utc == candles.index + duration).all()
    return candles


def prepare(asset):
    markets = pd.read_csv(DATA / "polymarket/crypto-4h" / asset.lower() / "markets.csv",
                          dtype={"up_token_id": str, "down_token_id": str})
    for column in ("window_start_utc", "window_end_utc", "resolved_at_utc"):
        markets[column] = pd.to_datetime(markets[column], utc=True, format="mixed")
    markets = markets.sort_values("window_start_utc").reset_index(drop=True)
    assert markets.market_slug.is_unique and markets.window_start_utc.is_unique
    assert markets.window_end_utc.sub(markets.window_start_utc).eq(FOUR_HOURS).all()
    markets = markets[markets.winner.isin(["Up", "Down"])].copy()
    native = read_candles(asset, "4h")
    hourly = read_candles(asset, "1h")
    first = markets.window_start_utc.min().floor("4h")
    last = markets.window_end_utc.max()
    assert last <= hourly.available_at_utc.iloc[-1]
    native_times = native.index[(native.index >= first-FIT_WINDOW) & (native.index + FOUR_HOURS <= last)]
    assert native_times[0] == first-FIT_WINDOW
    native_rows = pd.DataFrame({"decision_time_utc": native_times})
    actual = native.loc[native_times]
    native_rows["actual"] = np.select((actual.close > actual.open, actual.close < actual.open),
                                       ("Up", "Down"), default="Flat")

    phase = markets.window_start_utc.dt.hour % 4
    native_market_times = pd.DatetimeIndex(markets.loc[phase == 0, "window_start_utc"])
    assert native_market_times.isin(native_times).all()
    groups = {0: (native, native_times)}
    for offset in sorted(set(phase)-{0}):
        times = pd.DatetimeIndex(markets.loc[phase == offset, "window_start_utc"])
        groups[offset] = (resample(hourly, offset), times)

    times = []
    inputs = []
    uniforms = []
    volatility = []
    for offset, (candles, selected) in groups.items():
        times.append(selected)
        inputs.append(forecast_data(candles, selected, LOOKBACK, 1, ohlc_only=False))
        volatility.append(opening_volatility(candles, selected))
        seed = 20261218 if offset == 0 else 20261219
        uniforms.append(np.random.default_rng(seed).random((1, 2, len(selected), SAMPLES), dtype=np.float32))
    index = times[0].append(times[1:])
    assert index.is_unique
    inputs = tuple(np.concatenate(items) for items in zip(*inputs))
    draws = np.concatenate(uniforms, axis=2)
    vol = np.concatenate(volatility)
    marks = pd.DataFrame({"decision_time_utc": index, "typical_move": vol})
    assert len(marks) == len(inputs[0]) == draws.shape[2]
    return markets, native_rows, marks, inputs, draws, first, last


def infer_all(asset, inputs, uniforms, output):
    weights = ROOT / "downloads/pretrained"
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    total = len(inputs[0])
    with torch.inference_mode():
        for name in MODELS:
            destination = output / f"{name}_paths.npy"
            if destination.exists():
                candidate = np.load(destination)
                if candidate.shape == (total, SAMPLES, 1, len(FEATURES)):
                    paths[name] = candidate
                    print(f"{asset} {name}: reused {total} forecasts", flush=True)
                    continue
            tokenizer_name = "2k" if name == "mini" else "base"
            tokenizer = KronosTokenizer.from_pretrained(
                str(weights / f"Kronos-Tokenizer-{tokenizer_name}"), local_files_only=True).eval()
            model = Kronos.from_pretrained(str(weights / f"Kronos-{name}"), local_files_only=True).eval()
            parts = []
            for start in range(0, total, 240):
                stop = min(start + 240, total)
                chunk_file = output / f"{name}_{start}_{stop}.npy"
                if chunk_file.exists():
                    part = np.load(chunk_file)
                    assert part.shape == (stop-start, SAMPLES, 1, len(FEATURES))
                else:
                    data = tuple(value[start:stop] for value in inputs)
                    part = path_forecasts(model, tokenizer, data, uniforms[:, :, start:stop], verify=(start==0))
                    with chunk_file.with_suffix(".tmp").open("wb") as stream:
                        np.save(stream, part)
                    chunk_file.with_suffix(".tmp").replace(chunk_file)
                parts.append(part)
                print(f"{asset} {name}: {stop}/{total} forecasts", flush=True)
            paths[name] = np.concatenate(parts)
            with destination.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, paths[name])
            destination.with_suffix(".tmp").replace(destination)
            for start in range(0, total, 240):
                (output / f"{name}_{start}_{min(start+240,total)}.npy").unlink(missing_ok=True)
    return paths


def score(marks, paths):
    samples = np.stack([paths[model][:, :, 0, :] for model in MODELS], axis=1)
    changes = samples[..., 3] - samples[..., 0]
    up, down = (changes > 0).sum(axis=2), (changes < 0).sum(axis=2)
    directions = np.where((up > down) | ((up == down) & (changes.mean(axis=2) >= 0)), "Up", "Down")
    direction = np.where((directions == "Up").sum(axis=1) >= 2, "Up", "Down")
    for i, name in enumerate(MODELS):
        marks[f"{name}_direction"] = directions[:, i]
        marks[f"{name}_up_votes"] = up[:, i]
        marks[f"{name}_down_votes"] = down[:, i]
    marks["direction"] = direction
    marks["unanimous"] = np.all(directions == direction[:, None], axis=1)
    marks["votes"] = np.sort(np.maximum(up, down), axis=1)[:, 1]
    signed = np.log(samples[..., 3] / samples[..., 0]) * np.where(direction == "Up", 1, -1)[:, None, None]
    marks["q20"] = np.quantile(signed.reshape(len(marks), -1)/marks.typical_move.to_numpy()[:, None], .20, axis=1)
    assert np.isfinite(marks.q20).all()
    return marks


def select(calibration, gates, min_entries=72):
    truth = calibration.direction.eq(calibration.actual).to_numpy()
    best = None
    for q20 in gates:
        for votes in VOTES:
            chosen = gate(calibration, votes, q20)
            count = int(chosen.sum())
            if count < min_entries:
                continue
            hits = int((chosen & truth).sum())
            rank = wilson(hits, count), count
            if best is None or rank > best[0]:
                best = rank, dict(votes=votes, q20=q20, calibration_entries=count,
                                  calibration_hits=hits, wilson_lower=rank[0])
    if best is None:
        raise ValueError(f"No gate met the {min_entries}-case calibration minimum.")
    return best[1]


def chronological_wfo(native, market, begin, end):
    folds = []
    for frame in (native, market):
        for name in ("unanimous_wfo_votes", "unanimous_wfo_votes_q20"):
            frame[name] = False
        frame["vote_threshold"] = np.nan
        frame["q20_threshold"] = np.nan
    for boundary in pd.date_range(begin, end-pd.Timedelta(seconds=1), freq=TEST_WINDOW):
        calibration = native.loc[(native.decision_time_utc >= boundary-FIT_WINDOW) &
                                 (native.decision_time_utc+FOUR_HOURS <= boundary)]
        assert len(calibration) == 360 and calibration.decision_time_utc.max()+FOUR_HOURS == boundary
        for rule, candidates in (("unanimous_wfo_votes", (None,)), ("unanimous_wfo_votes_q20", Q20)):
            config = select(calibration, candidates)
            audit = {"rule": rule, "fold_start_utc": boundary, "fold_end_utc": boundary+TEST_WINDOW,
                     "calibration_start_utc": calibration.decision_time_utc.min(),
                     "calibration_end_utc": calibration.decision_time_utc.max()+FOUR_HOURS, **config}
            for label, frame in (("binance", native), ("polymarket", market)):
                current = frame.decision_time_utc.ge(boundary) & frame.decision_time_utc.lt(boundary+TEST_WINDOW)
                sub = frame.loc[current]
                flags = gate(sub, config["votes"], config["q20"])
                frame.loc[current, rule] = flags
                hits = sub.direction.eq(sub.actual).to_numpy()
                audit[f"{label}_windows"] = len(sub)
                audit[f"{label}_entries"] = int(flags.sum())
                audit[f"{label}_hits"] = int((flags & hits).sum())
                if rule == "unanimous_wfo_votes_q20":
                    frame.loc[current, "vote_threshold"] = config["votes"]
                    frame.loc[current, "q20_threshold"] = config["q20"]
            folds.append(audit)
    assert market.vote_threshold.notna().all()
    assert native.loc[native.decision_time_utc.ge(begin), "vote_threshold"].notna().all()
    return pd.DataFrame(folds)


def summarize(asset, frame, source, scope):
    rows = []
    selections = [(name, frame[f"{name}_direction"], np.ones(len(frame), dtype=bool)) for name in MODELS]
    selections.extend((name, frame.direction,
                       np.ones(len(frame), dtype=bool) if name=="majority" else frame[name].to_numpy())
                      for name in CANDIDATE_RULES)
    for name, direction, selected in selections:
        hits = int((direction.eq(frame.actual).to_numpy() & selected).sum())
        count = int(selected.sum())
        pnl = hits - count*.5
        rows.append(dict(asset=asset, source=source, scope=scope, rule=name, windows=len(frame), entries=count,
                         hits=hits, misses=count-hits, accuracy=hits/count if count else np.nan,
                         retention=count/len(frame) if len(frame) else np.nan,
                         cost_usd=count*.5, gross_pnl_usd=pnl,
                         gross_roi=pnl/(count*.5) if count else np.nan))
    return rows


def run(asset):
    market, native, marks, inputs, uniforms, begin, end = prepare(asset)
    output = OUTPUT / asset.lower()
    output.mkdir(parents=True, exist_ok=True)
    # Pin forecast ordering and input dates so cached paths cannot be used after a dataset change.
    run_key = dict(asset=asset, lookback=LOOKBACK, count=len(marks),
                   start=begin.isoformat(), end=end.isoformat(),
                   native_seed=20261218, shifted_seed=20261219,
                   ordered_times=marks.decision_time_utc.astype(str).tolist())
    manifest = output/"manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == run_key, f"Forecast cache for {asset} has a different input timeline"
    else:
        save_json(manifest, run_key)
    print(f"{asset}: {len(native)} native forecasts including calibration, {len(marks)-len(native)} shifted forecasts, {len(market)} Polymarket markets", flush=True)
    paths = infer_all(asset, inputs, uniforms, output)
    marks = score(marks, paths)
    native = native.merge(marks, on="decision_time_utc", validate="one_to_one")
    market = market.rename(columns={"winner":"actual", "window_start_utc":"decision_time_utc"})
    market = market.merge(marks, on="decision_time_utc", validate="one_to_one")
    folds = chronological_wfo(native, market, begin, end)
    native_test = native.loc[native.decision_time_utc.ge(begin)].copy()
    for frame in (native_test, market):
        frame["hit"] = frame.direction.eq(frame.actual)
        frame["hold_pnl_usd"] = np.where(frame.unanimous_wfo_votes_q20, frame.hit.astype(float)-.5, 0.)
    native.to_csv(output/"native_calibration_and_test.csv", index=False)
    market.to_csv(output/"market_decisions.csv", index=False)
    folds.to_csv(output/"folds.csv", index=False)
    marks.to_csv(output/"forecast_index.csv", index=False)
    rows = summarize(asset, native_test, "binance", "all")
    rows += summarize(asset, market, "polymarket", "all")
    for label, subset in (("aligned", market.loc[market.decision_time_utc.dt.hour%4==0]),
                          ("shifted", market.loc[market.decision_time_utc.dt.hour%4!=0])):
        rows += summarize(asset, subset, "polymarket", label)
    result = pd.DataFrame(rows)
    result.to_csv(output/"summary.csv", index=False)
    print(result.loc[(result.source=="polymarket") & (result.scope=="all")].to_string(index=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="+", choices=ASSETS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    results = [run(asset) for asset in args.assets]
    pd.concat(results).to_csv(OUTPUT/"summary.csv", index=False)


if __name__ == "__main__":
    main()
