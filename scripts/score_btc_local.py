"""Calibrate and evaluate fresh BTC paths, without consulting archived Mac decisions."""
import argparse
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from scripts import backtest_btc_1h_magnitude as one
from scripts import backtest_btc_4h_magnitude as four
from scripts import backtest_btc_sessions as sessions
from scripts import compare_btc_1h_4h_mixed as mixed
from scripts.backtest_crypto_4h_baseline import Q20, select
from scripts.compare_chainlink_backtest import FEATURES, MODELS, SAMPLES, bars
from scripts.download_btc_settlements import INPUT, OUTPUT
from scripts.public_market_data import save_json
from scripts.rebuild_btc_local import (
    CHUNK, END_TIME, FIT_WINDOW, START, TEST_WINDOW, checkpoint, fingerprint, labels, read_chunk, windows,
)
from scripts.replay_chainlink_midwindow_exit import gate


def load_group(group):
    candles, times, seed = windows(group)
    folder = INPUT / "forecast_archive" / group / fingerprint(group, times, seed)[:16]
    paths = {}
    for name in MODELS:
        parts = []
        for start in range(0, len(times), CHUNK):
            stop = min(start + CHUNK, len(times))
            parts.append(read_chunk(checkpoint(folder, name, start, stop), times[start:stop]))
        paths[name] = np.concatenate(parts)
    return candles, times, paths


def export_native(hours, native, paths):
    """Export CSV members compatible with the repository's WFO path reader."""
    file = INPUT / "forecast_archive" / f"kronos-btc-{hours}h-wfo.zip"
    tmp = file.with_suffix(".tmp")
    decisions = []
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        repeated = np.repeat(native.decision_time_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(), SAMPLES)
        for name in MODELS:
            rows = pd.DataFrame(paths[name].reshape(-1, len(FEATURES)), columns=FEATURES)
            rows.insert(0, "sample", np.tile(np.arange(1, SAMPLES+1), len(native)))
            rows.insert(0, "decision_time_utc", repeated)
            with archive.open(f"{name}_paths.csv", "w") as member:
                rows.to_csv(member, index=False, chunksize=10000)
            decisions.append(pd.DataFrame(dict(model=f"Kronos-{name}", decision_time_utc=native.decision_time_utc,
                target_bar_end_utc=native.target_bar_end_utc, actual_direction=native.actual,
                predicted_direction=native[f"{name}_direction"], up_votes=native[f"{name}_up_votes"],
                down_votes=native[f"{name}_down_votes"])))
        with archive.open("decisions.csv", "w") as member:
            pd.concat(decisions).to_csv(member, index=False)
    recovered, arrays, _ = four.load_native_forecasts(tmp, len(native), f"{hours}h")
    np.testing.assert_array_equal(recovered.decision_time_utc, native.decision_time_utc)
    for name in MODELS:
        np.testing.assert_array_equal(arrays[name], paths[name])
    tmp.replace(file)


def prepare(hours):
    candles, times, paths = load_group(f"{hours}h")
    hourly = candles if hours == 1 else bars(1, False)
    native = four.features(times, paths, hourly, hours=hours)
    targets = candles.loc[times]
    native["target_bar_end_utc"] = targets.available_at_utc.to_numpy()
    native["actual"] = np.select([targets.close > targets.open, targets.close < targets.open],
                                 ["Up", "Down"], default="Flat")
    export_native(hours, native, paths)
    scores = [native.drop(columns=["target_bar_end_utc", "actual"])]
    if hours == 4:
        _, shifted_dates, shifted = load_group("shifted")
        scores.append(four.features(shifted_dates, shifted, hourly, hours=4))
        for name in MODELS:
            np.savez_compressed(INPUT / "forecast_archive" / f"shifted_{name}.npz",
                                starts_ns=shifted_dates.asi8, paths=shifted[name][:, :, 0])
    markets = labels(hours)
    market = markets.merge(pd.concat(scores), validate="one_to_one", on="decision_time_utc")
    assert len(market) == len(markets)
    if hours == 4:
        market["aligned"] = market.decision_time_utc.dt.hour.mod(4).eq(0)
    return native, market


def calibrate(hours, native, market):
    count = 1440 // hours
    configs = {"baseline": {}, "joint_q20": {}}
    market["selected_without_amplitude"] = False
    market["selected_baseline"] = False
    covered = np.zeros(len(market), dtype=int)
    for start in pd.date_range(START, END_TIME, freq=TEST_WINDOW, inclusive="left"):
        train = native.loc[native.decision_time_utc.ge(start-FIT_WINDOW) & native.target_bar_end_utc.le(start)]
        assert len(train) == count and train.target_bar_end_utc.max() == start
        test = market.decision_time_utc.ge(start) & market.decision_time_utc.lt(start + TEST_WINDOW)
        covered += test.to_numpy()
        for name, gates, column in [("baseline", (None,), "selected_without_amplitude"),
                                     ("joint_q20", Q20, "selected_baseline")]:
            config = select(train, gates, min_entries=count // 5)
            configs[name][start] = dict(votes=config["votes"], gate=config["q20"])
            market.loc[test, column] = gate(market.loc[test], config["votes"], config["q20"])
    assert (covered == 1).all()
    names, folds = four.walk_forward(native, market, archived=configs, calibration_count=count)
    output = OUTPUT / f"btc-{hours}h-magnitude"
    thresholds = one.FIXED_THRESHOLDS if hours == 1 else four.FIXED_THRESHOLDS
    four.write_results(output, native, market, names, folds, thresholds=thresholds)
    four.fixed_sweep(native.loc[native.decision_time_utc.ge(START)], thresholds).to_csv(
        output / "binance_fixed_threshold_sweep.csv", index=False)
    return sessions.prepare(hours, OUTPUT)


def finish():
    combos = mixed.run(OUTPUT, OUTPUT / "mixed")
    both = sessions.run(OUTPUT, OUTPUT / "sessions")
    selected = combos.loc[combos.rule_1h.eq("fixed_0.200%") & combos.rule_4h.eq("rolling_10")]
    assert len(selected) == 1
    report = {}
    for key, rows in [("1H", both[both.period == "1H"]), ("4H", both[both.period == "4H"]), ("both", both)]:
        stats = sessions.metrics(rows)
        report[key] = {k: v.item() if isinstance(v, np.generic) else v for k, v in stats.items()}
    assert selected.iloc[0].combined_entries == report["both"]["entries"]
    assert selected.iloc[0].combined_hits == report["both"]["hits"]
    save_json(OUTPUT / "baseline.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, choices=[1, 4], nargs="+", default=[4, 1])
    args = parser.parse_args()
    for hours in args.hours:
        rows = calibrate(hours, *prepare(hours))
        print(hours, sessions.metrics(rows), flush=True)
    if set(args.hours) == {1, 4}:
        finish()


if __name__ == "__main__":
    main()
