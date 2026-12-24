"""Offline checks for paired hourly path evaluation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_spot_hourly import ROOT, HOUR, cases, paired_pvalue, read_pair, score, summarize, volatility


class TestCompareHourly(unittest.TestCase):
    def test_opposite_paths_retain_volatility(self):
        paths = np.exp([[0., .01, 0., .01, 0.], [0., -.01, 0., -.01, 0.]])
        self.assertAlmostEqual(volatility(paths), .01 * np.sqrt(4/3))
        self.assertAlmostEqual(volatility(np.ones(5)), 0.)

    def test_exact_paired_test(self):
        self.assertEqual(paired_pvalue(0, 0), 1)
        self.assertEqual(paired_pvalue(2, 2), 1)
        self.assertEqual(paired_pvalue(6, 0), .03125)
        self.assertEqual(paired_pvalue(1, 5), 14/64)

    def test_pairs_and_trailing_baseline(self):
        t = pd.Timestamp("2026-11-01")
        grid = pd.date_range(t - 24*HOUR, t + 4*HOUR, freq="h")
        bars = pd.DataFrame({"close": [100.]*25 + [101., 98., 102., 99.]}, index=grid)
        labels = list(cases(bars, t, t + 4*HOUR, 4))
        (ROOT / "outputs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as temp:
            out = Path(temp)
            (out / "cases").mkdir()
            for model, end in (("kronos", 101.), ("kit", 99.)):
                samples = np.full((2, 4), end)
                records = [dict(model=model, scale="1h", context="native", seed=42,
                                **score(samples, label, "1h", .7)) for label in labels]
                item = dict(close_paths=samples.tolist(), records=records, seconds=1.)
                path = out / "cases" / f"{model}_1h_native_20261101T00.json"
                path.write_text(json.dumps(item))
            cfg = {"paths": 2, "threshold": .7}
            frame = pd.DataFrame(read_pair(out, cfg, bars, t))
            metrics, pairs = summarize(frame)
            self.assertEqual(pairs.only_kronos.tolist(), [1, 0])
            self.assertEqual(pairs.only_kit.tolist(), [0, 1])
            self.assertEqual(metrics.flat_mae.tolist(), [1.]*4)
            self.assertTrue((frame.loc[frame.hours == 4, "vol_trailing"] == 0).all())
            self.assertTrue((frame.loc[frame.hours == 4, "vol_real"] > 0).all())
            with self.assertRaises(ValueError):
                summarize(frame.iloc[:-1])
            item["records"][0]["target"] = 123.
            path.write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                read_pair(out, cfg, bars, t)


if __name__ == "__main__":
    unittest.main()
