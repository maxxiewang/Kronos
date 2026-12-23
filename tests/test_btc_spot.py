"""Small offline checks for UTC, look-ahead and paired baseline scores."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from backtest_btc_spot import MODELS, ROOT, cases, execute, history_at, references, score
from prepare_spot_baseline import aggregate
from spot_predictors import future_times


class TestBTCSpot(unittest.TestCase):
    def setUp(self):
        self.t = pd.Timestamp("2026-11-01")
        times = pd.date_range("2026-10-31", periods=48 * 60, freq="min", name="datetime")
        price = np.arange(len(times)) + 100.0
        self.minutes = pd.DataFrame(dict(open=price, high=price+1, low=price-1, close=price,
                                         volume=2.0, amount=price*2), index=times)
        self.bars = aggregate(self.minutes, 60)

    def test_minute_boundary(self):
        quarter = aggregate(self.minutes, 15)
        self.assertEqual(self.bars.at[self.t, "close"], self.minutes.close.iloc[1439])
        self.assertEqual(quarter.at[self.t, "close"], self.bars.at[self.t, "close"])
        self.assertEqual(quarter.at[self.t, "volume"], 30)
        self.assertEqual(self.bars.at[self.t, "amount"], self.minutes.amount.iloc[1380:1440].sum())
        with self.assertRaises(ValueError):
            aggregate(self.minutes.drop(self.minutes.index[12]), 15)

    def test_history_never_sees_target(self):
        past = history_at(self.bars, self.t, 12).copy()
        self.bars.loc[self.bars.index > self.t, "close"] = 0
        pd.testing.assert_frame_equal(past, history_at(self.bars, self.t, 12))
        self.assertEqual(future_times(past, "1h", 4)[0], pd.Timestamp("2026-11-01 01:00"))
        with self.assertRaises(ValueError):
            history_at(self.bars, self.t, 25)

    def test_targets_and_cutoff(self):
        labels = list(cases(self.bars, self.t, self.t + pd.Timedelta(hours=8), 4))
        self.assertEqual([x["hours"] for x in labels], [1, 4, 1, 4])
        self.assertEqual([x["target"] - x["price"] for x in labels], [60, 240, 60, 240])
        with self.assertRaises(ValueError):
            list(cases(self.bars, pd.Timestamp("2025-12-31"), self.t, 4))

    def test_path_probability(self):
        paths = np.full((4, 16), 99.)
        paths[:3, 3] = 101
        case = dict(hours=1, price=100., target=101., up=1)
        record = score(paths, case, "15m", .7)
        self.assertEqual(record["p_up"], .75)
        self.assertEqual(record["brier"], .0625)
        self.assertEqual(record["hit"], 1)
        self.assertTrue(record["high"])
        self.assertEqual(score(paths, dict(case, hours=4), "15m", .7)["p_up"], 0)

    def test_incremental_pairs_and_resume(self):
        args = SimpleNamespace(scales=["1h"], windows=["native"], models=["kronos", "kit"],
                               seed=42, device="cpu", paths=4, steps=32, threshold=.7)
        bars = self.bars.reindex(pd.date_range(end=self.t + pd.Timedelta(hours=28),
                                               periods=550, freq="h")).ffill().bfill()
        labels = list(cases(bars, self.t, self.t + pd.Timedelta(hours=28), 4))
        self.assertEqual(references(labels).n.tolist(), [7, 7])
        calls = []
        (ROOT / "outputs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as folder:
            out = Path(folder)

            class Stub:
                def __init__(self, device):
                    pass

                def predict(self, history, scale, paths, seed, steps, native):
                    calls.append(history.index[-1])
                    if len(calls) == 7:
                        (out / "PAUSE").touch()
                    return np.full((paths, 4), history.close.iloc[-1] + 1)

            with patch.dict(MODELS, dict(kronos=Stub, kit=Stub)):
                execute(args, {"1h": bars}, labels, out)
                status = json.loads((out / "progress.json").read_text())
                self.assertEqual((status["state"], status["completed"], status["paired"]),
                                 ("paused", 7, 1))
                self.assertEqual(pd.read_csv(out / "summary.csv").n.tolist(), [1]*4)
                (out / "PAUSE").unlink()
                execute(args, {"1h": bars}, labels, out)
                self.assertEqual(len(calls), 14)
                self.assertEqual(pd.read_csv(out / "summary.csv").n.tolist(), [7]*4)
                self.assertEqual(json.loads((out / "progress.json").read_text())["state"], "complete")


if __name__ == "__main__":
    unittest.main()
