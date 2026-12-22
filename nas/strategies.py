"""The two BTC entry strategies selected from the 1h and 4h backtests."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Strategy:
    key: str
    hours: int
    fixed_magnitude_pct: float | None

    @property
    def interval(self):
        return f"{self.hours}h"

    @property
    def calibration_windows(self):
        return 60 * 24 // self.hours

    @property
    def magnitude_mode(self):
        return "fixed" if self.fixed_magnitude_pct is not None else "rolling_10"


STRATEGIES = {
    "BTC-1H": Strategy("BTC-1H", 1, .20),
    "BTC-4H": Strategy("BTC-4H", 4, None),
}


def fit_gate(strategy, calibration):
    """Fit the historical vote/Q20 rule and the selected strategy's magnitude threshold."""
    from scripts.backtest_btc_4h_magnitude import apply, choose
    from scripts.backtest_crypto_4h_baseline import Q20, select
    from scripts.replay_chainlink_midwindow_exit import wilson
    if len(calibration) != strategy.calibration_windows:
        raise ValueError(f"{strategy.key}: incorrect calibration window count")
    base = select(calibration, Q20, min_entries=strategy.calibration_windows // 5)
    if strategy.fixed_magnitude_pct is None:
        config = choose(calibration, "original_q20_plus_anchor_median_pct", .10,
                        {"votes": base["votes"], "gate": base["q20"]})
        threshold = config["threshold"]
        enabled = config["votes"] is not None
    else:
        threshold = strategy.fixed_magnitude_pct
        enabled = True
    mask = apply(calibration, dict(votes=base["votes"] if enabled else None, q20=base["q20"],
                                  metric="anchor_median_pct", threshold=threshold))
    entries = int(mask.sum())
    hits = int((mask & calibration.direction.eq(calibration.actual)).sum())
    return dict(votes=base["votes"], q20=base["q20"], magnitude_pct=threshold,
                magnitude_mode=strategy.magnitude_mode, enabled=enabled,
                calibration_entries=entries, calibration_hits=hits,
                wilson_lower=float(wilson(hits, entries)) if entries else None)


def entry_reason(signal, gate):
    if not gate["enabled"]:
        return "calibration_no_eligible_gate"
    if not signal["unanimous"]:
        return "models_disagree"
    if signal["votes"] < gate["votes"]:
        return "votes_below_threshold"
    if gate["q20"] is not None and signal["q20"] < gate["q20"]:
        return "q20_below_threshold"
    if signal["anchor_median_pct"] < gate["magnitude_pct"]:
        return "magnitude_below_threshold"
    return "passed"
