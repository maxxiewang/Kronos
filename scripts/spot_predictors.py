"""Official, unmodified inference APIs. Return sampled close paths for the next four hours."""
import json
import sys

import numpy as np
import pandas as pd
import torch

import setup_kit
from prepare_spot_baseline import ROOT, SCALES


def future_times(history, scale, steps):
    return pd.date_range(history.index[-1], periods=steps + 1, freq=f"{SCALES[scale]}min")[1:]


class KronosBase:
    def __init__(self, device):
        sys.path.insert(0, str(ROOT))
        from model import Kronos, KronosPredictor, KronosTokenizer

        base = ROOT / "downloads/pretrained"
        model = Kronos.from_pretrained(str(base / "Kronos-base")).eval()
        tokenizer = KronosTokenizer.from_pretrained(str(base / "Kronos-Tokenizer-base")).eval()
        self.predictor = KronosPredictor(model, tokenizer, device=device, max_context=512)

    @torch.inference_mode()
    def predict(self, history, scale, paths, seed, steps, native):
        n = 240 // SCALES[scale]
        past = history.index.to_series(index=range(len(history)))
        future = pd.Series(future_times(history, scale, n))
        torch.manual_seed(seed)
        # Each batch member is one path. The official sample_count dimension is averaged.
        predictions = self.predictor.predict_batch(
            [history] * paths, [past] * paths, [future] * paths, pred_len=n,
            T=1.0, top_k=0, top_p=0.9, sample_count=1, verbose=False)
        return np.stack([p.close.to_numpy() for p in predictions]).astype(float)


class KiTL:
    def __init__(self, device):
        setup_kit.check_source()
        setup_kit.verify(setup_kit.CHECKPOINT, setup_kit.SHA256)
        sys.path.insert(0, str(setup_kit.SOURCE))
        from kit_v1.infer import load_model_and_config
        from kit_v1.data.normalize import load_stats

        self.stats = load_stats(setup_kit.WEIGHTS / "stats.json")
        self.inst = json.loads((setup_kit.WEIGHTS / "instruments.json").read_text(encoding="utf-8"))["BTCUSDT"]
        self.model, self.cfg = load_model_and_config(str(setup_kit.CHECKPOINT), "tiny", 0)
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, history, scale, paths, seed, steps, native):
        from kit_v1.infer import (denormalize_paths, flow_sample, paths_to_ohlcv,
                                  prepare_inference_window)

        # Keep the trained forecast length even when testing a different context length.
        data = self.cfg.data
        length, horizon = data.window_for(scale)
        if not native:
            length = len(history)
        future = future_times(history, scale, horizon)
        # KiT defaults to skipping weekends if no trading calendar is supplied.
        days = pd.date_range(history.index[0].normalize() - pd.Timedelta(days=1),
                             future[-1].normalize() + pd.Timedelta(days=1), freq="D")
        win = prepare_inference_window(
            history.reset_index(), "crypto", scale, Lc=length, Lh=horizon,
            stats=self.stats, soft_clip_c=data.soft_clip_c, half_life_days=data.vol_ema_half_life_days,
            inst_id=self.inst["vocab_index"], sector_id=self.inst["sector"],
            trading_days=days.to_numpy("datetime64[D]"))
        if win["n_pad"] or not win["future_timestamps"].equals(future):
            raise ValueError("KiT calendar mismatch or padded context")
        samples = flow_sample(
            self.model, win["x_ctx"], win["cond"], Lh=horizon, n_paths=paths, steps=steps,
            generator=torch.Generator().manual_seed(seed), chunk_size=4)
        feats = denormalize_paths(samples, "crypto", scale, self.stats, c=data.soft_clip_c)[0]
        pred = paths_to_ohlcv(feats, win["prev_close"], win["prev_ema"], win["half_life_bars"])
        return pred["close"][:, :240 // SCALES[scale]]
