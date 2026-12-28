"""BTC 1H, A/C/E paired replay. No writing to the production database or order service."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import shutil

from nas import llm_predict_fun as pf
from nas.llm_context import MarketFeeds, rising_lows
from nas.llm_input import HOURLY_SYSTEM, messages_for
from nas.llm_store import encode
from scripts.compare_llm_hourly_intervals import (
    RESULT, STRESS, START, FIELDS, MODELS, NOTE, check, execute, save, variant,
)

ACE = RESULT.parent / "ace_BTC_1h_binance_spot_predict_fun_20261219T1200Z_20261226T0600Z_v45"
HOLDOUT = [datetime(2026, 12, 19, 12, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(6)]
STAMP = "%Y%m%dT%HZ"


def load(path):
    return json.loads(path.read_text())


def persist(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"Cached input differs for {path.name}")
    else:
        save(path, value)


def inputs(dt, base):
    c_inputs = variant(base, "C")
    check(dt, {"A": base, "C": c_inputs})
    payload = json.loads(base[1]["content"])
    ctx = payload["context"]
    bars = ctx["bars_oldest_first"]
    original = bars["15m"]
    bars["15m"] = original[-8:]
    if rising_lows(bars["15m"]) != ctx["indicators"]["15m"]["consecutive_higher_lows"]:
        raise ValueError("Shortening the window would change an indicator")
    e_inputs = [base[0], dict(base[1], content=encode(payload))]
    assert [len(bars[key]) for key in ("1h", "15m", "4h")] == [24, 8, 12]
    assert base[0]["content"] == HOURLY_SYSTEM
    assert HOURLY_SYSTEM.replace(NOTE, "") == c_inputs[0]["content"]
    # Reconstruct C from E and A from E, including the exact serialized content.
    expected = json.loads(e_inputs[1]["content"])
    for key in FIELDS:
        del expected["context"][key]["4h"]
    assert encode(expected) == c_inputs[1]["content"]
    bars["15m"] = original[:8] + bars["15m"]
    assert encode(payload) == base[1]["content"]
    return {"A": base, "C": c_inputs, "E": e_inputs}


def make_jobs(dt, base, outcome, src=None):
    dst = ACE / dt.strftime(STAMP)
    dst.mkdir(exist_ok=True, parents=True)
    if (outcome["winner"] not in ("Up", "Down") or
        (outcome["close"] >= outcome["opening"]) != (outcome["winner"] == "Up")):
        raise ValueError("Check the archived official settlement")
    pack = inputs(dt, base)
    persist(dst/"settlement.json", outcome)
    jobs = []
    for arm, msg in pack.items():
        persist(dst/f"input_{arm}.json", msg)
        if src and arm != "E":
            assert load(src/f"input_{arm}.json") == msg
        for model in MODELS:
            for trial in ([1, 2] if dt == START else [1]):
                if src and arm != "E":
                    f = f"{model}_{arm}_{trial}.json"
                    r = load(src/f)
                    assert r["status"] == "ok" and r["served_model"] == MODELS[model]
                    if not (dst/f).exists():
                        shutil.copyfile(src/f, dst/f)
                    assert (dst/f).read_bytes() == (src/f).read_bytes()
                jobs.append((dst, model, arm, trial, msg))
    return jobs


def prior():
    jobs = []
    for path in sorted([*RESULT.glob("2026*T*Z"), *STRESS.glob("2026*T*Z")]):
        dt = datetime.strptime(path.name, STAMP).replace(tzinfo=timezone.utc)
        jobs.extend(make_jobs(dt, load(path/"input_A.json"), load(path/"settlement.json"), path))
    assert len(jobs) == 66
    return jobs


def new_rounds():
    feeds = MarketFeeds()
    jobs = []
    for dt in HOLDOUT:
        folder = ACE / dt.strftime(STAMP)
        if (folder/"input_A.json").exists():
            base = load(folder/"input_A.json")
            outcome = load(folder/"settlement.json")
        else:
            start = int(dt.timestamp())
            assert datetime.now(timezone.utc).timestamp() > start + 3600
            market, _, winner = pf.fetch_round(feeds.session, start, pf.HOUR)
            ctx = feeds.context(start, period=pf.HOUR)
            base = messages_for(market, ctx)
            outcome = dict(winner=winner, opening=market.get("priceToBeat"), close=market.get("finalPrice"),
                           url="https://predict.fun/market/"+market["event_slug"])
        jobs.extend(make_jobs(dt, base, outcome))
        print(folder.name, "verified A/C/E", flush=True)
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=["prior", "new"])
    parser.add_argument("--call-models", action="store_true", help="Request missing responses (22 prior, 36 new)")
    args = parser.parse_args()
    items = prior() if args.batch == "prior" else new_rounds()
    out = ACE / args.batch
    out.mkdir(parents=True, exist_ok=True)
    execute(items, args.call_models, out)
