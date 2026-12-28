"""Paired BTC 1H input experiment. No live worker, order book, or trading database."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import time

import requests

from nas import llm_predict_fun as pf
from nas.llm_context import MarketFeeds
from nas.llm_input import VERSIONS, messages_for
from nas.llm_response import validate
from nas.llm_store import encode


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/llm/ab_BTC_1h_binance_spot_predict_fun_20261225T0000Z_20261226T0600Z_v45_structure"
TIME_OUT = OUT.with_name(OUT.name.replace("_structure", "_time_only"))
MODELS = {"glm": "glm-5.3-flash", "deepseek": "deepseek/deepseek-flash"}
START = datetime(2026, 12, 26, 6, tzinfo=timezone.utc)
ROUNDS = [START - timedelta(hours=6*i) for i in range(6)]
OLD = "consecutive_higher_lows 为截至 T 连续低点抬高的次数，不能把总体回升说成持续抬高。"
NEW = ("每行首列为开盘时间（UTC）。shape 按旧到新列出各周期最后四根，实体、上影、下影占本根高低差的百分比"
       "（零振幅为 null），高、低点变化分别为本根减前一根同周期的最高、最低价，单位 USDT。")


def shape(row, prev):
    o, h, l, c, _ = row
    parts = [abs(c-o), h-max(o,c), min(o,c)-l]
    ratios = [round(100*p/(h-l), 2) for p in parts] if h > l else [None]*3
    return [*ratios, round(h-prev[1], 2), round(l-prev[2], 2)]


def candidate(original, *, time_only=False):
    system, user = original
    payload = json.loads(user["content"])
    task, context = payload["task"], payload["context"]
    end = datetime.fromisoformat(task["start"])
    if task["strategy"] != pf.HOUR or system["content"].count(OLD) != 1:
        raise ValueError("Expected production btc-v4.5-1h")
    if end.timestamp() != context["bars_end_utc"] or context["source"] != "Binance Spot BTCUSDT":
        raise ValueError("Unexpected source or cutoff")
    context["columns"] = "open_utc " + context["columns"]
    if not time_only:
        context["shape_columns"] = "offset body_pct upper_wick_pct lower_wick_pct high_delta low_delta"
        context["shape"] = {}
    for key, minutes in (("15m", 15), ("1h", 60), ("4h", 240)):
        rows = context["bars_oldest_first"][key]
        if not time_only:
            context["indicators"][key].pop("consecutive_higher_lows")
        if not time_only and key in ("15m", "1h"):
            context["shape"][key] = [
                [offset, *shape(rows[i], rows[i-1])]
                for i, offset in zip(range(-4, 0), context["indicator_offsets"], strict=True)]
        context["bars_oldest_first"][key] = [
            [(end - timedelta(minutes=minutes*(len(rows)-i))).strftime("%m-%d %H:%M"), *row]
            for i, row in enumerate(rows)]
    header = system if time_only else dict(system, content=system["content"].replace(OLD, NEW))
    return [header, dict(user, content=encode(payload))]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def prepare(dt, feeds):
    folder = OUT / dt.strftime("%Y%m%dT%HZ")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "original.json"
    if not path.exists():
        start = int(dt.timestamp())
        if VERSIONS[pf.HOUR] != "btc-v4.5-1h" or time.time() < start+3600:
            raise ValueError("Only replay completed v4.5 rounds")
        market, _, winner = pf.fetch_round(feeds.session, start, pf.HOUR)
        inputs = messages_for(market, feeds.context(start, period=pf.HOUR))
        save(folder / "settlement.json", dict(winner=winner, opening=market.get("priceToBeat"),
             close=market.get("finalPrice"), url="https://predict.fun/market/"+market["event_slug"]))
        save(path, inputs)
    base = json.loads(path.read_text())
    if datetime.fromisoformat(json.loads(base[1]["content"])["task"]["start"]) != dt:
        raise ValueError("Cached input is for a different round")
    variants = {"A": base, "B": candidate(base)}
    other = folder / "candidate.json"
    if other.exists() and json.loads(other.read_text()) != variants["B"]:
        raise ValueError("Use a fresh output directory for changed inputs")
    save(other, variants["B"])
    return folder, variants


def prepare_time_only(dt):
    """Reuse the actual A answers, with no extra model calls on the production arm."""
    name = dt.strftime("%Y%m%dT%HZ")
    src, folder = OUT / name, TIME_OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    base = json.loads((src / "original.json").read_text())
    if datetime.fromisoformat(json.loads(base[1]["content"])["task"]["start"]) != dt:
        raise ValueError("Wrong baseline timestamp")
    stamped = candidate(base, time_only=True)
    for f in ("original.json", "settlement.json", "timestamped.json"):
        target = folder / f
        data = stamped if f == "timestamped.json" else json.loads((src / f).read_text())
        if target.exists() and json.loads(target.read_text()) != data:
            raise ValueError("Mismatched cached input or settlement")
        save(target, data)
    for model in MODELS:
        for trial in ([1, 2] if dt == START else [1]):
            source = src / f"{model}_A_{trial}.json"
            answer = json.loads(source.read_text())
            if answer["status"] != "ok" or answer["model"] != MODELS[model]:
                raise ValueError("Missing valid A completion")
            shutil.copyfile(source, folder / source.name)
    return folder, {"A": base, "T": stamped}


def run(job, config):
    folder, name, arm, trial, messages = job
    path = folder / f"{name}_{arm}_{trial}.json"
    if path.exists():
        return
    start = time.monotonic()
    record = dict(model=MODELS[name], arm=arm, trial=trial, status="error")
    try:
        for wait in (0, 10, 30):
            time.sleep(wait)
            reply = requests.post(config["LLM_BASE_URL"].rstrip("/")+"/chat/completions",
                                  headers={"Authorization":"Bearer "+config["LLM_API_KEY"]},
                                  json=dict(model=MODELS[name], messages=messages),
                                  timeout=(15, 600), allow_redirects=False)
            if reply.status_code != 429:
                break
        record["http"] = reply.status_code
        reply.raise_for_status()
        data = reply.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        record.update(status="invalid", content=content, usage=data.get("usage"),
                      finish_reason=choice.get("finish_reason"), served_model=data.get("model"))
        decision, confidence, reason, bias = validate(content)
        record.update(status="ok", decision=decision, bias=bias, confidence=confidence, reason=reason)
    except (requests.RequestException, IndexError, KeyError, TypeError, ValueError) as exc:
        record["error"] = type(exc).__name__
    record["seconds"] = round(time.monotonic()-start, 2)
    save(path, record)
    print(folder.name, path.name, record["status"], record.get("http"), record["seconds"], flush=True)


def summarize(jobs, out=OUT):
    """Join outcomes only after inference. The second pass is never a new event."""
    rows = []
    for folder, name, arm, trial, _ in jobs:
        path = folder / f"{name}_{arm}_{trial}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        data = json.loads((folder / "settlement.json").read_text())
        winner = (data["winner"] or "").upper()
        reason = r.get("reason", "")
        decision = r.get("decision")
        usage = r.get("usage") or {}
        rows.append(dict(start_utc=folder.name, model=name, variant=arm, trial=trial,
                         status=r["status"], decision=decision, bias=r.get("bias"), winner=winner,
                         correct=int(decision == winner) if winner and decision in ("UP", "DOWN") else None,
                         mentions_body_or_wick=int(bool(re.search("上影|下影|影线|实体", reason))),
                         prompt_tokens=usage.get("prompt_tokens"), total_tokens=usage.get("total_tokens"),
                         seconds=r["seconds"], reason=reason, market=data["url"]))
    if rows:
        with (out / "responses.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-models", action="store_true", help="Submit up to 28 paid completions, 14 with --time-only")
    parser.add_argument("--time-only", action="store_true", help="Compare timestamps only to cached A responses")
    args = parser.parse_args()
    feeds = MarketFeeds()
    scenarios = [prepare_time_only(dt) if args.time_only else prepare(dt, feeds) for dt in ROUNDS]
    jobs = []
    for i, (folder, versions) in enumerate([*scenarios, scenarios[0]]):
        trial = 1 if i < len(scenarios) else 2
        for j, name in enumerate(MODELS):
            order = "AT" if args.time_only else ("AB" if (i+j+trial)%2 else "BA")
            jobs.extend((folder, name, arm, trial, versions[arm]) for arm in order)
    if args.call_models:
        config = {k: v.strip().strip('"').strip("'") for k,v in
                  (line.split("=", 1) for line in (ROOT/"nas/llm.env").read_text().splitlines()
                   if line.startswith(("LLM_BASE_URL=", "LLM_API_KEY=", "LLM_MODELS=")))}
        if (config["LLM_BASE_URL"].rstrip("/") != "https://tokenhub.tencentmaas.com/v1"
                or not config["LLM_API_KEY"] or not set(MODELS.values()) <= set(config["LLM_MODELS"].split(","))):
            raise ValueError("Check the two configured models and gateway")
        with ThreadPoolExecutor(max_workers=4) as pool:
            active = [job for job in jobs if not args.time_only or job[2] == "T"]
            list(pool.map(lambda job: run(job, config), active))
    summarize(jobs, TIME_OUT if args.time_only else OUT)


if __name__ == "__main__":
    main()
