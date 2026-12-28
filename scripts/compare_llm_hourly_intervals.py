"""Offline BTC 1H interval ablation. Reuse v4.5 input/answers, never load trading services."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import random
import shutil

from nas import llm_predict_fun as pf
from nas.llm_context import MarketFeeds, rising_lows
from nas.llm_input import HOURLY_SYSTEM, messages_for
from nas.llm_store import encode
from scripts.compare_llm_candle_inputs import MODELS, ROOT, OUT, START, ROUNDS, run, save, summarize

RESULT = OUT.with_name(OUT.name.replace("ab_BTC", "abcd_BTC").replace("_structure","_intervals"))
STRESS = RESULT.with_name(RESULT.name.replace('20261225T0000Z_20261226T0600Z','20261222T0000Z_20261224T2200Z')+'_conflict')
NOTE = "4h K 线从本场开盘向前划分。"
FIELDS = ("bars_oldest_first","indicators","environment","range_position_pct",
          "spot_taker_buy_pct","perp_taker_buy_pct","oi_change_pct")
LENGTHS = {"A":{"15m":16,"1h":24,"4h":12}, "B":{"15m":16,"1h":24},
           "C":{"15m":8,"1h":24}, "D":{"1h":24}}


def variant(base, arm):
    if arm == "A":
        return base
    system,user=base
    payload=json.loads(user["content"])
    c=payload["context"]
    for key in FIELDS:
        del c[key]["4h"]
    if arm == "C":
        short=c["bars_oldest_first"]["15m"][-8:]
        c["bars_oldest_first"]["15m"]=short
        c["indicators"]["15m"]["consecutive_higher_lows"]=rising_lows(short)
    if arm=="D":
        for key in ("bars_oldest_first","indicators","spot_taker_buy_pct","perp_taker_buy_pct","oi_change_pct"):
            del c[key]["15m"]
    return [dict(system,content=system["content"].replace(NOTE,"")),dict(user,content=encode(payload))]


def check(dt, inputs):
    base=json.loads(inputs["A"][1]["content"])
    if inputs["A"][0]["content"] != HOURLY_SYSTEM or HOURLY_SYSTEM.count(NOTE)!=1:
        raise ValueError("Recheck against archived v4.5-1h system prompt")
    if (datetime.fromisoformat(base["task"]["start"])!=dt or
        base["context"]["bars_end_utc"]!=dt.timestamp() or
        set(base["task"])!={"slug","strategy","resolution_source","start","end","horizon_hours","platform","market_id"}):
        raise ValueError("Unexpected task or cutoff")
    for arm,msg in inputs.items():
        payload=json.loads(msg[1]["content"])
        c=payload["context"]
        orig=base["context"]
        assert payload["task"]==base["task"] and c.keys()==orig.keys()
        assert {k:len(v) for k,v in c["bars_oldest_first"].items()}==LENGTHS[arm]
        assert msg[0]["content"]==(HOURLY_SYSTEM if arm=="A" else HOURLY_SYSTEM.replace(NOTE,""))
        for key in c:
            if key not in FIELDS:
                assert c[key]==orig[key]
                continue
            for period,value in orig[key].items():
                if period in ('4h','15m') and period not in LENGTHS[arm]:
                    assert period not in c[key]
                elif period=='15m' and arm=='C' and key=="bars_oldest_first":
                    assert c[key][period]==value[-8:]
                elif period=='15m' and arm=='C' and key=="indicators":
                    assert c[key][period]==dict(value,consecutive_higher_lows=min(value['consecutive_higher_lows'],7))
                else:
                    assert c[key][period]==value
        assert all(c[k]['1h']==orig[k]['1h'] for k in FIELDS if '1h' in orig[k])
        if arm!="A":
            assert '"4h"' not in msg[1]["content"]
        if arm=="D":
            assert '"15m"' not in msg[1]["content"]


def prepare(src, folder, dt, reuse=True):
    folder.mkdir(exist_ok=True,parents=True)
    inp=json.loads((src/"original.json").read_text())
    pack={key:variant(inp,key) for key in LENGTHS}
    check(dt,pack)
    settlement=json.loads((src/"settlement.json").read_text())
    if settlement.get('winner') not in ('Up','Down'):
        raise ValueError("Need official result")
    for file,data in [('settlement.json',settlement)]+[(f"input_{key}.json",val) for key,val in pack.items()]:
        path=folder/file
        if path.exists() and json.loads(path.read_text())!=data:
            raise ValueError("Changed scenario, use new directory")
        if not path.exists():
            save(path,data)
    if reuse:
        for model in MODELS:
            for trial in ([1,2] if dt==START else [1]):
                file=f"{model}_A_{trial}.json"
                obj=json.loads((src/file).read_text())
                if obj['model']!=MODELS[model] or obj['status']!='ok':
                    raise ValueError("Missing valid cached A response")
                if not (folder/file).exists():
                    shutil.copyfile(src/file,folder/file)
                assert (folder/file).read_bytes()==(src/file).read_bytes()
    return pack


def plan():
    jobs=[]
    for dt in ROUNDS:
        name=dt.strftime('%Y%m%dT%HZ')
        folder=RESULT/name
        pack=prepare(OUT/name,folder,dt)
        for trial in ([1,2] if dt==START else [1]):
            for model in MODELS:
                jobs.extend((folder,model,arm,trial,pack[arm]) for arm in LENGTHS)
    return jobs


def conflict_times():
    """Last eligible example of each group, at least four hours apart. No target bars used."""
    import pandas as pd
    root = ROOT / "data/raw/binance/spot/1m/BTCUSDT"
    files = [root / f"BTCUSDT-1m-2026-12-{day}-data-api.json" for day in range(19, 25)]
    bar = pd.DataFrame([row for f in files for row in json.loads(f.read_text())])
    bar.index=pd.to_datetime(bar[0],unit="ms",utc=True)
    bar=bar.loc[:"2026-12-24",[1,4]].astype(float)
    assert bar.index.equals(pd.date_range("2026-12-19","2026-12-25",freq="min",tz="UTC",inclusive="left"))
    h=bar.resample("h",label="right").agg({1:"first",4:"last"})
    ema=h[4].ewm(span=20,adjust=False).mean()
    chosen={}
    for t in h.loc["2026-12-22":"2026-12-24"].index[::-1]:
        c=h.loc[t,4]
        four=c>h.loc[t-pd.Timedelta("3h"),1]
        if (c>ema[t])==four or any(abs(t-u)<pd.Timedelta("4h") for u in chosen.values()):
            continue
        pair=(four,(c>h.loc[t,1])==(c>bar.loc[t-pd.Timedelta("15min"),1]))
        chosen.setdefault(pair,t)
    assert len(chosen)==4
    return {dt.to_pydatetime():pair for pair,dt in chosen.items()}


def stress_plan():
    jobs=[]
    feeds=MarketFeeds()
    times=conflict_times()
    for dt,pair in times.items():
        folder=STRESS/dt.strftime("%Y%m%dT%HZ")
        folder.mkdir(exist_ok=True,parents=True)
        if not (folder/"original.json").exists():
            start=int(dt.timestamp())
            assert dt.tzinfo is not None and start+3600 < datetime.now(timezone.utc).timestamp()
            market,_,winner=pf.fetch_round(feeds.session,start,pf.HOUR)
            if winner not in ("Up","Down"):
                raise ValueError("Unsettled round")
            ctx=feeds.context(start,period=pf.HOUR)
            inputs=messages_for(market,ctx)
            save(folder/"settlement.json",dict(winner=winner,opening=market.get("priceToBeat"),
                 close=market.get("finalPrice"),url="https://predict.fun/market/"+market["event_slug"]))
            save(folder/"original.json",inputs)
        pack=prepare(folder,folder,dt,reuse=False)
        c=json.loads(pack["A"][1]["content"])["context"]
        bars=c["bars_oldest_first"]
        rose={k:v[-1][3]>v[-1][0] for k,v in bars.items()}
        assert (rose["4h"],rose["1h"]==rose["15m"])==pair
        assert (bars["1h"][-1][3]>c["indicators"]["1h"]["ema20"][-1])!=pair[0]
        print(folder.name,"4h vs EMA20 conflict verified",flush=True)
        for model in MODELS:
            jobs.extend((folder,model,arm,1,pack[arm]) for arm in LENGTHS)
    return jobs


def execute(jobs, call, out):
    todo=[j for j in jobs if not (j[0]/f"{j[1]}_{j[2]}_{j[3]}.json").exists()]
    random.Random(262612).shuffle(todo)
    todo.sort(key=lambda j:(j[3],j[1]!="glm"))
    print(f"verified {len(jobs)} inputs, {len(todo)} missing responses")
    if call:
        config = {k: v.strip().strip('"').strip("'") for k,v in
                  (line.split("=",1) for line in (ROOT/"nas/llm.env").read_text().splitlines()
                   if line.startswith(("LLM_BASE_URL=","LLM_API_KEY=","LLM_MODELS=")))}
        if (config["LLM_BASE_URL"].rstrip("/")!="https://tokenhub.tencentmaas.com/v1"
                or not config["LLM_API_KEY"] or not set(MODELS.values())<=set(config["LLM_MODELS"].split(","))):
            raise ValueError("Check the two configured models and gateway")
        with ThreadPoolExecutor(max_workers=3) as g, ThreadPoolExecutor(max_workers=3) as d:
            futures=[(g if job[1]=="glm" else d).submit(run,job,config) for job in todo]
            for f in futures:
                f.result()
    summarize(jobs,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-models",action='store_true',help="Request 42 missing B/C/D answers, or 32 A/B/C/D with --conflict")
    parser.add_argument("--conflict",action="store_true",help="Use 4 independent rounds where 4H and 1H EMA20 disagree")
    args=parser.parse_args()
    if args.conflict:
        execute(stress_plan(),args.call_models,STRESS)
    else:
        execute(plan(),args.call_models,RESULT)
