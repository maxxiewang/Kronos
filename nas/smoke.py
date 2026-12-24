"""Container smoke test for the two independent BTC paper strategies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import numpy as np
import pandas as pd
import requests

from nas import dashboard
from nas.feeds import Feeds,BINANCE,BINANCE_FALLBACK
from nas.inference import opening_features
from nas.storage import Store
from nas.strategies import STRATEGIES,entry_reason
from nas.worker import Worker

BASE=1800000000//14400*14400
OPEN=BASE+3600  # The 4H market starts in an offset UTC hour.
MARKETS={key:dict(slug=f"btc-updown-{strategy.interval}-{OPEN}",asset="BTC",strategy=key,
                  start=OPEN,end=OPEN+strategy.hours*3600,condition=key,
                  tokens={"Up":"up","Down":"down"},closed=False)
         for key,strategy in STRATEGIES.items()}
SEEDS={key:{"gate":dict(start=BASE,end=BASE+30*86400,votes=20,q20=-.25,
                         magnitude_pct=.2 if strategy.hours==1 else .389,
                         magnitude_mode=strategy.magnitude_mode,enabled=True)}
       for key,strategy in STRATEGIES.items()}


class TestFeeds:
    def current_market(self,key,now):
        market=MARKETS[key]
        return market.copy() if market["start"]<=now<market["end"] else None

    def book(self,token):
        return {"bid":.49,"ask":.51}

    def result(self,round_):
        return ("Up" if round_["strategy"]=="BTC-1H" else "Down"),round_["end"]+10


class TestModels:
    def opening(self,feeds,round_):
        return dict(direction="Up",unanimous=True,votes=24,q20=.1,anchor_median_pct=.4,
                    reference_price=100.,models={name:{"direction":"Up","up":24,"down":6}
                    for name in ("mini","small","base")},paths={},last_input_close=round_["start"])

    def calibration_steps(self,feeds,key,start):
        yield
        return dict(votes=24,q20=.1,magnitude_pct=.2 if key=="BTC-1H" else .50,
                    magnitude_mode=STRATEGIES[key].magnitude_mode,enabled=True)


def kline(end):
    return [(end-3600)*1000,"10","11","9","10","1",end*1000-1,"10"]


def test_binance_pagination():
    feeds=Feeds()
    with patch.object(feeds,"get",side_effect=[requests.exceptions.SSLError("TLS connection closed"),[kline(BASE)],[kline(BASE)]]) as get:
        assert len(feeds.candles("BTC","1h",BASE,1))==1
        assert feeds.binance_host==BINANCE_FALLBACK
        assert len(feeds.candles("BTC","1h",BASE,1))==1
        assert [call.args[0] for call in get.call_args_list]==[BINANCE+"/fapi/v1/klines",
            BINANCE_FALLBACK+"/fapi/v1/klines",BINANCE_FALLBACK+"/fapi/v1/klines"]

    def chunk(url,params):
        assert params["limit"]<=1500
        end=(params["endTime"]+1)//1000
        return [kline(end-offset*3600) for offset in range(params["limit"]-1,-1,-1)]

    with patch.object(feeds,"get",side_effect=chunk) as get:
        history=feeds.candles("BTC","1h",BASE,1680)
        assert len(history)==1680 and int(history.available_at_utc.iloc[-1].timestamp())==BASE
        assert [call.args[1]["limit"] for call in get.call_args_list]==[1500,180]


def test_market_windows():
    feeds=Feeds()
    for key,market in MARKETS.items():
        start=pd.Timestamp(market["start"],unit="s",tz="UTC").isoformat()
        end=pd.Timestamp(market["end"],unit="s",tz="UTC").isoformat()
        raw=dict(slug=market["slug"],eventStartTime=start,endDate=end,conditionId=key,closed=False,
                 outcomes=json.dumps(["Up","Down"]),clobTokenIds=json.dumps(["up","down"]))
        response={"events":[dict(startTime=start,endDate=end,markets=[raw])]}
        with patch.object(feeds,"get",return_value=response):
            found=feeds.current_market(key,OPEN+10)
            assert found["start"]==OPEN and found["end"]==market["end"] and found["strategy"]==key
        if key=="BTC-1H":
            raw["slug"]="bitcoin-up-or-down-example-et"
            assert feeds.market_data(raw,key)["start"]==OPEN
            raw["eventStartTime"]=None
            assert feeds.market_data(raw,key,dict(startTime=start,endDate=end))["start"]==OPEN


def test_features_and_gate():
    # Both live timeframes use the original path score and known closing price.
    for strategy in STRATEGIES.values():
        candles=pd.DataFrame({"close":100+np.linspace(0.,1.,240)})
        paths={name:np.tile(np.array([100.,102.,99.,101.5,1.,1.],dtype=np.float32),(1,30,1,1))
               for name in ("mini","small","base")}
        result=opening_features(candles,[240],paths,strategy.hours).iloc[0]
        assert result.unanimous and result.votes==30 and result.q20>0
        assert abs(result.anchor_median_pct-(101.5/101-1)*100)<1e-9
    gate=SEEDS["BTC-1H"]["gate"]
    signal=dict(unanimous=True,votes=20,q20=-.25,anchor_median_pct=.20)
    assert entry_reason(signal,gate)=="passed"
    assert entry_reason({**signal,"anchor_median_pct":.199},gate)=="magnitude_below_threshold"
    assert entry_reason({**signal,"q20":-.26},gate)=="q20_below_threshold"
    assert entry_reason({**signal,"votes":19},gate)=="votes_below_threshold"
    assert entry_reason({**signal,"unanimous":False},gate)=="models_disagree"


def tick(worker,now):
    with patch("nas.worker.time.time",return_value=now):
        worker.tick()


def main():
    test_binance_pagination()
    test_market_windows()
    test_features_and_gate()
    directory=Path("outputs/nas-smoke")
    directory.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        store=Store(Path(temporary)/"skipped.sqlite3")
        worker=Worker(store,TestFeeds(),TestModels(),SEEDS)
        raw=dict(timestamp=str(OPEN*1000),min_order_size="5",bids=[],
                 asks=[dict(price=".55",size="8"),dict(price=".51",size="2")])
        feeds=Feeds()
        with patch.object(feeds,"get",return_value=raw), patch.object(worker.feeds,"book",side_effect=feeds.book) as book, patch("nas.worker.entry_reason",return_value="models_disagree"):
            tick(worker,OPEN+10)
            assert book.call_count==2
        for key,market in MARKETS.items():
            skipped=store.round(market["slug"],key)
            assert not skipped["entered"] and "entry_price" not in skipped
            assert skipped["entry_book"]["asks"]==[[.51,2],[.55,8]]
            assert skipped["entry_book"]["ask"]==.51 and skipped["entry_book"]["bid"] is None
        store.connection.close()
    with TemporaryDirectory(dir=directory) as temporary:
        path=Path(temporary)/"test.sqlite3"
        store=Store(path)
        # A previous BTC 4H record must not block or inflate the new strategy.
        legacy={k:v for k,v in MARKETS["BTC-4H"].items() if k!="strategy"}
        store.save_round({**legacy,"state":"entered","entered":True,"entry_price":.5})
        worker=Worker(store,TestFeeds(),TestModels(),SEEDS)
        tick(worker,OPEN+10)
        for key,market in MARKETS.items():
            first=store.round(market["slug"],key)
            assert first["entered"] and first["entry_price"]==.5 and first["entry_book"]["ask"]==.51
        tick(worker,OPEN+10)
        assert len(store.open_rounds())==3
        store.connection.close()
        store=Store(path)
        worker=Worker(store,TestFeeds(),TestModels(),SEEDS)
        tick(worker,OPEN+3610)
        one=store.round(MARKETS["BTC-1H"]["slug"],"BTC-1H")
        four=store.round(MARKETS["BTC-4H"]["slug"],"BTC-4H")
        assert one["done"] and one["pnl"]==.5 and not four["done"]
        tick(worker,OPEN+14410)
        four=store.round(MARKETS["BTC-4H"]["slug"],"BTC-4H")
        assert four["done"] and four["pnl"]==-.5
        assert len(store.open_rounds())==1 and store.open_rounds()[0].get("strategy") is None
        dashboard.DB_PATH=path
        client=dashboard.app.test_client()
        assert client.get("/status").status_code==200 and client.get("/health").status_code==200
        assert client.get("/static/guanchao.svg").mimetype == "image/svg+xml"
        for url in ("/status", "/llm"):
            html = client.get(url).get_data(as_text=True)
            assert "<title>观潮 · " in html and "/static/guanchao.svg" in html
            assert html.index('href="/llm"') < html.index('href="/status"')
        payload=client.get("/api/status").get_json()
        assert len(payload["rounds"])==2
        assert [(r["strategy"],r["entries"],r["settled"],r["hits"],r["pnl"]) for r in payload["stats"]]==[
            ("BTC-1H",1,1,1,.5),("BTC-4H",1,1,0,-.5)]
        with patch("nas.worker.time.time",return_value=BASE+30*86400):
            assert worker.gate_for("BTC-4H",BASE+30*86400) is None
            worker.advance_calibration()
            assert worker.gate_for("BTC-4H",BASE+30*86400) is None
            worker.advance_calibration()
            gate=worker.gate_for("BTC-4H",BASE+30*86400)
        assert gate["start"]==BASE+30*86400 and gate["magnitude_pct"]==.50
        assert store.gate("BTC-1H")["magnitude_pct"]==.20
        store.connection.close()
    with TemporaryDirectory(dir=directory) as temporary:
        store=Store(Path(temporary)/"error.sqlite3")
        worker=Worker(store,TestFeeds(),TestModels(),SEEDS)
        with patch.object(worker.models,"opening",side_effect=RuntimeError("test TLS error")):
            tick(worker,OPEN+10)
        for key,market in MARKETS.items():
            failed=store.round(market["slug"],key)
            assert failed["state"]=="pending" and failed["opening_last_error"]=="test TLS error"
        tick(worker,OPEN+301)
        for key,market in MARKETS.items():
            missed=store.round(market["slug"],key)
            assert missed["state"]=="skipped" and missed["reason"]=="opening_failed"
        store.connection.close()
    print("NAS smoke passed: BTC 1H and 4H, UTC alignment, paginated candles, independent gates, paper settlement and dashboard.")


if __name__=="__main__":
    main()
