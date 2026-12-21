"""Container smoke test for database, dashboard, restart and paper lifecycle."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import requests

from nas import dashboard
from nas.feeds import Feeds,BINANCE,BINANCE_FALLBACK
from nas.storage import Store
from nas.worker import Worker

BASE = 1800000000 // 14400 * 14400
MARKET = {
    "slug": f"btc-updown-4h-{BASE+14400}", "asset": "BTC",
    "start": BASE+14400, "end": BASE+28800,
    "condition": "test", "tokens": {"Up":"up","Down":"down"}, "closed":False,
}


class TestFeeds:
    def current_market(self, asset, now):
        return MARKET.copy() if MARKET["start"] <= now < MARKET["end"] else None

    def book(self, token):
        return {"bid": .49, "ask": .51}

    def checkpoint_price(self, round_, now):
        return {"price": .8, "available_at": round_["start"]+3660}

    def result(self, round_):
        return "Down", round_["end"]+10


class TestModels:
    def opening(self, feeds, round_):
        return dict(direction="Up",unanimous=True,votes=24,q20=.1,
                    models={name:{"direction":"Up","up":24,"down":6} for name in ("mini","small","base")},
                    paths={},last_input_close=round_["start"])

    def reestimate(self, feeds, round_):
        return dict(features=[.1,24,.1,.4],raw_probability=.4,paths={})

    def calibrate(self, feeds, asset, start):
        return dict(votes=24,q20=.1,calibration_entries=120,calibration_hits=65,wilson_lower=.45)

def test_binance_fallback():
    feeds=Feeds()
    end=BASE
    row=[(end-3600)*1000,"10","11","9","10","1",end*1000-1,"10"]
    with patch.object(feeds,"get",side_effect=[requests.exceptions.SSLError("TLS connection closed"),[row],[row]]) as get:
        assert len(feeds.candles("BTC","1h",end,1))==1
        assert feeds.binance_host==BINANCE_FALLBACK
        assert len(feeds.candles("HYPE","1h",end,1))==1
        assert [call.args[0] for call in get.call_args_list]==[
            BINANCE+"/fapi/v1/klines",BINANCE_FALLBACK+"/fapi/v1/klines",BINANCE_FALLBACK+"/fapi/v1/klines"]


def tick(worker,now):
    with patch("nas.worker.time.time",return_value=now):
        worker.tick()


def main():
    test_binance_fallback()
    directory=Path("outputs/nas-smoke")
    directory.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        path=Path(temporary)/"test.sqlite3"
        store=Store(path)
        seeds={"BTC":{"gate":{"start":BASE,"end":BASE+30*86400,"votes":20,"q20":None},
               "exit_samples":[dict(slug=f"sample-{i}",decision=BASE-i*3600-14400,
                    resolved=BASE-i*3600-1,price=.8,payout=0,features=[.1,24,.1,.4])
                    for i in range(60)]}}
        worker=Worker(("BTC",),store,TestFeeds(),TestModels(),seeds)
        tick(worker,MARKET["start"]+10)
        first=store.round(MARKET["slug"])
        assert first["entered"] and first["entry_price"]==.5 and first["entry_book"]["ask"]==.51
        tick(worker,MARKET["start"]+10)
        assert len(store.open_rounds())==1
        # Reopen the same database as the process would do after a restart.
        store.connection.close()
        store=Store(path)
        worker=Worker(("BTC",),store,TestFeeds(),TestModels(),seeds)
        tick(worker,MARKET["start"]+3665)
        checkpoint=store.round(MARKET["slug"])
        assert checkpoint["checkpoint_done"] and checkpoint["exit_price"]==.8
        assert checkpoint["exit_calibration_count"]==60
        tick(worker,MARKET["end"]+30)
        final=store.round(MARKET["slug"])
        assert final["done"] and final["winner"]=="Down"
        assert abs(final["pnl"]-.3)<1e-9 and final["hold_pnl"]==-.5
        assert not store.open_rounds()
        dashboard.DB_PATH=path
        client=dashboard.app.test_client()
        assert client.get("/").status_code==200 and client.get("/health").status_code==200
        page=client.get("/status")
        assert page.status_code==200 and b'/static/favicon.png' in page.data
        favicon=client.get("/static/favicon.png")
        assert favicon.status_code==200 and favicon.mimetype=="image/png"
        payload=client.get("/api/status").get_json()
        assert payload["stats"][0]["entries"]==1 and payload["stats"][0]["settled"]==1
        assert abs(payload["stats"][0]["pnl"]-.3)<1e-9
        with patch("nas.worker.time.time",return_value=BASE+30*86400):
            gate=worker.gate_for("BTC",BASE+30*86400)
        assert gate["start"]==BASE+30*86400 and gate["votes"]==24
        store.connection.close()
    with TemporaryDirectory(dir=directory) as temporary:
        store=Store(Path(temporary)/"error.sqlite3")
        worker=Worker(("BTC",),store,TestFeeds(),TestModels(),seeds)
        with patch.object(worker.models,"opening",side_effect=RuntimeError("test TLS error")):
            tick(worker,MARKET["start"]+10)
        failed=store.round(MARKET["slug"])
        assert failed["state"]=="pending" and failed["opening_attempts"]==1
        assert failed["opening_last_error"]=="test TLS error"
        tick(worker,MARKET["start"]+301)
        missed=store.round(MARKET["slug"])
        assert missed["state"]=="skipped" and missed["reason"]=="opening_failed"
        assert missed["opening_last_error"]=="test TLS error"
        store.connection.close()
    print("NAS smoke test passed: dashboard, persistence, paper entry, checkpoint exit, settlement and rolling gate.")


if __name__=="__main__":
    main()
