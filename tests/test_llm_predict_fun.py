import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from nas import llm_predict_fun as pf
from nas.dashboard import app, predict_link
from nas.llm_input import messages_for
from nas.llm_context import MarketFeeds
from nas.llm_store import dashboard, open_store
from nas.llm_worker import settle, tick
if __package__:
    from .test_llm_service import Fixture
else:
    from test_llm_service import Fixture

START = 1798099200
SLUG = "btc-updown-4h-1798099200"


def page(done=False, period=pf.PERIOD):
    slug = pf.event_slug(START,period)
    hourly = period == pf.HOUR
    market_id = "41" if hourly else "42"
    category = dict(slug=slug, startsAt="2026-12-24T08:00:00Z",
                    endsAt="2026-12-24T09:00:00Z" if hourly else "2026-12-24T12:00:00Z",
                    status="RESOLVED" if done else "OPEN", marketVariant="CRYPTO_UP_DOWN",
                    resolutionProvider="ATLAS", description="greater than or equal " + pf.SOURCE,
                    marketData=[dict(marketId="42", priceFeedSymbol="BTCUSDT", priceFeedProvider="ATLAS",
                                     priceFeedId="1090", startPrice=100, startPricePublishTime="2026-12-24T08:00:00Z")])
    if hourly:
        category.update(resolutionProvider="THREE_PO",
                        description="Binance BTC/USDT 1 hour greater than or equal "+pf.SPOT)
        category["marketData"][0].update(marketId=market_id,priceFeedProvider="BINANCE",
            priceFeedId="1",startPricePublishTime=None,endPricePublishTime=None,
            endPrice=101 if done else None)
    nodes = [dict(index=1, name="Up", id="1", status="LOST" if done else None),
             dict(index=2, name="Down", id="2", status="WON" if done else None)]
    market = dict(id=market_id, category=dict(id=slug), isTradingEnabled=True,
                  status="RESOLVED" if done else "REGISTERED", resolution=nodes[1] if done else None,
                  outcomes=dict(edges=[dict(node=x) for x in nodes]))
    data = json.dumps([{"state":{"data":x}} for x in (category, market)], separators=(",", ":"))
    return "".join("<script>self.__next_f.push([1,"+json.dumps(part)+"])</script>"
                   for part in (data[:57], data[57:]))


def hourly(done=False):
    return page(done, pf.HOUR)


class Shifted(Fixture):
    current_market = MarketFeeds.current_market
    result = MarketFeeds.result

    def futures(self, path, **params):
        rows = super().futures(path, **params)
        if params.get("interval") == "1h":
            for row in rows:
                price = 50000+(row[0]//3600000-START//3600)
                row[1:5] = [price,price+2,price-2,price+1]
        return rows


class PredictFunTests(unittest.TestCase):
    def test_round_identity(self):
        info, active, winner = pf.parse_round(page(), START)
        self.assertTrue(active)
        self.assertIsNone(winner)
        self.assertEqual(info["priceToBeat"], 100)
        for invalid in ("", page().replace("1090", "1000"), page().replace("12:00:", "13:00:"),
                        page().replace("BTCUSDT", "ETHUSDT")):
            with self.assertRaises(ValueError):
                pf.parse_round(invalid, START)
        with self.assertRaises(ValueError):
            pf.parse_round(page(), START+3600)
        with self.assertRaises(ValueError):
            messages_for(info, Shifted().context(START+3600))
        with self.assertRaises(ValueError):
            messages_for(dict(info, strategy="BTC-4H"), Shifted().context(START))
        session = Mock()
        session.get.return_value.text = page(True)
        with self.assertRaises(ValueError):
            pf.result(session, dict(info, market_id="99"))

    @patch.dict("os.environ", clear=True, LLM_API_KEY="mock", LLM_MODELS="model",
                LLM_BASE_URL="https://example.invalid")
    @patch("nas.llm_worker.requests.post")
    def test_both_predict_periods_and_official_settlement(self, post):
        post.return_value.json.return_value = {"choices":[{"message":{"content":
            json.dumps(dict(bias="UP", decision="UP", reason="test"))}}]}
        post.return_value.text = json.dumps(post.return_value.json.return_value)
        feeds = Shifted()
        feeds.session = Mock()
        done = False
        def response(url, **kwargs):
            self.assertTrue(url.startswith("https://predict.fun/market/"))
            return Mock(text=page(done) if url.endswith(SLUG) else hourly(done))
        feeds.session.get.side_effect = response
        root = Path(__file__).resolve().parents[1]/"outputs/llm"
        root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"check.db"
            db = open_store(path)
            with patch("nas.llm_worker.public_feeds") as client:
                client.return_value.book.return_value = None
                with patch("nas.llm_worker.time.time",return_value=START+2):
                    for _ in range(2):
                        self.assertIsNone(tick(db, feeds, ["model"], START))
                self.assertEqual(post.call_count, 2)
                self.assertEqual(client.return_value.book.call_count, 2)
            self.assertEqual(feeds.session.get.call_count, 2)
            self.assertEqual(dict(db.execute("SELECT period,version FROM markets")),
                             {pf.HOUR: "btc-v4.4-1h", pf.PERIOD: "btc-v4.2"})
            prompts = {r["period"]:json.loads(r["prompt"]) for r in db.execute("SELECT * FROM markets")}
            self.assertEqual(set(prompts),{pf.HOUR,pf.PERIOD})
            self.assertIn("Atlas",prompts[pf.PERIOD][0]["content"])
            self.assertIn("Binance 现货",prompts[pf.HOUR][0]["content"])
            self.assertNotIn("Polymarket",str(prompts))
            for period, counts in [(pf.HOUR, {"15m":16, "1h":24, "4h":12}),
                                   (pf.PERIOD, {"5m":12, "15m":16, "1h":24, "4h":18})]:
                context = json.loads(prompts[period][1]["content"])["context"]
                self.assertEqual({k:len(v) for k,v in context["bars_oldest_first"].items()}, counts)
                self.assertEqual(set(context["indicators"]), set(counts))
            def last(period):
                return json.loads(prompts[period][1]["content"])["context"]["bars_oldest_first"]["4h"][-1]
            self.assertEqual(last(pf.HOUR),last(pf.PERIOD))
            self.assertEqual(last(pf.PERIOD)[:4], [49996,50001,49994,50000])
            with patch("nas.llm_worker.time.time", return_value=START+18000):
                settle(db, feeds, START+18000)
                self.assertEqual(db.execute("SELECT count(winner) FROM markets").fetchone()[0],0)
                done = True
                settle(db, feeds, START+18000)
            db.close()
            report = dashboard(path)
            self.assertEqual(report["count"],2)
            self.assertEqual([g["winner"] for g in report["games"]],["DOWN","DOWN"])
            with patch("nas.llm_store.dashboard",return_value=report):
                html = app.test_client().get("/llm").get_data(as_text=True)
            self.assertIn("https://predict.fun/market/"+SLUG, html)
            self.assertIn("https://predict.fun/market/"+pf.event_slug(START,pf.HOUR),html)
            self.assertNotIn("polymarket",html.lower())

    def test_hourly_rules_and_official_winner(self):
        html=hourly(True)
        info,active,winner=pf.parse_round(html,START,pf.HOUR)
        session=Mock()
        session.get.return_value.text=html
        with self.assertRaises(ValueError):
            pf.result(session,dict(info,tokens={"Up":"2","Down":"1"}))
        self.assertFalse(active)
        # Reference prices deliberately disagree with the official winner.
        self.assertEqual((info["priceToBeat"],info["finalPrice"]),(100,101))
        self.assertEqual(winner,"Down")
        self.assertEqual(info["resolution_source"],pf.SPOT)
        self.assertEqual(info["end"],START+3600)
        self.assertEqual(predict_link(dict(period=pf.HOUR, info=info))[0],
                         "https://predict.fun/market/"+pf.event_slug(START,pf.HOUR))
        for invalid in (page(),html.replace("BINANCE","ATLAS"),html.replace("BTCUSDT","ETHUSDT"),
                        html.replace("09:00:00Z","10:00:00Z"),html.replace("greater than or equal","greater")):
            with self.assertRaises(ValueError):
                pf.parse_round(invalid,START,pf.HOUR)
        with app.test_client().get("/static/predict-fun.png") as icon:
            self.assertEqual(icon.mimetype, "image/png")

    @patch.dict("os.environ", clear=True)
    def test_orderbook(self):
        session = Mock()
        market, _, _ = pf.parse_round(page(), START)
        self.assertIsNone(pf.book(session, market, "UP"))
        session.get.assert_not_called()
        data = dict(marketId=42, updateTimestampMs=START*1000, asks=[[0.55,5]], bids=[[0.48,6],[0.49,7]])
        session.get.return_value.json.return_value = dict(success=True,data=data)
        with patch.dict("os.environ", PREDICT_FUN_API_KEY="test"):
            self.assertEqual(pf.book(session,market,"UP")["ask"], 0.55)
            self.assertEqual(pf.book(session,market,"DOWN")["asks"], [(0.51,7),(0.52,6)])
            data["marketId"] = 43
            with self.assertRaises(ValueError):
                pf.book(session,market,"DOWN")

    def test_non_boundary_and_four_hour_opt_out(self):
        for opening,enabled in ((START+3600,True),(START,False)):
            feeds=Fixture()
            db=Mock()
            db.execute.return_value.fetchone.return_value=None
            with patch.object(feeds,"current_market",wraps=feeds.current_market) as current, \
                    patch.object(feeds,"bars",wraps=feeds.bars) as bars, \
                    patch("nas.llm_worker.reserve",return_value=None):
                tick(db,feeds,["m"],opening,predict_fun=enabled)
                current.assert_called_once_with(pf.HOUR,opening)
                self.assertNotIn("5m", [call.args[0] for call in bars.call_args_list])

    def test_hourly_input_from_full_snapshot_keeps_four_hour_data_intact(self):
        feeds = Fixture()
        snapshot = Shifted().context(START)
        four = feeds.current_market(pf.PERIOD, START)
        original = messages_for(four, snapshot)
        hourly = messages_for(feeds.current_market(pf.HOUR, START), snapshot)
        context = json.loads(hourly[1]["content"])["context"]
        for key in ("bars_oldest_first", "indicators"):
            self.assertNotIn("5m", context[key])
        self.assertEqual(context["bars_oldest_first"]["4h"], snapshot["bars_oldest_first"]["4h"][-12:])
        self.assertEqual(snapshot["indicators"]["4h"]["consecutive_higher_lows"], 17)
        self.assertEqual(context["indicators"]["4h"], dict(snapshot["indicators"]["4h"],
                                                          consecutive_higher_lows=11))
        self.assertEqual(messages_for(four, snapshot), original)

    def test_hourly_taker_buy_uses_volume_weighted_quarters(self):
        feeds = Fixture()
        original = feeds.bars
        def bars(key, end, count):
            self.assertNotEqual(key, "5m")
            frame = original(key, end, count)
            if key == "15m":
                frame.loc[frame.index[-1], ["volume", "buy"]] = [30, 3]
            return frame
        with patch.object(feeds, "bars", side_effect=bars):
            context = feeds.context(START, include_5m=False)
        self.assertEqual(context["taker_buy_pct"], {"15m":10, "1h":35, "4h":51.67})

    def test_failed_discovery_does_not_fall_back_to_other_venue(self):
        feeds=Shifted()
        feeds.session=Mock()
        feeds.session.get.return_value.text=""
        db=Mock()
        db.execute.return_value.fetchone.return_value=None
        with self.assertLogs(level="WARNING"), patch("nas.llm_worker.requests.post") as post:
            phase=tick(db,feeds,["m"],START)
        self.assertIn(pf.HOUR,phase)
        self.assertIn(pf.PERIOD,phase)
        self.assertEqual(feeds.session.get.call_count,2)
        for request in feeds.session.get.call_args_list:
            self.assertTrue(request.args[0].startswith("https://predict.fun/market/"))
        post.assert_not_called()
