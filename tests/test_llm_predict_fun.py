import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from nas import llm_predict_fun as pf
from nas.dashboard import app, predict_link
from nas.llm_input import messages_for
from nas.llm_store import dashboard, open_store
from nas.llm_worker import settle, tick
if __package__:
    from .test_llm_service import Fixture
else:
    from test_llm_service import Fixture

START = 1798099200
SLUG = "btc-updown-4h-1798099200"


def page(done=False):
    category = dict(slug=SLUG, startsAt="2026-12-24T08:00:00Z", endsAt="2026-12-24T12:00:00Z",
                    status="RESOLVED" if done else "OPEN", marketVariant="CRYPTO_UP_DOWN",
                    resolutionProvider="ATLAS", description="greater than or equal " + pf.SOURCE,
                    marketData=[dict(marketId="42", priceFeedSymbol="BTCUSDT", priceFeedProvider="ATLAS",
                                     priceFeedId="1090", startPrice=100, startPricePublishTime="2026-12-24T08:00:00Z")])
    nodes = [dict(index=1, name="Up", id="1", status="LOST" if done else None),
             dict(index=2, name="Down", id="2", status="WON" if done else None)]
    market = dict(id="42", category=dict(id=SLUG), isTradingEnabled=True,
                  status="RESOLVED" if done else "REGISTERED", resolution=nodes[1] if done else None,
                  outcomes=dict(edges=[dict(node=x) for x in nodes]))
    data = json.dumps([{"state":{"data":x}} for x in (category, market)], separators=(",", ":"))
    return "".join("<script>self.__next_f.push([1,"+json.dumps(part)+"])</script>"
                   for part in (data[:57], data[57:]))


class Shifted(Fixture):
    def current_market(self, period, now):
        if period == "BTC-4H":
            start = now//3600*3600
            return dict(strategy=period, slug=f"btc-updown-4h-{start}", start=start,
                        end=start+14400, resolution_source="Chainlink", tokens={"Up":"1","Down":"2"})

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
    def test_same_slug_separate_jobs_and_settlement(self, post):
        post.return_value.json.return_value = {"choices":[{"message":{"content":
            json.dumps(dict(bias="UP", decision="UP", reason="test"))}}]}
        post.return_value.text = json.dumps(post.return_value.json.return_value)
        feeds = Shifted()
        feeds.session = Mock()
        feeds.session.get.return_value.text = page()
        root = Path(__file__).resolve().parents[1]/"outputs/llm"
        root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"check.db"
            db = open_store(path)
            with patch("nas.llm_worker.public_feeds") as client:
                client.return_value.book.return_value = {"ask":0.52}
                for now in (START, START, START+3600):
                    with patch("nas.llm_worker.time.time", return_value=now+2):
                        tick(db, feeds, ["model"], now, predict_fun=True)
                self.assertEqual(post.call_count, 3)
                self.assertEqual(client.return_value.book.call_count, 2)
            self.assertEqual(feeds.session.get.call_count, 1)
            prompts = {r["slug"]:json.loads(r["prompt"]) for r in db.execute("SELECT * FROM markets")}
            pf_prompt = prompts["predict.fun:"+SLUG]
            self.assertNotIn("Polymarket", pf_prompt[0]["content"])
            self.assertIn("Atlas", pf_prompt[0]["content"])
            self.assertNotIn("Predict.fun", prompts[SLUG][0]["content"])
            def last(slug):
                return json.loads(prompts[slug][1]["content"])["context"]["bars_oldest_first"]["4h"][-1]
            self.assertEqual(last("predict.fun:"+SLUG), last(SLUG))
            self.assertEqual(last(SLUG)[:4], [49996,50001,49994,50000])
            self.assertEqual(last(f"btc-updown-4h-{START+3600}")[:4], [49997,50002,49995,50001])
            feeds.session.get.return_value.text = page(True)
            with patch("nas.llm_worker.time.time", return_value=START+18000):
                settle(db, feeds, START+18000)
            db.close()
            report = dashboard(path, dict(period=pf.PERIOD))
            self.assertEqual(report["count"], 1)
            self.assertEqual(report["games"][0]["winner"], "DOWN")
            self.assertEqual(dashboard(path, dict(period="BTC-4H"))["stats"][0]["hits"], 2)
            with patch("nas.llm_store.dashboard", return_value=report):
                html = app.test_client().get("/llm").get_data(as_text=True)
            self.assertIn("https://predict.fun/market/"+SLUG, html)
            self.assertNotIn("https://polymarket.com/event/", html)

    def test_predict_links_for_polymarket_rounds(self):
        url, hint = predict_link(dict(period="BTC-4H", start=START+3600))
        self.assertEqual(url, "https://predict.fun/market/"+SLUG)
        self.assertIn("早 1 小时", hint)
        url, _ = predict_link(dict(period="BTC-1H", start=START))
        self.assertEqual(url, "https://predict.fun/market/bitcoin-up-or-down-december-24-2026-3am-et")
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
