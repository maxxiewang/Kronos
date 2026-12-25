import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nas.dashboard import app
from nas.llm_context import MarketFeeds
from nas.llm_paper import position, simulate
from nas.llm_store import dashboard, open_store
from nas.llm_worker import collect, settle, submit, predict
from concurrent.futures import ThreadPoolExecutor

T = 1798099200
MARKET = dict(start=T, end=T+3600, market_id="42", strategy="PREDICT-BTC-1H", slug="predict.fun:slug",
              tokens={"Up":"up","Down":"down"}, taker_rate=0.01)
BOOK = dict(market_id="42", side="UP", timestamp=T+7, fetched_at=T+8, min_size=5,
            bid=0.39, ask=0.40, asks=[[0.4,10],[0.5,100]])


@patch.dict("os.environ",clear=True, LLM_API_KEY="mock", LLM_BASE_URL="https://example.invalid",
            LLM_MODELS="model")
class PaperTests(unittest.TestCase):
    def test_depth_and_payout(self):
        entry = simulate(MARKET,"UP",T+6,BOOK)
        self.assertEqual((entry["status"],entry["spent"],entry["shares"]),("filled",10,22))
        self.assertAlmostEqual(entry["average"], 10/22)
        self.assertIsNone(entry["fee"])
        self.assertAlmostEqual(position(entry,"UP")["gross"],12)
        self.assertAlmostEqual(position(entry,"DOWN")["gross"],-10)
        self.assertNotIn("net",position(entry,None))
        no_fee = simulate(dict(MARKET,taker_rate=None),"UP",T+6,BOOK)
        self.assertIsNone(position(no_fee,"DOWN")["net"])
        self.assertEqual(position(no_fee,"DOWN")["gross"],-10)

    @patch.dict("os.environ",LLM_PM_CAP_CENTS="45")
    def test_partial(self):
        entry = simulate(MARKET,"DOWN",T+6,dict(BOOK,side="DOWN"))
        self.assertEqual((entry["status"],entry["spent"],entry["shares"]),("partial",4,10))

    def test_reject(self):
        for book in [None, dict(BOOK,market_id="other"),dict(BOOK,side="DOWN"),
                     dict(BOOK,timestamp=T-1),dict(BOOK,fetched_at=T+3601),
                     dict(BOOK,fetched_at=T+19),dict(BOOK,asks=[]),dict(BOOK,bid=.4),
                     dict(BOOK,asks=[[.4,4.99]])]:
            self.assertEqual(simulate(MARKET,"UP",T+6,book)["status"], "rejected")

    @patch.dict("os.environ", LLM_PM_BUDGET_USD="bad")
    @patch("nas.llm_worker.time.time", return_value=T+6)
    @patch("nas.llm_worker.requests.post")
    @patch.object(MarketFeeds,"book",return_value=BOOK)
    def test_invalid_simulation_keeps_prediction_and_depth(self, book, post, clock):
        content = json.dumps(dict(bias="UP",decision="UP",reason="test"))
        post.return_value.json.return_value = {"choices":[{"message":{"content":content}}]}
        with self.assertLogs(level="WARNING"):
            row = predict("model", [], MARKET)
        self.assertEqual(row[:2], ("ok","UP"))
        quote = json.loads(row[6])
        self.assertEqual(quote["asks"], BOOK["asks"])
        self.assertEqual(quote["paper"]["status"], "rejected")

    @patch("nas.llm_worker.time.time",return_value=T+6)
    @patch("nas.llm_worker.requests.post")
    @patch.object(MarketFeeds,"book",return_value=BOOK)
    def test_persistent_position_and_official_settlement(self,book,post,clock):
        content=json.dumps(dict(bias="UP",decision="UP",reason="test"))
        post.return_value.json.return_value={"choices":[{"message":{"content":content}}]}
        post.return_value.text=json.dumps(post.return_value.json.return_value)
        root=Path(__file__).resolve().parents[1]/"outputs/llm"
        root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path=Path(tmp)/"paper.db"
            db=open_store(path)
            db.execute("INSERT INTO markets VALUES('predict.fun:slug','PREDICT-BTC-1H',?,?,?,NULL,'btc-v4.1',NULL)",
                       (T,T+3600,json.dumps(MARKET)))
            db.execute("INSERT INTO predictions(slug,model,status) VALUES('predict.fun:slug','model','pending')")
            with ThreadPoolExecutor(1) as pool:
                collect(db,submit(pool,[(MARKET,[])],["model"]),wait=True)
            db.close()
            book.assert_called_once_with(MARKET,"UP")
            self.assertEqual(dashboard(path)["paper"][0]["active"],10)
            db=open_store(path)
            clock.return_value=T+3700
            with patch.object(MarketFeeds,"result",return_value=("Up",T+3700)) as result:
                for _ in range(2):
                    settle(db,MarketFeeds(),T+3700)
                self.assertEqual(result.call_count,1)
            db.close()
            with patch.dict("os.environ",LLM_PM_BUDGET_USD="25"):
                report=dashboard(path)
            summary=report["paper"][0]
            self.assertEqual((summary["active"],summary["settled"]), (0,1))
            self.assertAlmostEqual(summary["gross"],12)
            self.assertAlmostEqual(summary["cost"],10)
            with patch("nas.llm_store.dashboard",return_value=report):
                html=app.test_client().get("/llm").get_data(as_text=True)
            self.assertIn("均价 45.45¢",html)
            self.assertIn("成交明细 · 2 档",html)
            self.assertIn("+12.00",html)
            self.assertIn("50¢ 基准盈亏",html)
            self.assertIn("+0.50",html)
            self.assertIn("FAK 买入试算",html)
