import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch, Mock

from nas.dashboard import app
from nas.llm_context import MarketFeeds, FIELDS, indicators, latest_cross, rising_lows
from nas.llm_input import messages_for
from nas.llm_store import dashboard, open_store
from nas.llm_worker import configured_models, tick, settle, validate, predict

NOW = int(time.time()) // 3600 * 3600


class Fixture(MarketFeeds):
    def futures(self, path, **params):
        end = params["endTime"]
        if "funding" in path:
            return [{"fundingTime": end-2000, "fundingRate": "0.0001"}]
        if "Interest" in path:
            return [{"timestamp": end-i*300000, "sumOpenInterest": 500-i} for i in range(55)]
        step = {"1h": 3600000, "15m": 900000, "5m": 300000}[params["interval"]]
        return [[end+1-(i+1)*step, 100, 102, 98, 100, 10, end-i*step, 1000, 20, 6]
                for i in reversed(range(params["limit"]))]

    def current_market(self, period, now):
        return dict(slug=period, start=NOW, end=NOW+int(period[-2])*3600,
                    strategy=period, resolution_source="fixture", tokens={"Up":"yes", "Down":"no"})

    def result(self, market):
        return "Up", NOW+15000


class ServiceTests(unittest.TestCase):
    @patch.dict("os.environ", clear=True, LLM_BASE_URL="https://t.invalid/v1",
                LLM_API_KEY="t-key", LLM_MODELS="deepseek/deepseek-flash,glm-5.3-flash",
                DASHSCOPE_BASE_URL="https://a.invalid/compatible-mode/v1",
                DASHSCOPE_MODELS="qwen4-max,qwen3.8-flash")
    @patch("nas.llm_worker.time.time", return_value=NOW+5)
    @patch("nas.llm_worker.requests.post")
    def test_gateways(self, post, clock):
        with self.assertLogs(level="WARNING"):
            self.assertEqual(configured_models(), ["deepseek/deepseek-flash", "glm-5.3-flash"])
        with patch.dict("os.environ", DASHSCOPE_API_KEY="a-key"):
            models = configured_models()
            self.assertEqual(len(models), 4)
            market = Fixture().current_market("BTC-1H", NOW)
            messages = messages_for(market, Fixture().context(NOW))
            content = json.dumps(dict(decision="SKIP", confidence=None, reason="冲突"), ensure_ascii=False)
            events = [
                {"choices":[{"delta":{"reasoning_content":"private"}}]},
                {"choices":[{"delta":{"content":content[:10]}}]},
                {"choices":[{"delta":{"content":content[10:]}, "finish_reason":"stop"}]},
                {"choices":[], "usage":{"total_tokens":123}},
            ]
            lines = [b"data: "+json.dumps(x, ensure_ascii=False).encode() for x in events]
            post.return_value.iter_lines.return_value = lines + [b"data: [DONE]"]
            post.return_value.json.return_value = {"choices":[{"message":{"content":content}}]}
            for model in models:
                result = predict(model, messages, market)
                self.assertEqual(result[:4], ("ok", "SKIP", None, "冲突"))
                call = post.call_args
                self.assertEqual(call.kwargs["json"]["messages"], messages)
                aliyun = model.startswith("qwen")
                base = "https://a.invalid/compatible-mode/v1" if aliyun else "https://t.invalid/v1"
                self.assertEqual(call.args[0], base+"/chat/completions")
                self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer a-key" if aliyun else "Bearer t-key")
                if aliyun:
                    self.assertTrue(call.kwargs["json"]["stream"])
                    self.assertEqual(json.loads(result[-1])["usage"]["total_tokens"], 123)
                    self.assertNotIn("private", result[-1])
            post.return_value.iter_lines.return_value = lines[:2]
            self.assertEqual(predict("qwen4-max", messages, market)[0], "invalid")
            with patch.dict("os.environ", DASHSCOPE_MODELS="glm-5.3-flash"):
                with self.assertRaises(SystemExit):
                    configured_models()

    def test_snapshot(self):
        s = Fixture().context(NOW)
        self.assertEqual(sum(map(len, s["bars_oldest_first"].values())), 70)
        self.assertEqual(s["taker_buy_pct"]["4h"], 60)
        self.assertEqual(s["environment"]["1h"]["er12"], 0)
        self.assertAlmostEqual(s["oi_change_pct"]["4h"], 10.6195)
        self.assertEqual(s["range_position_pct"]["4h"], 50)
        json.dumps(s, allow_nan=False)

    def test_indicator_alignment(self):
        frame = Fixture().bars("1h", NOW, 200)
        frame["close"] = [100 + (i % 7) / 4 for i in range(len(frame))]
        frame["volume"] = range(1, len(frame)+1)
        history, _ = indicators(frame)
        for index in range(4):
            prefix = frame.iloc[:len(frame)-3+index]
            at_close, _ = indicators(prefix)
            for field in FIELDS:
                self.assertEqual(history[field][index], at_close[field][-1])
            self.assertAlmostEqual(history["relative_volume"][index],
                                   prefix.volume.iloc[-1]/prefix.volume.iloc[-21:-1].mean(), places=5)
        self.assertEqual(Fixture().context(NOW)["indicator_offsets"], ["T-3", "T-2", "T-1", "T"])

    def test_state_is_not_a_cross(self):
        self.assertEqual(latest_cross([12, 13], [10, 11]), "none")
        self.assertEqual(latest_cross([117.59, 118.85], [139.80, 135.61]), "none")
        self.assertEqual(latest_cross([9, 11], [10, 10]), "up")
        self.assertEqual(latest_cross([11, 9], [10, 10]), "down")
        self.assertEqual(rising_lows([[0, 0, x] for x in [46880, 47080, 46975, 47109]]), 1)

    def test_invalid_indicator_history(self):
        feeds = Fixture()
        market = feeds.current_market("BTC-1H", NOW)
        for field, invalid in (("ema20", [1, 2, 3]), ("histogram", [1]*4),
                               ("signal", [float("nan")]*4), ("macd_cross_signal_at_T", "up"),
                               ("consecutive_higher_lows", 3)):
            s = feeds.context(NOW)
            s["indicators"]["1h"][field] = invalid
            with self.subTest(field=field), self.assertRaises(ValueError):
                messages_for(market, s)

    def test_input_contract(self):
        feeds = Fixture()
        market = feeds.current_market("BTC-4H", NOW)
        market.update(winner="Down", quote=0.75)
        snapshot = feeds.context(NOW)
        task = json.loads(messages_for(market, snapshot)[1]["content"])["task"]
        self.assertEqual(task["horizon_hours"], 4)
        self.assertFalse({"winner", "quote", "tokens"} & task.keys())
        for field, value in (("bars_end_utc", NOW+1), ("oi_asof_ms", NOW*1000+1),
                             ("funding_asof_ms", NOW*1000+1), ("funding_asof_ms", (NOW-28801)*1000),
                             ("funding_percentile_7d", 101), ("vwap_deviation_24h_pct", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                messages_for(market, {**snapshot, field: value})
        snapshot["bars_oldest_first"]["5m"].pop()
        with self.assertRaises(ValueError):
            messages_for(market, snapshot)

    def test_missing_feature_stops_before_gateway(self):
        feeds = Fixture()
        snapshot = feeds.context(NOW)
        del snapshot["taker_buy_pct"]["1h"]
        with patch.object(feeds, "context", return_value=snapshot), patch("nas.llm_worker.requests.post") as post:
            with self.assertRaises(KeyError):
                db = Mock()
                db.execute.return_value.fetchone.return_value = None
                tick(db, feeds, ["offline"], NOW)
            post.assert_not_called()

    def test_exact_json_block(self):
        block = '```json\n{"decision":"UP","confidence":58,"reason":"test"}\n```'
        self.assertEqual(validate(block), ("UP", 58, "test"))
        for invalid in ("extra"+block, block+"extra", block+"\n"+block):
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_schema(self):
        for raw in ['{}', 'null', '[]', '{"decision":"UP","reason":"x","confidence":true}',
                    '{"decision":"UP","reason":"x","confidence":115}']:
            with self.assertRaises(ValueError):
                validate(raw)

    @patch.dict("os.environ", LLM_BASE_URL="https://example.invalid/v1", LLM_API_KEY="fake")
    @patch("nas.llm_worker.time.time", return_value=NOW+10)
    @patch.object(MarketFeeds, "book", return_value={"ask":0.51})
    @patch("nas.llm_worker.requests.post")
    def test_two_markets(self, post, book, clock):
        def answer(url, **kwargs):
            model = kwargs["json"]["model"]
            if model == "offline":
                raise ConnectionError()
            raw = json.dumps(dict(decision=model, confidence=61, reason="<test>"))
            response = Mock(text=raw)
            response.json.return_value = {"choices":[{"message":{"content":raw}}]}
            return response

        post.side_effect = answer
        root = Path(__file__).resolve().parents[1] / "outputs/llm"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"llm.db"
            db = open_store(path)
            self.addCleanup(db.close)
            feeds = Fixture()
            for _ in range(2):
                tick(db, feeds, ["UP", "DOWN", "SKIP", "bad", "offline"], NOW+1)
            self.assertEqual(post.call_count, 10)
            self.assertEqual(book.call_count, 4)
            self.assertTrue(all(c.kwargs["timeout"] == (5, 110) for c in post.call_args_list))
            self.assertEqual(len({c.kwargs["json"]["messages"][1]["content"] for c in post.call_args_list}), 2)
            settle(db, feeds, NOW+15000)
            result = dashboard(path)
            self.assertEqual(sum(r["hits"] for r in result["stats"]), 2)
            self.assertEqual(sum(r["settled"] for r in result["stats"]), 4)
            self.assertEqual(sum(r["skips"] for r in result["stats"]), 2)
            self.assertEqual(sum(r["errors"] for r in result["stats"]), 4)
            client = app.test_client()
            with patch("nas.llm_store.dashboard", return_value=result):
                html = client.get("/llm").get_data(as_text=True)
                self.assertIn("51.0¢", html)
                self.assertIn("&lt;test&gt;", html)
                self.assertNotIn("reports.js", html)
                self.assertIn('href="/llm"', client.get("/status").get_data(as_text=True))
            clock.return_value = NOW+140
            self.assertEqual(predict("UP", [], {"start":NOW})[0], "late")
            self.assertEqual(post.call_count, 10)
