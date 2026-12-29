import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch, Mock

from nas.dashboard import app
from nas import llm_predict_fun as pf
from nas.llm_context import MarketFeeds, FIELDS, indicators, latest_cross, rising_lows
from nas.llm_input import messages_for
from nas.llm_store import dashboard, market_input, open_store
from nas.llm_worker import collect, configured_models, tick, settle, validate, predict

NOW = int(time.time()) // 14400 * 14400


class Fixture(MarketFeeds):
    def get(self, url, params):
        if url not in ("https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines"):
            raise AssertionError(url)
        assert params["symbol"] == "BTCUSDT" and 0 < params["limit"] <= 1000
        step = {"1h": 3600000, "15m": 900000}[params["interval"]]
        end = params["endTime"]+1
        rows = []
        for t in range(end-step*params["limit"], end, step):
            price = 60000+(t-1798099200000)//3600000
            volume = 80 if step == 3600000 else 20
            rows.append([t, price, price+2, price-2, price+1, volume, t+step-1,
                         price*volume, 30, volume/4])
        return rows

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
        slug = pf.event_slug(now, period)
        return dict(slug="predict.fun:"+slug, start=now, end=now+pf.DURATIONS[period],
                    event_slug=slug, market_id=str(pf.DURATIONS[period]),
                    strategy=period, resolution_source=pf.SOURCES[period], tokens={"Up":"yes", "Down":"no"})

    def result(self, market):
        return "Up", NOW+15000


class ServiceTests(unittest.TestCase):
    def test_prediction_requires_explicit_opt_in(self):
        from nas import llm_worker

        with TemporaryDirectory() as directory:
            path = Path(directory) / "worker.sqlite3"
            db = open_store(path)
            self.addCleanup(db.close)
            for value in (None, "0", "invalid", "1"):
                env = {"LLM_API_KEY": "dummy", "LLM_MODELS": "model",
                       "LLM_BASE_URL": "https://example.invalid"}
                if value is not None:
                    env["LLM_PREDICTION_ENABLED"] = value
                with self.subTest(value=value), patch.dict("os.environ", env, clear=True), \
                        patch.object(llm_worker, "open_store", return_value=db), \
                        patch.object(llm_worker, "public_feeds") as feeds, \
                        patch.object(llm_worker, "run_loop") as loop, \
                        patch("requests.sessions.Session.request") as request, \
                        patch("nas.llm_worker.time.sleep", side_effect=StopIteration):
                    if value == "1":
                        llm_worker.main()
                        loop.assert_called_once()
                    else:
                        with self.assertRaises(StopIteration):
                            llm_worker.main()
                        feeds.assert_not_called()
                        loop.assert_not_called()
                        self.assertEqual(dashboard(path)["phase"], "LLM 预测已关闭")
                    request.assert_not_called()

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
            market = Fixture().current_market("PREDICT-BTC-1H", NOW)
            messages = messages_for(market, Fixture().context(NOW, period=pf.HOUR))
            content = json.dumps(dict(bias="DOWN", decision="SKIP", confidence=None, reason="冲突"), ensure_ascii=False)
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
                self.assertEqual(result[-1], "DOWN")
                call = post.call_args
                self.assertEqual(call.kwargs["json"]["messages"], messages)
                aliyun = model.startswith("qwen")
                base = "https://a.invalid/compatible-mode/v1" if aliyun else "https://t.invalid/v1"
                self.assertEqual(call.args[0], base+"/chat/completions")
                self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer a-key" if aliyun else "Bearer t-key")
                if aliyun:
                    self.assertTrue(call.kwargs["json"]["stream"])
                    self.assertEqual(json.loads(result[-2])["usage"]["total_tokens"], 123)
                    self.assertNotIn("private", result[-2])
            post.return_value.iter_lines.return_value = lines[:2]
            self.assertEqual(predict("qwen4-max", messages, market)[0], "invalid")
            with patch.dict("os.environ", DASHSCOPE_MODELS="glm-5.3-flash"):
                with self.assertRaises(SystemExit):
                    configured_models()

    @patch.dict("os.environ", clear=True, LLM_BASE_URL="https://t.invalid/v1",
                LLM_API_KEY="t-key", LLM_MODELS="deepseek/deepseek-flash,glm-5.3-flash",
                CCAPI_BASE_URL="https://api-direct.ccapi.us/v1", CCAPI_MODELS="gpt-6.2-sol")
    @patch("nas.llm_worker.time.time", return_value=NOW+5)
    @patch("nas.llm_worker.requests.post")
    def test_ccapi(self, post, clock):
        market = Fixture().current_market("PREDICT-BTC-1H", NOW)
        messages = messages_for(market, Fixture().context(NOW, period=pf.HOUR))
        with self.assertLogs(level="WARNING"):
            self.assertEqual(len(configured_models()), 2)
        with self.assertRaises(ValueError):
            predict("gpt-6.2-sol", messages, market)
        post.assert_not_called()
        with patch.dict("os.environ", CCAPI_API_KEY="cc-key"):
            self.assertEqual(configured_models(), ["deepseek/deepseek-flash","glm-5.3-flash","gpt-6.2-sol"])
            content = json.dumps(dict(bias="UP", decision="SKIP", confidence=52, reason="冲突"))
            post.return_value.json.return_value = {"choices":[{"message":{"content":content}}]}
            self.assertEqual(predict("gpt-6.2-sol", messages, market)[:2], ("ok", "SKIP"))
            request = post.call_args
            self.assertEqual(request.args[0], "https://api-direct.ccapi.us/v1/chat/completions")
            self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer cc-key")
            self.assertEqual(request.kwargs["json"], dict(model="gpt-6.2-sol", messages=messages))
            with patch.dict("os.environ", CCAPI_MODELS="glm-5.3-flash"):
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
        market = feeds.current_market("PREDICT-BTC-1H", NOW)
        for field, invalid in (("ema20", [1, 2, 3]), ("histogram", [1]*4),
                               ("signal", [float("nan")]*4), ("macd_cross_signal_at_T", "up"),
                               ("consecutive_higher_lows", 3)):
            s = feeds.context(NOW, period=pf.HOUR)
            s["indicators"]["1h"][field] = invalid
            with self.subTest(field=field), self.assertRaises(ValueError):
                messages_for(market, s)

    def test_input_contract(self):
        feeds = Fixture()
        market = feeds.current_market("PREDICT-BTC-4H", NOW)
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
        snapshot = feeds.context(NOW, period=pf.HOUR)
        del snapshot["spot_taker_buy_pct"]["1h"]
        with patch.object(feeds, "context", return_value=snapshot), patch("nas.llm_worker.requests.post") as post:
            with self.assertLogs(level="WARNING"):
                db = Mock()
                db.execute.return_value.fetchone.return_value = None
                self.assertIn(pf.HOUR, tick(db, feeds, ["offline"], NOW, predict_fun=False))
            post.assert_not_called()

    def test_exact_json_block(self):
        block = '```json\n{"bias":"UP","decision":"UP","confidence":58,"reason":"test"}\n```'
        self.assertEqual(validate(block), ("UP", 58, "test", "UP"))
        for invalid in ("extra"+block, block+"extra", block+"\n"+block):
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_bias_required_even_for_skip(self):
        for bias, decision in [(None, "SKIP"), ("SKIP", "SKIP"), ("UP", "DOWN"), ("DOWN", "UP")]:
            with self.assertRaises(ValueError):
                validate(json.dumps(dict(bias=bias, decision=decision, reason="test")))
        self.assertEqual(validate('{"bias":"DOWN","decision":"SKIP","confidence":58,"reason":"冲突"}'),
                         ("SKIP", 58, "冲突", "DOWN"))

    def test_skip_metrics_and_old_database(self):
        root = Path(__file__).resolve().parents[1] / "outputs/llm"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"isolated.db"
            db = open_store(path)
            db.execute("ALTER TABLE predictions DROP COLUMN bias")
            db.execute("INSERT INTO markets VALUES('predict.fun:old','PREDICT-BTC-1H',1,2,NULL,NULL,'btc-v3','UP')")
            db.execute("INSERT INTO predictions(slug,model,status,decision) VALUES('predict.fun:old','m','ok','SKIP')")
            db.commit()
            db.close()
            self.assertEqual(dashboard(path)["stats"][0]["bias_n"], 0)
            db = open_store(path)
            cases = [("UP","UP","UP","ok"), ("SKIP","UP","DOWN","ok"),
                     ("SKIP","DOWN","DOWN","ok"), ("DOWN","DOWN","UP","late"),
                     ("SKIP","DOWN",None,"ok"), ("DOWN","DOWN","UP","ok")]
            for i,(decision,bias,winner,status) in enumerate(cases):
                ctx = {"environment":{"1h":{"atr_ratio_percentile_30d":[12,24,25,74,75,98][i]}}}
                prompt = json.dumps([{}, {"content":json.dumps({"context":ctx})}])
                db.execute("INSERT INTO markets VALUES(?,'PREDICT-BTC-1H',?,0,NULL,?,'btc-v4',?)",
                           ("predict.fun:"+str(i), i, prompt, winner))
                db.execute("INSERT INTO predictions(slug,model,status,decision,bias) VALUES(?,'m',?,?,?)",
                           ("predict.fun:"+str(i),status,decision,bias))
            db.commit()
            db.close()
            report = dashboard(path)
            old, new = report["stats"]
            self.assertEqual((old["skips"],old["bias_n"]), (1,0))
            self.assertEqual((new["valid"],new["skips"],new["longest_skip"]), (5,3,2))
            self.assertEqual((new["settled"],new["hits"],new["skip_n"],new["skip_hits"]), (2,1,2,1))
            self.assertEqual((new["bias_n"],new["bias_hits"]), (4,2))
            self.assertEqual([(r["band"],r["total"]) for r in report["regimes"]], [(0,2),(1,2),(2,2)])

            overview = dashboard(path, section="overview")
            self.assertEqual(overview["regimes"], [])
            self.assertTrue(overview["games"][0]["has_input"])
            self.assertNotIn("input", overview["games"][0])
            filtered = dashboard(path, dict(period="PREDICT-BTC-1H", model="m"), section="regimes")
            self.assertEqual(filtered["regimes"], report["regimes"])
            self.assertEqual(filtered["games"], [])
            with patch("nas.llm_store.market_input", side_effect=lambda slug: market_input(slug, path)):
                client = app.test_client()
                self.assertEqual(client.get("/llm/input?slug=predict.fun:5").get_data(as_text=True),
                                 report["games"][0]["input"])
                self.assertEqual(client.get("/llm/input?slug=missing").status_code, 404)

    def test_old_periods_are_archived_and_do_not_trigger_settlement(self):
        root = Path(__file__).resolve().parents[1] / "outputs/llm"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"archive.db"
            db = open_store(path)
            self.addCleanup(db.close)
            for key in ("BTC-1H","BTC-4H"):
                db.execute("INSERT INTO markets VALUES(?,?,1,2,?,NULL,'old',NULL)",
                           (key,key,json.dumps(dict(strategy=key,slug=key))))
                db.execute("INSERT INTO predictions(slug,model,status) VALUES(?,'old-model','ok')",(key,))
            db.commit()
            feeds=Mock()
            settle(db,feeds,NOW)
            feeds.result.assert_not_called()
            report=dashboard(path)
            self.assertEqual((report["count"],report["models"],report["versions"]),(0,[],[]))
            self.assertEqual(db.execute("SELECT count(*) FROM markets WHERE winner IS NULL").fetchone()[0],2)

    def test_common_sample_history_filters_and_pagination(self):
        root = Path(__file__).resolve().parents[1] / "outputs/llm"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"paper.db"
            db = open_store(path)
            for i in range(14):
                db.execute("INSERT INTO markets VALUES(?,?,?,0,NULL,NULL,'btc-v4.1',?)",
                           ("predict.fun:"+str(i), "PREDICT-BTC-1H" if i<13 else "PREDICT-BTC-4H", NOW-i, "UP" if i<12 else None))
                for name, decision in [("a","UP"),("b","SKIP" if i==1 else "DOWN" if i==2 else "UP")]:
                    db.execute("INSERT INTO predictions(slug,model,status,decision,response) VALUES(?,?,'ok',?,?)",
                               ("predict.fun:"+str(i),name,decision,'{"reasoning_content":"private","usage":{"total_tokens":87}}'))
            db.commit()
            db.close()
            report = dashboard(path, dict(period="PREDICT-BTC-1H", page="2"))
            self.assertEqual([g["slug"] for g in report["games"]], ["predict.fun:12"])
            self.assertEqual([(r["common_hits"],r["common_n"]) for r in report["stats"]], [(11,11),(10,11)])
            with patch("nas.llm_store.dashboard", return_value=report):
                html = app.test_client().get("/?period=PREDICT-BTC-1H&page=2").get_data(as_text=True)
            self.assertIn('href="/llm" aria-current="page"', html)
            self.assertLess(html.index("同场对比"), html.index("官方已结算"))
            summary = html.split('<summary>', 1)[1].split('</summary>', 1)[0]
            self.assertLess(summary.index('class="market-name"'), summary.index("https://predict.fun/market/12"))
            self.assertIn('width="16" height="16"', summary)
            self.assertIn('page=1#history">上一页</a>', html)
            self.assertIn('aria-disabled="true">下一页</span>', html)
            report = dashboard(path, dict(view="split", page="bad"))
            self.assertEqual(report["totals"]["n"],14)
            self.assertEqual(report["count"],1)
            self.assertEqual(report["games"][0]["slug"],"predict.fun:2")
            with patch("nas.llm_store.dashboard", return_value=report):
                html = app.test_client().get("/llm").get_data(as_text=True)
            self.assertIn("87 tokens", html)
            self.assertIn("未获取盘口", html)
            self.assertNotIn("private", html)
            self.assertEqual(dashboard(path, dict(view="pending"))["count"],2)

    def test_model_period_filter(self):
        root = Path(__file__).resolve().parents[1] / "outputs/llm"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"models.db"
            db = open_store(path)
            model = "deepseek/deepseek-flash"
            for i in range(15):
                period = "PREDICT-BTC-4H" if i==14 else "PREDICT-BTC-1H"
                db.execute("INSERT INTO markets VALUES(?,?,?,0,NULL,NULL,'btc-v4.1','UP')",
                           ("predict.fun:"+str(i), period, NOW-i))
                for name in ("other", "third", model):
                    if i==13 and name==model:
                        continue
                    vote = "UP" if name!=model or i>1 else ("DOWN" if i==0 else "SKIP")
                    db.execute("INSERT INTO predictions(slug,model,status,decision) VALUES(?,?,'ok',?)",
                               ("predict.fun:"+str(i), name, vote))
            db.commit()
            db.close()
            filters = dict(model=model, period="PREDICT-BTC-1H", days="7", version="btc-v4.1")
            report = dashboard(path, filters)
            self.assertEqual(report["performance"], dict(hits=11,settled=12,skips=1,total=13))
            self.assertEqual((report["count"],report["pages"]), (13,2))
            self.assertEqual([(r["model"],r["common_n"]) for r in report["stats"]], [(model,12)])
            self.assertEqual(dashboard(path, dict(filters, view="skip"))["count"], 1)
            self.assertEqual(dashboard(path, dict(filters, view="split"))["count"], 1)
            self.assertEqual(dashboard(path, dict(filters, period="PREDICT-BTC-4H"))["count"], 1)
            with patch("nas.llm_store.dashboard", return_value=report):
                html = app.test_client().get("/llm").get_data(as_text=True)
            self.assertIn("91.7%", html)
            self.assertIn("model=deepseek/deepseek-flash&amp;period=PREDICT-BTC-1H", html)
            self.assertIn("▲ 一致", html)
            self.assertNotIn("<small>other</small>", html)

    def test_dashboard_unanimous_directions(self):
        report = dashboard(Path(__file__).resolve().parents[1] / "outputs/llm/missing.db")
        for votes in (["UP"]*3, ["DOWN"]*3, ["SKIP"]*3, ["UP"]*2, ["UP"]*4,
                      ["UP","DOWN","UP"], ["DOWN","DOWN","pending"]):
            models = [dict(model=str(i), decision=v, latency=None,
                           status="pending" if v=="pending" else "ok") for i,v in enumerate(votes)]
            report["games"].append(dict(period="PREDICT-BTC-1H", slug=str(len(report["games"])),
                                        info={}, models=models, start=NOW, end=NOW+3600))
        with patch("nas.llm_store.dashboard", return_value=report):
            html = app.test_client().get("/").get_data(as_text=True)
        self.assertEqual(html.count("▲ 一致"), 1)
        self.assertEqual(html.count("▼ 一致"), 1)
        self.assertNotIn("location.reload(", html)

    def test_v41_reason_length(self):
        for length in (161, 181, 300, 301, 316, 1200):
            raw = json.dumps(dict(bias="UP", decision="UP", confidence=53, reason="涨"*length))
            self.assertEqual(validate(raw), ("UP", 53, "涨"*length, "UP"))
        for reason, error in [(None,"missing reason"), ([], "reason type"), ("  ", "blank reason")]:
            with self.assertRaisesRegex(ValueError, error):
                validate(json.dumps(dict(bias="UP", decision="UP", reason=reason)))

    @patch.dict("os.environ", clear=True, LLM_BASE_URL="https://example.invalid/v1",
                LLM_API_KEY="fake", LLM_MODELS="deepseek/deepseek-flash,glm-5.3-flash",
                CCAPI_BASE_URL="https://cc.invalid/v1", CCAPI_API_KEY="fake", CCAPI_MODELS="gpt-6.2-sol")
    @patch("nas.llm_worker.time.time", return_value=NOW+10)
    @patch.object(MarketFeeds, "book", return_value={"ask":0.51})
    @patch("nas.llm_worker.requests.post")
    def test_long_answers_all_models(self, post, book, clock):
        reason = "分析依据"*2500
        content = json.dumps(dict(bias="UP", decision="UP", confidence=61, reason=reason))
        reply = {"choices":[{"message":{"content":content}}]}
        post.return_value.json.return_value = reply
        post.return_value.text = json.dumps(reply)
        root = Path(__file__).resolve().parents[1] / "outputs/llm"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"predict.db"
            db = open_store(path)
            try:
                feeds = Fixture()
                tick(db, feeds, configured_models(), NOW+1)
                settle(db, feeds, NOW+15000)
                self.assertEqual(post.call_count, 6)
                self.assertEqual(book.call_count, 6)
                for call in post.call_args_list:
                    self.assertIn("不超过300字", call.kwargs["json"]["messages"][0]["content"])
                report = dashboard(path)
                self.assertEqual(sum(r["hits"] for r in report["stats"]), 6)
                for game in report["games"]:
                    for row in game["models"]:
                        self.assertEqual((row["status"],row["reason"],row["book"]["ask"]), ("ok",reason,0.51))
            finally:
                db.close()

    def test_long_reason_history(self):
        root = Path(__file__).resolve().parents[1] / "outputs/llm"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"long.db"
            db = open_store(path)
            db.execute("INSERT INTO markets VALUES('predict.fun:s','PREDICT-BTC-1H',1,2,NULL,NULL,'btc-v4.1','UP')")
            reason = "涨"*316
            raw = json.dumps(dict(bias="UP", decision="UP", reason=reason))
            content = "```json\n"+raw+"\n```"
            response = json.dumps({"choices":[{"message":{"content":content, "reasoning_content":"private"}}]})
            db.execute("INSERT INTO predictions(slug,model,status,reason,response) VALUES('predict.fun:s','old','invalid',?,?)",
                       ("依据为空、格式错误或超过 300 字", response))
            db.execute("INSERT INTO predictions(slug,model,status,decision,bias,reason) VALUES('predict.fun:s','new','ok','UP','UP',?)",
                       (reason,))
            db.commit()
            db.close()
            report = dashboard(path)
            self.assertEqual(sum(r["hits"] for r in report["stats"]), 1)
            self.assertEqual(sum(r["errors"] for r in report["stats"]), 1)
            with patch("nas.llm_store.dashboard", return_value=report):
                html = app.test_client().get("/llm").get_data(as_text=True)
            self.assertIn("依据共 316 字", html)
            self.assertIn("展开完整依据 · 316 字", html)
            self.assertNotIn("private", html)

    @patch.dict("os.environ", clear=True, LLM_BASE_URL="https://example.invalid/v1",
                LLM_API_KEY="fake", LLM_MODELS="test")
    @patch("nas.llm_worker.requests.post")
    def test_v41_cutoff(self, post):
        content = json.dumps(dict(bias="DOWN", decision="SKIP", confidence=56, reason="冲突"))
        post.return_value.json.return_value = {"choices":[{"message":{"content":content}}]}
        for elapsed, expected in ((156.78, "ok"), (240, "ok"), (619.99, "ok"), (620, "late")):
            with patch("nas.llm_worker.time.time", side_effect=[NOW+20, NOW+elapsed]):
                result = predict("test", [], {"start":NOW, "end":NOW+3600})
            self.assertEqual(result[0], expected)
            self.assertEqual(post.call_args.kwargs["timeout"], (30, 600))

    @patch.dict("os.environ", clear=True, LLM_BASE_URL="https://example.invalid/v1",
                LLM_API_KEY="fake", LLM_MODELS="test")
    @patch("nas.llm_worker.MODEL_TIMEOUT_SECONDS", 7200)
    @patch("nas.llm_worker.requests.post")
    def test_cannot_cross_market_end(self, post):
        raw = json.dumps(dict(bias="UP", decision="UP", reason="test"))
        post.return_value.json.return_value = {"choices":[{"message":{"content":raw}}]}
        with patch("nas.llm_worker.time.time", side_effect=[NOW+239, NOW+3600]):
            result = predict("test", [], Fixture().current_market("PREDICT-BTC-1H", NOW))
        self.assertEqual(result[0], "late")
        self.assertEqual(post.call_args.kwargs["timeout"], (30, 3361))

    def test_slow_model_does_not_block_others(self):
        from concurrent.futures import Future
        root = Path(__file__).resolve().parents[1] / "outputs/llm"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            db = open_store(Path(tmp)/"async.db")
            slow, fast = Future(), Future()
            jobs = {slow: ("market", "slow"), fast: ("market", "fast")}
            db.executemany("INSERT INTO predictions(slug,model,status) VALUES(?,?,'pending')",
                           list(jobs.values()))
            fast.set_result(("ok", "SKIP", 55, "冲突", NOW+2, 2, None, None, "UP"))
            collect(db, jobs)
            self.assertEqual(list(jobs), [slow])
            self.assertEqual(dict(db.execute("SELECT model,status FROM predictions")),
                             {"fast":"ok", "slow":"pending"})
            import requests
            slow.set_exception(requests.Timeout())
            collect(db, jobs)
            self.assertFalse(jobs)
            self.assertEqual(dict(db.execute("SELECT model,status FROM predictions"))["slow"], "late")
            db.close()

    def test_schema(self):
        for raw in ['{}', 'null', '[]', '{"decision":"UP","reason":"x","confidence":true}',
                    '{"decision":"UP","reason":"x","confidence":115}']:
            with self.assertRaises(ValueError):
                validate(raw)

    @patch.dict("os.environ", LLM_BASE_URL="https://example.invalid/v1", LLM_API_KEY="fake",
                LLM_MODELS="UP,DOWN,SKIP,bad,offline")
    @patch("nas.llm_worker.time.time", return_value=NOW+10)
    @patch.object(MarketFeeds, "book", return_value={"ask":0.51})
    @patch("nas.llm_worker.requests.post")
    def test_two_markets(self, post, book, clock):
        def answer(url, **kwargs):
            model = kwargs["json"]["model"]
            if model == "offline":
                raise ConnectionError()
            raw = json.dumps(dict(bias="UP" if model=="SKIP" else model, decision=model, confidence=61, reason="<test>"))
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
            self.assertTrue(all(c.kwargs["timeout"] == (30, 600) for c in post.call_args_list))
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
                self.assertIn("放弃时倾向命中率", html)
                self.assertIn("不同波动率下的表现", html)
                self.assertNotIn("btc-v4.2 · ", html)
                self.assertIn("btc-v4.2 · ", client.get("/llm/regimes").get_data(as_text=True))
                self.assertEqual(len(result["regimes"]), 10)
                self.assertEqual(sum(r["skip_hits"] for r in result["stats"]), 2)
                self.assertIn("&lt;test&gt;", html)
                self.assertNotIn("reports.js", html)
                self.assertIn('href="/llm"', client.get("/status").get_data(as_text=True))
            clock.return_value = NOW+240
            self.assertEqual(predict("UP", [], {"start":NOW, "end":NOW+3600})[0], "late")
            self.assertEqual(post.call_count, 10)
