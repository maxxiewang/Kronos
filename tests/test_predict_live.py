from unittest.mock import Mock, patch
import json
import sqlite3
import unittest

from nas import predict_live as live

T = 1798167600
SLUG = "bitcoin-up-or-down-december-24-2026-10pm-et"
MARKET = dict(id=27, categorySlug=SLUG, status="REGISTERED", tradingStatus="OPEN",
              isNegRisk=False,isYieldBearing=False,feeRateBps=200,
              outcomes=[dict(name="Down",positionId="102",indexSet=2),
                        dict(name="Up",positionId="101",indexSet=1)])
CATEGORY = dict(protocol="LEGACY",slug=SLUG,status="OPEN",marketVariant="CRYPTO_UP_DOWN",
                description="BTC/USDT 1 hour greater than or equal Binance",
                startsAt="2026-12-25T03:00:00Z", endsAt="2026-12-25T04:00:00Z",markets=[MARKET])
BOOK = dict(marketId=27,updateTimestampMs=T*1000,asks=[[.81,10],[.8,2]],bids=[[.2,3]])


class TestPredictLive(unittest.TestCase):
    def test_consensus(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""CREATE TABLE predictions(slug,model,status,decision,received);
            CREATE TABLE markets(slug,period,start,end,winner,market);""")
        info=dict(slug="predict.fun:"+SLUG, event_slug=SLUG, strategy=live.pf.HOUR, market_id="27",
                  resolution_source=live.pf.SPOT, start=T, end=T+3600)
        db.execute("INSERT INTO markets VALUES(?,?,?,?,NULL,?)",
                   (info["slug"],live.pf.HOUR,T,T+3600,json.dumps(info)))
        for m in live.MODELS:
            db.execute("INSERT INTO predictions VALUES(?,?,'ok','UP',?)",(info["slug"],m,T+5))
        self.assertEqual(live.consensus(db,T,T+7,T),("UP",27))
        self.assertIsNone(live.consensus(db,T,T+7,T+6))
        for side in ("DOWN","SKIP",None):
            db.execute("UPDATE predictions SET decision=? WHERE rowid=1",(side,))
            self.assertIsNone(live.consensus(db,T,T+7,T))
        db.execute("UPDATE predictions SET decision='DOWN'")
        self.assertEqual(live.consensus(db,T,T+7,T),("DOWN",27))
        db.execute("UPDATE predictions SET status='late' WHERE rowid=1")
        self.assertIsNone(live.consensus(db,T,T+7,T))
        db.execute("UPDATE predictions SET status='ok'")
        db.execute("UPDATE markets SET period='BTC-1H'")
        self.assertIsNone(live.consensus(db,T,T+7,T))
        db.execute("UPDATE markets SET period='PREDICT-BTC-4H'")
        self.assertIsNone(live.consensus(db,T,T+7,T))

    def test_market(self):
        self.assertEqual(live.slug_for(T),SLUG)
        self.assertEqual(live.select_market(CATEGORY,T,"DOWN")[1],"102")
        for cat in (dict(CATEGORY,protocol="PREDICT"),dict(CATEGORY,endsAt=CATEGORY["startsAt"]),
                    dict(CATEGORY,markets=[dict(MARKET,tradingStatus="CANCEL_ONLY")])):
            with self.assertRaises(ValueError):
                live.select_market(cat,T,"UP")

    def test_cap(self):
        for side in ("UP","DOWN"):
            self.assertEqual(live.buy_terms(BOOK,27,side,T,T+1),(8*10**17,125*10**16,0))
        self.assertIsNone(live.buy_terms(dict(BOOK,asks=[[.801,3]]),27,"UP",T,T+1))
        self.assertIsNone(live.buy_terms(dict(BOOK,bids=[[.19,100]]),27,"DOWN",T,T+1))
        self.assertEqual(live.buy_terms(dict(BOOK,asks=[[.81,5],[.5,.4]]),27,"UP",T,T+1),
                         (5*10**17,125*10**16,3750))
        for mid,now in ((22,T),(27,T+11)):
            with self.assertRaises(ValueError):
                live.buy_terms(BOOK,mid,"UP",T,now)

    def test_sdk_local(self):
        try:
            from predict_sdk import OrderBuilder,ChainId,OrderBuilderOptions
            from eth_account import Account
        except ImportError:
            self.skipTest("optional executor SDK")
        signer = Account.create()
        account = Account.create().address
        with patch("predict_sdk.order_builder.make_contracts") as contracts:
            validator = contracts.return_value.ecdsa_validator.functions
            validator.ecdsaValidatorStorage.return_value.call.return_value = signer.address
            builder = OrderBuilder.make(ChainId.BNB_MAINNET,signer,OrderBuilderOptions(predict_account=account))
        for price,bps in ((.01,9875),(.49,3875),(.51,3625),(.56,3000),(.79,125),(.799,13),(.8,0)):
            terms = live.buy_terms(dict(BOOK,asks=[[price,500]]),27,"UP",T,T+1)
            data = live.sign_order(builder,MARKET,"101",terms,account)
            order = data["order"]
            self.assertIs(type(order["expiration"]), int)
            self.assertEqual(order["maker"],account)
            self.assertEqual(order["signer"],account)
            self.assertTrue(order["signature"].startswith("0x01"))
            self.assertEqual(int(order["makerAmount"]),live.UNIT)
            self.assertEqual(int(order["takerAmount"]),125*10**16)
            self.assertEqual(int(order["makerAmount"])*100,int(order["takerAmount"])*80)
            self.assertEqual(data["strategy"],"MARKET")
            self.assertFalse(data["isFillOrKill"])
            self.assertEqual(data["slippageBps"],str(bps))
            self.assertTrue(data["isMinAmountOut"])
            self.assertEqual(int(data["pricePerShare"]),terms[0])
            self.assertGreaterEqual(live.UNIT**2,int(order["takerAmount"])*terms[0])
            json.dumps(data)
        for invalid in (terms._replace(min_shares_wei=125*10**16-1),
                        terms._replace(average_wei=801*10**15),terms._replace(slippage_bps=10000)):
            with self.assertRaises(ValueError):
                live.sign_order(builder,MARKET,"101",invalid,account)

        # Exercise the real SDK through the executor, with a fake REST transport.
        for side,token in (("UP","101"),("DOWN","102")):
            db = live.ledger(":memory:")
            self.addCleanup(db.close)
            def respond(path, body=None):
                if path.startswith("/categories/"):
                    return CATEGORY
                if path == "/markets/27/orderbook":
                    return dict(BOOK,asks=[[.51,5]],bids=[[.49,5]])
                self.assertEqual(path,"/orders")
                wire = body["data"]
                self.assertEqual(wire["strategy"],"MARKET")
                self.assertFalse(wire["isFillOrKill"])
                self.assertEqual(wire["pricePerShare"],str(51*10**16))
                self.assertEqual(wire["slippageBps"],"3625")
                self.assertTrue(wire["isMinAmountOut"])
                signed = wire["order"]
                self.assertEqual(str(signed["tokenId"]),token)
                self.assertEqual(int(signed["makerAmount"]),live.UNIT)
                self.assertEqual(int(signed["takerAmount"]),125*10**16)
                return {"orderHash":signed["hash"]}
            client = Mock(builder=builder,account=account)
            client.call.side_effect = respond
            with patch("nas.predict_live.time.time",return_value=T+1):
                live.execute(db,client,T,side,27)
            self.assertEqual(client.call.call_count,3)
            self.assertEqual(db.execute("SELECT status FROM attempts").fetchone(),("ACCEPTED",))

    @patch("nas.predict_live.time.time",return_value=T+4)
    def test_preview_no_post(self,clock):
        db = live.ledger(":memory:")
        self.addCleanup(db.close)
        client = Mock(builder=None)
        client.call.side_effect=[CATEGORY,BOOK]
        live.execute(db,client,T,"UP",27)
        self.assertEqual(client.call.call_count,2)
        self.assertEqual(db.execute("SELECT status FROM attempts").fetchone()[0],"DRY_RUN")

    @patch("nas.predict_live.time.time",return_value=T+4)
    @patch("nas.predict_live.sign_order",return_value={"order":{"hash":"0x123"}})
    def test_timeout_never_resubmits(self,sign,clock):
        db = live.ledger(":memory:")
        self.addCleanup(db.close)
        client=Mock()
        client.call.side_effect=[CATEGORY,BOOK,TimeoutError(),CATEGORY,BOOK,
            dict(order={"hash":"0x123"},marketId=27,status="CANCELLED",amountFilled="200000000000000000")]
        with self.assertRaises(TimeoutError):
            live.execute(db,client,T,"UP",27)
        live.execute(db,client,T,"UP",27)
        self.assertEqual(sum(c.args[0]=="/orders" for c in client.call.call_args_list),1)
        live.reconcile(db,client)
        self.assertEqual(db.execute("SELECT status,filled_wei FROM attempts").fetchone(),
                         ("CANCELLED","200000000000000000"))

    @patch("nas.predict_live.time.time",return_value=T+4)
    def test_above_cap_records_skip_once(self,clock):
        db = live.ledger(":memory:")
        self.addCleanup(db.close)
        client = Mock()
        client.call.side_effect=[CATEGORY,dict(BOOK,asks=[[.81,10]])]
        live.execute(db,client,T,"UP",27)
        self.assertEqual(client.call.call_count,2)
        self.assertEqual(db.execute("SELECT status FROM attempts").fetchone()[0],"NO_ASK_AT_OR_BELOW_80")

    @patch.dict("os.environ", PREDICT_FUN_API_KEY="secret")
    def test_error_code_only(self):
        client = live.Client(False)
        response = Mock(status_code=400)
        response.json.return_value = dict(success=False, error="create_order_invalid_numeric_value",
                                          message="private client info")
        with patch.object(client.session,"request",return_value=response):
            with self.assertRaises(live.ApiError) as ctx:
                client.call("/orders", {"data":"secret"})
            self.assertEqual(str(ctx.exception),"POST /orders HTTP=400 error=create_order_invalid_numeric_value")
            response.status_code=502
            response.json.side_effect=ValueError("private HTML")
            with self.assertRaises(live.ApiError) as ctx:
                client.call("/orders/0x123")
            self.assertEqual(str(ctx.exception),"GET /orders/0x123 HTTP=502 error=no_error_code")

    def test_forbidden_diagnostics_do_not_log_response_text(self):
        trace = "5c1e0d7a9b3f4e62a8d1c7f0b2e49a35"
        data = dict(error="forbidden", trace=trace,
                    message="This operation is not available in your jurisdiction.")
        error = live.ApiError("POST","/orders",403,data)
        self.assertEqual(live.diagnostic(error),
                         "POST /orders HTTP=403 error=forbidden hint=restricted_region trace="+trace)
        data.update(message="private wallet details", trace="secret\n"+trace)
        error = live.ApiError("POST","/orders",403,data)
        self.assertEqual(live.diagnostic(error),
                         "POST /orders HTTP=403 error=forbidden hint=check_region_or_wallet")

    @patch("nas.predict_live.time.time",return_value=T+4)
    @patch("nas.predict_live.sign_order",return_value={"order":{"hash":"0x123"}})
    def test_rejection_and_ambiguous_errors(self,sign,clock):
        for http,code,expected in [
                (400,"create_order_invalid_expiration_timestamp","REJECTED:create_order_invalid_expiration_timestamp"),
                (400,"create_order_duplicate_order","SUBMISSION_UNKNOWN"),
                (403,"forbidden","REJECTED:forbidden"),
                (403,None,"SUBMISSION_UNKNOWN"),
                (503,"forbidden","SUBMISSION_UNKNOWN"),
                (503,"unavailable","SUBMISSION_UNKNOWN")]:
            with self.subTest(http=http,code=code):
                db = live.ledger(":memory:")
                self.addCleanup(db.close)
                client=Mock()
                client.call.side_effect=[CATEGORY,BOOK,live.ApiError("POST","/orders",http,{"error":code}),
                                         CATEGORY,BOOK]
                with self.assertLogs(level="ERROR") as logs:
                    live.execute(db,client,T,"UP",27)
                    live.execute(db,client,T,"UP",27)
                self.assertIn("error="+(code or "no_error_code"),logs.output[0])
                self.assertIn("status="+expected,logs.output[0])
                self.assertEqual(db.execute("SELECT status FROM attempts").fetchone()[0],expected)
                self.assertEqual(sum(c.args[0]=="/orders" for c in client.call.call_args_list),1)
                if expected.startswith("REJECTED:"):
                    client.call.reset_mock()
                    live.reconcile(db,client)
                    client.call.assert_not_called()

    @patch("nas.predict_live.execute")
    @patch("nas.predict_live.Client")
    def test_lookup_only(self,client,execute):
        digest="0x"+"a"*64
        client.return_value.call.return_value=dict(order={"hash":digest},marketId=27,
                                                  status="FILLED",amountFilled="123")
        with patch("sys.argv",["predict_live","--check-order",digest]):
            live.main()
        client.return_value.call.assert_called_once_with("/orders/"+digest)
        execute.assert_not_called()

    @patch("nas.predict_live.time.time",return_value=T+4)
    def test_repeated_not_found_pauses_without_resubmitting(self,clock):
        db = live.ledger(":memory:")
        self.addCleanup(db.close)
        with db:
            db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?)",
                       (T,"UP",27,"1","0x123","SUBMISSION_UNKNOWN",None,T))
        client = Mock()
        client.call.side_effect = live.ApiError("GET","/orders/0x123",404,{"error":"not_found"})
        with self.assertLogs(level="WARNING") as logs:
            for offset in (4,34,64,94,124,3600):
                clock.return_value = T+offset
                live.reconcile(db,client)
        self.assertEqual(len(logs.output),2)
        self.assertEqual(client.call.call_count,3)
        self.assertEqual(db.execute("SELECT status,filled_wei FROM attempts").fetchone(),
                         ("CHECK_MANUALLY",None))
        self.assertTrue(db.execute("SELECT 1 FROM attempts WHERE opening=?", (T,)).fetchone())

    @patch("nas.predict_live.time.time",return_value=T+4)
    def test_accepted_recovers_from_404_and_outage(self,clock):
        db = live.ledger(":memory:")
        self.addCleanup(db.close)
        with db:
            db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?)",
                       (T,"UP",27,"1","0x123","ACCEPTED",None,T))
        client = Mock()
        missing = live.ApiError("GET","/orders/0x123",404,{"error":"not_found"})
        client.call.side_effect = [missing,missing,missing,TimeoutError(),
            dict(order={"hash":"0x123"},marketId=27,status="FILLED",amountFilled="123")]
        with self.assertLogs(level="WARNING"):
            for offset in (4,34,94,214,454):
                clock.return_value = T+offset
                live.reconcile(db,client)
        self.assertEqual(db.execute("SELECT status,filled_wei FROM attempts").fetchone(),("FILLED","123"))
        self.assertFalse(db.execute("SELECT 1 FROM lookup_retries").fetchone())

    def test_every_tick_can_sweep_to_exactly_80(self):
        for tick in range(1,801):
            book = dict(BOOK,asks=[[tick/1000,2000]],bids=[[(1000-tick)/1000,2000]])
            for side in ("UP","DOWN"):
                price,take,bps = live.buy_terms(book,27,side,T,T+1)
                self.assertEqual(price,tick*10**15)
                self.assertEqual(take,125*10**16)
                self.assertEqual(bps,10000-(tick*10000//800))
                self.assertEqual(live.UNIT**2,take*800*10**15)
                self.assertLess(live.UNIT**2,take*801*10**15)

    def test_multiple_levels_use_vwap_and_worst_eligible_price(self):
        book = dict(BOOK,asks=[[.81,10],[.60,5],[.51,1]],bids=[[.49,1],[.40,5]])
        for side in ("UP","DOWN"):
            price,take,bps = live.buy_terms(book,27,side,T,T+1)
            self.assertEqual(price,live.UNIT*60//109)
            self.assertEqual(take,125*10**16)
            self.assertEqual(bps,2500)

    def test_moving_book_can_cross_80_but_not_81(self):
        for side in ("UP","DOWN"):
            quote = dict(BOOK,asks=[[.51,10]],bids=[[.49,10]])
            terms = live.buy_terms(quote,27,side,T,T+1)
            self.assertEqual(terms,(51*10**16,125*10**16,3625))
            for cents in (51,52,60,79,80,81):
                self.assertEqual(cents*terms.min_shares_wei <= 100*live.UNIT, cents <= 80)

    @patch("nas.predict_live.time.time",return_value=T+4)
    @patch("nas.predict_live.sign_order",return_value={"order":{"hash":"0x123"}, "slippageBps":"0"})
    def test_cancelled_zero_after_acceptance_never_reposts(self,sign,clock):
        db = live.ledger(":memory:")
        self.addCleanup(db.close)
        client,trace = Mock(),Mock()
        trace.ready.is_set.return_value = False
        client.call.side_effect = [CATEGORY,BOOK,dict(orderHash="0x123"),
            dict(order={"hash":"0x123"},marketId=27,status="CANCELLED",amountFilled="0"),
            CATEGORY,BOOK]
        with self.assertLogs(level="INFO") as logs:
            live.execute(db,client,T,"UP",27,trace)
            live.reconcile(db,client)
            live.reconcile(db,client)
            live.execute(db,client,T,"UP",27)
        self.assertEqual(trace.digest,"0x123")
        trace.ready.wait.assert_not_called()
        self.assertEqual(db.execute("SELECT status,filled_wei FROM attempts").fetchone(),("CANCELLED","0"))
        self.assertEqual(sum(c.args[0]=="/orders" for c in client.call.call_args_list),1)
        self.assertTrue(any("CANCELLED filled_wei=0" in line for line in logs.output))

    def test_wallet_trace_only_logs_matching_safe_events(self):
        ws = Mock()
        trace = live.WalletTrace()
        trace.digest = "0xabc"
        topic = "predictWalletEvents/privateJWT"
        def event(digest,kind,reason):
            return json.dumps(dict(type="M",topic=topic,
                          data=dict(type=kind,orderHash=digest,reason=reason,details="secret")))
        ws.recv.side_effect = [json.dumps(dict(type="R",requestId=1,success=True)),
            json.dumps(dict(type="M",topic="heartbeat",data=123)),
            event("0xother","orderAccepted","private"),
            event("0xABC","orderNotAccepted","noMarketMatch"),
            event("0xabc","orderCancelled","secret"),TimeoutError()]
        with self.assertLogs(level="INFO") as logs:
            trace._listen(ws,topic)
        self.assertTrue(trace.ready.is_set())
        self.assertEqual(json.loads(ws.send.call_args.args[0]),dict(method="heartbeat",data=123))
        self.assertEqual(len(logs.output),2)
        self.assertIn("reason=noMarketMatch",logs.output[0])
        self.assertIn("reason=unspecified",logs.output[1])
        self.assertNotRegex(str(logs.output),"private|secret|0xother")

    def test_wallet_trace_connection_failure_redacted(self):
        try:
            import websockets.sync.client
        except ImportError:
            self.skipTest("optional executor websocket")
        trace = live.WalletTrace()
        with patch("websockets.sync.client.connect",side_effect=OSError("private")), self.assertLogs() as logs:
            trace._run({"Authorization":"Bearer secret","x-api-key":"private"})
        self.assertTrue(trace.ready.is_set())
        self.assertIn("OSError",logs.output[0])
        self.assertNotRegex(str(logs.output),"private|secret")

    def test_mismatched_signal_cannot_order(self):
        db=live.ledger(":memory:")
        self.addCleanup(db.close)
        client=Mock()
        client.call.return_value=CATEGORY
        with self.assertRaisesRegex(ValueError,"signal market changed"):
            live.execute(db,client,T,"UP",28)
        client.call.assert_called_once_with("/categories/"+SLUG)
        self.assertIsNone(db.execute("SELECT 1 FROM attempts").fetchone())
