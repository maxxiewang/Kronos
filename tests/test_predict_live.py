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
            CREATE TABLE markets(slug,period,start,end,winner);""")
        db.execute("INSERT INTO markets VALUES('s','BTC-1H',?,?,NULL)",(T,T+3600))
        for m in live.MODELS:
            db.execute("INSERT INTO predictions VALUES('s',?,'ok','UP',?)",(m,T+5))
        self.assertEqual(live.consensus(db,T,T+7,T),"UP")
        self.assertIsNone(live.consensus(db,T,T+7,T+6))
        for side in ("DOWN","SKIP",None):
            db.execute("UPDATE predictions SET decision=? WHERE rowid=1",(side,))
            self.assertIsNone(live.consensus(db,T,T+7,T))
        db.execute("UPDATE predictions SET decision='DOWN'")
        self.assertEqual(live.consensus(db,T,T+7,T),"DOWN")
        db.execute("UPDATE predictions SET status='late' WHERE rowid=1")
        self.assertIsNone(live.consensus(db,T,T+7,T))
        db.execute("UPDATE predictions SET status='ok'")
        db.execute("UPDATE markets SET period='BTC-4H'")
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
            self.assertEqual(live.buy_terms(BOOK,27,side,T,T+1),(8*10**17,125*10**16))
        self.assertIsNone(live.buy_terms(dict(BOOK,asks=[[.801,3]]),27,"UP",T,T+1))
        self.assertIsNone(live.buy_terms(dict(BOOK,bids=[[.19,100]]),27,"DOWN",T,T+1))
        self.assertEqual(live.buy_terms(dict(BOOK,asks=[[.81,5],[.5,.4]]),27,"UP",T,T+1),
                         (5*10**17,2*10**18))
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
        for price in (.01,.49,.51,.56,.79,.8):
            terms = live.buy_terms(dict(BOOK,asks=[[price,500]]),27,"UP",T,T+1)
            data = live.sign_order(builder,MARKET,"101",terms,account)
            order = data["order"]
            self.assertIs(type(order["expiration"]), int)
            self.assertEqual(order["maker"],account)
            self.assertEqual(order["signer"],account)
            self.assertTrue(order["signature"].startswith("0x01"))
            self.assertEqual(int(order["makerAmount"]),live.UNIT)
            self.assertGreater(int(order["takerAmount"]),live.UNIT)
            self.assertLessEqual(int(order["makerAmount"])*100,int(order["takerAmount"])*80)
            self.assertFalse(data["isFillOrKill"])
            json.dumps(data)

    @patch("nas.predict_live.time.time",return_value=T+4)
    def test_preview_no_post(self,clock):
        db = live.ledger(":memory:")
        self.addCleanup(db.close)
        client = Mock(builder=None)
        client.call.side_effect=[CATEGORY,BOOK]
        live.execute(db,client,T,"UP")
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
            live.execute(db,client,T,"UP")
        live.execute(db,client,T,"UP")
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
        live.execute(db,client,T,"UP")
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

    @patch("nas.predict_live.time.time",return_value=T+4)
    @patch("nas.predict_live.sign_order",return_value={"order":{"hash":"0x123"}})
    def test_rejection_and_ambiguous_errors(self,sign,clock):
        for http,code,expected in [
                (400,"create_order_invalid_expiration_timestamp","REJECTED:create_order_invalid_expiration_timestamp"),
                (400,"create_order_duplicate_order","SUBMISSION_UNKNOWN"),
                (503,"unavailable","SUBMISSION_UNKNOWN")]:
            with self.subTest(code=code):
                db = live.ledger(":memory:")
                self.addCleanup(db.close)
                client=Mock()
                client.call.side_effect=[CATEGORY,BOOK,live.ApiError("POST","/orders",http,{"error":code}),
                                         CATEGORY,BOOK]
                with self.assertLogs(level="ERROR") as logs:
                    live.execute(db,client,T,"UP")
                    live.execute(db,client,T,"UP")
                self.assertIn(code,logs.output[0])
                self.assertEqual(db.execute("SELECT status FROM attempts").fetchone()[0],expected)
                self.assertEqual(sum(c.args[0]=="/orders" for c in client.call.call_args_list),1)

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
