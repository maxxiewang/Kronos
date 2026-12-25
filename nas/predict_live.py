"""Opt-in Predict Account executor, isolated from model credentials and the web app."""
from contextlib import closing
from datetime import datetime
from decimal import Decimal, ROUND_CEILING
import logging
import os
from pathlib import Path
import sqlite3
import time
from zoneinfo import ZoneInfo

import requests

MODELS = {"deepseek/deepseek-flash", "glm-5.3-flash", "gpt-6.2-sol"}
API = "https://api.predict.fun/v1"
UNIT = 10**18
CAP = Decimal("0.80")
SIGNALS = Path("/signals/btc_1h_4h.sqlite3")
STATE = Path("/trades/attempts.sqlite3")


def consensus(db, start, now, activated):
    rows = db.execute("""SELECT slug,model,status,decision,received FROM predictions
        JOIN markets USING(slug) WHERE period='BTC-1H' AND start=? AND end=? AND winner IS NULL""",
        (start,start+3600)).fetchall()
    if len(rows) != 3 or {r[1] for r in rows} != MODELS or len({r[0] for r in rows}) != 1:
        return None
    side = rows[0][3]
    if side not in ("UP","DOWN") or any(r[2] != "ok" or r[3] != side or not r[4]
                                         or not start <= r[4] <= now for r in rows):
        return None
    if not start <= now < start+3600 or max(r[4] for r in rows) < activated:
        return None
    return side


def slug_for(start):
    dt = datetime.fromtimestamp(start,ZoneInfo("America/New_York"))
    return f"bitcoin-up-or-down-{dt:%B}-{dt.day}-{dt.year}-{dt.hour%12 or 12}{dt:%p}-et".lower()


def select_market(category, start, side):
    slug = slug_for(start)
    market, = category["markets"]
    rules = category["description"]
    if (category["slug"] != slug or market["categorySlug"] != slug
            or category["protocol"] != "LEGACY" or category["status"] != "OPEN"
            or category["marketVariant"] != "CRYPTO_UP_DOWN"
            or any(datetime.fromisoformat(category[k]).timestamp() != t
                   for k,t in (("startsAt",start),("endsAt",start+3600)))
            or "BTC/USDT 1 hour" not in rules or "Binance" not in rules
            or "greater than or equal" not in rules
            or market["tradingStatus"] != "OPEN" or market["status"] not in ("REGISTERED","UNPAUSED")
            or type(market["id"]) is not int or type(market["feeRateBps"]) is not int
            or not 0 <= market["feeRateBps"] <= 10000):
        raise ValueError("market")
    outcomes = {item["name"].upper():item for item in market["outcomes"]}
    if (len(market["outcomes"]) != 2 or {k:v["indexSet"] for k,v in outcomes.items()} != {"UP":1,"DOWN":2}
            or outcomes["UP"]["positionId"] == outcomes["DOWN"]["positionId"]):
        raise ValueError("outcomes")
    token = outcomes[side]["positionId"]
    if not token.isdigit() or int(token) <= 0:
        raise ValueError("token")
    return market, token


def buy_terms(book, market_id, side, start, now):
    """Keep the exact 1 USDT minimum. Do not round the buy notional down to shares."""
    if side not in ("UP","DOWN") or book["marketId"] != market_id:
        raise ValueError("book")
    timestamp = book["updateTimestampMs"]/1000
    if not start <= timestamp < start+3600 or not -2 <= now-timestamp <= 10:
        raise ValueError("stale")
    levels = []
    for p,q in book["asks" if side=="UP" else "bids"]:
        price, qty = Decimal(str(p)), Decimal(str(q))
        if not 0 < price < 1 or not qty.is_finite() or qty <= 0:
            raise ValueError("level")
        levels.append((price if side=="UP" else 1-price,qty))
    if not levels:
        return None
    spent = shares = Decimal(0)
    for price,qty in sorted(levels):
        if price > CAP or spent >= 1:
            break
        cost = min(price*qty,1-spent)
        shares += cost/price
        spent += cost
        worst = price
    if not shares:
        return None
    # For partial depth, leave the remainder cancellable. The signed ratio
    # limits the buy price even if the book moves before matching.
    take = int((UNIT/worst).to_integral_value(rounding=ROUND_CEILING))
    return min(int(worst*UNIT), int(spent*UNIT/shares)), take


def sign_order(builder, market, token, terms):
    from predict_sdk import BuildOrderInput, Side
    average, take = terms
    if not 0 < average <= int(CAP*UNIT) or take <= UNIT or UNIT*UNIT > take*int(CAP*UNIT):
        raise ValueError("price or quantity")
    order = builder.build_order("MARKET", BuildOrderInput(
        side=Side.BUY, token_id=token, maker_amount=UNIT, taker_amount=take,
        fee_rate_bps=market["feeRateBps"]))
    typed = builder.build_typed_data(order, is_neg_risk=market["isNegRisk"],
                                     is_yield_bearing=market["isYieldBearing"])
    signed = builder.sign_typed_data_order(typed)
    if (int(signed.maker_amount) != UNIT or int(signed.taker_amount) != take
            or signed.token_id != token or signed.side != Side.BUY):
        raise ValueError("signed terms")
    fields = dict(typed.message, hash=builder.build_typed_data_hash(typed), signature=signed.signature)
    return dict(order=fields, strategy="MARKET", isFillOrKill=False, pricePerShare=str(average),
                isMinAmountOut=True, slippageBps="0")


class Client:
    def __init__(self, live):
        self.session = requests.Session()
        self.session.headers["x-api-key"] = os.environ["PREDICT_FUN_API_KEY"].strip()
        if not self.session.headers["x-api-key"]:
            raise ValueError("missing API key")
        self.builder = None
        if live:
            from predict_sdk import ChainId, OrderBuilder, OrderBuilderOptions
            from web3 import Web3
            account = Web3.to_checksum_address(os.environ["PREDICT_ACCOUNT"])
            key = Path("/run/secrets/privy_key").read_text().strip()
            self.builder = OrderBuilder.make(ChainId.BNB_MAINNET,key,OrderBuilderOptions(
                predict_account=account,rpc_url=os.getenv("PREDICT_RPC_URL") or None))
            message = self.call("/auth/message")["message"]
            signature = self.builder.sign_predict_account_message(message)
            token = self.call("/auth",dict(signer=account,message=message,signature=signature))["token"]
            self.session.headers["Authorization"] = "Bearer "+token

    def call(self, path, body=None):
        response = self.session.request("GET" if body is None else "POST", API+path,
                                        json=body, timeout=(4,8), allow_redirects=False)
        response.raise_for_status()
        data = response.json()
        if data.get("success") is not True:
            raise ValueError("API rejection")
        return data["data"]


def ledger(path):
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS attempts(
        opening INTEGER PRIMARY KEY, side TEXT, market_id INTEGER, price_wei TEXT,
        hash TEXT, status TEXT, filled_wei TEXT, updated REAL)""")
    return db


def execute(db, client, start, side):
    market, token = select_market(client.call("/categories/"+slug_for(start)),start,side)
    mid = market["id"]
    book = client.call(f"/markets/{mid}/orderbook")
    terms = buy_terms(book,mid,side,start,time.time())
    order = None
    status = "NO_ASK_AT_OR_BELOW_80" if not terms else "DRY_RUN"
    if terms and client.builder is not None:
        order = sign_order(client.builder,market,token,terms)
        status = "SUBMISSION_UNKNOWN"
    now = time.time()
    if not start <= now < start+3600 or now-book["updateTimestampMs"]/1000 > 10:
        raise ValueError("expired")
    digest = order["order"]["hash"] if order else None
    # Durable intent BEFORE network submission. Never repeat after timeout/crash.
    with db:
        inserted = db.execute("INSERT OR IGNORE INTO attempts VALUES(?,?,?,?,?,?,NULL,?)",
                              (start,side,mid,str(terms[0]) if terms else None,digest,status,now))
    if not inserted.rowcount:
        return
    logging.info("BTC 1H %s %s %s %s",start,side,status,digest or "")
    if order:
        if time.time() >= start+3600 or time.time()-book["updateTimestampMs"]/1000 > 10:
            return
        data = client.call("/orders", {"data":order})
        if data["orderHash"].lower() != digest.lower():
            raise ValueError("order hash mismatch")
        with db:
            db.execute("UPDATE attempts SET status='ACCEPTED' WHERE opening=?", (start,))
        logging.info("Order accepted, awaiting fill %s",digest)


def reconcile(db, client):
    rows = db.execute("""SELECT opening,market_id,hash FROM attempts
        WHERE status IN ('SUBMISSION_UNKNOWN','ACCEPTED','OPEN') AND opening>?""",
        (time.time()-86400,)).fetchall()
    for start,mid,digest in rows:
        try:
            data = client.call("/orders/"+digest)
            if data["marketId"] != mid or (data["order"].get("hash") or digest).lower() != digest.lower():
                raise ValueError("order identity")
            state, filled = data["status"], str(int(data["amountFilled"]))
            with db:
                db.execute("UPDATE attempts SET status=?,filled_wei=?,updated=? WHERE opening=?",
                           (state,filled,time.time(),start))
            logging.info("Order %s %s filled_wei=%s",digest,state,filled)
        except Exception as exc:
            logging.warning("Check hash %s manually if unresolved: %s",digest,type(exc).__name__)


def main():
    logging.basicConfig(level=logging.INFO)
    live = os.getenv("PREDICT_LIVE") == "1"
    activated = time.time()
    client = None
    refresh = check = 0
    db = ledger(STATE if live else STATE.with_name("preview.sqlite3"))
    logging.info("Predict BTC 1H mode=%s", "LIVE" if live else "DRY_RUN")
    while True:
        try:
            now = time.time()
            start = int(now)//3600*3600
            if client is None or now >= refresh:
                client = Client(live)
                refresh = now+20*3600
            if not db.execute("SELECT 1 FROM attempts WHERE opening=?", (start,)).fetchone() and SIGNALS.exists():
                with closing(sqlite3.connect(SIGNALS.as_uri()+"?mode=ro",uri=True)) as signals:
                    side = consensus(signals,start,now,activated)
                if side:
                    execute(db,client,start,side)
            if live and now >= check:
                check = now+30
                reconcile(db,client)
            time.sleep(2)
        except Exception as exc:
            logging.error("Predict executor: %s",type(exc).__name__)
            time.sleep(10)


if __name__ == "__main__":
    main()
