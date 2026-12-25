"""Opt-in Predict Account executor, isolated from model credentials and the web app."""
from contextlib import closing
from decimal import Decimal
from fractions import Fraction
from math import ceil
from typing import NamedTuple
import argparse
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import time

import requests

from nas.predict_events import WalletTrace
from nas import llm_predict_fun as pf

MODELS = {"deepseek/deepseek-flash", "glm-5.3-flash", "gpt-6.2-sol"}
API = "https://api.predict.fun/v1"
UNIT = 10**18
CAP = Fraction(80, 100)
MIN_SHARES_WEI = ceil(UNIT / CAP)
BPS = 10_000
SIGNALS = Path("/signals/btc_1h_4h.sqlite3")
STATE = Path("/trades/attempts.sqlite3")


def consensus(db, start, now, activated):
    rows = db.execute("""SELECT slug,model,status,decision,received,market FROM predictions
        JOIN markets USING(slug) WHERE period=? AND start=? AND end=? AND winner IS NULL""",
        (pf.HOUR,start,start+3600)).fetchall()
    if len(rows) != 3 or {r[1] for r in rows} != MODELS or len({r[0] for r in rows}) != 1:
        return None
    side = rows[0][3]
    if side not in ("UP","DOWN") or any(r[2] != "ok" or r[3] != side or not r[4]
                                         or not start <= r[4] <= now for r in rows):
        return None
    if not start <= now < start+3600 or max(r[4] for r in rows) < activated:
        return None
    try:
        market = json.loads(rows[0][5])
    except (TypeError, ValueError):
        return None
    slug = slug_for(start)
    if (not isinstance(market, dict) or rows[0][0] != "predict.fun:"+slug
            or market.get("slug") != rows[0][0] or market.get("event_slug") != slug
            or market.get("strategy") != pf.HOUR or market.get("start") != start
            or market.get("end") != start+3600 or market.get("resolution_source") != pf.SPOT
            or not re.fullmatch(r"[1-9][0-9]{0,18}", str(market.get("market_id")))):
        return None
    return side, int(market["market_id"])


def slug_for(start):
    return pf.event_slug(start, pf.HOUR)


def select_market(category, start, side):
    slug = slug_for(start)
    market, = category["markets"]
    rules = category["description"]
    if (category["slug"] != slug or market["categorySlug"] != slug
            or category["protocol"] != "LEGACY" or category["status"] != "OPEN"
            or category["marketVariant"] != "CRYPTO_UP_DOWN"
            or any(pf.epoch(category[k]) != t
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


class BuyTerms(NamedTuple):
    average_wei: int
    min_shares_wei: int
    slippage_bps: int


def buy_terms(book, market_id, side, start, now):
    """Quote the current book, but allow immediate execution through 80 cents."""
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
        price = Fraction(price)
        levels.append((price if side=="UP" else 1-price,Fraction(qty)))
    if not levels:
        return None
    # Keep the VWAP exact until conversion to wei. Decimal division followed
    # by inversion can turn a single 51 cent level into 51 cents minus 1 wei.
    spent = shares = Fraction(0)
    for price,qty in sorted(levels):
        if price > CAP or spent >= 1:
            break
        cost = min(price*qty,1-spent)
        shares += cost/price
        spent += cost
        worst = price
    if not shares:
        return None
    # Legacy min-out BUY: the SDK discounts shares at the last consumed tier.
    # Round tolerance up to cover the cap even on a half-bp tick. Never derive
    # the signed minimum from rounded bps: 1 USDT / 1.25 shares fixes it at 80c.
    slippage = ceil(BPS * (1 - worst / CAP))
    return BuyTerms(int(spent*UNIT/shares), MIN_SHARES_WEI, slippage)


def sign_order(builder, market, token, terms, account=None):
    from predict_sdk import BuildOrderInput, Side
    average, take, slippage = terms
    if (not 0 < average <= CAP*UNIT or take != MIN_SHARES_WEI
            or not 0 <= slippage < BPS or UNIT > take*CAP):
        raise ValueError("price or quantity")
    order = builder.build_order("MARKET", BuildOrderInput(
        side=Side.BUY, token_id=token, maker_amount=UNIT, taker_amount=take,
        fee_rate_bps=market["feeRateBps"], maker=account, signer=account))
    typed = builder.build_typed_data(order, is_neg_risk=market["isNegRisk"],
                                     is_yield_bearing=market["isYieldBearing"])
    signed = builder.sign_typed_data_order(typed)
    if (int(signed.maker_amount) != UNIT or int(signed.taker_amount) != take
            or signed.token_id != token or signed.side != Side.BUY):
        raise ValueError("signed terms")
    if account and (signed.maker != account or signed.signer != account):
        raise ValueError("unexpected account")
    # The SDK represents uint256 values as strings. Legacy REST declares
    # expiration as int64; normalize the wire type without changing its value.
    fields = dict(typed.message, expiration=int(signed.expiration),
                  hash=builder.build_typed_data_hash(typed), signature=signed.signature)
    return dict(order=fields, strategy="MARKET", isFillOrKill=False, pricePerShare=str(average),
                isMinAmountOut=True, slippageBps=str(slippage))


class ApiError(Exception):
    """Keep raw response text and request credentials out of logs."""
    def __init__(self, method, path, status, data):
        code = data.get("error") if isinstance(data, dict) else None
        if not isinstance(code, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,95}", code):
            code = "no_error_code"
        self.code = code
        self.status = status
        summary = f"{method} {path} HTTP={status} error={code}"
        if status == 403 and code == "forbidden":
            # Human-readable text is only a diagnostic hint, never a state transition.
            message = data.get("message")
            if (isinstance(message, str) and message.strip().rstrip(".").lower()
                    == "this operation is not available in your jurisdiction"):
                summary += " hint=restricted_region"
            else:
                summary += " hint=check_region_or_wallet"
            trace = data.get("trace")
            if isinstance(trace, str) and re.fullmatch(r"[0-9a-fA-F]{32}", trace):
                summary += f" trace={trace}"
        super().__init__(summary)


def diagnostic(exc):
    # SDK exceptions, response messages and request headers can contain secrets.
    return str(exc) if isinstance(exc, ApiError) else type(exc).__name__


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
            self.account = account
            key = Path("/run/secrets/privy_key").read_text().strip()
            self.builder = OrderBuilder.make(ChainId.BNB_MAINNET,key,OrderBuilderOptions(
                predict_account=account,rpc_url=os.getenv("PREDICT_RPC_URL") or None))
            message = self.call("/auth/message")["message"]
            signature = self.builder.sign_predict_account_message(message)
            token = self.call("/auth",dict(signer=account,message=message,signature=signature))["token"]
            self.session.headers["Authorization"] = "Bearer "+token

    def call(self, path, body=None):
        method = "GET" if body is None else "POST"
        response = self.session.request(method, API+path, json=body, timeout=(4,8), allow_redirects=False)
        try:
            data = response.json()
        except ValueError:
            data = None
        if (not 200 <= response.status_code < 300 or not isinstance(data, dict)
                or data.get("success") is not True or "data" not in data):
            raise ApiError(method, path, response.status_code, data)
        return data["data"]


def ledger(path):
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS attempts(
        opening INTEGER PRIMARY KEY, side TEXT, market_id INTEGER, price_wei TEXT,
        hash TEXT, status TEXT, filled_wei TEXT, updated REAL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS lookup_retries(
        opening INTEGER PRIMARY KEY, failures INTEGER, missing INTEGER, next_check REAL)""")
    return db


def execute(db, client, start, side, expected_market_id, trace=None):
    # Start diagnostics alongside the market lookup. Never wait to sweep.
    if trace is not None:
        trace.start(client.session.headers)
    market, token = select_market(client.call("/categories/"+slug_for(start)),start,side)
    mid = market["id"]
    if mid != expected_market_id:
        raise ValueError("Predict.fun signal market changed")
    book = client.call(f"/markets/{mid}/orderbook")
    terms = buy_terms(book,mid,side,start,time.time())
    order = None
    status = "NO_ASK_AT_OR_BELOW_80" if not terms else "DRY_RUN"
    if terms and client.builder is not None:
        order = sign_order(client.builder,market,token,terms,client.account)
        status = "SUBMISSION_UNKNOWN"
    now = time.time()
    if not start <= now < start+3600 or now-book["updateTimestampMs"]/1000 > 10:
        raise ValueError("expired")
    digest = order["order"]["hash"] if order else None
    # Durable intent BEFORE network submission. Never repeat after timeout/crash.
    with db:
        inserted = db.execute("INSERT OR IGNORE INTO attempts VALUES(?,?,?,?,?,?,NULL,?)",
                              (start,side,mid,str(terms.average_wei) if terms else None,digest,status,now))
    if not inserted.rowcount:
        return
    logging.info("BTC 1H %s %s %s %s",start,side,"SUBMITTING" if order else status,digest or "")
    if terms:
        logging.info("BTC 1H %s MARKET sweep market=%s cap_cents=80 avg_price_wei=%s "
                     "min_shares_wei=%s slippage_bps=%s book_age_ms=%d",
                     start,mid,terms.average_wei,terms.min_shares_wei,terms.slippage_bps,
                     now*1000-book["updateTimestampMs"])
    if order:
        if trace is not None:
            trace.digest = digest
            if not trace.ready.is_set():
                logging.warning("Wallet diagnostics pending; early events may be missed")
        if time.time() >= start+3600 or time.time()-book["updateTimestampMs"]/1000 > 10:
            with db:
                db.execute("UPDATE attempts SET status='EXPIRED_BEFORE_SEND' WHERE opening=?", (start,))
            return
        try:
            data = client.call("/orders", {"data":order})
        except ApiError as exc:
            # An API refusal is definitive. A bare 403 from a proxy is ambiguous.
            forbidden = exc.status == 403 and exc.code == "forbidden"
            invalid = (exc.status in (400, 422) and exc.code.startswith("create_order_")
                       and exc.code not in ("create_order_contract_order_filled_or_cancelled",
                                            "create_order_duplicate_order"))
            if forbidden or invalid:
                status = "REJECTED:"+exc.code
                with db:
                    db.execute("UPDATE attempts SET status=?,updated=? WHERE opening=?",
                               (status,time.time(),start))
            logging.error("BTC 1H %s hash=%s %s status=%s",start,digest,exc,status)
            return
        if data["orderHash"].lower() != digest.lower():
            raise ValueError("order hash mismatch")
        with db:
            db.execute("UPDATE attempts SET status='ACCEPTED' WHERE opening=?", (start,))
        logging.info("Order accepted, awaiting fill %s",digest)


def lookup(client, digest):
    data = client.call("/orders/"+digest)
    if (data["order"].get("hash") or digest).lower() != digest.lower():
        raise ValueError("order identity")
    return data["marketId"], data["status"], str(int(data["amountFilled"]))


def reconcile(db, client):
    now = time.time()
    rows = db.execute("""SELECT opening,market_id,hash,status,
        coalesce(failures,0),coalesce(missing,0) FROM attempts
        LEFT JOIN lookup_retries USING(opening)
        WHERE status IN ('SUBMISSION_UNKNOWN','ACCEPTED','OPEN') AND opening>?
        AND coalesce(next_check,0)<=?""", (now-86400,now)).fetchall()
    for start,mid,digest,previous,failures,missing in rows:
        try:
            market_id, state, filled = lookup(client,digest)
            if market_id != mid:
                raise ValueError("order identity")
        except Exception as exc:
            absent = isinstance(exc, ApiError) and exc.status == 404 and exc.code == "not_found"
            missing = missing+1 if absent else 0
            failures += 1
            # An unconfirmed POST followed by 404 is not proof of rejection.
            # Never retire orders the exchange already acknowledged on a 404.
            if previous == "SUBMISSION_UNKNOWN" and missing >= 3:
                with db:
                    db.execute("""UPDATE attempts SET status='CHECK_MANUALLY',updated=?
                        WHERE opening=? AND status='SUBMISSION_UNKNOWN' AND hash=?""",
                        (now,start,digest))
                    db.execute("DELETE FROM lookup_retries WHERE opening=?", (start,))
                logging.warning("Automatic lookup paused; check hash %s manually: %s",digest,diagnostic(exc))
                continue
            delay = min(900,30 * 2**min(failures-1,5))
            with db:
                db.execute("INSERT OR REPLACE INTO lookup_retries VALUES(?,?,?,?)",
                           (start,failures,missing,now+delay))
            if failures == 1 or missing == 1:
                logging.warning("Lookup %s failed; retry in %ss: %s",digest,delay,diagnostic(exc))
            continue
        with db:
            db.execute("""UPDATE attempts SET status=?,filled_wei=?,updated=?
                       WHERE opening=? AND hash=? AND status=?""",
                       (state,filled,now,start,digest,previous))
            db.execute("DELETE FROM lookup_retries WHERE opening=?", (start,))
        if state == "CANCELLED" and filled == "0":
            logging.warning("Order %s CANCELLED filled_wei=0; check wallet events for this hash",digest)
        else:
            logging.info("Order %s %s filled_wei=%s",digest,state,filled)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-order", help="Authenticate and look up one order hash, then exit")
    args = parser.parse_args()
    if args.check_order:
        if not re.fullmatch(r"0x[0-9a-fA-F]{64}", args.check_order):
            parser.error("invalid order hash")
        try:
            mid,status,filled = lookup(Client(True),args.check_order)
            logging.info("market=%s status=%s filled_wei=%s",mid,status,filled)
        except Exception as exc:
            logging.error("Order lookup: %s",diagnostic(exc))
            raise SystemExit(1) from None
        return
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
                    signal = consensus(signals,start,now,activated)
                if signal:
                    execute(db,client,start,*signal,trace=WalletTrace() if live else None)
            if live and now >= check:
                check = now+30
                reconcile(db,client)
            time.sleep(2)
        except Exception as exc:
            logging.error("Predict executor: %s",diagnostic(exc))
            time.sleep(10)


if __name__ == "__main__":
    main()
