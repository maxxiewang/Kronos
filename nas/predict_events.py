"""Short-lived, read-only diagnostics for one Predict order. REST owns the ledger."""
import json
import logging
from threading import Event, Thread
import time

EVENTS = {"orderAccepted", "orderNotAccepted", "orderMarketMatchPlan", "orderCancelled",
          "orderExpired", "orderTransactionSubmitted", "orderTransactionSuccess",
          "orderTransactionFailed"}
REASONS = {"noMarketMatch", "rejectedDuplicate", "rejectedPostOnly", "selfTradePrevention"}


class WalletTrace:
    def __init__(self):
        self.digest = None
        self.ready = Event()

    def start(self, headers):
        try:
            Thread(target=self._run, args=(headers,), daemon=True).start()
        except RuntimeError:
            self.ready.set()
            logging.warning("Wallet diagnostics thread unavailable")

    def _run(self, headers):
        try:
            from websockets.sync.client import connect
            from websockets.exceptions import ConnectionClosedOK
            token = headers["Authorization"].removeprefix("Bearer ")
            # Never log headers, raw frames, the subscription topic or error text.
            logger = logging.Logger("predict.wallet", level=logging.CRITICAL)
            logger.addHandler(logging.NullHandler())
            with connect("wss://ws.predict.fun/ws", additional_headers={"x-api-key": headers["x-api-key"]},
                         open_timeout=4, close_timeout=1, logger=logger) as ws:
                try:
                    self._listen(ws, "predictWalletEvents/"+token)
                except ConnectionClosedOK:
                    logging.info("Wallet diagnostics connection closed")
        except Exception as exc:
            logging.warning("Wallet diagnostics unavailable: %s", type(exc).__name__)
        finally:
            self.ready.set()

    def _listen(self, ws, topic):
        ws.send(json.dumps(dict(method="subscribe", requestId=1, params=[topic])))
        until = time.monotonic()+90
        while (remaining := until-time.monotonic()) > 0:
            try:
                message = json.loads(ws.recv(timeout=min(remaining,20)))
            except TimeoutError:
                return
            if message.get("topic") == "heartbeat":
                ws.send(json.dumps(dict(method="heartbeat", data=message["data"])))
            elif message.get("type") == "R" and message.get("requestId") == 1:
                if message.get("success") is not True:
                    logging.warning("Wallet diagnostics subscription refused")
                    return
                self.ready.set()
            elif message.get("topic") == topic and self.digest:
                data = message["data"]
                if str(data.get("orderHash")).lower() != self.digest.lower():
                    continue
                event = data.get("type")
                if event not in EVENTS:
                    continue
                reason = data.get("reason")
                logging.info("Order %s event=%s reason=%s", self.digest, event,
                             reason if reason in REASONS else "unspecified")
