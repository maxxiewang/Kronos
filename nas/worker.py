"""Run the two BTC entry strategies as independent paper positions on Predict.fun."""
import json
import logging
import os
import time
from threading import Thread
from pathlib import Path

from nas.feeds import Feeds,epoch
from nas.inference import Models,PERIOD
from nas.storage import Store
from nas.strategies import STRATEGIES,entry_reason

LOG=logging.getLogger("kronos")
OPEN_GRACE=int(os.environ.get("KRONOS_OPEN_GRACE_SECONDS","300"))
SEED=Path(__file__).with_name("seed.json")


class Worker:
    def __init__(self,store,feeds,models,seeds):
        self.strategies=tuple(STRATEGIES)
        self.store=store
        self.feeds=feeds
        self.models=models
        self.current={}
        self.next_discovery={}
        self.next_result={}
        self.calibrations={}
        self.next_calibration={}
        for key in self.strategies:
            prior=self.store.gate(key)
            if prior is None or prior.get("magnitude_mode")!=STRATEGIES[key].magnitude_mode:
                gate=seeds[key]["gate"].copy()
                gate.update(start=epoch(gate["start"]),end=epoch(gate["end"]),source="historical_wfo")
                self.store.save_gate(key,gate)

    def status(self,key,phase,**details):
        self.store.status(key,{"phase":phase,"updated":int(time.time()),**details})

    def heartbeat(self,phase="running",**details):
        self.store.status("worker",{"phase":phase,"updated":int(time.time()),"strategies":list(self.strategies),**details})

    def discover(self,key,now):
        current=self.current.get(key)
        if current and now<current["end"]:
            return
        if now<self.next_discovery.get(key,0):
            return
        self.next_discovery[key]=now+10
        self.status(key,"checking_market",gate=self.store.gate(key))
        try:
            market=self.feeds.current_market(key,now)
            if market is None:
                self.status(key,"waiting_market",gate=self.store.gate(key))
                return
            if market["strategy"]!=key:
                raise ValueError("Market belongs to a different strategy")
            self.current[key]=market
            if self.store.round(market["slug"],key) is None:
                self.store.save_round({**market,"state":"pending","done":False,"entered":False,
                                       "first_seen_at":int(time.time())})
            self.status(key,"market_found",slug=market["slug"],next_open=market["end"],gate=self.store.gate(key))
        except Exception as error:
            LOG.warning("%s market discovery: %s",key,error)
            self.status(key,"data_error",error=str(error),gate=self.store.gate(key))

    def gate_for(self,key,opening):
        gate=self.store.gate(key)
        if gate["start"]<=opening<gate["end"]:
            return gate
        if opening<gate["start"]:
            raise ValueError("Requested market precedes configured WFO fold")
        start=gate["end"]+((opening-gate["end"])//PERIOD)*PERIOD
        if key not in self.calibrations and time.time()>=self.next_calibration.get(key,0):
            self.status(key,"calibrating",fold_start=start)
            self.calibrations[key]=(start,self.models.calibration_steps(self.feeds,key,start))
        return None

    def advance_calibration(self):
        if not self.calibrations:
            return
        key=min(self.calibrations,key=lambda item:STRATEGIES[item].calibration_windows)
        start,steps=self.calibrations[key]
        self.heartbeat("calibrating",strategy=key)
        try:
            next(steps)
        except StopIteration as finished:
            gate={**finished.value,"start":start,"end":start+PERIOD,"source":"rolling_wfo"}
            self.store.save_gate(key,gate)
            self.calibrations.pop(key)
            self.status(key,"market_found",gate=gate)
            LOG.info("%s calibration completed, magnitude threshold=%s",key,gate["magnitude_pct"])
        except Exception as error:
            self.calibrations.pop(key)
            self.next_calibration[key]=time.time()+30
            self.status(key,"data_error",error=str(error),fold_start=start)
            LOG.warning("%s calibration failed: %s",key,error)

    def opening(self,round_,now):
        key=round_["strategy"]
        deadline=min(round_["start"]+OPEN_GRACE,round_["end"]-1)
        if now>deadline:
            if round_.get("opening_last_error"):
                reason="opening_failed"
            elif round_.get("waiting_for_gate"):
                reason="calibration_window_missed"
            else:
                reason="opening_window_missed"
            round_.update(state="skipped",reason=reason)
            self.store.save_round(round_)
            LOG.warning("%s %s opening skipped: %s (attempts=%s, error=%s)",key,round_["slug"],reason,
                        round_.get("opening_attempts",0),round_.get("opening_last_error",""))
            return
        gate=self.gate_for(key,round_["start"])
        if gate is None:
            if not round_.get("waiting_for_gate"):
                round_["waiting_for_gate"]=True
                self.store.save_round(round_)
            return
        round_.setdefault("opening_started_at",now)
        round_["opening_attempts"]=round_.get("opening_attempts",0)+1
        if time.time()>deadline:
            round_.update(state="skipped",reason="opening_window_missed",gate=gate)
            self.store.save_round(round_)
            return
        self.heartbeat("predicting",strategy=key)
        self.status(key,"predicting",slug=round_["slug"],gate=gate)
        signal=self.models.opening(self.feeds,round_)
        reason=entry_reason(signal,gate)
        if time.time()>deadline:
            reason="opening_window_missed"
        passed=reason=="passed"
        round_.update(signal,gate=gate,entered=passed,reason=reason,
                      signal_at=int(time.time()),state="entered" if passed else "skipped")
        round_["opening_delay_seconds"]=round_["signal_at"]-round_["start"]
        if passed:
            round_["entry_price"]=.5
        # Snapshot the predicted outcome even when the strategy skips.
        try:
            round_["entry_book"]=self.feeds.book(round_,signal["direction"].upper())
        except Exception as error:
            round_["entry_book_error"]=str(error)
        self.store.save_round(round_)
        LOG.info("%s %s %s votes=%s q20=%.4f amplitude=%.4f%%",key,round_["slug"],round_["state"],
                 round_["votes"],round_["q20"],round_["anchor_median_pct"])

    def settle(self,round_,now):
        identifier=(round_["strategy"],round_["slug"])
        if now<round_["end"] or now<self.next_result.get(identifier,0):
            return
        self.next_result[identifier]=now+60
        official=self.feeds.result(round_)
        if official is None:
            return
        winner,resolved=official
        round_.update(winner=winner,resolved_at=resolved,done=True,
                      hit=round_.get("direction")==winner if "direction" in round_ else None)
        if round_.get("entered"):
            payout=int(round_["direction"]==winner)
            round_.update(state="settled",pnl=payout-round_["entry_price"],payout=payout)
        else:
            round_["state"]="skipped_settled"
        self.store.save_round(round_)
        self.next_result.pop(identifier,None)

    def process(self,round_,now):
        if round_["state"]=="pending":
            self.opening(round_,now)
        now=int(time.time())
        if now>=round_["end"]:
            self.settle(round_,now)
        else:
            key=round_["strategy"]
            current=self.current.get(key)
            if current and current["slug"]==round_["slug"]:
                phase="calibrating" if round_["state"]=="pending" and key in self.calibrations else round_["state"]
                self.status(key,phase,slug=round_["slug"],next_open=round_["end"],
                            gate=self.store.gate(key),last_input_close=round_.get("last_input_close"))

    def tick(self):
        self.heartbeat()
        now=int(time.time())
        for key in self.strategies:
            self.discover(key,now)
        rounds=self.store.open_rounds(self.strategies)
        # Openings have a deadline. Settlement retries can run after the fresh signals.
        rounds.sort(key=lambda row:(row["state"]!="pending",row["start"]))
        for round_ in rounds:
            key=round_.get("strategy")
            if key not in self.strategies:
                continue
            try:
                self.process(round_,int(time.time()))
            except Exception as error:
                LOG.warning("%s %s: %s",key,round_["slug"],error)
                if round_["state"]=="pending":
                    round_["opening_last_error"]=str(error)
                    round_["opening_last_error_at"]=int(time.time())
                    self.store.save_round(round_)
                self.status(key,"data_error",slug=round_["slug"],error=str(error),gate=self.store.gate(key))
        self.advance_calibration()
        if not self.calibrations:
            self.heartbeat()


def main():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    seeds=json.loads(SEED.read_text())["strategies"]
    store=Store()
    store.status("worker",{"phase":"loading_models","updated":int(time.time()),"strategies":list(STRATEGIES)})
    try:
        models=Models()
    except Exception as error:
        store.status("worker",{"phase":"model_error","updated":int(time.time()),"strategies":list(STRATEGIES),"error":str(error)})
        raise
    from nas.elon_worker import run as monitor_posts
    Thread(target=monitor_posts, name="elon-paper", daemon=True).start()
    worker=Worker(store,Feeds(),models,seeds)
    while True:
        worker.tick()
        time.sleep(.2 if worker.calibrations else 5)


if __name__=="__main__":
    main()
