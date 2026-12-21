"""Scheduled, paper-only Polymarket inference. All persistent transitions are idempotent."""
import json
import logging
import os
import time
from pathlib import Path

from nas.feeds import Feeds,epoch
from nas.inference import Models,PERIOD,calibrated_probability
from nas.storage import Store
from scripts.public_market_data import ASSETS

LOG=logging.getLogger("kronos")
OPEN_GRACE=int(os.environ.get("KRONOS_OPEN_GRACE_SECONDS","300"))
CHECKPOINT_GRACE=480
SEED=Path(__file__).with_name("seed.json")


class Worker:
    def __init__(self,assets,store,feeds,models,seeds):
        self.assets=assets
        self.store=store
        self.feeds=feeds
        self.models=models
        self.seeds=seeds
        self.current={}
        self.next_discovery={}
        self.next_result={}
        for asset in assets:
            if self.store.gate(asset) is None:
                gate=seeds[asset]["gate"].copy()
                gate.update(start=epoch(gate["start"]),end=epoch(gate["end"]),source="historical_wfo")
                self.store.save_gate(asset,gate)

    def status(self,asset,phase,**details):
        self.store.status(asset,{"phase":phase,"updated":int(time.time()),**details})

    def heartbeat(self,phase="running",**details):
        self.store.status("worker",{"phase":phase,"updated":int(time.time()),"assets":list(self.assets),**details})

    def discover(self,asset,now):
        current=self.current.get(asset)
        if current and now<current["end"]:
            return
        if now<self.next_discovery.get(asset,0):
            return
        self.next_discovery[asset]=now+10
        self.status(asset,"checking_market",gate=self.store.gate(asset))
        try:
            market=self.feeds.current_market(asset,now)
            if market is None:
                self.status(asset,"waiting_market",gate=self.store.gate(asset))
                return
            self.current[asset]=market
            if self.store.round(market["slug"]) is None:
                self.store.save_round({**market,"state":"pending","done":False,"entered":False,
                                       "first_seen_at":int(time.time())})
            self.status(asset,"market_found",slug=market["slug"],next_open=market["end"],gate=self.store.gate(asset))
        except Exception as error:
            LOG.warning("%s market discovery: %s",asset,error)
            self.status(asset,"data_error",error=str(error),gate=self.store.gate(asset))

    def gate_for(self,asset,opening):
        gate=self.store.gate(asset)
        if gate["start"]<=opening<gate["end"]:
            return gate
        if opening<gate["start"]:
            raise ValueError("Requested market precedes configured WFO fold")
        start=gate["end"]+((opening-gate["end"])//PERIOD)*PERIOD
        self.heartbeat("calibrating",asset=asset)
        self.status(asset,"calibrating",fold_start=start)
        config=self.models.calibrate(self.feeds,asset,start)
        gate={**config,"start":start,"end":start+PERIOD,"source":"rolling_wfo"}
        self.store.save_gate(asset,gate)
        return gate

    def opening(self,round_,now):
        asset=round_["asset"]
        if now>round_["start"]+OPEN_GRACE:
            reason="opening_failed" if round_.get("opening_last_error") else "opening_window_missed"
            round_.update(state="skipped",reason=reason)
            self.store.save_round(round_)
            LOG.warning("%s %s opening skipped: %s (attempts=%s, error=%s)",asset,round_["slug"],
                        reason,round_.get("opening_attempts",0),round_.get("opening_last_error",""))
            return
        round_.setdefault("opening_started_at",now)
        round_["opening_attempts"]=round_.get("opening_attempts",0)+1
        gate=self.gate_for(asset,round_["start"])
        self.heartbeat("predicting",asset=asset)
        self.status(asset,"predicting",slug=round_["slug"],gate=gate)
        signal=self.models.opening(self.feeds,round_)
        passed=(signal["unanimous"] and signal["votes"]>=gate["votes"] and
                (gate["q20"] is None or signal["q20"]>=gate["q20"]))
        if not signal["unanimous"]:
            reason="models_disagree"
        elif signal["votes"]<gate["votes"]:
            reason="votes_below_threshold"
        elif gate["q20"] is not None and signal["q20"]<gate["q20"]:
            reason="q20_below_threshold"
        else:
            reason="passed"
        if time.time()>round_["start"]+OPEN_GRACE:
            passed=False
            reason="opening_window_missed"
        round_.update(signal,gate=gate,entered=bool(passed),reason=reason,
                      signal_at=int(time.time()),state="entered" if passed else "skipped")
        round_["opening_delay_seconds"]=round_["signal_at"]-round_["start"]
        if passed:
            round_["entry_price"]=.5
            try:
                round_["entry_book"]=self.feeds.book(round_["tokens"][signal["direction"]])
            except Exception as error:
                round_["entry_book_error"]=str(error)
        self.store.save_round(round_)
        LOG.info("%s %s %s votes=%s q20=%.4f",asset,round_["slug"],round_["state"],round_["votes"],round_["q20"])

    def observations(self,round_):
        boundary=round_["gate"]["start"]
        first=boundary-60*86400
        seed=self.seeds[round_["asset"]]["exit_samples"]
        combined={sample["slug"]:sample for sample in seed}
        for sample in self.store.exit_samples(round_["asset"],boundary,first):
            combined[sample["slug"]]=sample
        return [sample for sample in combined.values() if first<=epoch_or_int(sample["decision"])<boundary
                and epoch_or_int(sample["resolved"])<=boundary]

    def checkpoint(self,round_,now):
        start=round_["start"]+3600
        if now<start or round_.get("checkpoint_done"):
            return
        asset=round_["asset"]
        if "checkpoint" not in round_:
            if now>=start+300:
                round_.update(checkpoint_done=True,checkpoint_reason="checkpoint_window_missed")
                self.store.save_round(round_)
                return
            self.heartbeat("reestimating",asset=asset)
            self.status(asset,"reestimating",slug=round_["slug"])
            round_["checkpoint"]=self.models.reestimate(self.feeds,round_)
            round_["checkpoint_at"]=int(time.time())
            self.store.save_round(round_)
        now=int(time.time())
        if now>start+CHECKPOINT_GRACE:
            round_.update(checkpoint_done=True,checkpoint_reason="no_checkpoint_trade")
            self.store.save_round(round_)
            return
        mark=self.feeds.checkpoint_price(round_,now)
        if mark is None:
            return
        observations=self.observations(round_)
        checkpoint=round_["checkpoint"]
        probability=calibrated_probability(observations,mark["price"],checkpoint["features"])
        sold=probability is not None and mark["price"]-probability>=.02
        round_.update(checkpoint_done=True,checkpoint_reference=mark,calibrated_probability=probability,
                      exit_calibration_count=len(observations),exit_price=mark["price"] if sold else None,
                      exit_at=mark["available_at"] if sold else None,
                      checkpoint_reason="sold" if sold else ("insufficient_calibration" if probability is None else "hold"),
                      state="early_exit" if sold else "entered")
        self.store.save_round(round_)
        LOG.info("%s checkpoint price=%.4f probability=%s known=%s sold=%s",asset,mark["price"],probability,len(observations),sold)

    def settle(self,round_,now):
        if now<round_["end"] or now<self.next_result.get(round_["slug"],0):
            return
        self.next_result[round_["slug"]]=now+60
        official=self.feeds.result(round_)
        if official is None:
            return
        winner,resolved=official
        round_.update(winner=winner,resolved_at=resolved,done=True,
                      hit=round_.get("direction")==winner if "direction" in round_ else None)
        if round_.get("entered"):
            payout=int(round_["direction"]==winner)
            price=round_.get("exit_price")
            round_.update(state="settled",pnl=(price if price is not None else payout)-round_["entry_price"],
                          hold_pnl=payout-round_["entry_price"],payout=payout)
            if round_.get("checkpoint_reference") is not None:
                round_["calibration_sample"]=dict(slug=round_["slug"],decision=round_["start"],
                      resolved=resolved,price=round_["checkpoint_reference"]["price"],payout=payout,
                      features=round_["checkpoint"]["features"])
        else:
            round_["state"]="skipped_settled"
        self.store.save_round(round_)
        self.next_result.pop(round_["slug"],None)

    def process(self,round_,now):
        if round_["state"]=="pending":
            self.opening(round_,now)
        if round_.get("entered") and now<round_["end"]:
            self.checkpoint(round_,int(time.time()))
        if now>=round_["end"]:
            self.settle(round_,now)
        if now<round_["end"]:
            current=self.current.get(round_["asset"])
            if current and current["slug"]==round_["slug"]:
                self.status(round_["asset"],round_["state"],slug=round_["slug"],next_open=round_["end"],
                            gate=self.store.gate(round_["asset"]),last_input_close=round_.get("last_input_close"))

    def tick(self):
        self.heartbeat()
        now=int(time.time())
        for asset in self.assets:
            self.discover(asset,now)
        rounds=self.store.open_rounds()
        # Openings and checkpoints have a time window; older settlement polling can wait.
        rounds.sort(key=lambda row:(row["end"]<=now,row["start"]))
        for round_ in rounds:
            if round_["asset"] not in self.assets:
                continue
            try:
                self.process(round_,int(time.time()))
            except Exception as error:
                LOG.warning("%s %s: %s",round_["asset"],round_["slug"],error)
                if round_["state"]=="pending":
                    round_["opening_last_error"]=str(error)
                    round_["opening_last_error_at"]=int(time.time())
                    self.store.save_round(round_)
                self.status(round_["asset"],"data_error",slug=round_["slug"],error=str(error),
                            gate=self.store.gate(round_["asset"]))
        self.heartbeat()


def epoch_or_int(value):
    return value if isinstance(value,int) else epoch(value)


def main():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    assets=tuple(dict.fromkeys(item.strip().upper() for item in os.getenv("KRONOS_ASSETS","BTC,HYPE").split(",") if item.strip()))
    if not assets or not set(assets)<=set(ASSETS):
        raise ValueError("KRONOS_ASSETS must contain supported symbols")
    seeds=json.loads(SEED.read_text())["assets"]
    store=Store()
    store.status("worker",{"phase":"loading_models","updated":int(time.time()),"assets":list(assets)})
    try:
        models=Models()
    except Exception as error:
        store.status("worker",{"phase":"model_error","updated":int(time.time()),"assets":list(assets),"error":str(error)})
        raise
    worker=Worker(assets,store,Feeds(),models,seeds)
    while True:
        worker.tick()
        time.sleep(5)


if __name__=="__main__":
    main()
