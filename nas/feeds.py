"""Public data clients. Requests honors the container HTTP(S)_PROXY environment."""
import json
import math
import time
import pandas as pd
import requests
from nas.strategies import STRATEGIES


GAMMA="https://gamma-api.polymarket.com"
BINANCE="https://fapi.binance.com"
BINANCE_FALLBACK="https://www.binance.com"
CLOB="https://clob.polymarket.com"
SERIES={"BTC-1H":10114,"BTC-4H":10331}


def epoch(value):
    return value if isinstance(value,int) else int(pd.Timestamp(value).timestamp())


class Feeds:
    def __init__(self):
        self.session=requests.Session()
        self.session.headers.update({"User-Agent":"Kronos-NAS/1.0","Accept":"application/json"})
        self.binance_host=BINANCE

    def get(self,url,params=None):
        response=self.session.get(url,params=params,timeout=(5,12))
        response.raise_for_status()
        return response.json()

    def market_data(self, raw, strategy_key, event=None):
        strategy=STRATEGIES[strategy_key]
        slug=raw["slug"]
        prefix=f"btc-updown-{strategy.interval}-"
        timestamp_slug=slug.startswith(prefix)
        legacy_hourly=strategy.hours==1 and slug.startswith("bitcoin-up-or-down-")
        if not timestamp_slug and not legacy_hourly:
            raise ValueError(f"Unexpected market {slug}")
        sides=dict(zip(json.loads(raw["outcomes"]),json.loads(raw["clobTokenIds"])))
        if set(sides)!={"Up","Down"}:
            raise ValueError(f"Unexpected outcome tokens: {slug}")
        reported_start=raw.get("eventStartTime") or (event or {}).get("startTime")
        if legacy_hourly and not reported_start:
            raise ValueError(f"{slug}: missing opening time")
        start=epoch(reported_start) if reported_start else int(slug.removeprefix(prefix))
        if timestamp_slug and int(slug.removeprefix(prefix))!=start:
            raise ValueError(f"{slug}: opening metadata conflicts with slug")
        if (event or {}).get("startTime") and epoch(event["startTime"])!=start:
            raise ValueError(f"{slug}: event and market opening times differ")
        end=epoch(raw["endDate"])
        if (event or {}).get("endDate") and epoch(event["endDate"])!=end:
            raise ValueError(f"{slug}: event and market ending times differ")
        if end-start!=strategy.hours*3600 or start%3600:
            raise ValueError(f"{slug} does not have an aligned {strategy.interval} window")
        event_slug = (event or {}).get("slug") or slug
        return dict(slug=slug,event_slug=event_slug,asset="BTC",strategy=strategy_key,start=start,end=end,condition=raw["conditionId"],
                    tokens=sides,resolution_source=raw.get("resolutionSource"),closed=bool(raw.get("closed")))

    def current_market(self,strategy_key,now):
        strategy=STRATEGIES[strategy_key]
        prefix=f"btc-updown-{strategy.interval}-"
        params=dict(series_id=SERIES[strategy_key],closed="any",limit=12,order="startTime",ascending="false",
                    start_time_min=pd.Timestamp(now-5*3600,unit="s",tz="UTC").isoformat(),
                    start_time_max=pd.Timestamp(now+3600,unit="s",tz="UTC").isoformat())
        response=self.get(f"{GAMMA}/events/keyset",params)
        candidates={}
        for event in response["events"]:
            for raw in event.get("markets",[]):
                slug=raw.get("slug","")
                if not slug.startswith(prefix) and not (strategy.hours==1 and slug.startswith("bitcoin-up-or-down-")):
                    continue
                market=self.market_data(raw,strategy_key,event)
                if market["start"]<=now<market["end"] and not market["closed"]:
                    candidates[slug]=market
        if len(candidates)>1:
            raise ValueError(f"{strategy_key}: multiple current markets for the same strategy")
        if candidates:
            return next(iter(candidates.values()))
        # The timestamp slug is tied to the actual UTC opening, which can be shifted for BTC 4H.
        hour=now//3600*3600
        for offset in range(strategy.hours):
            slug=f"{prefix}{hour-offset*3600}"
            try:
                raw=self.get(f"{GAMMA}/markets/slug/{slug}")
            except requests.HTTPError as error:
                if error.response.status_code==404:
                    continue
                raise
            market=self.market_data(raw,strategy_key)
            if market["start"]<=now<market["end"] and not market["closed"]:
                return market
        return None

    def result(self, round_):
        raw=self.get(f"{GAMMA}/markets/slug/{round_['slug']}")
        if raw.get("conditionId")!=round_["condition"]:
            raise ValueError("Market condition changed before settlement")
        if not raw.get("closed"):
            return None
        payouts=dict(zip(json.loads(raw["outcomes"]),map(float,json.loads(raw.get("outcomePrices") or "[]"))))
        if payouts.get("Up")==1 and payouts.get("Down")==0:
            winner="Up"
        elif payouts.get("Down")==1 and payouts.get("Up")==0:
            winner="Down"
        else:
            return None
        return winner,epoch(raw.get("closedTime") or pd.Timestamp.now(tz="UTC"))

    def candles(self,asset,interval,end,count):
        step=int(pd.Timedelta(interval).total_seconds())
        if end%step:
            raise ValueError(f"Unaligned Binance {interval} request")
        if count>1500:
            parts=[]
            remaining=count
            cursor=end
            while remaining:
                size=min(remaining,1500)
                parts.append(self.candles(asset,interval,cursor,size))
                remaining-=size
                cursor-=step*size
            frame=pd.concat(parts[::-1])
            if len(frame)!=count or not frame.index.is_unique or not frame.index.to_series().diff().dropna().eq(pd.Timedelta(seconds=step)).all():
                raise ValueError(f"{asset} {interval}: incomplete paginated candles")
            return frame
        params=dict(symbol=asset+"USDT",interval=interval,limit=count,endTime=end*1000-1)
        errors=[]
        # Both hosts serve the same Binance USD-M futures kline endpoint.
        # Remember the working host to avoid repeated TLS timeouts against the proxy.
        for host in dict.fromkeys((self.binance_host,BINANCE,BINANCE_FALLBACK)):
            try:
                rows=self.get(f"{host}/fapi/v1/klines",params)
                frame=self.closed_candles(rows,asset,interval,end,count,step)
            except (requests.RequestException,ValueError,TypeError,KeyError,IndexError) as error:
                errors.append(f"{host}: {error}")
                continue
            self.binance_host=host
            return frame
        raise RuntimeError("Binance kline request failed: "+" | ".join(errors))

    @staticmethod
    def closed_candles(rows,asset,interval,end,count,step):
        frame=pd.DataFrame([dict(timestamps=int(row[0])//1000,open=float(row[1]),high=float(row[2]),
             low=float(row[3]),close=float(row[4]),volume=float(row[5]),amount=float(row[7]),
             available_at_utc=(int(row[6])+1)//1000) for row in rows])
        if len(frame)!=count or frame.empty:
            raise ValueError(f"{asset} {interval}: expected {count} closed candles, got {len(frame)}")
        frame["timestamps"]=pd.to_datetime(frame.timestamps,unit="s",utc=True)
        frame["available_at_utc"]=pd.to_datetime(frame.available_at_utc,unit="s",utc=True)
        frame=frame.set_index("timestamps")
        delta=pd.Timedelta(seconds=step)
        if not frame.index.is_unique or not frame.index.to_series().diff().dropna().eq(delta).all():
            raise ValueError(f"{asset} {interval}: gap or duplicated candle")
        if not (frame.available_at_utc==frame.index+delta).all() or epoch(frame.available_at_utc.iloc[-1])!=end:
            raise ValueError(f"{asset} {interval}: most recent candle is not yet closed")
        return frame

    def book(self,token):
        raw=self.get(f"{CLOB}/book",{"token_id":token})
        return self.parse_book(raw)

    @staticmethod
    def parse_book(raw):
        def levels(side):
            result=[]
            for row in raw[side]:
                price,size=float(row["price"]),float(row["size"])
                if not (0<price<1 and math.isfinite(size) and size>0):
                    raise ValueError("Invalid CLOB price or size")
                result.append((price,size))
            return sorted(result)

        bids,asks=levels("bids"),levels("asks")
        return dict(bid=bids[-1][0] if bids else None,ask=asks[0][0] if asks else None,
                    asks=asks,fetched_at=time.time(),timestamp=int(raw["timestamp"])/1000,
                    min_size=float(raw["min_order_size"]))
