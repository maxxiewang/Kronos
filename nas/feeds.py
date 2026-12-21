"""Public data clients. Requests honors the container HTTP(S)_PROXY environment."""
import json
import pandas as pd
import requests


GAMMA="https://gamma-api.polymarket.com"
BINANCE="https://fapi.binance.com"
BINANCE_FALLBACK="https://www.binance.com"
CLOB="https://clob.polymarket.com"
DATA="https://data-api.polymarket.com/v2"
SERIES=dict(BTC=10331,ETH=10332,SOL=10333,DOGE=11331,XRP=10327,BNB=11332,HYPE=11333)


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

    def market_data(self, raw, asset):
        slug=raw["slug"]
        prefix=f"{asset.lower()}-updown-4h-"
        if not slug.startswith(prefix):
            raise ValueError(f"Unexpected market {slug}")
        sides=dict(zip(json.loads(raw["outcomes"]),json.loads(raw["clobTokenIds"])))
        if set(sides)!={"Up","Down"}:
            raise ValueError(f"Unexpected outcome tokens: {slug}")
        start=int(slug.removeprefix(prefix))
        end=epoch(raw["endDate"])
        if end-start!=14400:
            raise ValueError(f"{slug} does not have a four-hour window")
        return dict(slug=slug,asset=asset,start=start,end=end,condition=raw["conditionId"],
                    tokens=sides,resolution_source=raw.get("resolutionSource"),closed=bool(raw.get("closed")))

    def current_market(self,asset,now):
        params=dict(series_id=SERIES[asset],closed="any",limit=12,order="startTime",ascending="false",
                    start_time_min=pd.Timestamp(now-5*3600,unit="s",tz="UTC").isoformat(),
                    start_time_max=pd.Timestamp(now+3600,unit="s",tz="UTC").isoformat())
        response=self.get(f"{GAMMA}/events/keyset",params)
        for event in response["events"]:
            for raw in event.get("markets",[]):
                if not raw.get("slug","").startswith(f"{asset.lower()}-updown-4h-"):
                    continue
                market=self.market_data(raw,asset)
                if market["start"]<=now<market["end"]:
                    return market
        # The slug is tied to its actual UTC opening. Probe the four possible hours.
        hour=now//3600*3600
        for offset in range(4):
            slug=f"{asset.lower()}-updown-4h-{hour-offset*3600}"
            try:
                raw=self.get(f"{GAMMA}/markets/slug/{slug}")
            except requests.HTTPError as error:
                if error.response.status_code==404:
                    continue
                raise
            market=self.market_data(raw,asset)
            if market["start"]<=now<market["end"]:
                return market
        return None

    def result(self, round_):
        raw=self.get(f"{GAMMA}/markets/slug/{round_['slug']}")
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
        bids=[float(row["price"]) for row in raw.get("bids",[])]
        asks=[float(row["price"]) for row in raw.get("asks",[])]
        return {"bid":max(bids) if bids else None,"ask":min(asks) if asks else None}

    def checkpoint_price(self,round_,now):
        begin=round_["start"]+3600
        # Use the closing fill of the first fully elapsed minute with a trade.
        through=min(begin+300,now//60*60)
        if through<=begin:
            return None
        token=round_["tokens"][round_["direction"]]
        params={"condition":round_["condition"],"taker_only":"true","limit":1000}
        marks={}
        cursor=None
        for _ in range(100):
            page=self.get(f"{DATA}/trades",params|({"cursor":cursor} if cursor else {}))
            data=page["data"]
            for fill in data:
                stamp=int(fill["timestamp"])
                if begin<=stamp<through and fill.get("token_id")==token:
                    # API serves newest first; retain the first fill at the latest second.
                    minute=stamp//60*60
                    previous=marks.get(minute)
                    if previous is None or stamp>previous[0]:
                        marks[minute]=(stamp,float(fill["price"]))
            next_cursor=page["pagination"].get("next_cursor")
            if not next_cursor or (data and int(data[-1]["timestamp"])<begin):
                break
            if cursor==next_cursor:
                raise RuntimeError("Repeated trade cursor")
            cursor=next_cursor
        else:
            raise RuntimeError("Checkpoint trade page limit reached")
        if marks:
            minute=min(marks)
            return {"price":marks[minute][1],"available_at":minute+60}
        return None
