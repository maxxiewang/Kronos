"""Public data clients. Requests honors the container HTTP(S)_PROXY environment."""
from nas import llm_predict_fun as pf
import pandas as pd
import requests
from nas.strategies import STRATEGIES


BINANCE="https://fapi.binance.com"
BINANCE_FALLBACK="https://www.binance.com"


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

    def current_market(self,strategy_key,now):
        # Kronos retains its strategy keys for the calibrated gates.
        period = "PREDICT-"+strategy_key if strategy_key in STRATEGIES else strategy_key
        duration = pf.DURATIONS[period]
        start = now//duration*duration
        market, active, _ = pf.fetch_round(self.session, start, period)
        if active:
            return dict(market, strategy=strategy_key, closed=False)

    def result(self, market):
        return pf.result(self.session, market)

    def book(self, market, decision):
        return pf.book(self.session, market, decision)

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
