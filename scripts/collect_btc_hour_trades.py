"""Cache public Polymarket 1h taker prints without trader identifiers."""
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from scripts.public_market_data import ROOT, fetch_json, save_csv

BASE = ROOT/'data/backtest/polymarket/btc-1h/baseline/markets.csv'
CACHE = ROOT/'data/raw/polymarket/btc-1h-trades-20261110-20261218'
def markets():
    with BASE.open() as f:
        return [d for d in csv.DictReader(f) if d['market_slug'].startswith('btc-updown-1h-')
                and d['window_end_utc'] <= '2026-12-18T09:00:00Z'
                and d['market_count_same_window']=='1' and d['winner'] in ('Up','Down')]

def one(d):
    slug=d['market_slug']
    target=CACHE/(slug+'.csv')
    if target.exists():
        return
    start=int(datetime.fromisoformat(d['window_start_utc']).timestamp())
    assert int(slug.split('-')[-1])==start
    params=dict(condition=d['condition_id'],limit=1000,taker_only='true')
    out=[]
    while True:
        response=fetch_json('https://data-api.polymarket.com/v2/trades',params)
        for r in response['data']:
            assert r['condition_id'].lower()==d['condition_id'].lower()
            if not start<=r['timestamp']<start+3600:
                continue
            name=r['outcome'].lower()
            assert r['token_id']==d[name+'_token_id'] and r['side'] in ('BUY','SELL')
            out.append((r['timestamp'],name,r['side'],r['price'],r['size']))
        cursor=response['pagination'].get('next_cursor')
        if not cursor or not response['data'] or response['data'][-1]['timestamp']<start:
            break
        assert cursor!=params.get('cursor')
        params['cursor']=cursor
    save_csv(target,['ts','outcome','side','price','size'],sorted(out))

if __name__=='__main__':
    items=markets()
    print(len(items))
    with ThreadPoolExecutor(6) as pool:
        futures={pool.submit(one,d): d['market_slug'] for d in items}
        for i,f in enumerate(as_completed(futures),1):
            if f.exception(): print(futures[f],str(f.exception())[:180])
            if i%50==0: print(i)
