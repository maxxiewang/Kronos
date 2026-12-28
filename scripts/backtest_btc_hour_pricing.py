"""BTC hourly settlement-probability backtest, Polymarket Chainlink TWAP60, no Kronos."""
from datetime import datetime
import csv
import numpy as np
import pandas as pd

from scripts.collect_btc_hour_trades import markets, CACHE, ROOT
from scripts.prepare_chainlink_history import read_archive, tail

OUT = ROOT/'outputs/polymarket/btc-1h-vol-pricing-20261118T00-20261218T09'
WINDOW = 1440
EDGE = .05


def estimate():
    """Use trailing realized vol to scale the empirical distribution of terminal moves."""
    quotes = read_archive()
    quotes.update(tail(quotes)[0])
    bars = pd.DataFrame.from_dict(quotes, orient='index', columns=['o','h','l','c']).sort_index()
    assert np.all(np.diff(bars.index)==300)
    bars.index = pd.to_datetime(bars.index, unit='s', utc=True)
    # Label each close with the instant at which that bar has ended.
    px = bars.c.shift(1)
    r2 = np.log(px/px.shift()).pow(2)
    sigma = np.sqrt(sum(w*r2.rolling(12*h).mean() for h,w in [(1,.5),(4,.3),(24,.2)]))
    hours = bars.o.iloc[::12]
    ending = bars.c.iloc[11::12].to_numpy()
    frames = []
    for minute in [15,30,45]:
        t = hours.index + pd.Timedelta(minutes=minute)
        mid = px.loc[t].to_numpy()
        scale = sigma.loc[t].to_numpy() * np.sqrt((60-minute)/5)
        move = np.log(ending/mid)
        residual = move/scale
        out = []
        for i in range(WINDOW+25,len(hours)):
            # Use only the preceding 60 days of completed, same-minute observations.
            prior = slice(i-WINDOW,i)
            dist = np.log(mid[i]/hours.iloc[i])
            expected = scale[i]*np.abs(residual[prior])
            def probability(width):
                # Symmetric sign, empirical magnitude. Half of both signs including ties.
                return ((dist + width >= 0).mean() + (dist - width >= 0).mean())/2
            out.append((int(hours.index[i].timestamp()),minute,hours.iloc[i],mid[i],ending[i],
                        dist*1e4,scale[i]*1e4,probability(expected),probability(abs(move[prior]))))
        frames.extend(out)
    return pd.DataFrame(frames,columns=['start','minute','opening','current','close','gap_bp',
                       'scale_bp','model','no_vol']).set_index(['start','minute'])


def matches(lookup):
    records = []
    for d in sorted(markets(),key=lambda r:r['window_start_utc']):
        start = int(datetime.fromisoformat(d['window_start_utc']).timestamp())
        win = int(d['winner']=='Up')
        with (CACHE/(d['market_slug']+'.csv')).open() as f:
            tape = []
            for row in csv.DictReader(f):
                p = float(row['price'])
                assert 0<=p<=1
                if float(row['size'])>0:
                    tape.append((int(row['ts']),row['outcome']=='up',row['side']=='BUY',p))
        for minute in [15,30,45]:
            t = start+minute*60
            x = lookup.loc[(start,minute)].to_dict()
            assert (x['close']>=x['opening'])==win
            x.update(slug=d['market_slug'],utc=d['window_start_utc'],minute=minute,up=win)
            before = [(s,p if up else 1-p) for s,up,buy,p in tape if t-30<=s<t]
            if before:
                last=max(s for s,p in before)
                market=np.mean([p for s,p in before if s==last])
                diff=x['model']-market
                side=diff>0
                x.update(market=market,age=t-last,diff=diff,side='Up' if side else 'Down',
                         edge=abs(diff),won=int(side==win),entry_prob=x['model'] if side else 1-x['model'])
                # Subsequent same-outcome taker BUY is a reference print only, never a guaranteed fill.
                after=[(s,p) for s,up,buy,p in tape if t+5<=s<t+65 and side==up and buy]
                if after:
                    first=min(s for s,p in after)
                    price=max(p for s,p in after if s==first)
                    x.update(delay=first-t,price=price,fee=.01*price*(1-price),
                             pnl=x['won']-price-.01*price*(1-price))
            records.append(x)
    return pd.DataFrame(records)


def interval(values):
    # Paired resampling of consecutive 24-hour blocks on the original hourly grid.
    a=np.asarray(values)
    n=len(a)
    idx=(np.random.default_rng(20261226).integers(n,size=(3000,(n+23)//24,1))+np.arange(24))%n
    idx=idx.reshape(len(idx),-1)[:,:n]
    return np.nanquantile(np.nanmean(a[idx],axis=1),[.025,.975])


def summary(df):
    scores,ops=[],[]
    for minute,g in df.groupby('minute'):
        v=g.dropna(subset=['market'])
        loss={k: (v[k]-v.up)**2 for k in ['no_vol','model','market']}
        loss['half_mix']=((v.market+v.model)/2-v.up)**2
        gain=loss['market']-loss['model']
        lo,hi=interval(gain.reindex(g.index))
        scores.append(dict(minute=minute,n=len(v),**{k:z.mean() for k,z in loss.items()},
                           market_minus_model=gain.mean(),ci_low=lo,ci_high=hi))
        for edge in [.03,EDGE,.10]:
            sig=v[v.edge>=edge]
            fills=sig.dropna(subset=['price'])
            lo,hi=interval(fills.pnl.reindex(g.index))
            capped=fills.price+fills.fee<=fills.entry_prob-edge
            first=fills.utc<'2026-12-03'
            ops.append(dict(minute=minute,minimum_gap=edge,signals=len(sig),prints=len(fills),
                        predicted=fills.entry_prob.mean(),realized=fills.won.mean(),cost=(fills.price+fills.fee).mean(),
                        mean_pnl=fills.pnl.mean(),total_pnl=fills.pnl.sum(),lo=lo,hi=hi,
                        capped_prints=capped.sum(), capped_mean=fills.pnl[capped].mean(),
                        first_n=first.sum(), first_mean=fills.pnl[first].mean(),
                        second_mean=fills.pnl[~first].mean(), fresh_mean=fills.pnl[fills.age<=10].mean(),
                        extra_1c_mean=fills.pnl.mean()-.01))
    bins = df.dropna(subset=['market']).copy()
    bins['gap_group'] = pd.cut(bins['diff'],[-2,-.10,-.05,0,.05,.10,2],right=False)
    bins.groupby(['minute','gap_group'],observed=True).agg(
        n=('up','size'),market_up=('market','mean'),model_up=('model','mean'),
        settled_up=('up','mean')).to_csv(OUT/'gap_bins.csv')
    for name,table in [('hourly',df),('scores',pd.DataFrame(scores)),('print_proxy',pd.DataFrame(ops))]:
        table.to_csv(OUT/(name+'.csv'),index=False,float_format='%.9g')
        if name!='hourly': print(table.round(4).to_string(index=False))


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    rows=matches(estimate())
    assert len(rows)==729*3 and not rows.duplicated(['utc','minute']).any()
    assert rows.model.between(0,1).all() and rows.age.dropna().between(1,30).all()
    assert rows.delay.dropna().between(5,64).all()
    summary(rows)
