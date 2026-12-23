"""Compare BTC 1h and 4h magnitude entry strategies as a combined set of trades."""
from itertools import product

import numpy as np
import pandas as pd

from scripts.backtest_btc_4h_magnitude import ROOT, START, TAIL

OUTPUT = ROOT / 'outputs/polymarket/btc-1h-4h-mixed'
SOURCE = ROOT / 'outputs/polymarket'
PREFIX = 'original_q20_plus_anchor_median_pct_'
MIN_ACCURACY = .57


def load_market(hours, source=SOURCE):
    folder = source / f'btc-{hours}h-magnitude'
    header = pd.read_csv(folder / 'polymarket_decisions.csv', nrows=0)
    rolling = [column for column in header if column.startswith(PREFIX)]
    columns = ['market_slug', 'decision_time_utc', 'window_end_utc', 'actual', 'direction',
               'original_q20', 'anchor_median_pct', *rolling]
    market = pd.read_csv(folder / 'polymarket_decisions.csv', usecols=columns,
                         parse_dates=['decision_time_utc', 'window_end_utc'])
    market = market.sort_values('decision_time_utc').reset_index(drop=True)
    assert market.market_slug.is_unique and market.decision_time_utc.is_unique
    assert market.decision_time_utc.eq(market.decision_time_utc.dt.floor('h')).all()
    assert market.window_end_utc.sub(market.decision_time_utc).eq(pd.Timedelta(hours=hours)).all()
    assert market.actual.isin(['Up', 'Down']).all()
    assert market.decision_time_utc.min() == START
    market['hit'] = market.direction.eq(market.actual)
    market['early'] = market.decision_time_utc.lt(TAIL)
    options = {}
    summary = pd.read_csv(folder / 'summary.csv')
    summary = summary.loc[summary.source.eq('polymarket') & summary.scope.eq('all')].set_index('rule')
    for rule in rolling:
        label = 'rolling_' + rule.removeprefix(PREFIX)
        mask = market[rule].to_numpy(dtype=bool)
        assert int(mask.sum()) == summary.loc[rule, 'entries']
        assert int((mask & market.hit).sum()) == summary.loc[rule, 'hits']
        options[label] = mask
    fixed = pd.read_csv(folder / 'fixed_threshold_sweep.csv')
    fixed = fixed.loc[fixed.base_rule.eq('original_q20') & fixed.metric.eq('anchor_median_pct')
                      & fixed.scope.eq('all') & fixed.threshold_pct.notna()]
    for row in fixed.itertuples():
        label = f'fixed_{row.threshold_pct:.3f}%'
        mask = (market.original_q20 & market.anchor_median_pct.ge(row.threshold_pct)).to_numpy(dtype=bool)
        assert int(mask.sum()) == row.entries and int((mask & market.hit).sum()) == row.hits
        options[label] = mask
    return market, options


def intersection(one, four):
    """Return pairs of contracts with intersecting holding intervals."""
    # Both contract types open on an hourly boundary and a 1h trade occupies one hour.
    pairs = pd.DataFrame({'four_index': np.repeat(four.index.to_numpy(), 4),
                          'start': four.decision_time_utc.repeat(4).reset_index(drop=True)
                          + pd.to_timedelta(np.tile(np.arange(4), len(four)), unit='h')})
    by_hour = pd.DataFrame({'one_index': one.index, 'start': one.decision_time_utc})
    pairs = pairs.merge(by_hour, on='start', validate='many_to_one')
    assert not pairs.duplicated(['one_index', 'four_index']).any()
    one_index = pairs.one_index.to_numpy()
    four_index = pairs.four_index.to_numpy()
    same_side = one.direction.to_numpy()[one_index] == four.direction.to_numpy()[four_index]
    same_start = (one.decision_time_utc.to_numpy()[one_index] == four.decision_time_utc.to_numpy()[four_index])
    return one_index, four_index, same_side, same_start


def summarize_leg(market, selected):
    count = int(selected.sum())
    hits = int((selected & market.hit).sum())
    early = selected & market.early
    early_count = int(early.sum())
    early_hits = int((early & market.hit).sum())
    return dict(entries=count, hits=hits, accuracy=hits/count if count else np.nan, early_entries=early_count,
                early_hits=early_hits, late_entries=count-early_count, late_hits=hits-early_hits)


def combine(one, four, options_one, options_four):
    end = max(one.window_end_utc.max(), four.window_end_utc.max())
    days = (end-START).total_seconds()/86400
    window_count = len(one)+len(four)
    i1, i4, same_side, same_start = intersection(one, four)
    one_stats = {rule: summarize_leg(one, mask) for rule, mask in options_one.items()}
    four_stats = {rule: summarize_leg(four, mask) for rule, mask in options_four.items()}
    rows = []
    for rule1, rule4 in product(options_one, options_four):
        a, b = one_stats[rule1], four_stats[rule4]
        entries = a['entries']+b['entries']
        hits = a['hits']+b['hits']
        early_entries = a['early_entries']+b['early_entries']
        early_hits = a['early_hits']+b['early_hits']
        late_entries = entries-early_entries
        late_hits = hits-early_hits
        overlaps = options_one[rule1][i1] & options_four[rule4][i4]
        rows.append(dict(rule_1h=rule1, rule_4h=rule4,
                         entries_1h=a['entries'], hits_1h=a['hits'], accuracy_1h=a['accuracy'],
                         entries_4h=b['entries'], hits_4h=b['hits'], accuracy_4h=b['accuracy'],
                         combined_entries=entries, combined_hits=hits, combined_accuracy=hits/entries if entries else np.nan,
                         combined_retention=entries/window_count, average_entries_per_day=entries/days,
                         average_entries_per_30d=30*entries/days,
                         early_entries=early_entries, early_hits=early_hits,
                         early_accuracy=early_hits/early_entries if early_entries else np.nan,
                         late_entries=late_entries, late_hits=late_hits,
                         late_accuracy=late_hits/late_entries if late_entries else np.nan,
                         overlapping_pairs=int(overlaps.sum()),
                         overlapping_1h_entries=len(np.unique(i1[overlaps])),
                         overlapping_4h_entries=len(np.unique(i4[overlaps])),
                         overlapping_same_direction_pairs=int((overlaps & same_side).sum()),
                         overlapping_opposite_direction_pairs=int((overlaps & ~same_side).sum()),
                         same_start_pairs=int((overlaps & same_start).sum()),
                         both_legs_ge_57=a['accuracy']>=MIN_ACCURACY and b['accuracy']>=MIN_ACCURACY))
    return pd.DataFrame(rows).sort_values(['combined_entries', 'combined_accuracy'], ascending=False)


def run(source, output):
    one, options_one = load_market(1, source)
    four, options_four = load_market(4, source)
    if source == SOURCE:
        assert len(one) == 10260 and len(four) == 2537
    result = combine(one, four, options_one, options_four)
    eligible = result.loc[result.combined_accuracy.ge(MIN_ACCURACY)].copy()
    # With more trades always preferred at a given accuracy, retain the non-dominated choices.
    frontier = eligible.loc[eligible.combined_accuracy.gt(eligible.combined_accuracy.cummax().shift(fill_value=0))]
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / 'all_combinations.csv', index=False)
    eligible.to_csv(output / 'combined_ge_57.csv', index=False)
    eligible.loc[eligible.both_legs_ge_57].to_csv(output / 'both_legs_ge_57.csv', index=False)
    eligible.loc[eligible.early_accuracy.ge(MIN_ACCURACY) & eligible.late_accuracy.ge(MIN_ACCURACY)].to_csv(
        output / 'both_periods_ge_57.csv', index=False)
    frontier.to_csv(output / 'frequency_accuracy_frontier.csv', index=False)
    columns = ['rule_1h', 'rule_4h', 'entries_1h', 'entries_4h', 'combined_entries', 'combined_hits',
               'combined_accuracy', 'average_entries_per_day', 'early_accuracy', 'late_accuracy',
               'overlapping_pairs', 'overlapping_opposite_direction_pairs']
    print(f'{len(result)} combinations; {len(eligible)} at least 57%; '
          f'{int(eligible.both_legs_ge_57.sum())} with both legs at least 57%.')
    print(eligible.head(20)[columns].round(4).to_string(index=False))
    return result


def main():
    run(SOURCE, OUTPUT)


if __name__ == '__main__':
    main()
