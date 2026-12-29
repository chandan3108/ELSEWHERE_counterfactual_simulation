"""Chronological test of destination prediction and checks on simulated swaps."""
from collections import Counter, defaultdict
import argparse
import pandas as pd
import numpy as np
from handoff_study import links, MONTHS, ROOT, switches, graph


def predict(events):
    first = events.drop_duplicates('number', keep='first')
    rows=[]
    for m,n in zip(MONTHS,MONTHS[1:]):
        train=first[first.month==m]
        test=first[first.month==n]
        popular=Counter(train.target)
        by_sender=defaultdict(Counter)
        for row in train.itertuples():
            by_sender[row.source][row.target]+=1
        def top(counts):
            return min(counts,key=lambda team:(-counts[team],team))
        for src,g in test.groupby('source'):
            baseline=top({k:v for k,v in popular.items() if k!=src})
            partner=top(by_sender[src]) if by_sender[src] else baseline
            rows.append(dict(training=m,test=n,sender=src,total=len(g),
                             seen=bool(by_sender[src]),global_guess=baseline,partner_guess=partner,
                             global_hits=int((g.target==baseline).sum()),
                             partner_hits=int((g.target==partner).sum())))
    by_team=pd.DataFrame(rows)
    by_team.to_csv(ROOT/'handoff-predictions.csv',index=False)
    print(by_team.groupby('test')[['total','global_hits','partner_hits']].sum())
    print('Senders improved, tied, worse',np.sign(by_team.partner_hits-by_team.global_hits).value_counts())


def verify():
    df=pd.read_csv(ROOT/'handoff-links.csv')
    results=pd.read_csv(ROOT/'handoff-results.csv')
    assert len(results)==352 and (results.family==1056).all()
    assert not results.duplicated(['month','source','other','original','replacement','size','metric','rule']).any()
    for m,n in zip(MONTHS,MONTHS[1:]):
        src=graph(df,m,2)
        dst=graph(df,n,2)
        expected=set(switches(src,dst))
        expected|={(c,d,a,b) for a,b,c,d in expected}
        got=results[results.month==m]
        assert len(got)==8*len(expected)
        assert set(zip(got.source,got.original,got.other,got.replacement))==expected
    np.testing.assert_allclose(results.after-results.before,results.gap,atol=1e-12)
    assert (((results.before_lo>0)&(results.after_hi<0) |
             (results.before_hi<0)&(results.after_lo>0))==results.flip).all()
    assert ((results.gap_hi*results.gap_lo>0)==results['shift']).all()
    print(results.groupby(['rule','metric','size'])[['point_flip','flip','shift']].sum())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',nargs='?')
    args=ap.parse_args()
    if args.archive:
        from pathlib import Path
        predict(links(Path(args.archive),events=True))
    else:
        verify()
