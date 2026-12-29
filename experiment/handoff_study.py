"""Test queue sensitivity on recorded support-team links. See HANDOFFS.md."""
import argparse
import hashlib
from pathlib import Path
from itertools import combinations
from statistics import NormalDist
import pandas as pd
import numpy as np
import queue_study as q

ROOT = Path(__file__).resolve().parent
SHA = '6294e29a311647306bfdfc85783f7df66517c197b9cd49aa5ee36ba9c525d1d6'


def links(path, events=False):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    cols = ['number','sys_updated_at','sys_mod_count','assignment_group','reassignment_count']
    x = pd.read_csv(path, usecols=cols).sort_values(['number','sys_mod_count'])
    x['date'] = pd.to_datetime(x.sys_updated_at, format='%d/%m/%Y %H:%M')
    x['unique'] = ~x.duplicated(['number','sys_mod_count'],keep=False)
    x['team'] = x.assignment_group.str.extract(r'Group (\d+)')[0].astype(float)
    a = x.shift()
    keep = ((x.number == a.number) & x.unique & a.unique.eq(True)
            & (x.date >= a.date) & (x.reassignment_count > a.reassignment_count)
            & x.team.notna() & a.team.notna() & (x.team != a.team))
    y = x.loc[keep,['number','date','team']].copy()
    y['source'] = a.loc[keep,'team'].astype(int)
    y['target'] = y.team.astype(int)
    y['month'] = y.date.dt.strftime('%Y-%m')
    if events:
        return y
    return y.groupby(['month','source','target']).number.nunique().rename('tickets').reset_index()


def graph(df, month, cutoff):
    return {(r.source,r.target):r.tickets for r in df.itertuples()
            if r.month==month and r.tickets>=cutoff}


def switches(first, second):
    for (a,b),(c,d) in combinations(sorted(first.keys()-second.keys()),2):
        if len({a,b,c,d})==4 and all(e in second and e not in first for e in [(a,d),(c,b)]):
            yield a,b,c,d


MONTHS = ['2016-03','2016-04','2016-05']
WORLDS = 8192
BATCH = 512


def dispatch(tape, prefix, weights, swaps):
    # Keep the original draw slot and its probability when replacing a receiver.
    step, run, sender = np.nonzero(prefix.booked)
    total = weights.sum(axis=1)
    assert (total[sender] > 0).all()
    cdf = weights.cumsum(axis=1) / np.maximum(total[:,None],1)
    draw = tape.partner_draw[step,run,sender]
    receiver = (cdf[sender] <= draw[:,None]).sum(axis=1)
    assert (weights[sender,receiver] > 0).all()
    old = receiver.copy()
    for src, dst, new in swaps:
        receiver[(sender==src)&(old==dst)] = new
    stream = np.zeros_like(tape.late_factors)
    np.add.at(stream, ((step//3)*2,run,receiver),tape.order_effort[step,run,sender])
    np.testing.assert_allclose(stream.sum((0,2)),(tape.order_effort*prefix.booked).sum((0,2)))
    return stream


def simulate(graph, switch, index):
    a,b,c,d = switch
    nodes = [a]+sorted(set(sum(graph.keys(),()))-{a})
    n = len(nodes)
    counts = np.zeros((n,n),dtype=int)
    for (u,v),weight in graph.items():
        counts[nodes.index(u),nodes.index(v)] = weight
    changes = [(0,nodes.index(b),nodes.index(d)),(nodes.index(c),nodes.index(d),nodes.index(b))]
    links0 = (counts>0).astype(int)
    links1 = links0.copy()
    for src,old,new in changes:
        assert links0[src,old] and not links0[src,new] and src!=new
        links1[src,old],links1[src,new]=0,1
    for axis in (0,1):
        assert np.array_equal(links0.sum(axis),links1.sum(axis))
    blocks = []
    for batch in range(WORLDS//BATCH):
        events = q.tape(50000+100*index+batch,n,BATCH)
        events.offers[:,:,links0.sum(axis=1)==0] = False
        pre = [q.open_shift(events,helped) for helped in (False,True)]
        caps = [q.capacities(events,helped) for helped in (False,True)]
        assert np.all(pre[1].booked>=pre[0].booked)
        native = q.LATE_MEAN*events.late_factors
        effects = np.empty((2,2,2,2,BATCH))
        for w,weights in enumerate([counts,links0]):
            for j,swap in enumerate([[],changes]):
                streams = [dispatch(events,p,weights,swap) for p in pre]
                for k,size in enumerate(q.ORDER_SIZES):
                    base,aid = [q.close_shift(native,s,p,cap,size)
                                for s,p,cap in zip(streams,pre,caps)]
                    q.close_shift(native,streams[0],pre[1],caps[1],size,queue_ceiling=base.series)
                    effects[w,k,0,j] = aid.average-base.average
                    effects[w,k,1,j] = aid.closing-base.closing
        blocks.append(effects)
    return np.concatenate(blocks,axis=-1)


def run(df):
    tests = []
    for m,n in zip(MONTHS,MONTHS[1:]):
        old,new = graph(df,m,2),graph(df,n,2)
        for a,b,c,d in switches(old,new):
            tests.extend([(m,old,(a,b,c,d)),(m,old,(c,d,a,b))])
    family = len(tests)*2*2*2*3
    z = NormalDist().inv_cdf(1-.025/family)
    rows=[]
    for idx,(month,old,swap) in enumerate(tests):
        sim = simulate(old,swap,idx)
        for w,rule in enumerate(['frequency','uniform']):
            for k,size in enumerate(q.ORDER_SIZES):
                for outcome,metric in enumerate(['mean','end']):
                    x,y = sim[w,k,outcome]
                    r = dict(month=month,source=swap[0],original=swap[1],other=swap[2],
                             replacement=swap[3],rule=rule,size=size,metric=metric,
                             worlds=WORLDS,family=family,first_seed=q.EVENT_SEED+50000+100*idx)
                    for key,val in [('before',x),('after',y),('gap',y-x)]:
                        mean = val.mean()
                        error = z*val.std(ddof=1)/np.sqrt(len(val))
                        r.update({key:mean,key+'_lo':mean-error,key+'_hi':mean+error})
                    r['point_flip'] = r['before']*r['after']<0
                    r['flip'] = min(r['before_hi'],r['after_hi'])<0<max(r['before_lo'],r['after_lo'])
                    r['shift'] = r['gap_hi']<0 or r['gap_lo']>0
                    rows.append(r)
        print(idx+1,len(tests),flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    df=links(ap.parse_args().archive)
    df=df[df.month.isin(MONTHS)]
    df.to_csv(ROOT/'handoff-links.csv',index=False)
    rows=run(df)
    rows.to_csv(ROOT/'handoff-results.csv',index=False)
    print(rows.groupby(['rule','size','metric'])[['point_flip','flip','shift']].sum())
