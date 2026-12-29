"""Factorial partner and receiver-load experiment. See HANDOFF-GRID.md."""
import itertools as it
from statistics import NormalDist
import numpy as np
import pandas as pd
from handoff_study import ROOT, MONTHS, graph, switches, dispatch
import queue_study as q

DELTAS = [0.,.06,.12,.18,.24,.30,.36,.48,.60]
BATCH=1024
WORLDS=16384
RULES=['frequency','uniform']


def designs():
    df=pd.read_csv(ROOT/'handoff-links.csv')
    for m,n in zip(MONTHS,MONTHS[1:]):
        g,h=graph(df,m,2),graph(df,n,2)
        swaps=list(switches(g,h))
        swaps+= [(c,d,a,b) for a,b,c,d in swaps]
        for a in sorted(set(x[0] for x in swaps)):
            options=sorted((b,c,d) for u,b,c,d in swaps if u==a)
            def valid(t):
                return len({v for b,c,d in t for v in (b,d)})==2*len(t)
            pool=[x for k in range(1,5) for x in it.combinations(options,k) if valid(x)]
            selected=list(max(pool,key=len))
            natural=len(selected)
            more=[(b,c,d) for u,b in sorted(g) if u==a for c,d in sorted(g)
                  if len({a,b,c,d})==4 and (a,d) not in g and (c,b) not in g]
            rng=np.random.default_rng(970000+100*MONTHS.index(m)+a)
            rng.shuffle(more)
            for x in more:
                if len(selected)==4: break
                if valid(selected+[x]): selected.append(x)
            yield m,a,g,selected,natural


def setup(a,g,edges):
    nodes=[a]+sorted(set(sum(g.keys(),()))-{a})
    base=np.zeros((len(nodes),len(nodes)),int)
    for (u,v),w in g.items(): base[nodes.index(u),nodes.index(v)]=w
    swaps=[]
    for b,c,d in edges:
        b,c,d=map(nodes.index,(b,c,d))
        swaps.extend([(0,b,d),(c,d,b)])
    assert len({b for _,b,_ in swaps})==len(swaps)
    alt=(base>0).astype(int)
    for u,b,d in swaps:
        assert alt[u,b] and not alt[u,d] and u!=d
        alt[u,b],alt[u,d]=0,1
    for axis in (0,1): np.testing.assert_array_equal(alt.sum(axis),(base>0).sum(axis))
    return base,swaps


def effect(tape,prefix,caps,streams,ids,scale,size):
    # Late queues have no onward routing. Evaluate only the requested teams.
    vals=[]
    for p,cap,stream in zip(prefix,caps,streams):
        y=p.queue[:,ids]
        limit=cap[:,ids]
        total=0.
        for t in range(q.LATE):
            y,_=q.serve(y,tape.late_factors[t][:,ids]*scale+size*stream[t][:,ids],limit)
            total=total+y
        vals.append(np.stack([total/q.LATE,y]))
    return vals[1]-vals[0]


def block(base,swaps,seed,batch,validate=False):
    n=len(base)
    tape=q.tape(seed,n,batch)
    tape.offers[:,:,base.sum(1)==0]=False
    pre=[q.open_shift(tape,h) for h in [False,True]]
    caps=[q.capacities(tape,h) for h in [False,True]]
    ids=[b for _,b,_ in swaps]
    rest=sorted(set(range(n))-set(ids))
    k=len(ids)//2
    signs=np.tile([-1.,1.],k)
    out=np.empty((2,2,len(DELTAS),2,k+1,batch))
    for w,weights in enumerate([base,(base>0).astype(int)]):
        original=[dispatch(tape,p,weights,[]) for p in pre]
        changed=[dispatch(tape,p,weights,swaps) for p in pre]
        for x,y in zip(original,changed): np.testing.assert_array_equal(x[:,:,rest],y[:,:,rest])
        for i,size in enumerate(q.ORDER_SIZES):
            fixed=effect(tape,pre,caps,original,rest,.8,size).sum(-1)
            for j,d in enumerate(DELTAS):
                rates=.8+signs*d
                before,after=[effect(tape,pre,caps,streams,ids,rates,size) for streams in (original,changed)]
                dst=out[w,i,j]
                dst[:,0]=(fixed+before.sum(-1))/n
                dst[:,1:]=((after-before).reshape(2,batch,k,2).sum(-1)/n).transpose(0,2,1)
                if validate and j in (0,3,8):
                    native=tape.late_factors*.8
                    native[:,:,ids]=tape.late_factors[:,:,ids]*rates
                    for count in (0,1,k):
                        tails=[q.close_shift(native,dispatch(tape,p,weights,swaps[:2*count]),p,c,size)
                               for p,c in zip(pre,caps)]
                        target=np.stack([tails[1].average-tails[0].average,tails[1].closing-tails[0].closing])
                        np.testing.assert_allclose(target,dst[:,:count+1].sum(1),atol=1e-12)
    return out


def run():
    plans=list(designs())
    family=sum(2**len(e) for _,_,_,e,_ in plans)*8*len(DELTAS)
    critical=NormalDist().inv_cdf(1-.025/family)
    rows=[]
    for idx,(month,a,g,edges,natural) in enumerate(plans):
        base,swaps=setup(a,g,edges)
        seed=300000+100*idx
        block(base,swaps,seed+99,16,True)
        data=np.concatenate([block(base,swaps,seed+t,BATCH) for t in range(WORLDS//BATCH)],axis=-1)
        for bits in it.product((0,1),repeat=len(edges)):
            ix=[i for i,b in enumerate(bits) if b]
            values=data[:,:,:,:,[0]+[i+1 for i in ix]].sum(4)
            mean=values.mean(-1)
            err=critical*values.std(-1,ddof=1)/np.sqrt(WORLDS)
            if not ix: baseline=mean.copy(); uncertainty=err.copy()
            for w,i,j,l in np.ndindex(mean.shape):
                t=w,i,j,l
                lo,hi=mean[t]-err[t],mean[t]+err[t]
                blo,bhi=baseline[t]-uncertainty[t],baseline[t]+uncertainty[t]
                margin=min(max(-bhi,-hi),max(blo,lo))
                rows.append(dict(month=month,source=a,degree=(base[0]>0).sum(),pool=len(edges),
                    routes=' '.join('%s/%s/%s'%e for e in edges),recorded=natural,
                    mask='s'+''.join(map(str,bits)),changes=len(ix),observed_only=not any(bits[natural:]),
                    rule=RULES[w],size=q.ORDER_SIZES[i],metric=['mean','end'][l],offset=DELTAS[j],
                    original=baseline[t],original_lo=blo,original_hi=bhi,estimate=mean[t],lo=lo,hi=hi,
                    flip=margin>0,practical=margin>.01,worlds=WORLDS,first_seed=q.EVENT_SEED+seed,family=family))
        print(idx+1,month,a,len(edges),natural,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==family
    df.to_csv(ROOT/'handoff-grid.csv',index=False)


if __name__=='__main__': run()
