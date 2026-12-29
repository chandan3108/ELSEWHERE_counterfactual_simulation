"""Full-queue confirmation of every recorded-pattern sign reversal, using fresh draws."""
import pandas as pd
import numpy as np
from statistics import NormalDist
from observed_load import ROOT, q, setup, dispatch, plans


def replay():
    p=pd.read_csv(ROOT/'observed-teams.csv')
    x=pd.read_csv(ROOT/'observed-results.csv')
    hits=x[(x.kind=='recorded')&x.flip]
    assert len(hits)
    z=NormalDist().inv_cdf(1-.025/(2*len(hits)))
    records=[]
    for idx,(m,a,g,pool,extra,layouts) in enumerate(plans()):
        use=hits[(hits.month==m)&(hits.source==a)]
        if use.empty: continue
        nodes=[a]+sorted(set(sum(g.keys(),()))-{a})
        rate=p[p.month==m].set_index('team').loc[nodes]
        maps={'-':[]}
        base,_=setup(a,g,[])
        for route in use.routes.unique():
            _,maps[route]=setup(a,g,[tuple(map(int,e.split('/'))) for e in route.split()])
        seed=1500000+idx*100
        saved=[]
        for batch in range(64):
            tape=q.tape(seed+batch,len(nodes),1024)
            tape.offers[:,:,base.sum(1)==0]=False
            pairs=[(q.open_shift(tape,h),q.capacities(tape,h)) for h in (False,True)]
            cache={}
            streams={}
            for row in use.itertuples():
                weights=base if row.rule=='frequency' else (base>0).astype(int)
                for route in ['-',row.routes]:
                    key=(row.rule,route)
                    if key not in streams:
                        streams[key]=[dispatch(tape,pre,weights,maps[route]) for pre,cap in pairs]
                    label=key+(row.profile,row.size,row.metric)
                    if label not in cache:
                        native=tape.late_factors*rate[row.profile].to_numpy()
                        t=[q.close_shift(native,work,pre,cap,row.size)
                           for work,(pre,cap) in zip(streams[key],pairs)]
                        y=[v.average if row.metric=='mean' else v.closing for v in t]
                        cache[label]=y[1]-y[0]
            saved.append([[cache[r.rule,route,r.profile,r.size,r.metric]
                           for route in ['-',r.routes]] for r in use.itertuples()])
        v=np.concatenate(saved,axis=-1)
        for row,y in zip(use.itertuples(),v):
            mu=y.mean(1)
            width=z*y.std(1,ddof=1)/np.sqrt(y.shape[1])
            zlo,zhi=mu-width,mu+width
            strength=max(min(zlo[1],-zhi[0]),min(zlo[0],-zhi[1]))
            records.append(dict(month=m,source=a,routes=row.routes,profile=row.profile,
                                size=row.size,metric=row.metric,rule=row.rule,
                                before=mu[0],before_lo=zlo[0],before_hi=zhi[0],after=mu[1],
                                after_lo=zlo[1],after_hi=zhi[1],first_seed=q.EVENT_SEED+seed,
                                draws=y.shape[1],replicated=strength>0 and row.before*mu[0]>0,
                                practical=strength>q.MARGIN))
    out=pd.DataFrame(records)
    print(out.to_string(index=False))
    out.to_csv(ROOT/'observed-confirm.csv',index=False)


if __name__=='__main__': replay()
