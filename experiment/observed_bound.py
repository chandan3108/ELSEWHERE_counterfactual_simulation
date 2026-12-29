"""Uniform upper bound from the single-release queue rule, see OBSERVED-LOAD.md."""
import numpy as np
import pandas as pd
from observed_load import q, plans, ROOT, RULES


def bound():
    # Booking depends only on this shop's opening. No network or late rates needed.
    runs=1_000_000
    extra=0
    for i in range(100):
        x=q.tape(1_300_000+i,1,10_000)
        base,aid=[q.open_shift(x,h).booked for h in (False,True)]
        assert np.all(aid>=base)
        extra+=int(aid.sum()-base.sum())
    mean=extra/runs
    upper=mean+q.BOOKING_STEPS*np.sqrt(np.log(1/.05)/(2*runs))
    rows=[]
    for m,a,g,pool,extras,layouts in plans():
        teams=len({v for edge in g for v in edge})
        weights={b:w for (u,b),w in g.items() if u==a}
        for kind,chosen in layouts[1:]:
            for rule in RULES:
                mass=(sum(weights[b] for b,_,_ in chosen)/sum(weights.values())
                      if rule=='frequency' else len(chosen)/len(weights))
                for size in q.ORDER_SIZES:
                    ceiling=upper*mass*size/teams
                    rows.append(dict(month=m,source=a,kind=kind,routes=' '.join('%s/%s/%s'%e for e in chosen),
                                     rule=rule,size=size,teams=teams,share=mass,extra=mean,upper=upper,
                                     ceiling=ceiling,excluded=ceiling<2*q.MARGIN))
    return pd.DataFrame(rows)


if __name__=='__main__':
    df=bound()
    print(df.groupby(['kind','size']).excluded.agg(['sum','count']))
    print(df[['extra','upper','ceiling']].max(), df[df.kind=='recorded'].ceiling.max())
    df.to_csv(ROOT/'observed-bound.csv',index=False)
