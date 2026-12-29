"""Fresh full-queue replay at the lowest tested gap and fewest exchanges."""
import pandas as pd
import numpy as np
from statistics import NormalDist
from handoff_grid import ROOT,designs,setup,dispatch,q


def confirm(r,idx,total):
    g,edges=next((g,e) for m,a,g,e,_ in designs() if m==r.month and a==r.source)
    weights,swaps=setup(r.source,g,edges)
    rates=np.full(len(weights),.8)
    for i,(_,b,d) in enumerate(swaps[::2]):
        rates[b]-=r.offset
        rates[d]+=r.offset
    if r.rule=='uniform': weights=(weights>0).astype(int)
    use=[swap for j,swap in enumerate(swaps) if r['mask'][1+j//2]=='1']
    blocks=[]
    seed=600000+idx*100
    for t in range(32):
        events=q.tape(seed+t,len(weights),1024)
        events.offers[:,:,weights.sum(1)==0]=False
        pre=[q.open_shift(events,x) for x in (False,True)]
        caps=[q.capacities(events,x) for x in (False,True)]
        diffs=[]
        for which in [[],use]:
            arms=[q.close_shift(events.late_factors*rates,dispatch(events,p,weights,which),p,c,r['size'])
                  for p,c in zip(pre,caps)]
            values=[a.average if r.metric=='mean' else a.closing for a in arms]
            diffs.append(values[1]-values[0])
        blocks.append(diffs)
    x=np.concatenate(blocks,axis=1)
    mid=x.mean(1)
    err=NormalDist().inv_cdf(1-.025/(2*total))*x.std(1,ddof=1)/np.sqrt(x.shape[1])
    row=r[['month','source','mask','rule','size','metric','offset','changes','observed_only']].to_dict()
    row.update(worlds=x.shape[1],first_seed=q.EVENT_SEED+seed)
    for j,key in enumerate(['before','after']):
        row.update({key:mid[j],key+'_lo':mid[j]-err[j],key+'_hi':mid[j]+err[j]})
    row['confirmed']=(mid-err).max()>0 and (mid+err).min()<0
    return row


if __name__=='__main__':
    df=pd.read_csv(ROOT/'handoff-grid.csv')
    hits=df[df.flip]
    if hits.empty:
        print('No reversal to confirm.')
    else:
        pick=[]
        for keys in [['offset','changes'],['changes','offset']]:
            pick.append(hits.sort_values(keys+['month','source','mask','rule','size','metric']).index[0])
        for rule in ['uniform','frequency']:
            observed=hits[hits.observed_only & (hits.rule==rule)]
            if len(observed):
                pick.append(observed.sort_values(['offset','changes','month','source','mask','size','metric']).index[0])
        pick=list(dict.fromkeys(pick))
        out=pd.DataFrame([confirm(df.loc[i],idx,len(pick)) for idx,i in enumerate(pick)])
        out.to_csv(ROOT/'handoff-confirm.csv',index=False)
        print(out.to_string(index=False))
