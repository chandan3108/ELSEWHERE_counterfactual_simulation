"""Replay the handoff design with measured intake profiles. See OBSERVED-LOAD.md."""
from pathlib import Path
import argparse
import hashlib
from statistics import NormalDist
from itertools import product
import numpy as np
import pandas as pd
from handoff_grid import ROOT, designs, setup, effect, dispatch, q, RULES
from handoff_study import SHA, MONTHS, switches, graph

N=16384
BATCH=1024
PROFILES=('intake','per_id')


def profiles(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Archive differs from the UCI version used here.')
    cols=['number','sys_mod_count','opened_at','assignment_group','assigned_to','sys_updated_at']
    x=pd.read_csv(path, usecols=cols)
    for col in ['opened_at','sys_updated_at']:
        x[col]=pd.to_datetime(x[col],format='%d/%m/%Y %H:%M').dt.strftime('%Y-%m')
    x['team']=x.assignment_group.str.extract(r'Group (\d+)')[0].astype(float)
    x['unique']=~x.duplicated(['number','sys_mod_count'],keep=False)
    first=x.sort_values(['number','sys_mod_count']).drop_duplicates('number')
    assert len(first)==24918
    df=pd.read_csv(ROOT/'handoff-links.csv')
    out=[]
    for m in MONTHS[:2]:
        teams=sorted(set(sum(graph(df,m,2).keys(),())))
        f=first[first.opened_at==m]
        good=f[f.unique & f.team.isin(teams)]
        ids=x[(x.sys_updated_at==m)&(x.assigned_to!='?')].groupby('team').assigned_to.nunique()
        p=pd.DataFrame({'tickets':good.groupby('team').size().reindex(teams,fill_value=0),
                        'assignees':ids.reindex(teams,fill_value=0)})
        p.index=p.index.astype(int)
        p['month']=m
        p['opened']=len(f)
        for name,z in zip(PROFILES,[p.tickets,p.tickets/p.assignees.clip(lower=1)]):
            p[name]=q.LATE_MEAN*z/z.mean()
        print(m,len(f),len(good),'ambiguous',sum(~f.unique),'unknown',f.team.isna().sum(),
              'zero assignees',p[p.assignees==0].tickets.tolist(),flush=True)
        out.append(p.reset_index())
    return pd.concat(out,ignore_index=True)


def plans():
    df=pd.read_csv(ROOT/'handoff-links.csv')
    for m,a,g,pool,nat in designs():
        nxt=graph(df,MONTHS[MONTHS.index(m)+1],2)
        all_swaps=list(switches(g,nxt))
        all_swaps+=[(c,d,a,b) for a,b,c,d in all_swaps]
        extras=sorted((b,c,d) for u,b,c,d in all_swaps if u==a and (b,c,d) not in pool)
        layouts=[('base',[])]
        for bits in product((0,1),repeat=len(pool)):
            if not any(bits): continue
            chosen=[e for e,active in zip(pool,bits) if active]
            layouts.append(('constructed' if any(bits[nat:]) else 'recorded',chosen))
        layouts.extend(('recorded',[e]) for e in extras)
        yield m,a,g,pool,extras,layouts


def block(base,changes,rates,seed,count):
    # Single-release routing makes each affected receiver pair separable.
    events=q.tape(seed,len(base),count)
    events.offers[:,:,base.sum(1)==0]=False
    pre=[q.open_shift(events,h) for h in (False,True)]
    caps=[q.capacities(events,h) for h in (False,True)]
    all_ids=list(range(len(base)))
    out=np.zeros((len(PROFILES),2,2,2,1+len(changes),count))
    for w,weights in enumerate([base,(base>0).astype(int)]):
        before=[dispatch(events,p,weights,[]) for p in pre]
        for j,rate in enumerate(rates):
            for k,size in enumerate(q.ORDER_SIZES):
                out[j,w,k,:,0]=effect(events,pre,caps,before,all_ids,rate,size).mean(-1)
        for ix,swap in enumerate(changes):
            ids=[swap[0][1],swap[0][2]]
            after=[dispatch(events,p,weights,swap) for p in pre]
            for j,rate in enumerate(rates):
                for k,size in enumerate(q.ORDER_SIZES):
                    delta=[effect(events,pre,caps,streams,ids,rate[ids],size) for streams in [before,after]]
                    out[j,w,k,:,ix+1]=(delta[1]-delta[0]).sum(-1)/len(base)
    return out


def run(p):
    tests=list(plans())
    family=sum(len(t[-1]) for t in tests)*16
    z=NormalDist().inv_cdf(1-.025/family)
    rows=[]
    for i,(m,a,g,pool,extra,layouts) in enumerate(tests):
        nodes=[a]+sorted(set(sum(g.keys(),()))-{a})
        rates=p[p.month==m].set_index('team').loc[nodes,list(PROFILES)].to_numpy().T
        np.testing.assert_allclose(rates.mean(axis=1),.8)
        base,_=setup(a,g,pool)
        options=pool+extra
        changes=[setup(a,g,[e])[1] for e in options]
        seed=700000+100*i
        v=np.concatenate([block(base,changes,rates,seed+t,BATCH) for t in range(N//BATCH)],axis=-1)
        for kind,chosen in layouts:
            setup(a,g,chosen)
            data=v[...,0,:]+v[...,[1+options.index(e) for e in chosen],:].sum(axis=-2)
            means=data.mean(-1)
            err=z*data.std(-1,ddof=1)/np.sqrt(N)
            if not chosen: orig=means.copy(); oe=err.copy()
            for t in np.ndindex(means.shape):
                j,w,k,l=t
                lo,hi=means[t]-err[t],means[t]+err[t]
                blo,bhi=orig[t]-oe[t],orig[t]+oe[t]
                lower=max(min(-bhi,lo),min(-hi,blo))
                upper=max(min(-blo,hi),min(-lo,bhi))
                rows.append(dict(month=m,source=a,kind=kind,count=len(chosen),
                    routes=' '.join('%s/%s/%s'%e for e in chosen) or '-',profile=PROFILES[j],
                    rule=RULES[w],size=q.ORDER_SIZES[k],metric=['mean','end'][l],
                    before=orig[t],before_lo=blo,before_hi=bhi,after=means[t],after_lo=lo,after_hi=hi,
                    lower=lower,upper=upper,flip=lower>0,practical=lower>q.MARGIN,
                    worlds=N,first_seed=q.EVENT_SEED+seed,family=family))
        print(i+1,m,a,len(layouts),flush=True)
    assert len(rows)==family
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path,nargs='?')
    archive=parser.parse_args().archive
    prof=ROOT/'observed-teams.csv'
    if archive:
        profiles(archive).to_csv(prof,index=False)
    run(pd.read_csv(prof)).to_csv(ROOT/'observed-results.csv',index=False)
