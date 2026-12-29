"""Audit the aggregate workload and queue outputs without the original ZIP."""
import numpy as np
import pandas as pd
from observed_load import ROOT, plans, setup, q, dispatch, RULES, PROFILES, block
from observed_bound import bound


def check():
    p=pd.read_csv(ROOT/'observed-teams.csv')
    x=pd.read_csv(ROOT/'observed-results.csv')
    b=pd.read_csv(ROOT/'observed-bound.csv')
    pd.testing.assert_frame_equal(b,bound(),check_exact=False)
    assert len(x)==6288 and (x.family==len(x)).all()
    idx=['month','source','routes','rule','size']
    assert not x.duplicated(idx+['metric','profile']).any()
    assert (x.worlds==16384).all()
    for m,z in p.groupby('month'):
        for key,raw in [('intake',z.tickets),('per_id',z.tickets/z.assignees.clip(lower=1))]:
            np.testing.assert_allclose(z[key],.8*raw/raw.mean())
    assert tuple(p.groupby('month').tickets.sum())==(8387,7691)
    base=x[x.kind=='base']
    assert len(base)==384
    assert np.allclose(base.before,base.after)
    non=x[x.kind!='base'].merge(b,on=idx+['kind'],validate='many_to_one')
    assert len(non)==5904 and len(non[non.kind=='recorded'])==752
    for margin,name in [(0,'flip'),(.01,'practical')]:
        signs=((non.before_hi < -margin)&(non.after_lo > margin))|((non.before_lo > margin)&(non.after_hi < -margin))
        assert (signs==non[name]).all()
    for margin in [0,.0001,.0005,.001,.002,.005,.01]:
        print('threshold',margin,non[non.lower>margin].groupby(['kind','profile']).size().to_dict())
    print(non.groupby(['kind','profile']).agg({'flip':'sum','practical':'sum','upper_x':'max','lower':'max'}))
    print(non.loc[non.groupby(['kind','profile']).lower.idxmax(),idx+['profile','metric','before','after','lower']])
    print('excludes margin',sum(non.upper_x<.01),'of',len(non))
    print('bounds',b.excluded.sum(),len(b))
    c=pd.read_csv(ROOT/'observed-confirm.csv')
    hit=non[(non.kind=='recorded') & non.flip]
    assert len(c)==len(hit)==10 and (c.draws==65536).all()
    join=hit.merge(c,on=idx+['profile','metric'],validate='one_to_one',suffixes=('_main','_fresh'))
    assert len(join)==10 and (join.before_main*join.before_fresh>0).all()
    assert (((c.before_hi<0)&(c.after_lo>0))|((c.after_hi<0)&(c.before_lo>0))).all()
    assert (non.upper_x<.005).all()
    assert non.flip.sum()==111 and non.practical.sum()==0
    assert b.excluded.sum()==1472
    return non


def full_check():
    p=pd.read_csv(ROOT/'observed-teams.csv')
    for i,(m,a,g,pool,extra,layouts) in enumerate(plans()):
        nodes=[a]+sorted(set(sum(g.keys(),()))-{a})
        rates=p[p.month==m].set_index('team').loc[nodes,list(PROFILES)].to_numpy().T
        base,_=setup(a,g,pool)
        options=pool+extra
        changes=[setup(a,g,[e])[1] for e in options]
        seed=1400000+i
        vals=block(base,changes,rates,seed,16)
        tape=q.tape(seed,len(base),16)
        tape.offers[:,:,base.sum(1)==0]=False
        pre=[q.open_shift(tape,h) for h in (False,True)]
        caps=[q.capacities(tape,h) for h in (False,True)]
        for kind,chosen in layouts:
            _,swaps=setup(a,g,chosen)
            ix=[0]+[1+options.index(e) for e in chosen]
            expected=vals[:,:,:,:,ix,:].sum(axis=4)
            for w,weights in enumerate([base,(base>0).astype(int)]):
                streams=[dispatch(tape,t,weights,swaps) for t in pre]
                for j,r in enumerate(rates):
                    for k,size in enumerate(q.ORDER_SIZES):
                        tails=[q.close_shift(tape.late_factors*r,s,t,c,size) for s,t,c in zip(streams,pre,caps)]
                        actual=np.stack([tails[1].average-tails[0].average,tails[1].closing-tails[0].closing])
                        np.testing.assert_allclose(expected[j,w,k],actual,atol=1.e-12,rtol=0)
    print('All layouts agree with full queues on fresh draws.')


if __name__=='__main__':
    check()
    full_check()
