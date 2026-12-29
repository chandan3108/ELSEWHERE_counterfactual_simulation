"""Verify saved intervals and produce the paper's partner-count figure."""
import pandas as pd
import numpy as np
from handoff_grid import ROOT, DELTAS, designs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def check(df):
    assert len(df)==27072 and (df.family==len(df)).all()
    assert not df.duplicated(['month','source','mask','rule','size','metric','offset']).any()
    for m,a,g,edges,observed in designs():
        sub=df[(df.month==m)&(df.source==a)]
        assert len(sub)==72*2**len(edges)
        assert (sub.recorded==observed).all()
        for mask,z in sub.groupby('mask'):
            chosen=[i for i,b in enumerate(mask[1:]) if b=='1']
            assert (z.changes==len(chosen)).all()
            assert (z.observed_only==all(i<observed for i in chosen)).all()
            old=set(g)
            new=set(old)
            for i in chosen:
                b,c,d=edges[i]
                new.remove((a,b));new.remove((c,d))
                new.update([(a,d),(c,b)])
            for j in (0,1):
                assert sorted(e[j] for e in old)==sorted(e[j] for e in new)
    for band,flag in [(0,'flip'),(.01,'practical')]:
        condition=((df.original_hi < -band)&(df.lo>band))|((df.original_lo>band)&(df.hi < -band))
        assert (condition==df[flag]).all()
    assert not df.loc[df.changes==0,'flip'].any()


def table(df):
    return (df.groupby(['changes','offset','month','source']).flip.max()
        .groupby(level=[0,1]).sum().unstack().reindex(index=[1,2,3,4],columns=DELTAS,fill_value=0))


def report(df):
    check(df)
    x=df[df.changes>0]
    print('Confirmed and practical',x.flip.sum(),x.practical.sum())
    print('Recorded only',x[x.observed_only].groupby(['changes','offset']).flip.sum())
    print(x[x.flip].groupby(['rule','metric','size']).agg({'changes':['min','max'],'offset':['min','max'],'flip':'sum'}))
    print('All sender-months with any flip',x[x.flip][['month','source']].drop_duplicates())
    print('Smallest offset per count', x[x.flip].groupby('changes').offset.min())
    print('All senders',table(x))
    x=x[x.pool==4]
    maximum=max(1,table(x).max().max())
    fig,axes=plt.subplots(2,1,figsize=(3.48,2.91),layout='constrained')
    for ax,rule in zip(axes,['frequency','uniform']):
        z=table(x[x.rule==rule])
        print(rule,z)
        ax.imshow(z,cmap='Blues',vmin=0,vmax=maximum,aspect='auto')
        ax.set_yticks(range(4),[1,2,3,4])
        ax.set_xticks(range(9),[f'{2*d:.2f}' for d in DELTAS])
        ax.tick_params(length=0,labelsize=7,pad=2)
        ax.set_title('Ticket frequencies' if rule=='frequency' else 'Equal routing probabilities',loc='left',fontsize=8)
        ax.set_ylabel('Swaps',fontsize=7)
        for (i,j),v in np.ndenumerate(z.values):
            ax.text(j,i,str(v),ha='center',va='center',fontsize=7,color='white' if v>maximum*.55 else '#102537')
        for sp in ax.spines.values():sp.set_visible(False)
    axes[-1].set_xlabel('Difference in mean incoming work per step',fontsize=7)
    fig.savefig(ROOT/'paper/figures/handoff-grid.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__': report(pd.read_csv(ROOT/'handoff-grid.csv'))
