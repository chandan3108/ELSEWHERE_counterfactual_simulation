"""Build the incident-profile comparison from the fresh replay data."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from observed_load import ROOT


def plot():
    data=pd.read_csv(ROOT/'observed-confirm.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.06,2.56),gridspec_kw={'width_ratios':[1.06,1]},layout='constrained')
    p=pd.read_csv(ROOT/'observed-teams.csv')
    for m,color in [('2016-03','#0c6375'),('2016-04','#b64619')]:
        u=p[p.month==m].sort_values('tickets',ascending=False)
        a.plot(np.arange(len(u))+1,100*u.tickets.cumsum()/u.tickets.sum(),color=color,
               lw=1.4,label='March' if m=='2016-03' else 'April',ls='-' if m=='2016-03' else '--')
    a.set_xlim(0,65)
    a.set_ylim(0,105)
    a.set_xlabel('Teams included, highest intake first',fontsize=8)
    a.set_ylabel('Cumulative share of tickets (%)',fontsize=8)
    a.legend(frameon=False,fontsize=7,loc='lower right')
    a.set_title('A   One team took over half the intake',loc='left',fontsize=8.4)
    a.grid(axis='y',color='#dddddd',lw=.5)
    b.set_title('B   Team 72, fresh closing estimates',loc='left',fontsize=8.4)
    b.axvspan(-10,10,color='#ecf1f4')
    b.axvline(0,color='#222222',lw=.65)
    for x in [-10,10]: b.axvline(x,color='#535d69',ls='--',lw=.85)
    for i,profile in enumerate(['intake','per_id']):
        sel=data[(data.routes=='54/55/24')&(data.profile==profile)&(data.metric=='end')].iloc[0]
        for j,key in enumerate(['before','after']):
            v=sel[key]*1000
            b.errorbar(v,3-i*2-j,xerr=(sel[key+'_hi']-sel[key])*1000,fmt='o',ms=4,
                       color=['#0c6375','#b64619'][j],capsize=2,lw=1)
    b.set_yticks([3,2,1,0],['Intake, original','Intake, swapped','Per ID, original','Per ID, swapped'])
    b.set_ylim(-.6,3.6)
    b.set_xlim(-11.6,11.6)
    b.set_xticks([-10,-5,0,5,10])
    b.set_xlabel('Backlog change per team (×10⁻³ work units)',fontsize=8)
    for ax in (a,b):
        ax.tick_params(labelsize=7)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'paper/figures/observed-intake.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__': plot()
