"""Draw from verified score files. PDF and SVG contain paths and text, PNG carries explicit 600 dpi."""
from pathlib import Path
import os
H=Path(__file__).resolve().parents[1]
R=H/'results'
OUT=H/'output'/'figures'
OUT.mkdir(exist_ok=True,parents=True)
for key in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME'):os.environ[key]=str(H/'output'/'cache')
(H/'output'/'cache').mkdir(exist_ok=True)
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.6,'axes.edgecolor':'#8292A1',
 'xtick.major.size':0,'ytick.major.size':0,'text.color':'#132D44','axes.labelcolor':'#243F54',
 'xtick.color':'#3A5269','ytick.color':'#243F54','pdf.fonttype':42,'svg.fonttype':'none',
 'svg.hashsalt':'humid-dcm-v1','savefig.dpi':600})
ink,teal,amber,pale,grey='#132D44','#007568','#AE4F20','#DBE6EB','#486477'
def read(name):return pd.read_csv(R/(name+'.csv'),index_col=0)
m=read('metrics')
sl=read('slices')
def export(fig,num):
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/(num+'.'+ext),dpi=600,facecolor='white')
    plt.close(fig)
def forest():
    fig=plt.figure(figsize=(6.65,4.08))
    ax=fig.add_axes([.33,.145,.404,.755])
    ax.set(xlim=(-20,72),ylim=(-.6,10.25),yticks=[],xticks=[-20,0,20,40,60])
    ax.grid(axis='x',color=pale,linewidth=.6)
    ax.axvline(0,color=ink,lw=.85)
    ax.set_xlabel('Relative reduction in group MAE (%)',labelpad=6)
    left=lambda x,y,s,**kw:ax.text(x,y,s,transform=ax.get_yaxis_transform(),va='center',clip_on=False,**kw)
    left(-.80,10.85,'Reference or slice',weight='bold')
    left(-.06,10.85,'Groups',weight='bold',ha='right')
    left(1.64,10.85,'Gain [95% CI], %',ha='right',weight='bold')
    for y in [10.43,5.66]:
        ax.plot([-.80,1.64],[y,y],transform=ax.get_yaxis_transform(),clip_on=False,color=pale,lw=.9)
    for y,label,color in [(9.95,'A    Original predictions',ink),(5.18,'B    Subsets vs Tweedie',teal)]:
        left(-.8,y,label,weight='bold',color=color)
    rows=[(9,'Tweedie 1.8','Tweedie'),(8.05,'Quantile tree','qTree'),(7.1,'Kernel SVR','SVR'),
          (6.15,'Two-stage trees','twoStage'),(4.22,'PLD < 5 Å','PLD < 5'),(3.25,'PLD ≥ 5 Å','PLD >= 5'),
          (2.28,'Low loading','Low'),(1.31,'High water uptake','High water'),(.34,'Remote structures','Remote')]
    for y,label,key in rows:
        main=key in m.index
        w=m.loc[key] if main else sl.loc[key]
        col=ink if main else teal
        a,l,h=100*w[['gain','lo','hi']]
        ax.errorbar(a,y,xerr=[[a-l],[h-a]],fmt='D' if main else 'o',markersize=4.6,color=col,lw=1.25,capsize=2.7)
        left(-.8,y,label)
        left(-.06,y,str(323 if main else int(w.groups)),ha='right',color=grey)
        left(1.64,y,f'{a:.1f} [{l:.1f}, {h:.1f}]'.replace('-','−'),ha='right',color=col)
    export(fig,'fig1_effects')
def drivers():
    fig=plt.figure(figsize=(6.65,3.04))
    a,b=fig.add_axes([.085,.205,.365,.65]),fig.add_axes([.68,.205,.295,.65])
    fig.text(.025,.928,'A   Cost of tree count',weight='bold',fontsize=9.3)
    fig.text(.53,.928,'B   Contributions by loading',weight='bold',fontsize=9.3)
    for ax in (a,b):
        ax.grid(axis='x',color=pale,linewidth=.6)
        ax.set_axisbelow(True)
    a.set(xlim=(.36,3.75),ylim=(47.5,60),xticks=[.5,1,2,3],yticks=[48,51,54,57,60])
    a.set_xlabel('Time relative to Tweedie (×)',labelpad=6)
    a.set_ylabel('Group MAE (×10⁻³)',labelpad=5)
    a.axvline(1.2,color=grey,ls='--',lw=.8)
    a.text(1.32,54.9,'1.2× limit',color=grey,fontsize=7.5)
    for k,name,dx,dy in [('R1','16',-6,-12),('ET20','20 trees',-11,24),('R2','32',7,3),
                         ('noGate','80',-5,9),('Tweedie','Tweedie',7,-3)]:
        t=m.loc[k]
        c=teal if k=='ET20' else ink
        a.scatter(t.time_ratio,t.mae*1e3,s=33 if k=='ET20' else 19,c=c,marker='D' if k=='ET20' else 'o',zorder=5)
        a.annotate(name,(t.time_ratio,t.mae*1e3),xytext=(dx,dy),textcoords='offset points',color=c,
                   fontsize=8,weight='bold' if k=='ET20' else 'normal',
                   bbox=dict(facecolor='white',edgecolor='none',pad=.6),
                   arrowprops=dict(arrowstyle='-',lw=.7,color=teal) if k=='ET20' else None)
    d=read('decomposition')
    b.set(xlim=(-.8,6.1),ylim=(-.65,3.65),xticks=[0,2,4,6],yticks=range(4))
    b.set_yticklabels(['>1','(0.01, 1]','(0, 0.01]','0'])
    b.axvline(0,color=ink,lw=.7)
    for j,v in enumerate(d.contribution.to_numpy()[::-1]*1000):
        c=teal if v>0 else amber
        b.barh(j,v,height=.38,color=c)
        b.text(max(v,0)+.14,j,f'{v:+.2f}'.replace('-','−'),color=c,va='center',fontsize=7.9)
    b.set_xlabel('MAE saved (×10⁻³)',labelpad=6)
    b.text(-.45,1.02,'q (mg/g)',color=grey,fontsize=7.5,transform=b.transAxes)
    export(fig,'fig2_drivers')
if __name__=='__main__':
    forest()
    drivers()

def decisions():
    # Reconstruct each list separately. Never resolve a cutoff tie using the response.
    p=pd.read_csv(R/'z_predictions.csv',float_precision='round_trip')
    truth=pd.read_csv(R/'z_truth.csv',float_precision='round_trip')
    fig,(a,b)=plt.subplots(1,2,figsize=(6.65,3.08),gridspec_kw={'width_ratios':[1.19,1]})
    fig.subplots_adjust(left=.16,right=.97,bottom=.21,top=.80,wspace=.47)
    fig.text(.025,.92,'A   Recall at a budget of 37 rows',fontsize=9,weight='bold')
    fig.text(.572,.92,'B   Two test structures',fontsize=9,weight='bold')
    methods=['Tweedie','ET20','twoStage']
    for j,k in enumerate(methods):
        hits=[]
        for s,z in p.groupby('seed'):
            chosen=z.nlargest(37,k)
            hit=truth[truth.row.isin(chosen.row)&(truth.q>1)]
            hits.append((len(hit),hit.group.nunique()))
        assert len(set(hits))==1
        for off,n,denom,color in [(.16,hits[0][0],14,ink),(-.16,hits[0][1],7,teal)]:
            a.barh(2-j+off,100*n/denom,color=color,height=.24)
            a.text(100*n/denom+2,2-j+off,f'{n}/{denom}',va='center',fontsize=7.6,color=color)
    a.set(yticks=[0,1,2],yticklabels=['Two-stage','ET20','Tweedie'],xticks=[0,25,50,75,100],xlim=(0,114),xlabel='Recall (%)')
    a.text(0,1.04,'Rows',color=ink,transform=a.transAxes,weight='bold')
    a.text(.30,1.04,'Groups',color=teal,transform=a.transAxes,weight='bold')
    h=pd.read_csv(R/'rh_scores.csv').query("split=='Z'")
    for j,(i,d) in enumerate(h.groupby('row')):
        d=d.sort_values('RH')
        b.plot(d.RH,100*(d.q/d.q.iloc[0]-1),'o-' if j==0 else 's--',ms=4.2,lw=1.15,color=[teal,ink][j],label={4:'RONSIY',434:'KOHLIE'}[i])
    b.set(xticks=[0,45,80],xlim=(-4,84),xlabel='Relative humidity (%)',ylabel='Loading change from dry gas (%)',ylim=(-42,20))
    b.axhline(0,color=grey,lw=.7,ls=':')
    b.legend(loc='lower left',fontsize=7.4,frameon=False)
    export(fig,'fig3_screening')
if __name__=='__main__': decisions()
