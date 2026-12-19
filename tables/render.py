"""Generate standalone pdfLaTeX source with individually reusable table fragments."""
from pathlib import Path
import pandas as pd
H=Path(__file__).resolve().parents[1]
R=H/'results'
OUT=H/'output'/'tables'
OUT.mkdir(exist_ok=True,parents=True)
def get(s):return pd.read_csv(R/(s+'.csv'),index_col=0)
m=get('metrics')
s=get('slices')
def number(x):return f'{x:.6f}'
def pct(x):return f'${100*x:+.2f}$'
def prob(x):
    if x>=.001:return f'{x:.4f}'
    mantissa,e=f'{x:.3e}'.split('e')
    return '$'+mantissa+r'\times 10^{'+str(int(e))+'}$'
def tab(name,head,rows):
    j=len(head)
    result=[r'{\footnotesize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.16}',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+'r'*(j-1)+r'@{}}',
         r'\noalign{\hrule height .85pt}', ' & '.join(head)+r'\\[1pt]\hline\noalign{\vskip 2pt}']
    for line in rows:
        if not line:
            result.append(r'\noalign{\vskip 2pt}\hline\noalign{\vskip 2pt}')
        else:
            assert len(line)==j
            result.append(' & '.join(map(str,line))+r'\\')
    result += [r'\noalign{\vskip 2pt\hrule height .85pt}',r'\end{tabular*}\par}']
    (OUT/(name+'.tex')).write_text('\n'.join(result)+'\n','ascii')
labels={'Tweedie':'Tweedie 1.8','qTree':'Quantile tree','SVR':'Kernel SVR','twoStage':'Two-stage trees',
'ET':'Extra Trees','RF':'Random forest','median':'Median','HGB':'Hist. boosting','Ridge':'Ridge'}
rows=[]
for k in labels:
    a=m.loc[k]
    ci=f'$[{a.lo*100:.2f}, {a.hi*100:.2f}]$'
    rows.append([labels[k],number(a.mae),pct(a.gain),ci,prob(a.p),prob(a.p_holm4) if pd.notna(a.p_holm4) else '---',f'{a.ms:.3f}'])
    if k=='twoStage':rows.append([])
tab('tab1_baselines',['Reference','MAE',r'Gain (\%)',r'95\% CI',r'$p$',r'$p_{\rm Holm}$','ms'],rows)
rows=[]
for i,(k,name) in enumerate([('ET20','ET20'),('R1','16 trees'),('R2','32 trees'),('noGate','80 trees'),
    ('gate20','Soft classifier (20)'),('hard20','Hard classifier (20)'),('allLog','All rows with log floor'),
    ('linear','Positive rows, direct'),('allLinear','All rows, direct'),('geom','Geometry only'),('chem','Chemistry only'),
    ('noPLD','Without PLD'),('noHydro','No composition proxy'),('phys','Three added features'),
    ('shuffled','Shuffled labels'),('A','Soft classifier (80)'),('binGate','Hard classifier (80)'),('swapGate','Classifier inputs swapped'),
    ('B','Two-branch network'),('plainNN','Single-branch network'),('C','Point mass mixture'),('noMass','Without point mass')]):
    if i in (4,9,15):rows.append([])
    a=m.loc[k]
    rows.append([name,number(a.mae),pct(a.gain) if i else '---',f'{a.ms:.3f}',f'{a.hits:.2f}',prob(a.p_holm_all) if i else '---'])
tab('tab2_ablation',['Variant','MAE',r'Gain (\%)','ms','Hits',r'$p_{\rm all}$'],rows)
rows=[]
for k,name in zip(s.index,['All','PLD below 5~\\AA','PLD at least 5~\\AA','Low loading','Exact zero','Active','High water uptake',
                             'Out of range','Remote','Reliable','Use with caution']):
    a=s.loc[k]
    rows.append([name,int(a.rows),int(a.groups),number(a.Tweedie),number(a.ET20),pct(a.gain),
                 f'$[{a.lo*100:.1f}, {a.hi*100:.1f}]$'])
tab('tab3_slices',['Slice','Rows','Groups','Tweedie','ET20',r'Gain (\%)',r'95\% CI'],rows)
rows=[]
for k,name in zip(['minus','plus','missing','noise','swap'],[r'PLD $-0.1$~\AA',r'PLD $+0.1$~\AA',r'10\% missing',r'2\% noise','Swapped diameters']):
    a=s.at['All','Tweedie_'+k]
    b=s.at['All','ET20_'+k]
    rows.append([name,361,number(a),number(b),pct(1-b/a)])
rows.append([])
rh=get('rh_scores')
for level,d in rh[rh.split=='Z'].groupby('RH'):
    a,b=d.Tweedie.mean(),d.ET20.mean()
    rows.append([f'RH challenge, {level}'+r'\% RH',len(d),number(a),number(b),pct(1-b/a)])
tab('tab4_stress',['Condition','Rows','Tweedie','ET20',r'Gain (\%)'],rows)
rows=[]
for j,sub in pd.read_csv(R/'by_seed.csv').groupby('seed'):
    t=sub.set_index('model')
    a,b=t.loc['Tweedie'],t.loc['ET20']
    rows.append([j,number(a.mae),number(b.mae),pct(1-b.mae/a.mae),f'{a.ms:.3f}',f'{b.ms:.3f}',f'{int(a.hits)} / {int(b.hits)}'])
tab('tab5_seeds',['Seed','Tweedie','ET20',r'Gain (\%)','Ref. ms','ET20 ms','Hits (ref. / ET20)'],rows)

proj=pd.read_csv(R/'constraint_scores.csv').query("policy=='projected'").set_index("model")
rows=[]
for k in ['Tweedie','qTree','SVR','twoStage']:
    a=proj.loc[k]
    rows.append([labels[k],int(a.negative_Z),number(a.mae),pct(a.gain),f'$[{a.lo*100:.2f}, {a.hi*100:.2f}]$',prob(a.p_holm4)])
tab('tab6_nonnegative',['Reference','Negative outputs','MAE',r'Gain (\%)',r'95\% CI',r'$p_{\rm Holm}$'],rows)
rows=[]
topo=pd.read_csv(R/'topology_diagnostics.csv')
for key,label in [('seen_DV','Seen in D or V'),('unseen_DV','Unseen in D and V'),('unassigned','Missing'),('all','All')]:
    a=topo[(topo.key=='topology')&(topo.subset==key)].iloc[-1]
    rows.append([label,int(a.rows),int(a.groups),int(a.blocks),int(a.active),pct(a.gain),f'$[{a.lo*100:.2f}, {a.hi*100:.2f}]$'])
tab('tab7_topology',['Label','Rows','Groups','Blocks','Active',r'Gain (\%)',r'95\% CI'],rows)
