"""Independent offline verifier. No training code, raw archive, XGBoost or network."""
from pathlib import Path
import os, math, json, hashlib, itertools, bisect
if not __debug__:raise RuntimeError('verification requires enabled assertions')
H=Path(__file__).resolve().parents[1]
R=H/'results'
P=H/'data'
recipe=json.loads((H/'configs/recipe.json').read_text('utf8'))
for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(H)
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pandas as pd
from scipy.stats import t
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def table(s):
    directory=R
    if os.environ.get('HUMID_ADSORPTION_REFIT')=='1' and s in ('z_predictions','v_predictions','development_D','development_V','z_inputs'):
        directory=H/'output/refit'
    return pd.read_csv(directory/(s+'.csv'),float_precision='round_trip')
def js(s):return json.loads((R/(s+'.json')).read_text('utf8'))
def check(x,y,atol=2e-12):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=2e-10,atol=atol,equal_nan=False)
def grouped(values,g):
    _,idx,n=np.unique(g,return_inverse=True,return_counts=True)
    return np.bincount(idx,weights=values)/n
def discrete(q):
    # Independently encode integer coefficients as digits in a single large integer.
    terms=[int(x) for x in q if x]
    if sum(terms)==0:return 1.
    cap=min(sum(x for x in terms if x>0),sum(-x for x in terms if x<0))
    w=len(terms)+1
    mask=(1<<((cap+1)*w))-1
    poly=1
    for x in sorted(map(abs,terms)):
        if x>cap:break
        poly=(poly+(poly<<(x*w)))&mask
    return 2*(poly%((1<<w)-1))/2**len(terms)
def blocked(d):
    # Count one signed tail via pairwise sums, retaining exact binary differences.
    integers=[float(x).as_integer_ratio() for x in d]
    scale=max(b for a,b in integers)
    parts=np.array_split(np.array([a*(scale//b) for a,b in integers],dtype=object),32)
    z=[sum(p) for p in parts]
    target=-abs(sum(z))
    if target==0:return 1.
    def gen(seq):
        vals=[0]
        for v in seq:vals=[a+b for a in vals for b in [v,-v]]
        return vals
    a=sorted(gen(z[::2]))
    return sum(bisect.bisect_right(a,target-b) for b in gen(z[1::2]))/2**31
def sign(d):
    n=int(np.count_nonzero(d))
    k=int(min(sum(d>0),sum(d<0)))
    return min(1,2*sum(math.comb(n,j) for j in range(k+1))/2**n)
def interval(b,c,mult=False):
    gen=np.random.default_rng(71)
    values=[]
    for _ in range(20):
        ix=gen.choice(len(b),size=(500,len(b)),replace=True)
        values.extend((b-c)[ix].sum(axis=1)/b[ix].sum(axis=1))
    return np.percentile(values,[2.5,97.5,.625,99.375] if mult else [2.5,97.5])
def holm(vals):
    ans={}
    remain=len(vals)
    curr=0
    for k,p in sorted(vals.items(),key=lambda kv:kv[1]):
        curr=max(curr,min(1,remain*p))
        ans[k]=curr
        remain-=1
    return ans
def verify_dev():
    dev=js('development')
    vord=pd.read_csv(P/'power_order.csv').group.to_list()
    clocks=js('dev_clock_ns')
    results={}
    for tag,source in [('D','D_oof_pred'),('V','V_pred')]:
        a=table('development_'+tag)
        old=pd.read_csv(P/'membership.csv').query("split == @tag")
        assert a.group.tolist()==old.group.tolist()
        for k,m in dev['metrics'].items():
            pred=a[[k+str(s) for s in seeds]].to_numpy()
            if k=='Tweedie':pred=pred.astype(np.float32)
            error=np.mean(np.abs(pred-a.y.to_numpy()[:,None]),1)
            b=grouped(error,a.group)
            check(b.mean(),m[tag])
            if tag=='V':
                results[k]=pd.Series(b,index=sorted(set(a.group))).loc[vord].to_numpy()
                for name,mask in [('hard',old.hard),('normal',~old.hard)]:
                    check(grouped(error[mask.to_numpy()],a.group[mask.to_numpy()]).mean(),m[name])
                check(np.median([clocks[str(s)][k] for s in seeds])/1e6,m['ms'])
                check(m['ms']/dev['metrics']['Tweedie']['ms'],m['ratio'])
                check(1-m[tag]/dev['metrics']['Tweedie'][tag],m['gain'])
    eligible=[k for k in ('R1','ET20','Phys20') if dev['metrics'][k]['ratio']<=1.2 and
              all(dev['metrics'][k][h]<=1.02*dev['metrics']['Tweedie'][h] for h in ('hard','normal'))]
    assert min(eligible,key=lambda k:dev['metrics'][k]['D'])==dev['selected']=='ET20'
    diff=(results['Tweedie']-results['ET20'])/np.mean(results['Tweedie'])
    eps=(diff-diff.mean())/diff.std(ddof=1)*max(1.5*diff.std(ddof=1),.18)
    samp=np.random.default_rng(6119).choice(eps,size=(10000,323))
    for key,vals in dev['power'].items():
        lim=t.isf(float(key)/2,322)*samp.std(1,ddof=1)/323**.5-samp.mean(1)
        check([np.mean(lim<.05),np.mean(lim<.1),np.percentile(lim,80)],[vals['at05'],vals['at10'],vals['mde80']])
def verify_lock():
    members=pd.read_csv(P/'membership.csv')
    assert members.groupby('group').split.nunique().max()==1
    groups=members.groupby('group').split.first()
    digest=hashlib.sha256(('b06|17|'+'\n'.join(i+':'+v for i,v in groups.items())).encode()).hexdigest()
    assert digest=='b411a4a2360f985f71729d724f3259ecb5b66f284967ba6be7f3f18ddec3a017'
    return members[members.split=='Z']
seeds=[17,43,71]
def main():
    member=verify_lock()
    verify_dev()
    x=table('z_inputs')
    a=table('z_truth')
    z=table('z_predictions')
    v=table('v_predictions')
    g=a.group.to_numpy()
    y=np.array([math.log1p(q) for q in a.q])
    check(a.y,y)
    assert len(x)==len(a)==361 and len(set(g))==323 and x.row.is_unique
    assert a.row.tolist()==x.row.tolist() and a.group.tolist()==member.group.tolist()==x.group.tolist()
    assert x.hard.tolist()==member.hard.tolist()==list(x.PLD_A<5)
    names=recipe['models']
    assert len(names)==31 and set(seeds)==set(z.seed) and len(z)==1083
    assert set(z.columns)=={'row','seed','group',*names,*[k+'_'+j for k in ('Tweedie','ET20') for j in recipe['stress']]}
    assert np.isfinite(z.drop(columns='group')).all().all()
    groups=table('z_groups')
    assert groups.group.tolist()==sorted(set(g))
    m=table('metrics').set_index('model')
    clocks=js('clock_ns')
    scores=table('by_seed').set_index(['model','seed'])
    diag=table('diagnostics')
    assert len(scores)==93 and scores.index.is_unique and set(m.index)==set(names)
    hits={}
    errors={}
    for s in seeds:
        p=z[z.seed==s]
        assert p.row.tolist()==a.row.tolist() and p.group.tolist()==a.group.tolist()
        for k in z.columns[3:]:
            e=np.fromiter((abs(float(u)-math.log1p(q)) for u,q in zip(p[k],a.q)),float)
            errors.setdefault(k,[]).append(e)
            if k not in names:continue
            assert len(clocks[str(s)][k])==31
            ids=sorted(range(361),key=lambda i:-p[k].iat[i])[:37]
            good={i for i in ids if a.q[i]>1}
            hits[k,s]=good
            row=scores.loc[(k,s)]
            check([row.mae,row.hits,row.misses,row.ms],[grouped(e,g).mean(),len(good),sum(a.q>1)-len(good),np.median(clocks[str(s)][k])/1e6])
            if k in ('ET20','Tweedie'):
                lines=diag[diag.seed==s]
                assert list(lines.row)==list(a.row)
                check(lines[k+'_ae'],e)
                assert set(np.flatnonzero(lines[k+'_top37']))==set(ids)
    errors={k:np.mean(e,axis=0) for k,e in errors.items()}
    for k,e in errors.items():check(grouped(e,g),groups[k])
    c=groups.ET20.to_numpy()
    ps={p:{} for p in ('p','block_p','sign_p')}
    for k in names:
        b=groups[k].to_numpy()
        row=m.loc[k]
        vloss=np.mean([grouped(abs(d.y-d[k]),d.group).mean() for _,d in v.groupby('seed')])
        check([row.mae,row.V,row.ms,row.hits,row.time_ratio],[b.mean(),vloss,np.median([clocks[str(s)][k] for s in seeds])/1e6,
              np.mean([len(hits[k,s]) for s in seeds]),row.ms/m.loc['Tweedie'].ms])
        if k=='ET20':continue
        d=b-c
        check([row.wins,row.ties,row.unit,row.gain],[sum(d>0),sum(d==0),vloss*.01,d.sum()/b.sum()])
        check(interval(b,c,True),[row.lo,row.hi,row.lo_adj,row.hi_adj])
        for name,value in zip(ps,[discrete(np.round(d/(.01*vloss))),blocked(d),sign(d)]):
            ps[name][k]=value
            check(row[name],value,0)
    for key,tests in ps.items():
        for suffix,family in [('4',recipe['family']),('_all',tests.keys())]:
            for k,pval in holm({k:tests[k] for k in family}).items():
                check(m.loc[k,key+'_holm'+suffix],pval,0)

    summary=js('summary')
    for k,vv in summary['primary'].items():check(vv,m.loc['Tweedie',k])
    b=groups.Tweedie.to_numpy()
    loo=[1-np.delete(c,i).mean()/np.delete(b,i).mean() for i in range(len(b))]
    check(summary['loo'],[min(loo),max(loo)])
    check(summary['max_change_group'],max(abs(b-c))/abs(sum(b-c)))
    check([summary['n'],summary['groups'],summary['active'],summary['budget'],summary['speed']],
          [len(y),len(set(g)),sum(a.q>1),math.ceil(len(y)/10),m.loc['ET20'].time_ratio])
    cut=table('d_water').water.quantile(.75)
    check(summary['water_cut'],cut)
    assert list(x.distance>recipe['cut'])==list(x.far)
    masks={'All':a.q>=0,'PLD < 5':x.PLD_A<5,'PLD >= 5':x.PLD_A>=5,'Low':a.q<=.01,'Zero':a.q==0,
           'Active':a.q>1,'High water':a.water>=cut,'Out of range':x.outside,'Remote':x.far}
    for key in set(a.reliability):masks['Flag '+key]=a.reliability==key
    slices=table('slices').set_index('slice')
    assert set(slices.index)==set(masks)
    for label,mask in masks.items():
        row=slices.loc[label]
        ll={k:grouped(e[mask],g[mask]) for k,e in errors.items()}
        for k,w in ll.items():check(row[k],w.mean())
        check([row.rows,row.groups,row.gain],[sum(mask),len(set(g[mask])),1-row.ET20/row.Tweedie])
        check([row.lo,row.hi],interval(ll['Tweedie'],ll['ET20']))
    # Check per-row weights and post hoc decomposition without regrouping within bands.
    cnt=a.group.value_counts()
    weight=np.array([1/(cnt[i]*323*3) for i in g])
    check(diag.weight,np.tile(weight,3))
    check(diag.contribution,diag.weight*(diag.Tweedie_ae-diag.ET20_ae))
    check(diag.contribution.sum(),b.mean()-c.mean())
    bands=table('decomposition').set_index('band')
    for key,mask in [('zero',a.q==0),('low positive',(a.q>0)&(a.q<=.01)),('intermediate',(a.q>.01)&(a.q<=1)),('active',a.q>1)]:
        val=sum((errors['Tweedie']-errors['ET20'])[mask]*weight[mask])*3
        check(bands.loc[key],[sum(mask),len(set(g[mask])),val,val/(b.mean()-c.mean())])
    rh=table('rh_scores')
    assert rh[['row','group','split','RH','q']].equals(table('humidity'))
    assert set(rh.split)<={'D','V','Z'} and not rh.duplicated(['row','RH']).any()
    for line in rh.itertuples():
        for k in ('ET20','Tweedie'):
            if line.split=='Z':
                sub=z[z.row==line.row]
                assert set(sub.group)=={line.group}
                vals=sub[k]
            else:
                j=recipe['dev_rows'][line.split].index(line.row)
                src=table('development_'+line.split).iloc[j]
                assert src.group==line.group
                vals=[src[k+str(i)] for i in seeds]
            check(getattr(line,k),sum(abs(float(p)-math.log1p(line.q)) for p in vals)/3)

    correct=[hits[k,s] for k in ('ET20','Tweedie') for s in seeds]
    assert all(h==correct[0] for h in correct) and len(correct[0])==11
    assert len(set(g[a.q>1]))==7 and len(set(g[list(correct[0])]))==4
    projected=table('constraint_scores').query("policy=='projected'").set_index('model')
    tests={}
    for k in names:
        pv=np.maximum(0,z[k].to_numpy().reshape(3,-1))
        loss=grouped(abs(pv-y).mean(0),g)
        vloss=grouped(abs(v.y-v[k].clip(lower=0)),v.group).mean()
        check([loss.mean(),vloss],[projected.at[k,'mae'],projected.at[k,'V']])
        if k!='ET20':
            tests[k]=discrete(np.rint((loss-c)/(.01*vloss)))
            check(tests[k],projected.at[k,'p'],0)
            check(interval(loss,c),projected.loc[k,['lo','hi']])
    for k,val in holm({k:tests[k] for k in recipe['family']}).items():
        check(val,projected.at[k,'p_holm4'],0)
    out=H/'output'/'statistics'
    out.mkdir(parents=True,exist_ok=True)
    b=groups.Tweedie.to_numpy()
    raw={k:grouped(abs(np.expm1(z[k].to_numpy().reshape(3,-1))-a.q.to_numpy()).mean(0),g).mean() for k in ('Tweedie','ET20')}
    result=dict(rows=len(y),groups=len(b),models=len(names),comparisons=len(tests),gain=1-c.mean()/b.mean(),
        ci95=interval(b,c).tolist(),holm_p=holm({k:ps['p'][k] for k in recipe['family']})['Tweedie'],
        latency_ratio=summary['speed'],raw_mae_mg_g=raw,active_hits=len(correct[0]),active_group_hits=4)
    (out/'summary.json').write_text(json.dumps(result,indent=2),'utf8')
    rows=[]
    for k in names:
        u=groups[k].to_numpy()
        rows.append(dict(model=k,mae=u.mean(),gain=1-c.mean()/u.mean(),p=ps['p'].get(k),hits=np.mean([len(hits[k,s]) for s in seeds])))
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    print('PASS',result)
if __name__=='__main__':main()
