"""Re-fit the fixed panel. Only development targets are read from the source archive."""
import json, sys, hashlib, zipfile, shutil, os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / d) for d in ['models','baselines']]
from panel import all_models, stress
from estimators import tree, base, benchmark
threadpool_limits(1)
recipe = json.loads((root/'configs/recipe.json').read_text())
cols = recipe['inputs']
out = root/'output'/'refit'
out.mkdir(parents=True, exist_ok=True)
seeds = recipe['seeds']
name = 'MOF_DCM_Humid-.zip'
path = out/name

def acquire():
    if shutil.disk_usage(out).free < 16*2**30:
        raise OSError('Disk reserve')
    if not path.exists():
        for route in ['api/records/24126550/files/'+name+'/content','records/24126550/files/'+name+'?download=1']:
            try:
                with requests.get('https://zenodo.org/'+route, stream=True, timeout=(16,90)) as res:
                    res.raise_for_status()
                    blob = res.raw.read(59172224, decode_content=True)
                if len(blob)==59172223 and hashlib.sha256(blob).hexdigest()==recipe['source']:
                    path.write_bytes(blob)
                    break
            except requests.RequestException as exc:
                print(type(exc).__name__)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=recipe['source']:
        raise ValueError('Expected the verified archive in output/refit')
    print('Source verified',recipe['source'],flush=True)

def read(file):
    return pd.read_csv(root/'results'/file, float_precision='round_trip')

def compare(f, block):
    path = out/f
    block.to_csv(path,index=False)
    a = pd.read_csv(path,float_precision='round_trip')
    b = read(f)
    assert set(a)==set(b) and len(a)==len(b)
    for k in b:
        if k in ('seed','group','row','hard','outside','far'):
            assert a[k].equals(b[k]),k
        else:
            np.testing.assert_allclose(a[k], b[k], rtol=1e-6, atol=1e-7,err_msg=f+' '+k)
    print(f,'matched',len(a),'rows',flush=True)

def main():
    acquire()
    m = pd.read_csv(root/'data/membership.csv')
    with zipfile.ZipFile(path) as archive:
        key, = [v for v in archive.namelist() if v.endswith('/screening_2365_processed.csv')]
        raw = pd.read_csv(archive.open(key),usecols=cols+['MOF_Name'])
        ok = np.isfinite(raw[cols]).all(axis=1)
        assert len(raw)==2365 and ok.sum()==len(m)==2360
        m['row'] = np.flatnonzero(ok)
        src = raw[ok].reset_index(drop=True)
        m['root'] = src.MOF_Name.str[:6].str.upper()
        m['unit'] = m.groupby('group').root.transform('min')
        assert (m.unit.map(lambda s:hashlib.sha256(('b06|17|'+s).encode()).hexdigest())==m.group).all()
        assert m.groupby('group').split.nunique().max()==1
        dev = m.split.isin(['D','V'])
        skip = np.setdiff1d(np.arange(len(raw)),m.loc[dev,'row'])+1
        labels = pd.read_csv(archive.open(key),skiprows=skip,usecols=['CH2Cl2_Loading_mg_g'])
        m.loc[dev,'y'] = np.log1p(labels.iloc[:,0].to_numpy())
    train,val,test = [m[m.split.eq(tag)] for tag in 'DVZ']
    x,v,u = [src.loc[d.index,cols].to_numpy() for d in (train,val,test)]
    g,y = train.unit.to_numpy(),train.y.to_numpy()
    assert len(np.unique(g))==903 and (y>0).sum()==885
    cut,dist,mods = stress(x,g,u)
    meta = test[['row','group','hard']].copy()
    meta[cols] = u
    meta['outside'] = ((u<x.min(0))|(u>x.max(0))).any(1)
    meta['distance'],meta['far'] = dist,dist>cut
    compare('z_inputs.csv',meta)
    d_oof,valid = [j[['group','y']].copy() for j in (train,val)]
    vp,zp,timing = [],[],{}
    for seed in seeds:
        def devfit(xx, yy):
            return dict(Tweedie=base(xx,yy,seed),R1=tree(xx,yy,seed,16),ET20=tree(xx,yy,seed,20),
                        Phys20=tree(xx,yy,seed,20,'phys'),R2=tree(xx,yy,seed,32),noGate=tree(xx,yy,seed,80))
        for a,b in GroupKFold(4).split(x,groups=g):
            assert set(g[a]).isdisjoint(g[b])
            for k,fn in devfit(x[a],y[a]).items():
                d_oof.loc[d_oof.index[b], k+str(seed)] = fn(x[b])
        for k,fn in devfit(x,y).items():
            valid[k+str(seed)] = fn(v)
        fs = all_models(x,y,g,seed,recipe['config'])
        assert list(fs)==recipe['models']
        vp.append(pd.DataFrame(dict(seed=seed,group=val.group,y=val.y,**{k:fn(v) for k,fn in fs.items()})))
        pred = {k:fn(u) for k,fn in fs.items()}
        for k in ['ET20','Tweedie']:
            for tag,arr in mods.items():
                pred[k+'_'+tag] = fs[k](arr)
        zp.append(pd.DataFrame(dict(seed=seed,row=test.row,group=test.group,**pred)))
        timing[seed] = benchmark(fs,u)
        print('Fitted seed',seed,flush=True)
    compare('development_D.csv',d_oof)
    compare('development_V.csv',valid)
    compare('z_predictions.csv',pd.concat(zp))
    compare('v_predictions.csv',pd.concat(vp))
    (out/'clock_ns.json').write_text(json.dumps(timing))
    print('Fresh CPU latency ratio',np.median([t['ET20'] for t in timing.values()])/np.median([t['Tweedie'] for t in timing.values()]))
if __name__=='__main__':
    main()
