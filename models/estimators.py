import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import xgboost, time
def macro(g,e):
    return pd.Series(e).groupby(g).mean().to_numpy()
def base(x,y,seed):
    return xgboost.XGBRegressor(objective='reg:tweedie',tweedie_variance_power=1.8,
        n_estimators=150,max_depth=4,learning_rate=.045,random_state=seed,n_jobs=1,
        base_score=float(y.mean()),device='cpu').fit(x,y).predict
def prepare(z,mode):
    if mode=='phys':
        return np.column_stack((z,z[:,1]-z[:,0],z[:,2]*z[:,5],z[:,3]*z[:,8]))
    if mode=='geom':return z[:,:5]
    if mode=='chem':return z[:,5:]
    if mode=='noPLD':return z[:,1:]
    if mode=='noHydro':return z[:,[0,1,2,3,4,6,7,8,9]]
    return z
def tree(x,y,seed,k,mode='raw'):
    pos=y>0
    if mode=='allLog':
        target=np.log(np.maximum(y,y[pos].min()/2))
        ix=np.ones(len(y),bool)
    elif mode in ('linear','allLinear'):
        ix=pos if mode=='linear' else np.ones(len(y),bool)
        target=y[ix]
    else:
        ix=pos
        target=np.log(y[ix])
    z=prepare(x[ix],mode)
    et=ExtraTreesRegressor(n_estimators=k,min_samples_leaf=1,random_state=seed,n_jobs=1).fit(z,target)
    nodes=[e.tree_ for e in et.estimators_]
    def fast(u):
        a=np.ascontiguousarray(u,dtype=np.float32)
        v=np.zeros(len(a))
        for t in nodes:
            v+=t.predict(a).ravel()
        return v/k
    np.testing.assert_array_equal(fast(z),et.predict(z))
    def predict(u):
        v=fast(prepare(u,mode))
        return v if mode in ('linear','allLinear') else np.exp(v)
    return predict
def benchmark(fs,x):
    # Three warmups and 31 alternating timed batches. Identical input layout for every method.
    out={k:[] for k in fs}
    for i in range(34):
        for k in (list(fs) if i%2 else list(fs)[::-1]):
            t=time.perf_counter_ns()
            y=fs[k](x)
            elapsed=time.perf_counter_ns()-t
            assert y.shape==(len(x),) and np.isfinite(y).all()
            if i>=3:out[k].append(elapsed)
    return out
def loss(g,y,mat):
    return macro(g,np.mean(abs(y[:,None]-mat),axis=1))
