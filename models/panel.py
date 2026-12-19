from estimators import base,tree
import reference
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import expit
from scipy.spatial.distance import cdist
import numpy as np
BASE='Tweedie'
def all_models(x,y,g,seed,cfg):
    reference.seed=seed
    factory=reference.fit
    models={k:factory(7,k,t,x,y,g) for k,t in cfg.items() if k not in (BASE,'noGate')}
    models[BASE]=base(x,y,seed)
    models['noGate']=tree(x,y,seed,80)
    models['ET20']=tree(x,y,seed,20)
    models['R1']=tree(x,y,seed,16)
    models['R2']=tree(x,y,seed,32)
    for mode in ['phys','linear','allLinear','allLog','geom','chem','noPLD','noHydro']:
        models[mode]=tree(x,y,seed,20,mode)
    def geom(a):
        p,q=a[:,0],a[:,1]
        return np.c_[p,q-p,p/(q+1e-8),a[:,2:4]]
    gate=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(geom(x),y>0)
    models['gate20']=lambda a:models['ET20'](a)*expit(gate.decision_function(geom(a)))
    models['hard20']=lambda a:models['ET20'](a)*(gate.decision_function(geom(a))>=0)
    models['shuffled']=tree(x,np.random.default_rng(seed).permutation(y),seed,20)
    return models
def stress(x,g,u):
    scale=StandardScaler().fit(x)
    a=scale.transform(x)
    dd=cdist(a,a)
    dd[g[:,None]==g]=np.inf
    cut=np.quantile(dd.min(1),.95)
    dist=cdist(scale.transform(u),a).min(1)
    mod={}
    for s,name in [(-.1,'minus'),(.1,'plus')]:
        z=u.copy()
        z[:,0]=np.maximum(0,z[:,0]+s)
        mod[name]=z
    rng=np.random.default_rng(6119)
    mod['missing']=np.where(rng.random(u.shape)<.1,np.median(x,axis=0),u)
    mod['noise']=u+rng.normal(size=u.shape)*x.std(axis=0)*.02
    mod['swap']=u.copy()
    mod['swap'][:,[0,1]]=u[:,[1,0]]
    return cut,dist,mod
