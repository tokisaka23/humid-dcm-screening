import numpy as np
from scipy.special import expit, ndtr, ndtri
from sklearn.ensemble import ExtraTreesRegressor as ET, ExtraTreesClassifier as ETC, RandomForestRegressor as RF, HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.kernel_approximation import Nystroem
from sklearn.kernel_ridge import KernelRidge
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
def weights(g):
    _,j,n=np.unique(g,return_inverse=True,return_counts=True)
    return len(g)/len(n)/n[j]
def hgb(leaves=31,**kw):
    args=dict(max_iter=100,early_stopping=False,min_samples_leaf=7,random_state=seed,max_leaf_nodes=leaves)
    return HGB(**(args|kw))
def trees(leaf=1):
    return ET(n_estimators=80,min_samples_leaf=leaf,random_state=seed,n_jobs=1)
def reg(m,x,y):
    return m.fit(x,y).predict
def scaled(m):return make_pipeline(StandardScaler(),m)
def fit(i,k,t,x,y,g):
    if k=='median':
        m=np.median(y)
        return lambda z:np.full(len(z),m)
    if k=='Ridge':return reg(scaled(Ridge(t)),x,y)
    if k=='ET':return reg(trees(t),x,y)
    if k=='HGB':return reg(hgb(t),x,y)
    if k=='RF':return reg(RF(n_estimators=120,min_samples_leaf=t,random_state=seed,n_jobs=1),x,y)
    if k in ('B','plainNN'):
        return neural(i,k,x,y,g)
    return humid(k,t,x,y,g)

def humid(k,t,x,y,g):
    pos=y>0
    if k=='SVR':return reg(scaled(SVR(C=t,epsilon=.002)),x,y)
    if k=='qTree':return reg(hgb(t,loss='quantile',quantile=.5),x,y)
    if k=='twoStage':
        gate=ETC(n_estimators=80,min_samples_leaf=t,random_state=seed).fit(x,pos)
        amp=reg(trees(t),x[pos],y[pos])
        return lambda z:gate.predict_proba(z)[:,1]*amp(z)
    if k in ('A','noGate','binGate','swapGate'):
        def geom(z):
            a,b=z[:,0],z[:,1]
            return np.c_[a,b-a,a/(b+1e-8),z[:,2:4]]
        gate=scaled(LogisticRegression(C=t or 1,max_iter=500)).fit(geom(x),pos)
        amp=reg(trees(1),x[pos],np.log(y[pos]))
        def predict(z):
            u=z.copy()
            if k=='swapGate':u[:,[0,1]]=u[:,[1,0]]
            prob=expit(gate.decision_function(geom(u))/1.)
            if k=='noGate':prob=1.
            if k=='binGate':prob=(prob>=.5)
            return prob*np.exp(amp(z))
        return predict
    assert k in ('C','noMass')
    leaf=t or 7
    gate=ETC(n_estimators=80,min_samples_leaf=leaf,random_state=seed).fit(x,pos)
    v=np.log(y[pos])
    loc=reg(trees(leaf),x[pos],v)
    var=reg(trees(leaf),x[pos],v**2)
    def dist(z):
        q=gate.predict_proba(z)[:,0] if k=='C' else np.zeros(len(z))
        mu=loc(z)
        sd=np.sqrt(np.maximum(var(z)-mu**2,.01))
        def quant(p):
            return np.where(q>=p,0,np.exp(mu+sd*ndtri(np.clip((p-q)/(1-q+1e-12),1e-8,1-1e-8))))
        return quant(.5),quant(.05),quant(.95),q
    def predict(z):return dist(z)[0]
    predict.dist=dist
    return predict


def neural(i,k,x,y,g):
    torch.manual_seed(seed)
    tensor=lambda u:torch.as_tensor(u,dtype=torch.float32)
    sc=StandardScaler().fit(x)
    def inputs(z):return tensor(sc.transform(z))
    def block(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            if k=='B':
                self.cap=block(5,32,1)
                self.inh=block(5,32,1)
            else:self.base=block(10,32,1)
        def forward(self,z):
            capacity=F.softplus(self.cap(z[:,:5]) if k=='B' else self.base(z))
            if k=='B':capacity=capacity/(1+F.softplus(self.inh(z[:,5:])))
            return capacity[:,0]
    model=Model()
    opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.02)
    X=inputs(x)
    Y=tensor(y/.04)
    W=tensor(weights(g))
    for epoch in range(145):
        for j in torch.randperm(len(X)).split(1024):
            opt.zero_grad()
            loss=F.smooth_l1_loss(model(X[j]),Y[j],beta=.08,reduction='none')
            (loss*W[j]).mean().backward()
            opt.step()
    model.eval()
    @torch.no_grad()
    def predict(z):return .04*model(inputs(z)).numpy().astype(float)
    return predict
