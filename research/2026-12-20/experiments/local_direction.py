"""P37. Estimate two correction directions at a posterior median."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from experiments.projection import UniformBins
from experiments.screen import HEADS
from experiments.signs import features


def scale_grid(y):
    for k in (10.,100.,1000.):
        if np.max(abs(np.round(y*k)/k-y))<=.000002:
            return k
    return 0.


def snap(y,k):
    return np.rint(y*k)/k if k else y.copy()


def balance(g,a,b):
    """Whiten and maximize the lesser fraction of individually feasible gains."""
    g,a,b=map(lambda x:np.asarray(x,float),(g,a,b))
    if (a.ndim!=1 or not len(a) or b.shape!=a.shape or g.shape!=(len(a),len(a))
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not np.isfinite(g).all() or not np.allclose(g,g.T)):
        raise ValueError("Need symmetric curvature and two finite gradients")
    h=np.linalg.cholesky(g)
    u,v=solve_triangular(h,np.column_stack((a,b)),lower=True).T
    m,n=np.linalg.norm(u),np.linalg.norm(v)
    base=solve_triangular(h.T,u)
    c=float(np.clip(np.dot(u/m,v/n),-1.,1.)) if m>0. and n>0. else 0.
    if min(m,n)<1.e-14 or c<=-1.+1.e-12:
        return np.zeros_like(a),base,dict(cos=c,ratio=0.,mean=0.,high=0.,zero=True)
    # (1-t^2)/(1-min(0,c)^2) = (c+t)/(1+c).
    d=(1.-c) if c<0. else 1./(1.+c)
    t=2.*(1.-d*c)/(d+np.sqrt(d*d+4.*(1.-d*c)))
    step=solve_triangular(h.T,u+(t*m)*(v/n))
    x,y=np.dot(a,step)-.5*np.dot(step,np.dot(g,step)),np.dot(b,step)
    f=x/(.5*m*m*(1.-min(c,0.)**2))
    if min(x,y)<-1.e-11 or abs(f-y/(m*n*(1.+c)))>2.e-5:
        raise ArithmeticError("Ill-conditioned local improvement")
    return step,base,dict(cos=c,ratio=f,mean=x,high=y,zero=False)


@dataclass
class Basis:
    features: dict
    p: np.ndarray
    s: np.ndarray
    ft: np.ndarray
    t: float

    def subset(self,ix):
        return Basis({k:a[ix] for k,a in self.features.items()},self.p[ix],
                      self.s[ix],self.ft[ix],self.t)


def summaries(prob,r,t,st,z,u,heads=None):
    f=UniformBins(prob)
    p=f.quantile(.5)
    left,right=f.quantile(.1),f.quantile(.9)
    s=((right-left)/2.563).clip(.04,1.25)
    ft=f.prob(t)
    grid=f.lower+f.width*(np.arange(f.k)+.5)
    mean=np.einsum("ij,j->i",f.p,grid)
    def three(v):
        return [v.prob(p)-.5,(v.quantile(.5)-p)/s,
                 v.prob(p+.10)-v.prob(p-.10),1.-v.prob(t)]
    posterior=np.column_stack((features(f,r,t)[0],p,p**2,(p-r)/s,(mean-p)/s,
              np.log(s),np.sin(20*np.pi*p),np.cos(20*np.pi*p),np.sqrt((1.-ft).clip(0.,1.)),
              (right+left-2*p)/s,f.prob(p+.05)+f.prob(p-.05)-1.,
              1.-f.prob(t-.05)))
    sensor=np.column_stack((posterior,st,z,u))
    views=dict(sensor=sensor,posterior=posterior)
    if heads is not None:
        if set(heads)!=set(HEADS):
            raise ValueError("Unexpected family of histograms")
        extra=[q for k in HEADS for q in three(UniformBins(heads[k]))]
        views["full"]=np.column_stack((sensor,*extra))
    if not all(np.isfinite(x).all() for x in views.values()):
        raise ValueError("Nonfinite input features")
    return Basis(views,p,s,ft,float(t))


def standardize(x,loc,scale):
    return np.column_stack((np.ones(len(x)),np.clip((x-loc)/scale,-5.,5.)))


@dataclass
class Rule:
    view: str
    loc: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    t: float

    def predict(self,z):
        if z.t!=self.t:
            raise ValueError("The magnitude threshold changed")
        x=standardize(z.features[self.view],self.loc,self.scale)
        return z.p+z.s*np.clip(np.einsum('ij,j->i',x,self.weights),-.5,.5)


@dataclass
class Policy:
    rules: dict
    rounding: float
    controls: bool

    def predict(self,z):
        values={k:v.predict(z) for k,v in self.rules.items() if v.view in z.features}
        if self.controls:
            values["P37_snap"]=snap(z.p,self.rounding)
            if "P37" in values:
                values["P37_rounded"]=snap(values["P37"],self.rounding)
        return values


def fit(z,y,w,mode="main"):
    y,w=np.asarray(y,float),np.asarray(w,float)
    if (y.shape!=z.p.shape or w.shape!=y.shape or not len(y) or (w<=0.).any()
            or not np.isfinite(y).all() or not np.isfinite(w.sum())):
        raise ValueError("Missing or nonpositive calibration weights")
    w=w/w.sum()
    rules,stats={},[]
    p,s,t=z.p,z.s,z.t
    multiple=scale_grid(y)
    if mode=="main":
        views={"full":"P37","sensor":"P37_sensor","posterior":"P37_posterior"}
    elif mode=="split":
        views={"full":"P37_split"}
    elif mode=="three":
        views={"sensor":"P37_three"}
    else:
        raise ValueError("Unknown variant")
    for view,name in views.items():
        x=z.features[view].astype(float)
        loc=np.dot(w,x)
        sd=np.sqrt(np.dot(w,(x-loc)**2)).clip(1.e-4)
        r=standardize(x,loc,sd)
        weights=w*s
        ridge=np.ones(r.shape[1])*.30*weights.sum()
        ridge[0]*=.1
        g=np.sqrt(2./np.pi)*(np.dot(r.T*weights,r)+np.diag(ridge))
        ramp=((y-p)/(.25*s)).clip(-1.,1.)
        q=np.minimum(z.ft,1.-z.ft).clip(0.,.5)
        def compute(tag,first,second,extra=False):
            a,b=np.dot(r.T,weights*first),np.dot(r.T,weights*second)
            direction,uncoupled,info=balance(g,a,b)
            def make(v):
                return Rule(view,loc,sd,v,t)
            rules[tag]=make(.5*direction)
            stats.append(dict(method=tag,grid=multiple,columns=r.shape[1],**info))
            if extra:
                rules["P37_quarter"]=make(.25*direction)
                rules["P37_full"]=make(direction)
                rules["P37_mean"]=make(.5*uncoupled)
        compute(name,ramp,q,name=="P37")
        if name=="P37":
            compute("P37_obs",ramp,np.sign(y-p)*(y>=t))
            compute("P37_prob",ramp,(1.-z.ft).clip(0.,1.))
            compute("P37_sign",np.sign(y-p),q)
    return Policy(rules,multiple,mode=="main"),stats
