"""P80. Limit disagreement using independent groups, then refit the operator."""
from dataclasses import dataclass
import numpy as np

from experiments.proximal import Potential,pairs,train
from experiments.prox_risk import premium,constant,norm_group


def budget(a,b,w,groups,high):
    a,b = pairs(a,b)
    w = np.asarray(w,float)
    high = np.asarray(high)
    if (w.shape!=a.shape or high.shape!=w.shape or high.dtype.kind!="b" or
            np.shape(groups)!=a.shape or not len(w) or not np.isfinite(w).all() or
            np.any(w<=0.)):
        raise ValueError("Invalid groups or weights")
    inv = np.unique(groups,return_inverse=True)[1]
    d = abs(a-b)*w
    def one(z):
        total = z.sum()
        if not np.isfinite(total):
            raise ArithmeticError("Movement too large")
        up,down = norm_group(z*(a<b),inv),norm_group(z*(b<a),inv)
        return float((up+down)/total) if total else 0.
    s,h = one(d),one(d*high)
    r = min(1.,s/h) if h else 0.
    if not np.isfinite([s,h,r]).all() or r*h>s+1.e-13:
        raise ArithmeticError("Failed width bound")
    return r,s,h


def move(a,b,t):
    if not 0.<=t<=1.:
        raise ValueError("Interpolation must stay within the interval")
    if t==1.:
        return b
    if t==0.:
        return a
    return a+t*(b-a)


def restrict(a,b,share,radius):
    prior = move(a,b,share)
    return move(prior,a,radius),move(prior,b,radius)


@dataclass(frozen=True)
class Narrow:
    radius: float
    share: float
    fitted: Potential

    def __post_init__(self):
        if not (0.<=self.share<=1. and 0.<=self.radius<=1.):
            raise ValueError("Invalid share or radius")

    def extremes(self,a,b):
        return self.fitted.extremes(*restrict(*pairs(a,b),self.share,self.radius))

    def predict(self,a,b,which="mean"):
        if which not in ("mean","lower","upper"):
            raise ValueError("Unknown tie rule")
        l,h = self.extremes(a,b)
        if which=="mean":
            return l+.5*(h-l)
        return l if which=="lower" else h

    def export(self):
        return dict(radius=self.radius,share=self.share,fitted=self.fitted.export())

    @classmethod
    def restore(cls,data):
        return cls(data["radius"],data["share"],Potential.restore(data["fitted"]))


def estimate(a,b,y,w,seq,t,share):
    p,beta,risk = premium(a,b,y,w,seq,t)
    radius,s,h = budget(a,b,w,seq,np.asarray(y)>=t)
    l,u = restrict(*pairs(a,b),share,radius)
    rule = Narrow(radius,share,train(l,u,y,p,share,beta))
    cost = np.sum(p*(abs(rule.predict(a,b)-y)-abs(move(a,b,share)-y)+
                   beta*abs(rule.predict(a,b)-move(a,b,share))))/p.sum()
    if cost>3.e-9:
        raise ArithmeticError("Worse in design than the feasible prior")
    return rule,p,beta,dict(**risk,radius=radius,share=share,all_unit=s,high_unit=h,
                           restricted=radius*h,change=float(cost))


def compare(a,b,y,w,seq,t,full,share,test,wide):
    a,b = pairs(a,b)
    x,z = pairs(*test)
    if not 0.<=share<=full<=1. or np.shape(wide)!=x.shape or not np.isfinite(wide).all():
        raise ValueError("Inconsistent reference predictions")
    rule,p,beta,log = estimate(a,b,y,w,seq,t,share)
    r = rule.radius
    l,u = restrict(a,b,share,r)
    theta = constant(l,u,np.asarray(y,float),p,share,beta)
    old = move(x,z,share)
    low,high = rule.extremes(x,z)
    nom = low+.5*(high-low)
    out = dict(P80=nom,least=low,greatest=high,post=move(old,wide,r),
               constant=move(*restrict(x,z,share,r),theta))
    singles = budget(a,b,w,np.arange(len(a)),np.asarray(y)>=t)[0]
    log.update(individual=singles,fraction=theta,shift=float(abs(nom-old).sum()),
               width=float(abs(x-z).sum()),test=len(x),changes=int((abs(nom-old)>1.e-9).sum()))
    for key,rate,price,prior in (
            ("tenth",.1,p,share),("quarter",.25,p,share),("half",.5,p,share),
            ("squared",r*r,p,share),("root",np.sqrt(r),p,share),
            ("rows",singles,p,share),("unpriced",r,w,share),("compact",r,p,full)):
        model = train(*restrict(a,b,prior,rate),y,price,prior,beta)
        out[key] = model.predict(*restrict(x,z,prior,rate))
    return out,rule,log
