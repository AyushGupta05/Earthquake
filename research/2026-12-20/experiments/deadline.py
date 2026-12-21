"""P82. A monotone forecast limited to a deadline-dependent subinterval."""
from dataclasses import dataclass
import numpy as np

from experiments.proximal import pairs,train
from experiments.prox_risk import cuts,constant,premium,loss
from experiments.replay import DURATIONS
from experiments.width_rule import Narrow,move,restrict


@dataclass(frozen=True)
class Rule:
    seconds: int
    value: Narrow

    def __post_init__(self):
        if self.seconds not in DURATIONS or self.value.radius!=self.seconds/5. or (
                self.value.share!=np.sqrt(self.seconds/5.)):
            raise ValueError("Unexpected deadline schedule")

    def issue(self,anchor,full):
        a,q = pairs(anchor,full)
        return self.value.predict(a,q,"lower")

    def export(self):
        return dict(seconds=self.seconds,value=self.value.export())

    @classmethod
    def restore(cls,z):
        return cls(z["seconds"],Narrow.restore(z["value"]))


def fit(a,q,y,w,seq,t,seconds):
    if seconds not in DURATIONS:
        raise ValueError("Choose a supported deadline")
    a,q = pairs(a,q)
    p,beta,stats = premium(a,q,y,w,seq,t)
    rate = seconds/5.
    prior = float(np.sqrt(rate))
    restricted = restrict(a,q,prior,rate)
    op = Rule(seconds,Narrow(rate,prior,train(*restricted,y,p,prior,beta)))
    b = move(a,q,prior)
    value = loss(op.issue(a,q),y,p,b,beta)
    baseline = loss(b,y,p,b,beta)
    if value>baseline+3.e-9:
        raise ArithmeticError("Prior was feasible")
    stats.update(fit=value,baseline=baseline,prior=prior,radius=rate)
    return op,p,beta,stats


def assess(a,q,graph,y,w,seq,t,seconds,test):
    a,q = pairs(a,q)
    u,v = pairs(*test[:2])
    model,p,beta,stats = fit(a,q,y,w,seq,t,seconds)
    rate,share = model.value.radius,model.value.share
    b = move(a,q,share)
    c = move(u,v,share)
    l,h = restrict(a,q,share,rate)
    x,z = restrict(u,v,share,rate)
    low,high = model.value.extremes(u,v)
    if np.any((low<np.minimum(x,z))|(high>np.maximum(x,z))):
        raise ArithmeticError("Outside the feasible interval")
    big = train(a,q,y,p,share,beta).extremes(u,v)[0]
    simple = cuts(l,h,y,p,b,beta).extremes(x,z)[0]
    theta = constant(l,h,y,p,share,beta)
    directed = c.copy()
    for ix,j in ((l<h,x<z),(l>h,x>z)):
        if ix.any():
            step = constant(l[ix],h[ix],y[ix],p[ix],share,beta)
            directed[j] = move(x[j],z[j],step)
    out = dict(P82=low,upper=high,center=low+.5*(high-low),wide=big,
               post=move(c,big,rate),one_cut=simple,constant=move(x,z,theta),
               directed=directed,midpoint=.5*(x+z),prior=c,
               graph=fit(a,graph,y,w,seq,t,seconds)[0].issue(u,test[2]))
    for key,r,wt,reg in (("half",.5,p,beta),("root",share,p,beta),
                         ("squared",rate**2,p,beta),("ordinary_price",rate,w,beta),
                         ("no_penalty",rate,p,0.)):
        alt = train(*restrict(a,q,share,r),y,wt,share,reg)
        out[key] = alt.extremes(*restrict(u,v,share,r))[0]
    stats.update(theta=theta,rows=len(y),test=len(u),changed=int(np.sum(abs(low-c)>1.e-9)),
                 deviation=float(abs(low-c).sum()),width=float(abs(v-u).sum()),
                 saturation=float(np.max(abs(low-c)-rate*np.maximum(abs(u-c),abs(v-c)))))
    if stats["saturation"]>1.e-11:
        raise ArithmeticError("Exceeded the pointwise movement allowance")
    return out,model,stats
