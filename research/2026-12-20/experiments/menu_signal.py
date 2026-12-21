"""P88. Test whether reweighted-median incompatibility identifies useful movement."""
from dataclasses import dataclass
import numpy as np

from experiments.boundary_audit import protect


CUES = ("magnitude","gap","motion","span")


@dataclass(frozen=True)
class Threshold:
    cutoff: float
    share: float

    def apply(self,x):
        a = np.asarray(x,float)
        return np.where(a==self.cutoff,self.share,(a>self.cutoff).astype(float))


def match(x,mass,target):
    """Threshold the largest cues first, splitting a tied block uniformly."""
    a,m = np.asarray(x,float),np.asarray(mass,float)
    if (a.ndim!=1 or not len(a) or a.shape!=m.shape or not np.isfinite([a,m]).all()
            or (m<0).any() or not 0.<=target<=m.sum()*(1+1.e-12)):
        raise ValueError("Invalid scores or movement budget")
    if target==0.:
        return Threshold(np.inf,0.)
    values,ix = np.unique(-a,return_inverse=True)
    weights = np.bincount(ix,weights=m)
    keep = weights>0.
    v,w = values[keep],weights[keep]
    end = w.cumsum()
    j = min(len(v)-1,int(np.searchsorted(end,target)))
    past = end[j-1] if j else 0.
    choice = Threshold(-v[j],np.clip((target-past)/w[j],0.,1.))
    np.testing.assert_allclose((m*choice.apply(a)).sum(),target,rtol=1.e-9,
                               atol=1.e-11*max(1.,m.sum()))
    return choice


def components(anchor,tilt,prior,actions,price,t):
    a,b,r = (np.asarray(z,float) for z in (anchor,tilt,prior))
    q,p = np.asarray(actions,float),np.asarray(price,float)
    if (a.ndim!=1 or not len(a) or not a.shape==b.shape==r.shape
            or p.ndim!=2 or p.shape[1]!=2 or q.shape!=(len(a),len(p))
            or not np.isfinite([a,b,r]).all() or not np.isfinite(q).all()):
        raise ValueError("Incomplete score controls")
    high = (p[:,0]==t)&(p[:,1]==18.)
    if high.sum()!=1:
        raise ValueError("Expected one price-18 query")
    u = protect(q[:,high][:,0],r,t,True)
    return dict(magnitude=r,gap=abs(a-b),motion=u-r,span=np.ptp(q,axis=1),upper=u)


def select(count):
    """An infeasible singleton also implies that one common law was impossible."""
    if count.ndim!=2 or count.shape[1]!=2 or (count==0).any():
        raise ValueError("Expected two distribution counts per recording")
    fixed = count[:,1]!=1
    exact = count[:,0]!=1
    if (fixed&~exact).any():
        raise ArithmeticError("Relaxation violated nesting")
    return fixed,exact


def issue(cal,weights,train_count,test,test_count,t):
    weights = np.asarray(weights,float)
    mass = weights*cal["motion"]
    if (np.shape(weights)!=mass.shape or not np.isfinite(mass).all()
            or not np.all(weights>0.) or not np.all(mass>=0.)
            or len(train_count)!=len(mass) or len(test_count)!=len(test["motion"])):
        raise ValueError("Invalid training inputs")
    train,_ = select(train_count)
    fixed,exact = select(test_count)
    budget = mass[train].sum()
    fraction = min(1.,budget/mass.sum()) if mass.sum() else 0.
    info = dict(units=mass.sum(),target=budget,fraction=fraction,
                train_rejected=int(train.sum()),test_rejected=int(fixed.sum()))
    moves = dict(P88=fixed,exact=exact,all=np.ones(len(fixed)),
                 constant=np.full(len(fixed),fraction))
    for key in CUES:
        policy = match(cal[key],mass,budget)
        moves[key] = policy.apply(test[key])
        info[key+"_cut"] = policy.cutoff if np.isfinite(policy.cutoff) else np.nan
        info[key+"_fraction"] = policy.share
    out = {}
    r,u = test["magnitude"],test["upper"]
    for key,progress in moves.items():
        z = np.where(progress==1.,u,r+test["motion"]*progress)
        z = np.clip(z,r,u)
        if any(((z>=s)!=(r>=s)).any() for s in (3.95,4.,t-.05,t)):
            raise ArithmeticError("Changed a protected side")
        out[key] = z
        info[key+"_test_budget"] = float((z-r).sum())
    return out,info
