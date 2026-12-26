"""P145. Choose two forecasts with the sequence substitution risk estimate."""
from dataclasses import dataclass

import numpy as np

from experiments import yardstick
from experiments.compact import costs
from experiments.exchange_risk import profile, table
from experiments.landmark import block_split, grid, inner
from experiments.lattice_rule import RATIOS
from experiments.ordered_pool import choose, readout
from experiments.probe import design
from experiments.projection import UniformBins


WARP = tuple(f"warp{z:g}" for z in RATIOS)
NAMES = (*yardstick.CANDIDATES,*WARP)
MAIN = ("P145","P145_observed","P145_crossed","P145_half","P145_single","P145_law")
CHECKS = ("P133","P133_pool","P133_zero")


def menu(forecasts, warped, cutoff):
    raw = np.column_stack([forecasts[key] for key in yardstick.CANDIDATES])
    return np.column_stack((raw,grid(warped,cutoff)))


def plan(gains):
    if gains.shape!=(2,len(NAMES)) or np.any(gains[:,0]) or not np.isfinite(gains).all():
        raise ValueError("Expected finite gains relative to the first forecast")
    if not np.any(gains[1]):
        i = int(np.argmax(gains[0]))
        return i,i,0.
    return choose(-gains,np.zeros(2),True)


def rates(h):
    a,b = h["ordinary"],h["high"]
    return dict(P145=(a,b),P145_observed=(0.,0.),P145_crossed=(1.,1.),
                P145_half=(.5,.5),P145_single=(a,h["single"]))


def cross_tables(f,r,y,w,seq,actions,t):
    """Trials already have out-of-block predictions. Do not swap across blocks."""
    levels = t+np.arange(-2.,.01,.5)
    p = f.quantile(.5)
    d = ((f.quantile(.9)-f.quantile(.1))/2.563).clip(.04,1.25)
    split = block_split(seq)
    cells,weights = [],[]
    for b in range(3):
        ix = split==b
        count = len(np.unique(seq[ix]))
        mass = w[ix].sum()
        cells.append(table(y[ix],count*w[ix]/mass,seq[ix],p[ix],d[ix],r[ix],
                           actions[ix],levels))
        weights.append(mass)
    h = profile(cells,levels)
    scores = {key:np.average([c.at(a,b) for c in cells],axis=0,weights=weights)
              for key,(a,b) in rates(h).items()}
    actual = abs(r-y)[:,None]-abs(actions-y[:,None])
    direct = np.average([actual,actual*(y>=t)[:,None]],weights=w,axis=1)
    np.testing.assert_allclose(scores["P145_observed"],direct,rtol=1.e-11,atol=1.e-11)
    return scores,dict(**h,min_block=min(c.groups for c in cells),
                       high_blocks=sum(int((y[split==b]>=t).any()) for b in range(3)))


def price_design(f,warped,q,y,w,t):
    law = UniformBins(.5*(f.p+warped.p))
    if not np.any(y>=t) and not np.any(law.prob(t)<1.):
        # No support, even after smoothing. Keep a zero high-gain row.
        bill = np.array([.5*np.average(abs(x-y)+2.*law.integral(x)-x,weights=w)
                         for x in q.T])
        loss = np.array([bill,np.zeros_like(bill)])
    else:
        loss = costs(law,t,y,w,q)
    return loss[:,[0]]-loss


def view(b,t,station,spec):
    return design(b.dist,b.simple["mix"],t,spec,station)


@dataclass
class Fitted:
    predictor: object
    probe: object
    plans: dict
    checks: dict
    cutoff: float

    def predict(self,b,inputs):
        fixed = self.predictor.predict(b)
        warped,_ = self.probe.predict(b.dist,inputs)
        q = menu(fixed,warped,self.cutoff)
        out = {key:readout(q,fixed["mix"],rule) for key,rule in self.plans.items()}
        out.update({key:yardstick.interpolate(fixed,choice) for key,choice in self.checks.items()})
        return out


def train(b,inputs,y,w,seq,t):
    """Only calibration labels may be passed here. All thresholds are fixed."""
    n = b.dist.n
    y,w = yardstick.vector(y,n),yardstick.vector(w,n)
    seq = np.asarray(seq)
    r = b.simple["mix"]
    if (np.any(w<=0.) or seq.shape!=(n,) or not np.isfinite(t)
            or not np.isfinite(seq).all() or len(inputs["P15"])!=n):
        raise ValueError("Invalid calibration panel")
    probe,_,warped = inner(b.dist,r,t,inputs,y,w,seq)
    rows = yardstick.crossfit(b,y,w,t,seq)
    checks = {key:yardstick.combination(rows,y,w,t,base,names)
              for key,(base,names) in yardstick.OPTIONS.items()}
    q = menu(rows,warped,t)
    scores,stats = cross_tables(b.dist,r,y,w,seq,q,t)
    scores["P145_law"] = price_design(b.dist,warped,q,y,w,t)
    plans = {name:plan(v) for name,v in scores.items()}
    predictor = yardstick.fit(b,y,t,w)
    logs = []
    for name,(a,c,s) in plans.items():
        i,j = max(0,a),max(0,c)
        u,v = rates(stats).get(name,(np.nan,np.nan))
        ma,hi = (1.-s)*scores[name][:,i]+s*scores[name][:,j]
        preds = readout(q,r,plans[name])
        delta = abs(preds-y)-abs(r-y)
        high = y>=t
        logs.append(dict(method=name,n=n,sequences=len(np.unique(seq)),
                         high_n=int(high.sum()),high_groups=len(np.unique(seq[high])),
                         first=NAMES[i],second=NAMES[j],share=s,used_all=u,used_high=v,
                         gain=ma,high_gain=hi,chosen_delta=np.average(delta,weights=w),
                         chosen_high=(np.average(delta[high],weights=w[high])
                                      if high.any() else np.nan),**stats))
    return Fitted(predictor,probe,plans,checks,t),logs
