"""P152. Compare estimates of gains using the same P145 roster and refits."""
from dataclasses import dataclass
import numpy as np

from experiments import exchange_policy as baseline
from experiments import yardstick
from experiments.exchange_numeric import posterior
from experiments.landmark import block_split, inner
from experiments.menu_covariance import METHODS
from experiments.menu_sampling import alias, tables
from experiments.ordered_pool import readout

NEW = (*map(alias,METHODS),"P150_posterior","P150_warped")
ALL = (*NEW,*baseline.MAIN)


def cross(f,y,w,seq,q,t):
    """The probe and regression trials in q are already out-of-block."""
    p = f.quantile(.5)
    d = ((f.quantile(.9)-f.quantile(.1))/2.563).clip(.04,1.25)
    split = block_split(seq)
    cells,masses,info = [],[],[]
    for b in range(3):
        ix = split==b
        est,logs = tables(y[ix],seq[ix],w[ix],p[ix],d[ix],q[ix],t,[152,b])
        cells.append(est)
        masses.append(w[ix].sum())
        info.extend(dict(block=b,**row) for row in logs)
    scores = {k:np.average([z[k] for z in cells],axis=0,weights=masses) for k in cells[0]}
    return scores,info


@dataclass
class Panel:
    predictor: object
    probe: object
    gains: dict
    cutoff: float
    plans: dict

    def predict(self,b,inputs):
        ordinary = self.predictor.predict(b)
        warped,_ = self.probe.predict(b.dist,inputs)
        q = baseline.menu(ordinary,warped,self.cutoff)
        issued = {k:readout(q,ordinary["mix"],rule) for k,rule in self.plans.items()}
        return q,issued


def fit(b,inputs,y,w,seq,t):
    n = b.dist.n
    y,w = yardstick.vector(y,n),yardstick.vector(w,n)
    seq = np.asarray(seq)
    r = b.simple["mix"]
    if (np.any(w<=0.) or seq.shape!=(n,) or not np.isfinite(t)
            or not np.isfinite(seq).all() or len(inputs["P15"])!=n):
        raise ValueError("Invalid calibration panel")
    probe,_,warped = inner(b.dist,r,t,inputs,y,w,seq)
    rows = yardstick.crossfit(b,y,w,t,seq)
    q = baseline.menu(rows,warped,t)
    scores,info = cross(b.dist,y,w,seq,q,t)
    for name,f in (("P150_posterior",b.dist),("P150_warped",warped)):
        scores[name] = np.average(posterior(f,q,t),axis=0,weights=w)
    other,_ = baseline.cross_tables(b.dist,r,y,w,seq,q,t)
    other["P145_law"] = baseline.price_design(b.dist,warped,q,y,w,t)
    scores.update(other)
    if set(scores)!=set(ALL):
        raise ValueError("Missing gain estimates")
    plans = {name:baseline.plan(score) for name,score in scores.items()}
    # P145_law selects with conditional high gains. Preserve the original
    # plan (including rounding), then express its risk on the same
    # unnormalized scale as all other gain estimates.
    measure = (.5*scores["P145_observed"]+.25*scores["P150_posterior"]
               +.25*scores["P150_warped"])
    prevalence = np.average(.5*(y>=t)+.25*(1.-b.dist.prob(t))+.25*(1.-warped.prob(t)),
                            weights=w)
    raw = scores["P145_law"]*np.array([[1.],[prevalence]])
    np.testing.assert_allclose(measure,raw,atol=1.e-10,rtol=1.e-9)
    scores["P145_law"] = measure
    predictor = yardstick.fit(b,y,t,w)
    report = []
    for name,(a,c,s) in plans.items():
        i,j = max(0,a),max(0,c)
        ma,hi = (1.-s)*scores[name][:,i]+s*scores[name][:,j]
        report.append(dict(method=name,n=n,sequences=len(np.unique(seq)),
                           high_n=int((y>=t).sum()),high_groups=len(np.unique(seq[y>=t])),
                           first=baseline.NAMES[i],second=baseline.NAMES[j],share=s,
                           gain=ma,high_gain=hi))
    return Panel(predictor,probe,scores,t,plans),report,info


def gain_audit(panel,q,y):
    """Evaluate a frozen calibration table against all held-out refitted forecasts."""
    y = np.asarray(y,float)
    if (not len(y) or q.shape!=(len(y),len(baseline.NAMES)) or
            not np.isfinite(q).all() or not np.isfinite(y).all()):
        raise ValueError("Expected every held-out candidate in the same order")
    loss = np.abs(q-y[:,None])
    g = loss[:,[0]]-loss
    high = y>=panel.cutoff
    target = np.stack([g.mean(0),(g*high[:,None]).mean(0)])
    for name,estimate in panel.gains.items():
        if estimate.shape!=target.shape or not np.isfinite(estimate).all():
            raise ValueError("Invalid calibration gain")
        delta = estimate[:,1:]-target[:,1:]
        i,j,s = panel.plans[name]
        true = (1.-s)*target[:,max(0,i)]+s*target[:,max(0,j)]
        moved = np.abs(y-readout(q,q[:,0],panel.plans[name]))
        actual = loss[:,0]-moved
        point = np.array([actual.mean(),(high*actual).mean()])
        if np.any(point+1.e-11<true):
            raise ArithmeticError("Violation of convexity")
        yield dict(method=name,test=len(y),test_high=int(high.sum()),
                   mse=np.mean(delta[0]**2),mse_high=np.mean(delta[1]**2),
                   contrast_mse=2.*np.var(estimate[0]-target[0]),
                   contrast_mse_high=2.*np.var(estimate[1]-target[1]),
                   actual_lottery=true[0],actual_lottery_high=true[1],
                   actual_point=point[0],actual_point_high=point[1])
