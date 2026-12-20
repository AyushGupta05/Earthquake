"""P35. Estimate a local shift from the difference in two competing errors."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.landmark import block_split,grid
from experiments.lattice_rule import RATIOS
from experiments.price_frontier import game
from experiments.probe import design,warp
from experiments.profile_stops import geometry,rescaled
from experiments.robust_gain import Law,Gains,action
from experiments.weak_motion import NAMES


CENTRAL = int(np.flatnonzero(RATIOS==1.)[0])


def discrepancy(f,p,y,h,kind="main"):
    p,y,h = map(f.vector,(p,y,h))
    if h.min()<=0.:
        raise ValueError("Use positive probe lengths")
    def difference(d):
        obs = ((y-p)/d).clip(-1.,1.)
        expected = 1.-(f.integral(p+d)-f.integral(p-d))/d
        return obs-expected
    if kind=="main":
        return difference(h)
    if kind=="richardson":
        return (4.*difference(.5*h)-difference(h))/3.
    if kind=="sign":
        return np.sign(y-p)-(1.-2.*f.prob(p))
    raise ValueError("Unknown pressure estimate")


def matrix(f,r,t,z,st,u,quality):
    core = design(f,r,t,z,st)["P15"]
    if u.shape!=(f.n,len(NAMES)) or not np.isfinite(u).all():
        raise ValueError("Missing sensor properties")
    motion = np.column_stack((core,u))
    if quality is None:
        full = motion
    else:
        if (quality.shape!=(f.n,2) or not np.isfinite(quality).all() or
                (quality<0.).any() or (quality>1.).any()):
            raise ValueError("Invalid peer estimates")
        corrected = u[:,0]+np.log10(np.maximum(quality[:,0],.01))
        full = np.column_stack((motion,quality,corrected))
    return dict(main=full,motion=motion,original=core)


def regress(x,y,w):
    return HistGradientBoostingRegressor(loss="squared_error",learning_rate=.06,
           max_iter=80,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2.,
           early_stopping=False,random_state=6128).fit(x,y,sample_weight=w/w.mean())


def coefficient(model,x):
    return (2.*model.predict(x)).clip(-.8,.8)


def rotate(x,y,w,seq):
    if not len(x) or any(v.shape!=(len(x),) for v in (y,w,seq)) or (w<=0.).any():
        raise ValueError("Incomplete sequence calibration data")
    selection = block_split(seq)
    theta = np.full(len(x),np.nan)
    for k in range(3):
        tr = selection!=k
        model = regress(x[tr],y[tr],w[tr])
        theta[~tr] = coefficient(model,x[~tr])
    if not np.isfinite(theta).all():
        raise ArithmeticError("Missing inner prediction")
    return regress(x,y,w),theta


def bank(f,p,r,t,span,quality):
    a = grid(f,t)
    h = .05*span
    x = np.column_stack((p,r,a,2.*p-a[:,CENTRAL],p-.05,p+.05,p-h,p+h))
    if quality is not None:
        shifts = a-p[:,None]
        clipped = a-(1.-quality[:,[0]])*np.maximum(0.,shifts)
        x = np.column_stack((x,clipped))
    return x


def solve(law,x,kind="row",both=False,limit=80):
    """Optimize the product versus the pool, or versus both reference forecasts.

    The common improvement region can be empty. Include a null payoff outside
    that region. A null choice returns column zero and reports actual margins.
    """
    if x.shape[1]<2 or not isinstance(limit,int) or limit<1:
        raise ValueError("Expected a decision bank and a positive work budget")
    problem = Gains(law,x,kind)
    p = np.zeros(x.shape[1])
    p[0] = 1.
    best = p.copy()
    if law.prior<=0.:
        return best,dict(score=0.,upper=np.nan,gap=np.nan,abstain=True,empty=True)
    r = np.zeros_like(p)
    r[1] = 1.
    offset = np.maximum(problem.support(r)[0],0.) if both else np.zeros(2)
    score,upper = 0.,np.inf
    cuts = []
    fallback = 0
    for it in range(limit):
        v,plane = problem.support(p)
        v = v-offset
        value,coef = geometry(v,(.5,.5))
        if value>score:
            score,best = value,p.copy()
        cuts.append(np.sum(coef[:,None]*(plane-offset[:,None]),axis=0))
        try:
            _,p,_,bound = game(cuts)
        except ArithmeticError:
            p,bound = rescaled(cuts)
            fallback += 1
        upper = min(upper,max(0.,bound))
        if upper<score-1.e-8:
            raise ArithmeticError("Invalid product upper bound")
        if upper-score<=1.e-5+.002*score:
            break
    m,h = problem.support(best)[0]-offset
    return best,dict(score=score,upper=upper,gap=upper-score,rounds=it+1,abstain=score==0.,
          empty=False,margin_mean=m,margin_high=h,target_mean=offset[0],target_high=offset[1],
          active=int((best>1.e-9).sum()),rescale=fallback)


@dataclass
class Rules:
    cutoff: float
    single: bool
    paired: bool
    experts: dict
    actions: dict

    def predict(self,f,r,z,st,u,quality):
        if self.paired!=(quality is not None):
            raise ValueError("Reliability feature set changed")
        views = matrix(f,r,self.cutoff,z,st,u,quality)
        p = r if self.single else f.quantile(.5)
        span = f.quantile(.9)-f.quantile(.1)
        result = {}
        for key,(view,model) in self.experts.items():
            q = quality if view=="main" else None
            h = warp(f,coefficient(model,views[view])) if model is not None else f
            x = bank(h,p,r,self.cutoff,span,q)
            if key=="P35":
                result["P35_median"] = x[:,2+CENTRAL]
            for name,(source,a) in self.actions.items():
                if source==key:
                    result[name] = action(x,a,self.cutoff,"open")
        return result


def train(f,r,t,z,st,u,quality,y,w,seq,sizes,single=False):
    x = matrix(f,r,t,z,st,u,quality)
    span = f.quantile(.9)-f.quantile(.1)
    p = r if single else f.quantile(.5)
    width = (.2*span).clip(.025,.30)
    experts,actions,reports = {},{},[]
    variants = {"P35_three":("main","main")} if single else {
          "P35":("main","main"),"P35_richardson":("main","richardson"),
          "P35_sign":("main","sign"),"P35_original":("original","main"),
          "P35_raw":("original",None)}
    if not single and quality is not None:
        variants["P35_motion"] = ("motion","main")
    law = Law(f,t,y,w,sizes)
    for name,(view,kind) in variants.items():
        if kind is not None:
            target = discrepancy(f,p,y,width,kind)
            model,theta = rotate(x[view],target,width*w,seq)
            h = warp(f,theta)
        else:
            model,h = None,f
        experts[name] = view,model
        a = bank(h,p,r,t,span,quality if view=="main" else None)
        def choose(key,objective=law,profile="row",both=False):
            beta,info = solve(objective,a,profile,both)
            actions[key] = name,beta
            reports.append(dict(method=key,origin=name,profile=profile,**info))
        choose(name)
        if name=="P35":
            choose("P35_both",both=True)
            choose("P35_profile",profile="all")
            choose("P35_obs",Law(f,t,y,w,sizes,1.))
            if quality is None:
                actions["P35_motion"] = actions[name]
                reports.append(dict(reports[0],method="P35_motion"))
    return Rules(t,single,quality is not None,experts,actions),reports
