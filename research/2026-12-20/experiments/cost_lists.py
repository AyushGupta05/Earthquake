"""P23. Combine an outcome-tilted posterior and independent cost regressions."""
from dataclasses import dataclass

import numpy as np

from experiments.landmark import PRICES,block_split,grid,clip,emphasis,evaluate,repairs
from experiments.landmark_cut import evidence
from experiments.lattice import SCALE,select
from experiments.menu_projection import band_projection,train
from experiments.order_repair import chain
from experiments.probe import fit
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.surplus_rule import floor


def bracket(raw,t):
    """Project with low and high weights. Find the crossing of the threshold."""
    lower = chain(raw,PRICES)
    upper = chain(raw,np.ones(len(PRICES)))
    if (lower>upper+1.e-10).any():
        raise ArithmeticError("Ordered weights produced reversed bounds")
    return np.clip(t,lower,upper)


def views(a,raw,r,t,alert=True):
    b = repairs(t)[0].predict(raw)
    w = np.stack((np.ones(len(PRICES)),PRICES))
    return {"landmark":(a,b),"sort":(a,np.sort(raw,axis=1)),
            "split":(a,band_projection(raw,[t],w)),"bracket":(a,bracket(raw,t)),
            "two":clip(a,b,r,t,"two",alert),"up":clip(a,b,r,t,"up",alert)}


def independent(model,f,x):
    anchor = f.quantile(.5)
    result = anchor[:,None]+np.column_stack([m.predict(x) for m in model.models])
    return result.clip(f.lower,f.lower+f.width*f.k)


@dataclass
class Experts:
    menu: object
    probe: object

    def predict(self,f,x,t):
        if t!=self.menu.t:
            raise ValueError("Tail cutoff changed")
        h,_ = self.probe.predict(f,{"P15":x})
        return grid(h,t),independent(self.menu,f,x)


def learn_experts(f,r,t,x,y,w,group,alert=True):
    """Entire sequences are excluded from the inner fits that produce the votes."""
    fold = block_split(group)
    if fold.shape!=(f.n,) or len(x)!=f.n:
        raise ValueError("Check inner group and input lengths")
    r,y,w = map(f.vector,(r,y,w))
    probe = np.empty_like(f.p)
    raw = np.empty((f.n,len(PRICES)))
    def subset(i):
        return UniformBins(f.p[i],f.lower,f.width)
    for k in range(3):
        mask = fold==k
        g,h = subset(~mask),subset(mask)
        q = fit(g,r[~mask],t,{"P15":x[~mask]},y[~mask],w[~mask],"P15",alert)
        probe[mask] = q.predict(h,{"P15":x[mask]})[0].p
        models = train(g,x[~mask],t,y[~mask],w[~mask])
        raw[mask] = independent(models,h,x[mask])
    model = Experts(train(f,x,t,y,w),fit(f,r,t,{"P15":x},y,w,"P15",alert))
    h = UniformBins(probe,f.lower,f.width)
    return model,grid(h,t),raw,UniformBins(.5*(f.p+h.p),f.lower,f.width)


@dataclass
class Paths:
    decisions: dict

    def predict(self,a,raw,r,t,alert=True):
        out = {}
        pairs = views(a,raw,r,t,alert)
        for name,(key,rule) in self.decisions.items():
            value = evaluate(rule,*pairs[key],r,t)
            if key in ("up","two"):
                left = r if key=="up" else floor(r,t,alert)
                right = ceiling(r,t,alert)
                if (value<left-1.e-10).any() or (value>right+1.e-10).any():
                    raise ArithmeticError("Forecast crossed protected bound")
                value = value.clip(left,right)
            out[name] = value
        return out


def learn(a,raw,r,t,w,y,law,alert=True):
    decisions,logs = {},[]
    pairs = views(a,raw,r,t,alert)
    for key in [*pairs,"observed"]:
        source = "landmark" if key=="observed" else key
        name = "P23" if key=="landmark" else "P23_"+key
        cost = evidence(*pairs[source],r,t,w,y,law,1. if key=="observed" else .5)
        hull = cost.envelope()
        left,right,base = cost.candidates()
        choices = select(left+right,base)
        def add(label,rule):
            decisions[label] = source,rule
            logs.append(dict(method=label,gain=float(rule.gain/SCALE),
                     high_gain=float(rule.high_gain/SCALE),rate=float(rule.rate),vertices=len(hull)))
        major = select(hull,base)
        if major.product<choices.product:
            raise ArithmeticError("Dominated by the input list")
        add(name,major)
        if key in ("up","two","landmark"):
            add(name+"_mean",emphasis(hull,base))
            add(name+"_lists",choices)
            add(name+"_independent",select(right,base))
            add(name+"_probe",select(left,base))
    return Paths(decisions),logs
