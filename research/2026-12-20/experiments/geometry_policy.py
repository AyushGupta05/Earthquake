"""P28. Only estimates of path length enter the single-station magnitude forecaster."""
from dataclasses import dataclass

import numpy as np

from experiments.directional import COUPLED,NAMES
from experiments.geometry_fit import HEAD,auxiliary,stable
from experiments.landmark import grid,inner
from experiments.ordered_pool import choose,readout
from experiments.price_core import Market
from experiments.probe import design
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.surplus_rule import floor


FREE = ("P28","P28_plain","P28_power","P28_scalar","P28_marginal",
        "P28_shape","P28_no_volume","P28_direct")
POOL = ("P28_pool","P28_pool_old")


def matrices(f,r,t,z,st,u,estimates,pooled):
    if u.shape!=(len(r),len(NAMES)) or not np.isfinite(u).all():
        raise ValueError("Missing shape descriptors")
    x = design(f,r,t,z,st)["P15"]
    extra = auxiliary(u,z,estimates)
    def add(*v):
        return np.column_stack((x,*v))
    shape = stable(u)[:,HEAD:]
    if pooled:
        return {"P28_pool":add(u[:,:2],shape,extra["full"]),"P28_pool_old":x}
    return {"P28":add(u[:,:2],shape,extra["full"]),
            "P28_plain":x,"P28_power":add(u[:,2:HEAD]),
            "P28_scalar":add(u[:,2:HEAD],extra["scalar"]),
            "P28_marginal":add(u[:,:2],shape[:,:-len(COUPLED)],extra["marginal"]),
            "P28_shape":add(u[:,:2],shape),
            "P28_no_volume":add(u[:,0],shape),
            "P28_direct":add(u[:,:2],shape,extra["direct"])}


def protected(values,r,t,mode):
    if mode=="open":
        return values
    if mode not in ("two","up"):
        raise ValueError("Unknown bounds")
    lo = r if mode=="up" else floor(r,t)
    return values.clip(lo[:,None],ceiling(r,t)[:,None])


@dataclass
class Policy:
    probe: object
    t: float
    decisions: dict

    def apply(self,f,r,x):
        z = grid(self.probe.predict(f,{"P15":x})[0],self.t)
        out = {}
        for name,(mode,rule) in self.decisions.items():
            v = readout(protected(z,r,self.t,mode),r,rule)
            out[name] = protected(v[:,None],r,self.t,mode)[:,0]
        return out


def fit(name,f,r,t,x,y,w,group):
    if name not in FREE+POOL:
        raise ValueError("Unknown geometry method")
    probe,_,adjusted = inner(f,r,t,{"P15":x},y,w,group)
    law = UniformBins(.5*(adjusted.p+f.p),f.lower,f.width)
    m = Market(law,t,y,w)
    a = grid(adjusted,t)
    decisions = {}
    modes = ("open","up","two") if name in ("P28","P28_pool") else ("open",)
    for mode in modes:
        key = name if mode=="open" else name+"_"+mode
        cost = m.costs(np.column_stack((protected(a,r,t,mode),r)))
        decisions[key] = mode,choose(cost[:,:-1],cost[:,-1])
        if mode=="open" and name in ("P28","P28_pool"):
            decisions[key+"_mean"] = mode,choose(cost[:,:-1],cost[:,-1],True)
    return Policy(probe,t,decisions)
