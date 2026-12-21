"""P69. Use three distinct likelihoods with one model each, including at calibration."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from experiments.compact import Epoch,fit_epoch
from experiments.connectivity import fit
from experiments.replay import DURATIONS,THRESHOLDS,median
from experiments.useful_vote import movement,share


FAMILIES = ("mix","mixdgr","eqdgr")
ORDERS = tuple("".join(v) for v in permutations("012"))
HOMOGENEOUS = "free"


def layout(order):
    if order==HOMOGENEOUS:
        return tuple(("mix",s) for s in range(3))
    if order not in ORDERS:
        raise ValueError("Expected an assignment of the three seeds")
    return tuple(zip(FAMILIES,map(int,order)))


def aggregate(members):
    """Rows by three networks by 101 bins. One deadline only."""
    a = np.asarray(members)
    if (a.ndim!=3 or a.shape[1:]!=(3,101) or not len(a) or not np.isfinite(a).all()
            or a.min()<0. or (a.sum(2)<=0.).any()):
        raise ValueError("Check the individual histograms")
    return a.mean(1,dtype=np.float64).astype("f4"),median(a[:,0]),median(a[:,2])


def fit_three(tag,k,order,prob,y,w,seq,event,site,station,spec,u):
    t = THRESHOLDS[tag]
    y,w,seq,event,site = [np.asarray(v) for v in (y,w,seq,event,site)]
    if (not len(y) or y.ndim!=1 or any(v.shape!=y.shape for v in (seq,event,site,w))
            or k not in range(5) or len(station)!=len(y) or not np.isfinite([y,w]).all()
            or w.min()<=0. or np.shape(prob)!=(len(y),3,3,101)):
        raise ValueError("Invalid training panel")
    layout(order)
    block,normal,expert = {},[],[]
    for j,d in enumerate(DURATIONS):
        p,r,e = aggregate(prob[:,j])
        block[str(d)],mu = fit_epoch(t,p,r,y,w,seq,event,site,station,spec[:,j],u[:,j])
        normal.append(mu)
        expert.append(e)
    good,length = movement(y,w,np.column_stack(normal),np.column_stack(expert),t)
    c = fit(event,site,y>=t,w).c
    return dict(tag=tag,fold=k,order=order,protocol=69,width=station.shape[1],
                g=float(share(good.sum(),length.sum())),c=c,seconds=block)


@dataclass
class Three:
    tag: str
    order: str
    width: int
    g: float
    c: float
    epochs: dict

    @classmethod
    def restore(cls,meta,tag,fold,order,fast=False):
        if ((meta["tag"],meta["fold"],meta["order"],meta["protocol"])!=(tag,fold,order,69)
                or not 0.<=meta["g"]<=1. or not 0.<=meta["c"]<=1.):
            raise ValueError("Three-member policy does not match this run")
        layout(order)
        epochs = {d:Epoch(THRESHOLDS[tag],meta["seconds"][str(d)],fast) for d in DURATIONS}
        return cls(tag,order,meta["width"],meta["g"],meta["c"],epochs)

    def correct(self,prob,d,station,spec,u,site):
        if d not in self.epochs or station.shape!=(len(prob),self.width):
            raise ValueError("Invalid preparation or deadline")
        p,r,_ = aggregate(prob)
        ep = self.epochs[d]
        values = ep.estimate(p,r,station,spec,u,site,self.g,True)
        offset = np.zeros(len(r)) if site is None else np.array([ep.moves.get(k,0.) for k in site])
        a,b = values["P58_anchor"],values["P58_tilt"]
        return dict(P69=values["P58"],pool=median(p),P69_anchor=a,P69_tilt=b,
                 P69_half=values["P58_half"],P69_unwarped=values["P58_unwarped"],
                 P69_graph=a+max(self.g,self.c**2)*(b-a)+self.c*offset)
