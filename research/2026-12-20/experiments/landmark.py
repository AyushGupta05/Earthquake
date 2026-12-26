"""P21. Cross-fitted probe, ordered raw and calibrated medians, and reference vote."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np

from experiments.frontier import wmed
from experiments.lattice import SCALE, Choice, select, lower
from experiments.lattice_rule import RATIOS
from experiments.landmark_cut import evidence
from experiments.order_repair import Menu,chain
from experiments.probe import fit
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.surplus_rule import floor


PRICES = np.array([1,2,4,8,16,32])
VIEWS = {"P21":("open","honest",.5),"P21_observed":("open","honest",1.),
         "P21_model":("open","honest",0.),"P21_in":("open","training",.5),
         "P21_up":("up","honest",.5),"P21_two":("two","honest",.5)}


def block_split(groups,seed=8258):
    groups = np.asarray(groups)
    if groups.ndim!=1 or not np.isfinite(groups).all():
        raise ValueError("Missing inner group identifiers")
    labels,inv = np.unique(groups,return_inverse=True)
    if len(labels)<3:
        raise ValueError("At least three independent groups required")
    return (np.random.default_rng(seed).permutation(len(labels))%3)[inv]


def inner(f,r,t,x,y,w,group,alert=True):
    fold = block_split(group)
    if len(fold)!=f.n:
        raise ValueError("Unaligned inner groups")
    total = fit(f,r,t,x,y,w,"P15",alert)
    trained,_ = total.predict(f,x)
    mass = np.empty_like(f.p)
    def batch(mask):
        return UniformBins(f.p[mask],f.lower,f.width),{"P15":x["P15"][mask]}
    for k in range(3):
        test = fold==k
        train = ~test
        s,z = batch(train)
        part = fit(s,r[train],t,z,y[train],w[train],"P15",alert)
        h,_ = part.predict(*batch(test))
        mass[test] = h.p
    return total,trained,UniformBins(mass,f.lower,f.width)


def grid(f,t):
    v = wmed(f,t,RATIOS)
    if (np.diff(v,axis=1)<-1.e-8).any():
        raise ArithmeticError("Nonmonotone weighted medians")
    return np.maximum.accumulate(v,axis=1)


def clip(a,b,r,t,label,alert=True):
    if label=="open":
        return a,b
    if label not in ("two","up"):
        raise ValueError("Invalid clipping mode")
    left = r if label=="up" else floor(r,t,alert)
    right = ceiling(r,t,alert)
    return tuple(x.clip(left[:,None],right[:,None]) for x in (a,b))


def emphasis(hull,base):
    """As in select, but give the gain in ordinary MAE a second power."""
    pts = lower([*hull,base])
    result = select(pts,base,deterministic=True)
    def consider(left,right,s):
        nonlocal result
        a = base.mean-left.mean-s*(right.mean-left.mean)
        b = base.high-left.high-s*(right.high-left.high)
        if a<0 or b<0:
            return
        if (a*a*b,b,a)>(result.gain*result.product,result.high_gain,result.gain):
            result = Choice(left,right,s,a,b)
    for x in pts:
        consider(x,x,Fraction(0))
    for x,y in zip(pts,pts[1:]):
        u,v = y.mean-x.mean,x.high-y.high
        a,b = base.mean-x.mean,base.high-x.high
        s = Fraction(a*v-2*b*u,3*u*v)
        if 0<s<1:
            consider(x,y,s)
    return result


def evaluate(choice,a,b,r,t):
    low = choice.first.rule.predict(a,b,r,t)
    if not choice.rate:
        return low
    high = choice.second.rule.predict(a,b,r,t)
    return low+float(choice.rate)*(high-low)


@dataclass
class Policy:
    decisions: dict
    free: list
    ordered: list

    def predict(self,f,h,r,t,alert=True,menus=False):
        a,b = grid(f,t),grid(h,t)
        views = {k:clip(a,b,r,t,k,alert) for k in ("open","up","two")}
        choices = {}
        for name,(key,z) in self.decisions.items():
            v = evaluate(z,*views[key],r,t)
            if key!="open":
                left = r if key=="up" else floor(r,t,alert)
                right = ceiling(r,t,alert)
                if (v<left-1.e-10).any() or (v>right+1.e-10).any():
                    raise ArithmeticError("Outside protected bounds")
                v = v.clip(left,right)
            choices[name] = v
        if not menus:
            return choices
        def apply(rules):
            return np.column_stack([v.predict(a,b,r,t) for v in rules])
        ordered = apply(self.ordered)
        if (np.diff(ordered,axis=1)<-1.e-11).any():
            raise ArithmeticError("Ordering failure")
        return choices,apply(self.free),ordered


def learn(f,r,t,x,y,w,group,alert=True):
    total,trained,honest = inner(f,r,t,x,y,w,group,alert)
    a = grid(f,t)
    h = {"honest":honest,"training":trained}
    voters = {key:grid(v,t) for key,v in h.items()}
    laws = {key:UniformBins(.5*(v.p+f.p),f.lower,f.width) for key,v in h.items()}
    decisions,logs,free,ordered = {},[],[],[]
    for name,(limits,source,observed) in VIEWS.items():
        first,second = clip(a,voters[source],r,t,limits,alert)
        cost = evidence(first,second,r,t,w,y,laws[source],observed)
        hull = cost.envelope()
        l1,l2,base = cost.candidates()
        def select_one(key,proposals,weight=False):
            opt = (emphasis if weight else select)(proposals,base)
            decisions[key] = (limits,opt)
            logs.append(dict(method=key,vertices=len(proposals),fraction=float(opt.rate),
                 gain=float(opt.gain/SCALE),tail_mass=float(opt.high_gain/SCALE),
                 product=float(opt.product/SCALE**2)))
            return opt
        major = select_one(name,hull)
        if name in ("P21","P21_up","P21_two"):
            ordinary = select_one(name+"_lists",l1+l2)
            first_opt = select_one(name+"_raw",l1)
            second_opt = select_one(name+"_probe",l2)
            if major.product<max(ordinary.product,first_opt.product,second_opt.product):
                raise ArithmeticError("Worse product than restricted list")
            select_one(name+"_mean",hull,True)
        if name=="P21":
            for ratio in PRICES:
                def objective(p):
                    return p.mean+(int(ratio)-1)*p.high,p.high
                smaller = min([base,*l1,*l2],key=objective)
                v = min(hull,key=objective)
                if objective(v)>objective(smaller):
                    raise ArithmeticError("Dominated objective")
                free.append(smaller.rule)
                ordered.append(v.rule)
    return total,Policy(decisions,free,ordered),logs


@lru_cache
def repairs(t):
    weights = np.stack((np.ones(len(PRICES)),PRICES))
    return (Menu.pieces([t],weights).compile(),
            Menu.pieces([],np.ones((1,len(PRICES)))).compile())


def audit_menu(free,ordered,y,t):
    table,pava = repairs(t)
    revised = table.predict(free)
    if table.factor!=1.:
        raise ArithmeticError("Missing unit-factor certificate")
    vals = {"independent":free,"landmark":revised,
            "sort":np.sort(free,axis=1),"isotonic":chain(free,np.ones(len(PRICES))),
            "layer_isotonic":pava.predict(free),"closure":ordered}
    weights = np.where(y[:,None]>=t,PRICES,1.)
    raw = np.sum(np.abs(free-y[:,None])*weights,axis=1)
    for label,v in vals.items():
        totals = np.sum(np.abs(v-y[:,None])*weights,axis=1)
        delta = totals-raw
        crossings = (np.diff(v,axis=1)<-1.e-10).any(axis=1)
        if label=="landmark" and ((delta>1.e-9).any() or crossings.any()):
            raise ArithmeticError("Pointwise order guarantee failed")
        yield dict(policy=label,n=len(y),crossings=crossings.sum(),
             worse=(delta>1.e-9).sum(),better=(delta< -1.e-9).sum(),
             old=raw.sum(),score=totals.sum(),peak=delta.max())
