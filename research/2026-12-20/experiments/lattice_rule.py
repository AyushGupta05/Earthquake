"""P20. Apply the exact empirical loss frontier to two forecast families."""
import numpy as np

from experiments.frontier import wmed
from experiments.lattice import SCALE, layers, frontier, first_list, second_list, lower, select
from experiments.quantile_rule import ceiling
from experiments.surplus_rule import floor

RATIOS = np.array([.25,.5,.75,1.,1.25,1.5,2.,3.,4.,6.,8.,12.,16.,32.,64.,128.,256.,512.,1024.])
OFFSETS = np.array([-.5,-.25,-.125,-.0625,0.,.0625,.125,.25,.5,1.,2.])
REFERENCE = int(np.flatnonzero(OFFSETS==0.)[0])
VARIANTS = {"P20":("open",.5),"P20_observed":("open",1.),
            "P20_model":("open",0.),"P20_up":("up",.5),"P20_two":("two",.5),
            "P20_plain":("plain",.5)}


def ingredients(f,h,r,t,alert=True):
    r = f.vector(r)
    if h.n!=f.n or not np.isfinite(t):
        raise ValueError("Misaligned inputs")
    def median_grid(v):
        a = wmed(v,t,RATIOS)
        if (np.diff(a,axis=1)<-1.e-8).any():
            raise ArithmeticError("Weighted-absolute-loss curve reversed")
        return np.maximum.accumulate(a,axis=1)
    def location(v):
        scale = v.quantile(.9)-v.quantile(.1)
        u = (r[:,None]+OFFSETS*scale[:,None])
        u = np.clip(u,f.lower,f.lower+f.width*f.k)
        # Allow for the original float32 median at an edge.
        if (abs(u[:,REFERENCE]-r)>1.e-6).any():
            raise ValueError("Reference beyond model support")
        u[:,:REFERENCE] = np.minimum(u[:,:REFERENCE],r[:,None])
        u[:,REFERENCE:] = np.maximum(u[:,REFERENCE:],r[:,None])
        u[:,REFERENCE] = r
        return u
    def clip(pair,bottom):
        top = ceiling(r,t,alert)
        if (top<r).any() or (r<bottom).any():
            raise ValueError("Reference outside allowed interval")
        return tuple(x.clip(bottom[:,None],top[:,None]) for x in pair)
    a = median_grid(f)
    b = location(h)
    return {"open":(a,b),"up":clip((a,b),r),"two":clip((a,b),floor(r,t,alert)),
            "plain":(a,location(f)),"probe":(median_grid(h),b)}


def calibrate(f,h,r,t,y,w,alert=True):
    pairs = ingredients(f,h,r,t,alert)
    decisions, logs = {}, []
    for name,(view,obs) in VARIANTS.items():
        q = f if view=="plain" else h
        cost = layers(*pairs[view],t,w,y,q,obs)
        base = second_list(cost)[-1-REFERENCE]
        vertices = frontier(cost)
        scores = first_list(cost)+second_list(cost)
        if (base not in scores and base.pair not in [p.pair for p in scores]):
            raise ArithmeticError("Reference must be in the aggregation class")
        def add(key,choices,fixed=False,mode=view,ref=base):
            policy = select(choices,ref,fixed)
            decisions[key] = mode,policy
            logs.append(dict(method=key,vertices=len(choices),fraction=float(policy.rate),
                        predicted_gain=float(policy.gain/SCALE),
                        predicted_high_mass=float(policy.high_gain/SCALE),
                        product=float(policy.product/SCALE**2),
                        endpoints_equal=policy.first.pair==policy.second.pair))
            return policy
        winner = add(name,vertices)
        if name in ("P20","P20_up","P20_two"):
            restricted = add(name+"_lists",scores)
            first = add(name+"_pooled",first_list(cost))
            if winner.product<max(restricted.product,first.product):
                raise ArithmeticError("Closure excluded a feasible forecast")
        if name=="P20":
            add("P20_vertex",vertices,True)
            # Evaluate the weighted medians of the adjusted law as a separate control.
            corrected = layers(*pairs["probe"],t,w,y,h,obs)
            add("P20_readout",first_list(corrected),mode="probe",
                ref=second_list(corrected)[-1-REFERENCE])
            for ratio in (1,2,4,8,16,32,64,256):
                p = min(vertices,key=lambda v:(v.mean+(ratio-1)*v.high,v.high))
                # A weighted objective may legitimately sacrifice one of the two risks.
                decisions[f"P20_fixed{ratio}"] = view,p.rule
            for low,high in zip(vertices,vertices[1:]):
                if (low.rule.boundary<high.rule.boundary).any():
                    raise ArithmeticError("Non-nested policies")
            if len(lower(vertices))!=len(vertices):
                raise ArithmeticError("Redundant vertex")
    return decisions,logs


def issue(f,h,r,t,decisions,alert=True):
    pairs = ingredients(f,h,r,t,alert)
    r = f.vector(r)
    out = {}
    for name,(mode,decision) in decisions.items():
        v = decision.issue(*pairs[mode],t)
        if not np.isfinite(v).all():
            raise ArithmeticError("Non-finite decision")
        if mode in ("two","up"):
            lo = r if mode=="up" else floor(r,t,alert)
            top = ceiling(r,t,alert)
            if (v<lo-1.e-10).any() or (v>top+1.e-10).any():
                raise ArithmeticError("Clipping restriction violated")
            v = v.clip(lo,top)
        out[name] = v
    return out
