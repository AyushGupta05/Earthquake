"""Calibration via the support function of all monotone score and price tables."""
from dataclasses import dataclass

import numpy as np

from experiments.order_audit import from_calibration
from experiments.quantile_budget import Policy
from experiments.quantile_rule import Calibration,calibrated_rule,calibrated_fraction


@dataclass
class Calibrated:
    rank: Policy
    limited: Policy
    probability: tuple
    nominal: Policy
    active: bool
    amount: float
    default: float


def decisions(c,fit):
    """No evaluation labels or other evaluation cases affect these outputs."""
    def rank(rule):
        return np.minimum(c.cap,c.reference+rule.movement(c.score,c.free,c.sizes))
    nominal=rank(fit.nominal)
    if not fit.active:
        return dict(P13=c.reference,limited=c.reference,probability=c.reference,P11=nominal)
    v=calibrated_fraction(c,fit.probability)
    return dict(P13=rank(fit.rank),limited=rank(fit.limited),
                probability=np.minimum(c.cap,c.reference+c.free+np.sum(c.sizes*v,axis=1)),P11=nominal)


def subset(c,rows):
    return Calibration(c.score[rows],c.free[rows],c.sizes[rows],c.prices,c.credit[rows],
                       c.cap[rows],c.reference[rows],c.rho)


def fit_rule(c,y,w):
    w=np.asarray(w,dtype=float)
    env=from_calibration(c,y,w)
    normalized=w/w.sum()
    g=float(np.sum(normalized*c.credit))
    active=env.base<0.
    nominal,_,default=c.solve(w,.25)
    target=.75*env.base if active else 0.
    fraction=0.
    if active:
        bound=env.boundary(loss=target)
        if g>0.:
            fraction=float(np.clip(bound.lower/g,0.,1.))
    if fraction==.25:
        rank=nominal
    else:
        rank,_,_=c.solve(w,fraction)
    limiting=nominal if fraction>=.25 else rank
    amount=g*fraction
    data=Calibrated(rank,limiting,calibrated_rule(c,w,fraction),nominal,active,amount,default)
    surface=env.boundary(budget=amount)
    alt=env.boundary(budget=default)
    if active and surface.upper>target+1.e-8:
        raise ArithmeticError("Worst empirical cost exceeds target")
    info=dict(n=len(y),active=active,nominal_saving=g,free_loss=env.base,target=target,
              allowed=amount,default=default,spend=fraction,total_paid_capacity=env.maximum,
              training_worst=surface.upper if active else 0.,training_at_default=alt.upper,
              hull_width=bound.upper-bound.lower if active else 0.,
              slope=surface.slope,intercept=surface.intercept)
    for name,a in decisions(c,data).items():
        # Explicit reduction avoids platform BLAS floating-status flags for
        # this small weighted sum. Reject any nonfinite measurement.
        measured=float(np.sum(normalized*(abs(y-a)-abs(y-c.reference))))
        if not np.isfinite(measured):
            raise ArithmeticError("Nonfinite calibration loss")
        info["fit_"+name]=measured
        if name!="P11" and measured>target+1.e-8:
            raise ArithmeticError("Calibration rule violates its certified loss limit")
    return data,info


def verify(c,y,rule,out):
    """Diagnostic after prediction. Quantify actual expense and generalization gaps."""
    env=from_calibration(c,y,np.ones_like(y))
    info=dict(test_n=len(y),test_credit=c.credit.mean(),test_free=env.base)
    for key in ("P13","P11"):
        a=out[key]
        x=abs(y-a)-abs(y-c.reference)
        active=rule.active or key=="P11"
        nominal=rule.default if key=="P11" else rule.amount
        if active:
            charge=float((c.expense(a-c.reference)+c.credit).mean())
            peak=env.boundary(budget=max(0.,charge))
            limit=env.boundary(budget=nominal)
            if x.mean()>peak.upper+1.e-8:
                raise ArithmeticError("Held-out rule exceeds empirical supremum")
            worst=peak.upper
            at_fit=limit.upper
        else:
            charge=worst=at_fit=0.
        info.update({key+"_paid":charge,key+"_all":x.mean(),key+"_worst":worst,
                     key+"_worst_fixed":at_fit,key+"_exceeds":bool(charge>nominal+1.e-10)})
    return info
