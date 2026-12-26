"""A two-sided, threshold-preserving upgrade of a protected quantile policy."""
from dataclasses import dataclass

import numpy as np

from experiments.confirm import RHO
from experiments.quantile_rule import calibration, _quantiles
from experiments.signed_surplus import fit


def kink(v, kappa):
    return np.where(v<0., kappa*v, v)


def floor(r,t,alert=True,limit=.25):
    """No decrease in the upper rounding band. Leave room above lower alert boundaries."""
    if not np.isfinite(limit) or limit<0.:
        raise ValueError("Nonnegative downward limit required")
    if alert:
        gap = np.where(r>=3.95, np.minimum(limit,.5*(r-3.95)), limit)
        return np.where(r>=t-.05, r, r-gap)
    return np.where(r>=t, r, r-limit)


@dataclass
class Bands:
    reference: np.ndarray
    template: np.ndarray
    minimum: np.ndarray
    upper: np.ndarray
    credit: np.ndarray
    score: np.ndarray
    prices: np.ndarray
    lengths: np.ndarray
    prior: np.ndarray

    def cost(self, a):
        a = np.asarray(a,dtype=float)
        if (a.shape!=self.reference.shape or not np.isfinite(a).all()
                or (a<self.minimum-1.e-9).any() or (a>self.upper+1.e-9).any()):
            raise ValueError("Action outside feasible price range")
        before = np.cumsum(self.lengths,axis=1)-self.lengths
        amounts = np.clip((a-self.minimum)[:,None]-before, 0., self.lengths)
        return -self.credit+np.sum(amounts*self.prices,axis=1)

    def pieces(self, kappa, upward=False):
        """Split each band at the template and optionally at the reference."""
        if not np.isfinite(kappa) or kappa<1.:
            raise ValueError("Use a finite distortion of at least one")
        p = self.prices
        costs = np.unique(np.r_[p/kappa,p])
        if costs.min()<=0.:
            raise ValueError("Unrepresentable distortion")
        committed = self.prior if upward else 0.
        base = np.maximum(self.minimum,self.reference) if upward else self.minimum
        span = np.cumsum(self.lengths,axis=1)-self.lengths
        below = np.clip((self.template-self.minimum)[:,None]-span,0.,self.lengths)
        below_free = np.maximum(below-committed,0.)
        required = np.sum(below_free*p,axis=1)
        sizes = np.zeros((len(base),len(costs)))
        sizes[:,np.searchsorted(costs,p/kappa)] += below_free*kappa
        sizes[:,np.searchsorted(costs,p)] += self.lengths-below
        start = kink(base-self.template,kappa)
        return Offers(self.score,kappa,start,sizes,costs,required,base,self.upper,self.template)


@dataclass
class Offers:
    score: np.ndarray
    kappa: float
    start: np.ndarray
    sizes: np.ndarray
    prices: np.ndarray
    required: np.ndarray
    lower: np.ndarray
    cap: np.ndarray
    template: np.ndarray

    def solve(self, w, floor_only=False):
        plan, evidence = fit(self.score, self.start, self.sizes, self.prices, w,
                             float(np.average(self.required,weights=w)), floor_only)
        return plan, evidence

    def issue(self, rule):
        v = self.start+np.sum(rule.fraction(self.score)*self.sizes,axis=1)
        a = self.template+np.where(v<0., v/self.kappa,v)
        if (not np.isfinite(a).all() or (a<self.lower-1.e-9).any() or (a>self.cap+1.e-9).any()):
            raise ArithmeticError("Invalid signed forecast")
        return np.clip(a,self.lower,self.cap)


def bands(f, r, t, teacher, rho=RHO, n=24, alert=True, limit=.25):
    """A common ordered price grid for increases and decreases.

    On the left we need a lower bound on the derivative integrated BACK
    to the reference. Use the preceding price, including zero on the
    final interval adjoining the minimizer. On the right use the next price.
    """
    c = calibration(f,r,t,alert=alert,rho=rho,n=n)
    r = c.reference
    offer = teacher.movement(c.score,c.free,c.sizes)
    a = np.clip(r+offer,r+c.free,c.cap)
    low = floor(r,t,alert,limit)
    u = .5*(1.+c.prices[:-1])
    lev = np.minimum(rho*u,1.-(1.-u)/rho)
    knots = _quantiles(f,lev).clip(low[:,None],r[:,None])
    # The survival band at p=1 is automatic. There are n prices and
    # the left side has no piece charged at the largest price.
    back = np.diff(np.column_stack((knots,r,r)),axis=1)
    if (back< -1.e-9).any():
        raise ArithmeticError("Inconsistent reflected quantiles")
    back = np.maximum(0.,back)
    down = back.sum(1)
    if ((c.free>1.e-9)&(down>1.e-9)).any():
        raise ArithmeticError("Conflicting negative-cost movements")
    best = np.clip(r+c.free-down,low,c.cap)
    credit = c.credit+np.sum(c.prices*back,axis=1)
    return Bands(r,a,best,c.cap,credit,c.score,c.prices,c.sizes+back,back)
