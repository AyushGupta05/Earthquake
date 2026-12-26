"""Maximize deterministic gains against unknown monotone reporting policies (P71)."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.stop_policy import Family


def normalise(a):
    x = np.maximum(0.,np.asarray(a,float))
    if x.ndim!=1 or not x.size or not np.isfinite(x.sum()):
        raise ArithmeticError("Invalid simplex coefficients")
    return x/x.sum() if x.sum()>0. else np.full(len(x),1./len(x))


def value(a,h):
    return float(np.cbrt(max(0.,a))**2*np.cbrt(max(0.,h)))


def slope(a,h):
    # z <= 2r/3 * a + 1/(3r^2) * h. Any positive r is a valid price.
    return float(np.clip(np.cbrt(max(1.e-12,h)/max(1.e-12,a)),1.e-3,1.e3))


def prices(r):
    r = np.asarray(r,float)
    return np.column_stack([(2./3.)*r,(1./3.)/(r*r)])


@dataclass
class Bound:
    weights: np.ndarray
    gains: np.ndarray
    upper: float
    scale: np.ndarray
    dual: tuple
    prices: np.ndarray

    def verify(self,planes):
        """Construct an upper bound for all mixtures, independent of LP accuracy."""
        p = np.einsum("i,ij->j",self.scale,prices(self.prices))
        mixture = [np.einsum("i,ij->j",u,d) for u,d in zip(self.dual,planes)]
        return float(np.max(p[0]*mixture[0]+p[1]*mixture[1]))


def master(planes,rates):
    """Nonnegative LP for expert weights, two savings and a geometric mean."""
    a,h = (np.asarray(p,float) for p in planes)
    rates = np.asarray(rates,float)
    if (a.ndim!=2 or h.ndim!=2 or a.shape[1]!=h.shape[1] or min(*a.shape,*h.shape)<1
            or rates.ndim!=1 or not len(rates) or (rates<=0.).any()):
        raise ValueError("Need two lists of upper planes and positive prices")
    n,m,q,d = len(a),len(h),len(rates),a.shape[1]
    rows = np.zeros((n+m+q,d+3))
    rows[:n,:d] = -a
    rows[n:n+m,:d] = -h
    rows[:n,d] = 1.
    rows[n:n+m,d+1] = 1.
    rows[n+m:,d:d+2] = -prices(rates)
    rows[n+m:,d+2] = 1.
    eq = np.zeros((1,d+3))
    eq[0,:d] = 1.
    result = linprog(-np.eye(1,d+3,d+2)[0],A_ub=rows,b_ub=np.zeros(len(rows)),
                   A_eq=eq,b_eq=[1.],bounds=(0,None),method="highs",options={
                   "primal_feasibility_tolerance":1.e-9,"dual_feasibility_tolerance":1.e-9})
    if not result.success:
        raise ArithmeticError(result.message)
    u = np.maximum(0.,-result.ineqlin.marginals)
    # If the optimum is on the boundary, a binding nonnegativity restriction
    # can shift the relative prices of the two endpoints. Project that ratio
    # back to a single supporting price for the geometric mean. Every positive
    # price is valid even if the returned multipliers are approximate.
    ratio = np.cbrt(max(1.e-15,u[:n].sum())/(2.*max(1.e-15,u[n:n+m].sum())))
    cert = Bound(normalise(result.x[:d]),np.maximum(0.,result.x[d:d+2]),np.inf,
                 np.ones(1),(normalise(u[:n]),normalise(u[n:n+m])),np.array([ratio]))
    cert.upper = cert.verify((a,h))
    return cert


class Game:
    """Inputs have dimensions (records, 3 deadlines, candidates). Candidate 0 is baseline."""
    def __init__(self,x,y,weights,high,scores,mode="adaptive"):
        if mode not in ("fixed","average","adaptive","prophet","linear"):
            raise ValueError("Unknown timing set")
        x,y,w = (np.asarray(a,float) for a in (x,y,weights))
        high = np.asarray(high)
        if (x.ndim!=3 or x.shape[1]!=3 or x.shape[2]<1 or len(x)<1 or y.shape!=(len(x),)
                or w.shape!=y.shape or high.shape!=y.shape or high.dtype!=bool
                or not np.isfinite(x).all() or not np.isfinite(y).all() or not (w>0.).all()
                or not np.isfinite(w.sum())):
            raise ValueError("Need finite aligned examples with positive weights")
        self.mode = mode
        self.d = x.shape[2]
        self.ok = bool(high.any())
        self.panels = []
        self.units = np.zeros(2)
        if not self.ok:
            return
        if mode in ("linear","adaptive") and (
                not scores or any(np.shape(s)!=(len(y),2) for s in scores.values())):
            raise ValueError("Supply pairs of stopping scores")
        for j,ids in enumerate((slice(None),high)):
            z,b = x[ids],y[ids,None,None]
            ref = np.abs(z[:,:,0]-b[:,:,0])
            mass = normalise(w[ids])
            base_risk = float((mass*ref.mean(1)).sum())
            # A perfect baseline permits no positive joint improvement.
            # Leave its gain in natural units, avoiding a division by zero.
            self.units[j] = unit = base_risk if base_risk>0. else 1.
            fam = ([Family(s[ids]) for s in scores.values()] if mode in ("linear","adaptive")
                   else [])
            # Deterministic savings at u are -|true residual| + |baseline residual|.
            gap = ((ref[:,:,None]-np.abs(z-b)) if mode=="linear" else z-b)
            if not np.isfinite(gap).all() or not np.isfinite(unit):
                raise ValueError("Nonfinite prediction error")
            self.panels.append((ref,gap,mass/unit,fam))

    def separate(self,u):
        """Return exact normalized gains and affine upper bounds tight at u."""
        gains,cuts = [],[]
        if (np.shape(u)!=(self.d,) or abs(np.sum(u)-1.)>1.e-9 or np.min(u)<0.
                or not np.isfinite(u).all() or not self.ok):
            raise ValueError("Need valid weights and support for both outcomes")
        for ref,gap,mass,fam in self.panels:
            residual = np.einsum("ijk,k->ij",gap,u)
            if self.mode=="linear":
                saved = residual
            else:
                saved = ref-np.abs(residual)
            cost = -saved*mass[:,None]
            if self.mode=="average":
                probs = np.full_like(cost,1./3.)
            elif self.mode=="fixed":
                probs = np.zeros_like(cost)
                probs[:,cost.sum(0).argmax()] = 1.
            else:
                probs = np.zeros_like(cost)
                if self.mode=="prophet":
                    index = cost.argmax(1)
                else:
                    worst = max((family.solve(cost) for family in fam),key=lambda x:x.regret)
                    index = worst.steps
                probs[np.arange(len(cost)),index] = 1.
            gain = -float((cost*probs).sum())
            probs *= mass[:,None]
            if self.mode=="linear":
                plane = np.einsum("ij,ijk->k",probs,gap)
            else:
                plane = float((probs*ref).sum())-np.einsum("ij,ijk->k",probs*np.sign(residual),gap)
            if not np.isfinite(plane).all() or abs(np.sum(plane*u)-gain)>1.e-7*(1.+abs(gain)):
                raise ArithmeticError("Invalid tangent")
            gains.append(gain)
            cuts.append(plane)
        return np.array(gains),cuts


@dataclass
class Solution:
    weights: np.ndarray
    gains: np.ndarray
    lower: float
    upper: float
    iterations: int
    supported: bool
    dual: Bound | None
    planes: tuple

    def summary(self):
        return dict(lower=self.lower,upper=self.upper,gap=self.upper-self.lower,
                    all_saving=self.gains[0],high_saving=self.gains[1],iterations=self.iterations,
                    supported=self.supported,active=int((self.weights>1.e-8).sum()))


def optimize(game,limit=80,abs_tol=1.e-5,rel_tol=.002):
    if limit<1 or min(abs_tol,rel_tol)<0.:
        raise ValueError("Bad stopping criterion")
    u = np.eye(1,game.d,dtype=float)[0]
    if not game.ok:
        return Solution(u,np.zeros(2),0.,np.nan,0,False,None,())
    result = Solution(u,np.zeros(2),0.,np.inf,0,True,None,())
    current = u
    planes = ([],[])
    rates = [1.]
    for step in range(1,limit+1):
        gains,cuts = game.separate(current)
        if np.min(gains)>0.:
            lower = value(*gains)
            if lower>result.lower:
                result.lower,result.weights,result.gains = lower,current,gains
            rates.append(slope(*gains))
        for dest,c in zip(planes,cuts):
            dest.append(c)
        sets = tuple(np.array(p) for p in planes)
        bound = master(sets,rates)
        if not np.isfinite(bound.upper):
            raise ArithmeticError("Nonfinite dual")
        if bound.upper<result.upper:
            result.dual,result.planes = bound,sets
            result.upper = bound.upper
        result.iterations = step
        if result.upper<result.lower-1.e-8*(1.+result.lower):
            raise ArithmeticError("Primal-dual inconsistency")
        if result.upper-result.lower<=abs_tol+rel_tol*result.lower:
            break
        current = bound.weights
        rates.append(slope(*bound.gains))
    return result
