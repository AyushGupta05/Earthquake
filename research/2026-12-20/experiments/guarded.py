"""Semi-infinite constraints on forecast error alongside the protected label tail."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize

from experiments.pricing import choose, guarded_cap
from experiments.stoploss import error_band, maximum, normal_weights, relative_stop

# Small linear reserve for positive moves to keep the numerical endpoint inside
# the unrelaxed constraint. This has no statistical confidence interpretation.
RESERVE = 1.e-5


@dataclass
class Solution:
    price: float
    knots: list
    multipliers: list
    scale: float
    lo: float
    hi: float
    cost: float
    high: float
    worst: float
    gap: float
    iterations: int
    fallback: bool

    def to_dict(self):
        return asdict(self)


def act(rule, price, knots=(), multipliers=(0.,), iterations=31):
    """Projected coordinatewise minimizer of the finite Lagrangian."""
    lm = np.asarray(multipliers, float)
    if (lm.shape != (1+len(knots),) or (lm < 0).any() or not np.isfinite(lm).all()
            or not np.isfinite(price) or price < 0 or not np.isfinite(knots).all()
            or (np.asarray(knots) < 0).any() or iterations < 1):
        raise ValueError("Invalid price specification")
    if not lm.any():
        return choose(rule, price)
    r = rule.r
    f = rule.F
    cap = np.minimum(rule.cap, guarded_cap(r))
    pairs = [(k, v) for k, v in zip(knots, lm[1:]) if v > 0]
    def derivative(rows, x):
        rho = rule.rho[rows]
        def u(t):
            j, frac = f._position(t)
            p = f.cdf[rows, j]+f.p[rows, j]*frac
            return np.minimum(rho*p, 1.-(1-p)/rho)
        p = u(x)
        value = (1+lm[0])*(2*p-1) + price*(2*np.maximum(p-rule.cut[rows], 0.)
                                            -rule.mass[rows]) + RESERVE*lm.sum()
        for k, mult in pairs:
            value += mult*(u(x-k)+u(x+k)-1)
        return value
    active = (cap>r) & (derivative(f.rows, r) < 0)
    indices = np.flatnonzero(active)
    out = r.copy()
    if len(indices):
        lo, hi = r[indices], cap[indices]
        at_cap = derivative(indices, hi) <= 0
        lo = np.where(at_cap, hi, lo)
        for _ in range(iterations):
            mid = .5*(lo+hi)
            below = derivative(indices, mid) < 0
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[indices] = .5*(lo+hi)
    return out


def apply(rule, solution):
    target = act(rule, solution.price, solution.knots, solution.multipliers)
    if not (0 <= solution.scale <= 1):
        raise ValueError("Invalid contraction")
    if solution.scale == 1:
        return target
    return np.minimum(rule.cap, rule.r+solution.scale*(target-rule.r))


def solve(rule, weight, price, alpha=.95, beta=.99, limit=10):
    """Exchange algorithm. Final verification uses every knot, including stationary points.

    The restricted dual gives a numerical lower bound on the constrained objective.
    If convergence fails, return a feasible contracted forecast and report the gap.
    """
    w = normal_weights(weight, len(rule.r))
    lo, hi = error_band(rule, w, alpha, beta)
    knots, lm = [], np.zeros(1)
    def at(x):
        a = act(rule, price, knots, x)
        bulk, high = (np.sum(w*z) for z in rule.costs(a))
        margin = RESERVE*np.sum(w*(a-rule.r))
        g = np.array([bulk]+[np.sum(w*relative_stop(rule, a, v)) for v in knots])+margin
        return a, bulk, high, g, bulk+price*high+g@x

    def scan(a):
        worst = maximum(rule, a, w, lo, hi)
        return worst, RESERVE*np.sum(w*(a-rule.r))

    lower_bound = -np.inf
    for count in range(limit+1):
        if count:
            step = np.array([1.]+[30.]*len(knots))
            def dual(z):
                *_, grad, obj = at(step*z)
                return -1.e6*obj, -1.e6*grad*step
            fit = minimize(dual, lm/step, method="L-BFGS-B", jac=True,
                           bounds=[(0., None)]*len(step),
                           options={"ftol": 1.e-14, "gtol": 1.e-7, "maxiter": 65, "maxls": 35})
            if not np.isfinite(fit.x).all():
                break
            lm = step*fit.x
        a, bulk, high, g, dual_val = at(lm)
        lower_bound = max(lower_bound, dual_val)
        worst, margin = scan(a)
        if (max(worst.value+margin, bulk+margin) <= 5.e-11
                and max(worst.value, bulk) <= 0.):
            return Solution(float(price), knots, lm.tolist(), 1., lo, hi, bulk, high,
                            worst.value, bulk+price*high-lower_bound, count, False)
        if count == limit:
            break
        if worst.value+margin > 0:
            if any(abs(worst.where-x) <= 1.e-9 for x in knots):
                break
            knots.append(float(worst.where))
            lm = np.r_[lm, 0.]
    # Convex constraints on the segment start at zero. The origin is feasible.
    a = act(rule, price, knots, lm)
    left, right = 0., 1.
    for _ in range(21):
        s = .5*(left+right)
        v = np.minimum(rule.cap, rule.r+s*(a-rule.r))
        worst, margin = scan(v)
        if max(worst.value, np.sum(w*rule.costs(v)[0]))+margin <= 0:
            left = s
        else:
            right = s
    v = np.minimum(rule.cap, rule.r+left*(a-rule.r))
    bulk, high = (np.sum(w*z) for z in rule.costs(v))
    return Solution(float(price), knots, lm.tolist(), left, lo, hi, bulk, high,
                    scan(v)[0].value, bulk+price*high-lower_bound, count, True)
