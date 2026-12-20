"""Allow small downward changes in exchange for more mean-error headroom.

Four quantities are kept separate: expected absolute-loss change, high-label
benefits, high-label harm *amount*, and the fraction of high labels harmed.
Only the first three enter the model-based procedure.
"""
import numpy as np

from experiments.anchored import Anchored
from experiments.pricing import guarded_cap
from experiments.projection import UniformBins


def upper(p, rho):
    return np.minimum(rho*p, 1.-(1.-p)/rho)


class Signed:
    """Least-favourable bidirectional MAE with a larger price on high-label harm.

    sign is nominal Pr(Y<=r). sign_rho controls uncertainty about this event.
    rho controls the conditional density ratios on either side of r separately.
    At cost multiplier k, a unit of harm counts 1/epsilon times a unit of gain.
    epsilon=0 restricts to the pointwise protected rule.
    """
    def __init__(self, center, r, t, sign, rho, sign_rho=1., epsilon=.05,
                 down_limit=.25):
        if not (0 <= epsilon <= 1 and sign_rho >= 1 and rho >= 1 and down_limit >= 0
                and np.isfinite([epsilon, sign_rho, rho, down_limit, t]).all() and t >= 3.95):
            raise ValueError("Bad ambiguity, threshold or damage settings")
        self.epsilon = epsilon
        self.r = center.vector(r)
        self.t = t
        c = center.vector(sign)
        if ((c <= 0) | (c >= 1)).any():
            raise ValueError("Degenerate sign probability")
        self.up = Anchored(center, self.r, t, upper(c, sign_rho), rho)
        self.cap = np.minimum(self.up.cap, guarded_cap(self.r))
        # Downward moves are represented as upward moves on the reflected law.
        # The reflected tail defined inside Anchored is never used.
        reflect = UniformBins(center.p[:, ::-1],
                              -center.lower-center.k*center.width, center.width)
        self.down = Anchored(reflect, -self.r, -center.lower+down_limit+1,
                             upper(1-c, sign_rho), rho)
        limit = np.where(self.r >= 3.95, .5*(self.r+3.95), center.lower)
        live = self.up.live & self.down.live & (epsilon > 0)
        self.floor = np.where(live, np.maximum(self.r-down_limit, limit), self.r)
        if np.any(self.floor > self.r):
            raise ValueError("Reference below histogram support")
        # For any downward move, all labels >= t incur the whole movement.
        # Bound their mass by distorting the conditional upper side to the right.
        p = ((1-center.prob(t))/self.up.denom).clip(0, 1)
        self.high_mass = self.down.c * upper(p, rho)
        self.penalty_mass = self.high_mass/(epsilon or 1.)

    def action(self, k):
        k = self.up.F.vector(k)
        high = self.up.action(k).clip(self.r, self.cap)
        if self.epsilon == 0:
            return high
        # Minimize C^- + k * upper(P(Y>=t)) * movement / epsilon in reflection.
        # The derivative is 2*U_reflected(-r+d)-1 + k*penalty_mass.
        level = .5*(1.-k*self.penalty_mass)
        side = self.down
        h = ((level-side.c)/(1-side.c)).clip(0.,1.)
        v = np.maximum(h/side.rho, 1.-side.rho*(1.-h)).clip(0.,1.)
        point = -side.F.quantile((side.base+side.q*v).clip(0.,1.))
        low = np.where(level<=side.c, self.r, point).clip(self.floor, self.r)
        if np.any((high>self.r)&(low<self.r)):
            raise ArithmeticError("Contradictory optimal directions")
        return np.where(high>self.r, high, low)

    def signed_costs(self, a):
        """Absolute loss, nonpositive high-label excess, nonnegative high-label damage."""
        a = self.up.F.vector(a)
        if ((a<self.floor) | (a>self.cap)).any():
            raise ValueError("Infeasible move")
        c, benefit = self.up.costs(np.maximum(a, self.r))
        movement = np.maximum(self.r-a, 0.)
        c += 2*self.down.area(np.maximum(-a,-self.r))-movement
        return c, benefit, self.high_mass*movement

    def costs(self, a):
        c, gain, harm = self.signed_costs(a)
        return c, gain + harm/(self.epsilon or 1.)


def constrained_price(rule, weights, spend, cap=256., iterations=23):
    """First match the high-label improvement of the upward-only MAE minimizer.

    Find its least expensive replacement in the signed family, then spend a fixed
    fraction of that improvement on stronger high-label benefits. All costs refer
    to the model and the supplied input panel. No guarantee about observed labels.
    """
    w = np.asarray(weights, float)
    if (not 0 <= spend <= 1 or w.shape != rule.r.shape or not np.isfinite(w).all()
            or (w <= 0).any() or not np.isfinite(cap) or cap <= 0 or iterations < 1):
        raise ValueError("Invalid weights or parameters")
    w = w/w.sum()
    def costs(k):
        c, h = rule.costs(rule.action(k))
        return np.sum(w*c), np.sum(w*h)
    up = np.maximum(rule.action(0.), rule.r)
    goal = np.sum(w*rule.costs(up)[1])
    lo, hi = 0., min(cap,1.)
    if costs(lo)[1] <= goal:
        start = 0.
    else:
        while hi < cap and costs(hi)[1] > goal:
            hi = min(cap, 2.*hi)
        if costs(hi)[1] > goal:
            # Use the feasible one-sided problem when a finite price cannot
            # enforce the target (e.g. an arbitrarily small probability mass).
            return None
        for _ in range(iterations):
            mid = .5*(lo+hi)
            if costs(mid)[1] > goal:
                lo = mid
            else:
                hi = mid
        start = hi
    minimum, high = costs(start)
    if minimum > 0 or high > goal:
        return None
    budget = (1.-spend)*minimum
    lo, hi = start, min(cap, max(1.,2.*start))
    if minimum >= -1.e-12 or spend == 0:
        return start, minimum, minimum
    while hi < cap and costs(hi)[0] <= budget:
        hi = min(cap,2.*hi)
    if costs(hi)[0] <= budget:
        lo = hi
    else:
        for _ in range(iterations):
            mid = .5*(lo+hi)
            if costs(mid)[0] <= budget:
                lo = mid
            else:
                hi = mid
    c, h = costs(lo)
    if h > goal+1.e-10 or c > budget+1.e-10:
        raise ValueError("Failed double price constraints")
    return lo, minimum, c
