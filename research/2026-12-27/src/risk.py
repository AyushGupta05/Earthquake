"""Optimal two-constraint value for the specified continuous regression law."""

import math
from dataclasses import dataclass

import numpy as np

WIDTH = 0.1
TAIL = 0.01
GAIN = 0.05
GAP = 1 - 2 * WIDTH


def median(q):
    """Median given high-category probability q. Choose the low end at a tie."""
    return np.where(q <= 0.5, WIDTH / (2 * np.maximum(1 - q, 0.5)),
                    1 - WIDTH / (2 * np.maximum(q, 0.5)))


def losses(f):
    """Exact conditional MAEs given each of the two uniform components."""
    low = f - WIDTH / 2 + np.maximum(WIDTH - f, 0)**2 / WIDTH
    high = 1 - WIDTH / 2 - f + np.maximum(f - 1 + WIDTH, 0)**2 / WIDTH
    return low, high


def differences(f, ref):
    # Subtract before weighting. The reference is always in the low component.
    low = (f - ref) + (np.maximum(WIDTH - f, 0)**2 - (WIDTH - ref)**2) / WIDTH
    high = ref - f + np.maximum(f - 1 + WIDTH, 0)**2 / WIDTH
    return low, high


def tilted(q, k, h):
    """Bayes action for k times all errors plus h times unnormalized high errors."""
    return median((k + h) * q / (k + h * q))


@dataclass(frozen=True)
class Problem:
    D: float
    a: float
    eps: float

    @property
    def inside(self):
        return (1 - self.a * self.eps) / 2

    @property
    def outside(self):
        return (TAIL - self.D * self.inside) / (1 - self.D)

    def baselines(self):
        overall, tail = 0.0, 0.0
        for mass, q in [(self.D, self.inside), (1 - self.D, self.outside)]:
            if not 0 < q <= 0.5:
                raise ValueError("baseline must belong to low component")
            l0, l1 = losses(median(q))
            overall += mass * ((1 - q) * l0 + q * l1)
            tail += mass * q / TAIL * l1
        return float(overall), float(tail)

    def requested_mass(self):
        limit_tail = Problem(self.D, self.a, 0.0).baselines()[1]
        return 2 * TAIL * GAIN * limit_tail / (self.D * GAP)


class Frontier:
    """Lift the law of the absolute posterior mean to a two-risk frontier."""

    def __init__(self, problem, abs_means, mass):
        if (not np.all((0 <= abs_means) & (abs_means <= 1)) or
                not np.all(mass >= 0) or abs(mass.sum() - 1) > 1e-12):
            raise ValueError("invalid probability distribution on [0,1]")
        self.p = problem
        self.tail0 = self.p.baselines()[1]
        self.refs = median(self.p.inside), median(self.p.outside)
        self.q = self.p.inside + (self.p.eps / 2) * np.concatenate((abs_means, -abs_means))
        self.weights = np.tile(mass / 2, 2)
        if self.p.eps <= 0 or not np.all((0 < self.q) & (self.q < 1)):
            raise ValueError("finite law requires positive rates")

    def risks(self, t):
        """Normalized overall excess and absolute tail violation at a dual optimum."""
        D, eps, r = self.p.D, self.p.eps, self.p.outside
        k, h = (1 - t) / (D * eps), t / TAIL
        a0, a1 = differences(tilted(self.q, k, h), self.refs[0])
        b0, b1 = differences(tilted(r, k, h), self.refs[1])
        low = D * np.sum(self.weights * (1 - self.q) * a0) + (1 - D) * (1 - r) * b0
        high = D * np.sum(self.weights * self.q * a1) + (1 - D) * r * b1
        return np.array([(low + high) / (D * eps), high / TAIL + GAIN * self.tail0])

    def value(self, t):
        overall, tail = self.risks(t)
        return float((1 - t) * overall + t * tail)

    def solve(self, tol=2e-11):
        """Bracket by a dual lower bound and an achievable mixture upper bound."""
        left, right = 0.0, 1.0
        lr, rr = self.risks(left), self.risks(right)
        if lr[1] <= lr[0]:
            return lr[0], lr[0], 0.0, lr
        if rr[1] >= rr[0]:
            return rr[1], rr[1], 1.0, rr
        for _ in range(60):
            t = (left + right) / 2
            r = self.risks(t)
            if r[1] > r[0]:
                left, lr = t, r
            else:
                right, rr = t, r
            # Mix actions until their two normalized violations agree.
            dl, dr = lr[1] - lr[0], rr[1] - rr[0]
            mix = (dl * rr - dr * lr) / (dl - dr)
            hi = max(mix)
            lo = (1 - t) * r[0] + t * r[1]
            if lo > hi + 1e-10 or not np.isfinite(hi + lo):
                raise ArithmeticError("inconsistent optimization bounds")
            if hi - lo <= tol:
                return min(lo, hi), hi, t, mix
        raise ArithmeticError("duality gap did not close")


def shifted(z, delta=0.0):
    """Positive delta moves probability to 1, negative to 0. Input sorted."""
    if (len(z) < 1 or np.any(z[1:] < z[:-1]) or abs(delta) > 1):
        raise ValueError("sorted distribution and |delta| <= 1 required")
    n = len(z)
    if z[0] == z[-1] and delta == 0:
        return z[:1], np.ones(1)
    p = np.clip(np.arange(n + 1, dtype=float) / n - delta, 0, 1)
    return np.r_[0, z, 1], np.r_[p[0], np.diff(p), 1 - p[-1]]


def top(z, fraction):
    """Upper-fraction average of a symmetric sign times z, with fractional ties."""
    if not 0 < fraction <= 1:
        raise ValueError("invalid mass")
    x = np.sort(np.concatenate((-z, z)))[::-1]
    need = fraction * len(x)
    k = int(need)
    return (x[:k].sum() + (need - k) * x[min(k, len(x) - 1)]) / need


def dkw(n, panels=32, alpha=0.05):
    return math.sqrt(math.log(2 * panels / alpha) / (2 * n))


def evaluate(problem, sample, blank=False):
    """Report numerical bounds and a simultaneous DKW interval."""
    z = np.sort(np.abs(sample))
    if blank and z[-1] != 0:
        raise ValueError("blank experiment must be uninformative")
    delta = 0.0 if blank else dkw(len(z))
    low, high, t, mix = Frontier(problem, *shifted(z)).solve()
    lb = Frontier(problem, *shifted(z, delta)).solve()[0]
    ub = Frontier(problem, *shifted(z, -delta)).solve()[1]
    if lb > low + 1e-10 or ub < high - 1e-10:
        raise ArithmeticError("stochastic bounds reversed")
    overall, tail = problem.baselines()
    # Additional buffer for floating point arithmetic. Not interval arithmetic.
    lb, ub = lb - 1e-9, ub + 1e-9
    mass = problem.requested_mass()
    return dict(
        baseline_overall=overall, baseline_tail=tail, sign_accuracy=(1 + z.mean()) / 2,
        top_mass=mass, top_mean=top(z, mass), dual_t=t,
        opt_lower=low, opt_upper=high, dkw_radius=delta, lower95=lb, upper95=ub,
        status="feasible" if ub < 0 else "infeasible" if lb > 0 else "unresolved",
        estimated_overall=overall + mix[0] * problem.D * problem.eps,
        estimated_tail=tail * (1 - GAIN) + mix[1],
    )
