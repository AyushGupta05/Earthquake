"""P243. Retain a fitted update subject to every paired upper-tail constraint."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from experiments.paired_shortfall import Tail, worst


TOL = 1.e-8
SHAPES = ("all", "sign", "length", "source", "full")


def _segments(delta, scale):
    lo, hi = scale*.5, scale*2.
    dist = abs(delta)
    a = np.column_stack((np.minimum(dist, lo), (dist-lo).clip(0., hi-lo),
                         np.maximum(0., dist-hi)))
    return np.stack((a*(delta > 0.)[:, None], -a*(delta < 0.)[:, None]), axis=1)


def design(ref, center, high, scale, shape="full"):
    """Basis indexed by direction, length and fraction attributed to each step."""
    r, c, h = (np.asarray(z, float) for z in (ref, center, high))
    if (shape not in SHAPES or r.shape != c.shape or c.shape != h.shape
            or r.ndim != 1 or not len(r) or not np.isfinite([r, c, h]).all()
            or not 0. < scale < np.inf):
        raise ValueError("Expected a known basis, finite reports and positive scale")
    if shape == "all":
        return (h-r)[:, None]
    basis = _segments(h-r, scale)
    if shape in ("sign", "source"):
        basis = basis.sum(axis=2, keepdims=True)
    if shape in ("full", "source"):
        d = abs(h-c)+abs(c-r)
        u = np.divide(abs(h-c), d, out=np.zeros_like(d), where=d > 0.)
        basis = basis[..., None]*np.stack((1.-u, u), axis=1)[:, None, None, :]
    return basis.reshape(len(r), -1)


def objective(basis, mass, two_parts=True):
    """Normalize length within each retained source before averaging over sources."""
    if (basis.ndim != 2 or not basis.shape[1] or mass.shape != (len(basis),)
            or not np.isfinite(mass).all() or not np.isfinite(basis).all()
            or mass.min() < 0. or mass.max() <= 0. or (two_parts and basis.shape[1] % 2)):
        raise ValueError("Missing columns, mass, or paired parts")
    cost = np.einsum("ij,i->j", abs(basis), mass/mass.sum())
    block = cost.reshape(-1, 2 if two_parts else 1)
    total = block.sum(axis=0)
    block /= np.where(total > 0., total, 1.)
    # Tiny positive preference even for components absent from calibration.
    return (cost+1.e-8)/(cost.sum()+1.e-8*len(cost))


def movement(basis, coef):
    return np.einsum("ij,j->i", basis, coef)


def allocate(loss, mass, p):
    """Choose a maximizing fractional allocation at this law, stable at ties."""
    order = np.argsort(-loss, kind="stable")
    v = np.empty(len(order))
    upper = np.clip(np.cumsum(mass[order])/p, 0., 1.)
    v[order] = np.diff(np.r_[0., upper])
    return v


@dataclass(frozen=True)
class Cut:
    gap: float
    mass: np.ndarray
    fraction: float


class Band:
    """Each row of populations gives the observation masses of one distribution."""
    def __init__(self, residual, populations, *, mixed=True, mean=None, lo=.01, hi=.05):
        self.x = np.asarray(residual, float)
        z = np.asarray(populations, float)
        if (self.x.ndim != 1 or not len(self.x) or z.ndim != 2 or not len(z)
                or z.shape[1] != len(self.x) or not np.isfinite(z).all()
                or not np.isfinite(self.x).all() or np.any(z < 0.)
                or np.any(z.sum(1) <= 0.) or not 0. < lo <= hi <= 1.):
            raise ValueError("Expected finite residuals and a nonempty population table")
        self.masses = z/z.sum(axis=1, keepdims=True)
        self.lo, self.hi, self.mixed = lo, hi, mixed
        self.ref = self.tails(abs(self.x))
        self.mean = None
        if mean is not None:
            w = np.asarray(mean, float)
            if (w.shape != self.x.shape or w.min() < 0. or not np.isfinite(w).all()
                    or w.sum() <= 0.):
                raise ValueError("Invalid masses for the additional mean constraint")
            self.mean = w/w.sum()

    def tails(self, losses):
        return [Tail.fit(losses, m) for m in self.masses]

    def check(self, step):
        """Maximum over this paired band and an optional pooled ordinary loss."""
        candidate = abs(self.x + step)
        peak = worst(self.tails(candidate), self.ref, self.lo, self.hi, mixed=self.mixed)
        if self.mean is not None:
            gap = np.dot(self.mean, candidate-abs(self.x))
            if gap > peak.value:
                return Cut(float(gap), self.mean, 1.)
        law = np.einsum("i,ij->j", peak.weights(len(self.ref)), self.masses)
        return Cut(peak.value, law, peak.fraction)

    def cut(self, step, basis, witness):
        """Any feasible vector must satisfy row @ beta <= limit."""
        e = self.x+step
        w = allocate(abs(e), witness.mass, witness.fraction)
        v = allocate(abs(self.x), witness.mass, witness.fraction)
        signed = w*np.sign(e)
        row = np.einsum("i,ij->j", signed, basis)
        # Subtract this fixed signed allocation at beta=0 from the incumbent ES.
        limit = np.dot(abs(self.x), v)-np.dot(signed, self.x)
        gap = np.dot(signed, step)-limit
        if abs(gap-witness.gap) > TOL*.5 or limit < -TOL*.5:
            raise ArithmeticError("Inconsistent active constraint")
        return row, max(float(limit), 0.)


@dataclass(frozen=True)
class Solution:
    coef: np.ndarray
    value: float
    upper: float
    cuts: int
    fallback: bool
    gap: float
    fraction: float


def solve(problem, basis, cost, *, limit=160):
    """Maximize retained movement with a witness-based linear relaxation."""
    d = basis.shape[1]
    if (basis.shape != (len(problem.x), d) or cost.shape != (d,) or not d
            or np.any(cost < 0.) or not np.isfinite(cost).all()
            or not np.isfinite(basis).all() or limit < 0):
        raise ValueError("Expected a finite matrix, a nonnegative cost and a cut budget")
    rows, rhs = [], []
    coef = np.ones(d)
    upper = float(cost.sum())
    while True:
        step = movement(basis, coef)
        hit = problem.check(step)
        if hit.gap <= TOL or len(rows) >= limit:
            break
        row, b = problem.cut(step, basis, hit)
        norm = max(np.max(abs(row)), b, 1.e-12)
        rows.append(row/norm)
        rhs.append(b/norm)
        res = linprog(-cost, A_ub=np.asarray(rows), b_ub=np.asarray(rhs), bounds=(0., 1.),
                      method="highs-ds", options={"primal_feasibility_tolerance": 1.e-10,
                                                 "dual_feasibility_tolerance": 1.e-10})
        if not res.success:
            break
        coef = res.x.clip(0., 1.)
        upper = min(upper, float(-res.fun))
    fallback = hit.gap > TOL
    if fallback:
        # The zero vector always recovers the incumbent. The feasible interval
        # along a ray is convex, even with the optional pooled constraint.
        a, b = 0., 1.
        for _ in range(28):
            s = .5*(a+b)
            if problem.check(s*step).gap <= TOL*.5:
                a = s
            else:
                b = s
        coef = a*coef
        hit = problem.check(movement(basis, coef))
    value = float(np.dot(coef, cost))
    if hit.gap > TOL or not np.isfinite(value) or value > upper+TOL:
        raise ArithmeticError("Invalid feasible objective or relaxation")
    return Solution(coef, value, upper, len(rows), fallback, hit.gap, hit.fraction)
