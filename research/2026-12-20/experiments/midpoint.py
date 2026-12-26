"""P198-200. Absolute risk, using a fixed nonnegative measure for each endpoint."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import minimize

from experiments.pair_cycles import F, utility
from experiments.predictable import norms, paths, permutations
from experiments.predictable_gains import Design, auxiliary, group_sum
from experiments.strata_solver import Master

SOURCE = Path(__file__).with_name("midpoint_scan.cpp")
LIBRARY = Path(".cache/midpoint_scan.dylib" if sys.platform == "darwin"
               else ".cache/midpoint_scan.so")
PREVIOUS, DIRECT, MODEL, JOINT = "P153", "P145_observed", "P153_model", "coherent"


def build():
    LIBRARY.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                    "-shared", "-Wall", "-Wextra", str(SOURCE), "-o", str(LIBRARY)],
                   check=True)


@lru_cache
def library():
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build with python -m experiments.midpoint first")
    lib = ct.CDLL(str(LIBRARY.resolve()))
    lib.midpoint_scan.argtypes = [ct.c_int64]*3+[ct.c_double]*3+[F]*11
    lib.midpoint_scan.restype = ct.c_int
    return lib


def fractions(design, q, y, t, groups, w, seed):
    """Replay the P153 paths on vertex gains. Never recompute a bet on pairs."""
    w = np.asarray(w, float)
    w = w/w.sum()
    unique, labels = np.unique(groups, return_inverse=True)
    n = len(unique)
    order = permutations(n, seed)
    gap = norms(q[:, 1:]-q[:, [0]])
    loss = np.abs(q-y[:, None])
    gain = loss[:, [0]]-loss[:, 1:]
    above = y >= t
    out = np.empty((len(q), 2))
    for j in (0, 1):
        prob = design.tail if j else np.ones(len(q))
        measured = group_sum(w[:, None]*(gain*above[:, None] if j else gain), labels)
        h = design.expected[:, j, 1:]
        residual = measured-group_sum(w[:, None]*h, labels)
        length = norms(h)
        bound = group_sum(w*(gap+length), labels).max()
        var = group_sum(w*np.sqrt((prob*gap**2-length**2).clip(min=0.)), labels)**2
        factors = auxiliary(design.cdf, design.tail, above, bool(j), labels, w)
        weights = np.zeros(n)
        step = max(1, 65536//n)
        for k in range(0, len(order), step):
            ix = order[k:k+step]
            state = paths(residual[ix], var[ix], bound, factors[ix], 1./n)
            weights += np.bincount(ix.ravel(), state.steps["main"].ravel(), minlength=n)
        out[:, j] = weights[labels]/len(order)
    if not ((out >= 0.) & (out <= 1.)).all():
        raise ArithmeticError("Expected a convex combination")
    return out


def recover(f, q, y, t, groups, w, split=None, seed=None, design=None):
    """Return the fractions and all three original tables for cross-checking."""
    if design is None:
        design = Design.from_bins(f, q, y, t)
    if split is None:
        if seed is None:
            raise ValueError("Single block needs a seed")
        blocks = [(np.ones(len(y), bool), seed)]
    else:
        split = np.asarray(split)
        if split.shape != y.shape or not np.array_equal(np.unique(split), np.arange(3)):
            raise ValueError("Need the original three blocks")
        blocks = [(split == j, [155, j]) for j in range(3)]
    out = np.empty((len(y), 2))
    previous = {key:np.zeros((2, q.shape[1])) for key in (PREVIOUS, DIRECT, MODEL)}
    logs = []
    for j, (use, order) in enumerate(blocks):
        mass = w[use].sum()/w.sum()
        sub = design.part(use)
        args = (q[use], y[use], t, groups[use], w[use], order)
        result, info = sub.apply(*args)
        out[use] = fractions(sub, *args)
        for name, key in ((PREVIOUS, "main"), (DIRECT, "direct"), (MODEL, "model")):
            previous[name] += mass*result[key]
        _, one = np.unique(groups[use], return_index=True)
        for a, row in enumerate(info):
            np.testing.assert_allclose(np.mean(out[use, a][one]), row["main_weight"],
                                       rtol=0., atol=1.e-12)
            logs.append(dict(block=j, mass=mass, **row))
    return out, previous, logs


def contiguous(z):
    return np.require(z, dtype=np.float64, requirements=["A", "C"])


class Law:
    """Evaluate the same mixtures on discrete midpoints or a general mean."""
    def __init__(self, f, q, y, t, w, fraction):
        self.q, self.y, self.w, self.fraction = map(contiguous, (q, y, w, fraction))
        n = f.n
        if (self.q.ndim != 2 or not 1 <= self.q.shape[1] <= 1024 or n < 1
                or self.q.shape[0] != n or self.y.shape != (n,) or self.w.shape != (n,)
                or self.fraction.shape != (n, 2) or not 1 <= f.k <= 65536
                or f.p.shape != (n, f.k) or f.cdf.shape != (n, f.k+1) or f.area.shape != f.cdf.shape
                or not np.isfinite(t) or not ((self.fraction >= 0.) & (self.fraction <= 1.)).all()
                or not np.isfinite(self.q).all() or not np.isfinite(self.y).all()
                or not np.isfinite(self.w.sum()) or self.w.sum() <= 0. or (self.w < 0.).any()):
            raise ValueError("Need a finite histogram panel and aligned gains")
        self.f, self.t = f, float(t)
        self.w = self.w/self.w.sum()
        self.ft = contiguous(f.prob(t))
        self.base = contiguous(f.integral(t))
        self.empty = np.all((f.p == 0.) | ((f.lower+f.width*(np.arange(f.k)+1)) <= t), axis=1)
        self.above = self.y >= self.t
        self.ref = self.q[:, 0]
        self.delta = self.q-self.ref[:, None]
        self.past = self.cost(self.ref)

    def tables(self, original=None):
        f = self.f
        n, m = self.q.shape
        res = np.empty((m, m, 7))
        code = library().midpoint_scan(n, m, f.k, f.lower, f.width, self.t,
                                       self.q, self.y, self.w, self.fraction,
                                       contiguous(f.p), contiguous(f.cdf), contiguous(f.area),
                                       self.ft, self.base, contiguous(self.empty), res)
        if code or not np.isfinite(res).all() or res[0, 0].any():
            raise ArithmeticError("Invalid midpoint integrals")
        scores = {DIRECT:res[:, :, [0, 1]].transpose(2, 0, 1),
                  MODEL:res[:, :, [2, 3]].transpose(2, 0, 1),
                  PREVIOUS:res[:, :, [4, 5]].transpose(2, 0, 1),
                  JOINT:res[:, :, [4, 6]].transpose(2, 0, 1)}
        if original is not None:
            for name in (PREVIOUS, DIRECT, MODEL):
                np.testing.assert_allclose(np.diagonal(scores[name], axis1=1, axis2=2),
                                           original[name], atol=2.e-10, rtol=1.e-9)
        return scores

    def cost(self, z):
        """Histogram loss relative to the cutoff plus observed loss relative to zero loss."""
        d = z-self.t
        a = 2.*(self.f.integral(z)-self.base)-d
        h = np.where(z < self.t, -(1.-self.ft)*d, a-self.ft*d)
        h[self.empty] = 0.
        obs = np.abs(z-self.y)
        return np.column_stack((obs, self.above*obs, a, h))

    def score(self, p, source=PREVIOUS, gradient=False):
        p = np.asarray(p, float)
        if (p.shape != (self.q.shape[1],) or (p < 0.).any() or not np.isfinite(p).all()
                or abs(p.sum()-1.) > 1.e-9):
            raise ValueError("Invalid prediction weights")
        z = self.ref+np.einsum("ij,j->i", self.delta, p)
        dr = self.past-self.cost(z)
        share = {PREVIOUS:self.fraction, DIRECT:1., MODEL:0., JOINT:self.fraction[:, :1]}[source]
        change = dr[:, :2]*share+dr[:, 2:]*(1.-share)
        g = np.einsum("i,ij->j", self.w, change)
        if not gradient:
            return g
        prob = self.f.prob(z)
        high = np.where(z < self.t, 1.-self.ft, 1.+self.ft-2.*prob)
        high[self.empty] = 0.
        h = np.column_stack((1.-2.*prob, high))
        v = np.sign(self.y-z)
        obs = np.column_stack((v, v*self.above))
        grad = np.einsum("i,ij,ik->jk", self.w, share*obs+(1.-share)*h, self.delta)
        plane = grad+(g-np.einsum("ij,j->i", grad, p))[:, None]
        return g, plane


@dataclass
class Dense:
    p: np.ndarray
    gains: np.ndarray
    scales: np.ndarray
    lower: float
    upper: float
    calls: int
    status: str

    @property
    def gap(self):
        return self.upper-self.lower


def refine(law, p, source, scales, gains):
    """Suggest a point for the master with a smooth log objective in
    gain space, continued linearly below a small per-coordinate floor.
    The row losses can have kinks. We use no certificate from this search.
    """
    floor = np.maximum(1.e-6, .05*gains/scales)
    exponents = np.array([2., 1.])/3.

    def target(x):
        mass = x.sum()
        if not mass > 0.:
            return 1.e20, np.zeros_like(x)
        q = x/mass
        g, grad = law.score(q, source, gradient=True)
        u = g/scales
        cap = np.maximum(u, floor)
        value = -np.dot(exponents, np.log(cap)+(u-cap)/cap)
        vec = -np.einsum("i,ij->j", exponents/(scales*cap), grad)
        # Normalize ambient variables onto the simplex. Subtracting a
        # constant from every component also removes each plane's offset.
        return value, (vec-vec.dot(q))/mass

    constraint = {"type":"eq", "fun":lambda z:z.sum()-1.,
                  "jac":lambda z:np.ones_like(z)}
    res = minimize(target, p, jac=True, method="SLSQP",
                   constraints=constraint, bounds=[(0., 1.)]*len(p),
                   options=dict(maxiter=60, ftol=1.e-10))
    x = res.x.clip(min=0.)
    if not np.isfinite(x).all() or x.sum() <= 0.:
        return p
    return x/x.sum()


def continuous(law, start, scales, *, source=PREVIOUS, steps=96, absolute=2.e-7, relative=2.e-4):
    """Outer LP for the direct point comparator. Every retained lower value
    uses the risk of an attainable mean. Two upper planes per evaluation
    bound the two separate gains, then tangent planes bound their product.
    """
    sa, sh = scales
    if (not np.isfinite(scales).all() or min(sa, sh) <= 0. or steps < 1
            or absolute < 0. or relative < 0.):
        raise ValueError("Invalid optimization settings")
    p = np.asarray(start, float)
    best = 0.
    answer = np.eye(1, len(p))[0]
    score = np.zeros(2)
    upper = np.inf
    reason = "limit"
    for j in range(steps):
        gains, planes = law.score(p, source, gradient=True)
        value = utility(*(gains/scales))
        if value > best or (not j and min(gains) >= 0.):
            best, answer, score = value, p, gains
        if j == 0:
            # All three slots are tied in the master. Supply a valid high
            # tangent at the initial point in place of a linear high vector.
            solver = Master((0, 0, 0), planes, (sa, sh))
            zero = np.zeros_like(p)
        else:
            solver.add(np.stack((planes[1], zero, zero)), 0., 1., sh)
        solver.add(np.stack((planes[0], zero, zero)), 1., 0., sa)
        if min(gains) > 0.:
            solver.touch(*(gains/scales))
        nxt, u, v, limit = solver.next()
        upper = min(upper, limit)
        if upper < best-2.e-7*max(1., best):
            raise ArithmeticError("Continuous upper value below a feasible product")
        upper = max(upper, best)
        if upper-best <= absolute+relative*best:
            reason = "tolerance"
            break
        solver.touch(u, v)
        if j == 0 and len(p) >= 20 and min(gains) > 0.:
            p = refine(law, p, source, scales, gains)
        else:
            p = nxt[0]
    return Dense(answer, score, scales, best, upper, j+1, reason)


if __name__ == "__main__":
    build()
