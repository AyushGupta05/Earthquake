"""P120. Calibrate a score for two absolute-error criteria in hindsight."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.price_core import VEC


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/monotone_core"+(".dylib" if sys.platform == "darwin" else ".so"))


def build():
    LIB.parent.mkdir(exist_ok=True, parents=True)
    path = LIB.with_name(f"pending-{os.getpid()}-{LIB.name}")
    subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-Wall", "-Wextra",
                    str(SOURCE), "-o", str(path)], check=True)
    path.replace(LIB)


@lru_cache(None)
def native():
    if not LIB.is_file() or LIB.stat().st_mtime < SOURCE.stat().st_mtime:
        raise RuntimeError("Build first using python -m experiments.monotone_core")
    lib = ct.CDLL(str(LIB.resolve()))
    lib.monotone_fit.argtypes = [ct.c_int, ct.c_double]+[VEC]*5
    lib.monotone_fit.restype = ct.c_int
    return lib


def dual(x, y, w, k, p):
    """Summation by parts. Valid for ANY signed masses within the box."""
    if p.shape != w.shape or (abs(p) > w).any() or not np.isfinite(p).all():
        raise ValueError("Invalid signed support")
    cumul = np.cumsum(p)
    lo, hi = y.min(), y.max()
    delta = np.diff(x)
    if np.isinf(k):
        # Extremal monotone responses switch once from lo to hi.
        worst = min(0., cumul[-1], cumul[:-1].min(where=delta > 0., initial=0.))
        return float((p*y).sum()-hi*cumul[-1]+(hi-lo)*worst)
    # Maximize the price of the last value, then allow every increment to
    # range independently in [0,K*delta]. Relaxing their sum is conservative.
    last = max(lo*cumul[-1], hi*cumul[-1])
    return float((p*y).sum()-last+k*(np.minimum(0., cumul[:-1])*delta).sum())


def check(x, f, k):
    delta, inc = np.diff(x), np.diff(f)
    if (not np.isfinite(f).all() or (inc < -2.e-11).any()
            or (inc[delta == 0.] != 0.).any()
            or (np.isfinite(k) and (inc-k*delta > 2.e-11).any())):
        raise ArithmeticError("Infeasible recalibration")


def fit(x, y, w, k=np.inf):
    """Weighted absolute loss on sorted scores. Duplicates receive identical values."""
    x, y, w = [np.ascontiguousarray(v, dtype=float) for v in (x, y, w)]
    if (x.ndim != 1 or not 0 < len(x) < 2**31 or x.shape != y.shape or x.shape != w.shape
            or not np.isfinite(w.sum()) or np.isnan(k) or k < 0.):
        raise ValueError("Invalid regression arrays or Lipschitz constant")
    f, p = np.empty_like(y), np.empty_like(y)
    if native().monotone_fit(len(x), k, x, y, w, f, p):
        raise ValueError("Invalid score ordering, weights or numerical range")
    check(x, f, k)
    return f, p


@dataclass(frozen=True)
class Point:
    price: float
    f: np.ndarray
    delta: np.ndarray
    lower: float
    scalar_gap: float

    @property
    def slope(self):
        return float(self.delta[0]-self.delta[1])


@dataclass(frozen=True)
class Optimum:
    lower: float
    upper: float
    price: float
    delta: np.ndarray
    f: np.ndarray
    steps: int
    scalar_gap: float

    @property
    def status(self):
        if self.lower > 1.e-7:
            return "separated"
        if self.upper < -1.e-7:
            return "beaten"
        return "inconclusive"


class Problem:
    def __init__(self, x, y, q, w, groups, k):
        x, y, q, w = [np.asarray(v, float) for v in (x, y, q, w)]
        g = np.asarray(groups)
        if (x.ndim != 1 or not len(x) or any(z.shape != x.shape for z in (g, y, q))
                or g.dtype.kind not in "iu" or w.shape != (len(x), 2)
                or any(not np.isfinite(z).all() for z in (x, y, q, w))
                or np.any(w < 0.) or not np.allclose(w.sum(axis=0), 1., rtol=1.e-9, atol=1.e-11)
                or k < 0. or np.isnan(k)):
            raise ValueError("Invalid comparison")
        self.order = np.lexsort((x, g))
        groups = g[self.order]
        limits = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1])+1, len(g)]
        self.parts = [slice(int(i), int(j)) for i, j in zip(limits[:-1], limits[1:])]
        self.x, self.y = x[self.order], y[self.order]
        self.weights = np.ascontiguousarray(w[self.order].T)
        self.k = k
        self.base = np.einsum("ij,j->i", self.weights, abs(q[self.order]-self.y))

    def costs(self, f):
        return np.einsum("ij,j->i", self.weights, abs(f-self.y))-self.base

    def point(self, price):
        if not 0. <= price <= 1.:
            raise ValueError("Invalid risk price")
        weight = price*self.weights[0]+(1.-price)*self.weights[1]
        q = np.empty_like(self.x)
        bound = -price*self.base[0]-(1.-price)*self.base[1]
        for s in self.parts:
            x, y, w = self.x[s], self.y[s], weight[s]
            f, p = fit(x, y, w, self.k)
            q[s] = f
            bound += dual(x, y, w, self.k, p)
        delta = self.costs(q)
        gap = price*delta[0]+(1.-price)*delta[1]-bound
        if gap < -2.e-9 or not np.isfinite(gap):
            raise ArithmeticError("The signed lower witness exceeded the feasible cost")
        return Point(price, q, delta, float(bound), float(gap))

    def solve(self, tol=2.e-6, limit=60):
        if not 0. < tol < 1. or type(limit) is not int or limit < 2:
            raise ValueError("Invalid search budget")
        lo, hi = None, None
        upper, lower, worst = np.inf, -np.inf, 0.
        price = 1.
        for step in range(1, limit+1):
            pt = self.point(price)
            worst = max(worst, pt.scalar_gap)
            if pt.lower > lower:
                lower, witness = pt.lower, price
            if pt.delta.max() < upper:
                upper, best = float(pt.delta.max()), pt.f
            if pt.slope > 0.:
                lo = pt
            else:
                hi = pt
            if lo is not None and hi is not None:
                # Equalize the two gaps under linear interpolation of risks.
                # Interpolating the predictions is at least as good by convexity.
                alpha = -hi.slope/(lo.slope-hi.slope)
                v = alpha*lo.f+(1.-alpha)*hi.f
                mixed = float(self.costs(v).max())
                if mixed < upper:
                    upper, best = mixed, v
            if lower > upper+2.e-9:
                raise ArithmeticError("Inconsistent bracket")
            if upper-lower <= tol:
                break
            if step == 1:
                price = 0.
            elif hi is None or lo is None or hi.price-lo.price < 2.e-14:
                break
            else:
                pivot = (hi.delta[1]-lo.delta[1])/(lo.slope-hi.slope)
                # Fall back to bisection if a tangent intersection stalls.
                if not lo.price < pivot < hi.price or step % 5 == 0:
                    pivot = (hi.price+lo.price)/2.
                price = pivot
        for s in self.parts:
            check(self.x[s], best[s], self.k)
        f = np.empty_like(best)
        f[self.order] = best
        return Optimum(lower, upper, witness, self.costs(best), f, step, worst)


if __name__ == "__main__":
    build()
