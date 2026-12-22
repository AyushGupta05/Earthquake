"""P197-198. Optimize one vector of forecast weights using two midpoint tables."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


SOURCE = Path(__file__).with_name("cycle_mean.cpp")
LIBRARY = Path(".cache/cycle_mean.dylib" if sys.platform == "darwin"
               else ".cache/cycle_mean.so")
F = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
I = np.ctypeslib.ndpointer(dtype=np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))


def build():
    LIBRARY.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                    "-shared", "-Wall", "-Wextra", str(SOURCE), "-o", str(LIBRARY)],
                   check=True)


@lru_cache
def library():
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build with python -m experiments.pair_cycles first")
    lib = ct.CDLL(str(LIBRARY.resolve()))
    lib.cycle_mean.argtypes = [ct.c_int64, F, F, ct.c_double, ct.c_double, I, F, F]
    lib.cycle_mean.restype = ct.c_int64
    return lib


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    walk: tuple

    @property
    def utility(self):
        return utility(self.x, self.y)


def utility(x, y):
    return 0. if min(x, y) <= 0. else (x*x*y)**(1./3.)


def segment(left, right):
    """Best positive product between two points, including both endpoints."""
    x, y = left.x, left.y
    u, v = right.x-x, right.y-y
    which = float(right.utility > left.utility)
    value = max(left.utility, right.utility)
    if u*v < 0.:
        t = -(2.*u*y+v*x)/(3.*u*v)
        if 0. < t < 1.:
            trial = utility(x+u*t, y+v*t)
            if trial > value:
                which, value = t, trial
    return value, which


def check_table(z):
    z = np.require(z, dtype=float, requirements=["A", "C"])
    if (z.ndim != 3 or z.shape[0] != 2 or z.shape[1] != z.shape[2]
            or not 1 <= z.shape[1] <= 1024 or not np.isfinite(z).all()
            or z[:, 0, 0].any() or not np.array_equal(z, z.transpose(0, 2, 1))):
        raise ValueError("Need two finite symmetric tables with reference zero")
    return z


def recover(point, m):
    """Count each unordered edge including its multiplicity in one cycle."""
    visits = np.asarray(point.walk, dtype=int)
    nxt = np.roll(visits, -1)
    if (len(visits) < 2 or (visits < 0).any() or (visits >= 2*m).any()
            or np.any(visits//m == nxt//m)):
        raise ValueError("Invalid alternating path")
    out = np.zeros((2, m, m))
    r, s = visits%m, nxt%m
    np.add.at(out, (visits//m, np.minimum(r, s), np.maximum(r, s)), 2./len(visits))
    return out


def barycenter(edges):
    a = np.asarray(edges, float)
    if (a.ndim != 3 or a.shape[0] != 2 or a.shape[1] != a.shape[2]
            or not np.isfinite(a).all() or (a < 0.).any()):
        raise ValueError("Invalid edge measures")
    p = (a.sum(1)+a.sum(2))*.5
    if max(abs(p.sum(1)-1.).max(), abs(p[0]-p[1]).max()) > 1.e-10:
        raise ValueError("Decompositions do not preserve a common mean")
    return p[0]


@dataclass(frozen=True)
class Fit:
    p: np.ndarray
    edges: np.ndarray
    gains: np.ndarray
    scales: np.ndarray
    lower: float
    upper: float
    calls: int
    price: float
    status: str

    @property
    def gap(self):
        return self.upper-self.lower


class Auction:
    """Normalized support oracle. A color represents a whole endpoint or a stratum."""
    def __init__(self, scores, *, disjoint=False, shared=False, scales=None):
        g = check_table(scores)
        self.m = g.shape[1]
        self.base = g
        self.shared = bool(shared)
        self.disjoint = bool(disjoint)
        if scales is None:
            a = np.abs(g).max((1, 2))
            scales = np.where(a == 0., 1., a)
        self.scales = np.asarray(scales, float)
        if (self.scales.shape != (2,) or not np.isfinite(self.scales).all()
                or min(self.scales) <= 0.):
            raise ValueError("Invalid gain units")
        self.red = g[0]/self.scales[0]
        self.blue = g[1]/self.scales[1]
        self.extra = 0.
        if disjoint:
            self.red -= g[1]/self.scales[0]
            self.extra = float(self.scales[1]/self.scales[0])
        if not np.isfinite(self.red).all() or not np.isfinite(self.blue).all() or not math.isfinite(self.extra):
            raise ValueError("Cannot normalize these tables")
        self.cycle = np.empty(2*self.m, np.int64)
        self.potentials = np.empty(2*self.m)
        self.witness = np.empty(3)
        if not self.shared:
            self.step = library().cycle_mean

    def support(self, t):
        """Return an attained point and a checked upper value for (1-t)x+t*y."""
        if not 0. <= t <= 1.:
            raise ValueError("Expected a price between zero and one")
        a, b = 1.-t, t+(1.-t)*self.extra
        if self.shared:
            score = a*self.red+b*self.blue
            i, j = divmod(int(np.argmax(score)), self.m)
            x = self.red[i, j]+self.extra*self.blue[i, j]
            return Point(float(x), float(self.blue[i, j]), (i, self.m+j)), float(score[i, j])
        n = self.step(self.m, self.red, self.blue, a, b, self.cycle,
                      self.potentials, self.witness)
        if n < 2:
            raise ArithmeticError(f"Cycle mean computation failed ({n})")
        r, s, h = self.witness
        x = float(r+self.extra*s)
        actual = (1.-t)*x+t*s
        err = max(1., abs(h), abs(a*r), abs(b*s))*1.e-9
        if not math.isfinite(actual+h) or abs(h-actual) > err:
            raise ArithmeticError("Cycle mean differs from its potential bound")
        return Point(x, float(s), tuple(self.cycle[:n].tolist())), float(max(h, actual))

    def score(self, edges):
        a = self.base
        if self.disjoint:
            high = np.sum(edges[1]*a[1])
            return np.array([np.sum(edges[0]*(a[0]-a[1]))+high, high])
        return np.einsum("ijk,ijk->i", edges, a)

    def optimize(self, *, initial=None, tol=1.e-10, steps=80):
        """Bracket a supporting price, certifying attained products independently."""
        if not 0. < tol < 1. or steps < 1:
            raise ValueError("Check the tolerance or iteration limit")
        m = self.m
        origin = Point(0., 0., (0, m))
        best = 0.
        plan = None
        status = "reference"
        if initial is not None:
            edges = np.asarray(initial, float)
            if edges.shape != self.base.shape:
                raise ValueError("Inconsistent initial point")
            barycenter(edges)
            if self.shared and not np.array_equal(edges[0], edges[1]):
                raise ValueError("Need identical distributions for a shared start")
            initial_score = self.score(edges)/self.scales
            v = utility(*initial_score)
            if v > 0.:
                best, plan, status = v, edges, "incumbent"
        answer = (origin, origin, 0.)
        left, x_max = self.support(0.)
        right, y_max = self.support(1.)
        calls = 2
        upper = utility(x_max, y_max)
        price = math.nan
        lo, hi = 0., 1.
        for _ in range(steps):
            value, share = segment(left, right)
            if value > best+tol*.01:
                answer = (left, right, share)
                best, plan, status = value, None, "new"
            if upper-best <= tol:
                break
            s = 1.-share
            x, y = s*left.x+share*right.x, s*left.y+share*right.y
            if value > 0.:
                # Tangent of (x^2*y)^(1/3), with prices summing to one.
                t = x/(x+2.*y)
            else:
                dx, dy = left.x-right.x, right.y-left.y
                t = dx/(dx+dy) if dx+dy > 0. else .5
            if not lo < t < hi:
                t = (lo+hi)*.5
            if not lo < t < hi:
                break
            z, sup = self.support(t)
            calls += 1
            cap = max(sup, 0.)*(4./(27.*(1.-t)**2*t))**(1./3.)
            if cap < upper:
                upper = cap
                price = t
            if (1.-t)*z.x >= 2.*t*z.y:
                left, lo = z, t
            else:
                right, hi = z, t
        # Include the last support point even if the price budget was reached.
        value, share = segment(left, right)
        if value > best+tol*.01:
            answer = (left, right, share)
            best, plan, status = value, None, "new"
        if plan is None:
            x, y, rate = answer
            plan = (1.-rate)*recover(x, m)+rate*recover(y, m)
        p = barycenter(plan)
        score = self.score(plan)
        actual = utility(*(score/self.scales))
        if abs(best-actual) > 2.e-9 or actual > upper+2.e-9:
            raise ArithmeticError("Inconsistent cycle reconstruction or utility bound")
        if upper-actual > tol*1.01+1.e-12:
            status = "limit"
        return Fit(p, plan, score, self.scales, actual, max(upper, actual), calls, price, status)


if __name__ == "__main__":
    build()
