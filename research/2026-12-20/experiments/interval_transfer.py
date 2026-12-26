"""P205. A conditional CDF restriction for decisions based on coarse labels."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import subprocess
import sys

import numpy as np

SOURCE = Path(__file__).with_name("interval_scan.cpp")
LIB = Path(".cache")/("interval_scan.dylib" if sys.platform == "darwin" else "interval_scan.so")


def build():
    LIB.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                    "-shared", "-Wall", "-Wextra", str(SOURCE), "-o", str(LIB)], check=True)


@lru_cache
def library():
    if not LIB.exists() or LIB.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build with python -m experiments.interval_transfer")
    lib = ct.CDLL(str(LIB.resolve()))
    f = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    i = np.ctypeslib.ndpointer(np.int64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.interval_scan.argtypes = [ct.c_int64, ct.c_int64, f, f, i, i, f, f]
    lib.interval_scan.restype = ct.c_int
    return lib


def breakpoints(c, share):
    """Donor exit and recipient entry, with ±1 denoting the sweep boundaries."""
    q = 1.-share
    s = np.divide(c-share, q, out=np.full(c.shape, -1.), where=q > 0.)
    r = np.divide(c+share, q, out=np.full(c.shape, 1.), where=q > 0.)
    return np.where(c >= 1., 1., s.clip(-1., 1.)), np.where(c <= -1., -1., r.clip(-1., 1.))


def fractions(share, shape):
    a = np.broadcast_to(np.asarray(share, float), shape)
    if not np.isfinite(a).all() or (a < 0.).any() or (a > 1.).any():
        raise ValueError("Expected fractions between zero and one")
    return a


@dataclass
class Curve:
    lo: float
    hi: float
    levels: np.ndarray
    cuts: np.ndarray

    def at(self, key):
        """Choose the midpoint of the two limiting quantiles at exact ties."""
        left = np.searchsorted(self.levels, key)
        right = np.searchsorted(self.levels, key, side="right")
        return np.where(key <= -1., self.hi, np.where(key >= 1., self.lo,
                        .5*(self.cuts[left]+self.cuts[right])))

    def issue(self, anchor, score, share):
        """Inductive rule. Each new signal uses the training curve, without updates."""
        a, c = np.broadcast_arrays(np.asarray(anchor, float), np.asarray(score, float))
        if not np.isfinite(a).all() or not np.isfinite(c).all():
            raise ValueError("Expected finite anchors and cost ratios")
        e = fractions(share, a.shape)
        s, r = breakpoints(c, e)
        return np.clip(a, self.at(r), self.at(s))


@dataclass
class Sweep:
    curve: Curve
    value: float
    point: np.ndarray | None


def scan(anchor, mass, score, share, lo, hi, recover=True):
    """Sort and sweep one interval. Mass is positive. Score is the signed ratio
    of lower minus higher priced masses to mass in this interval.
    """
    a, b, c = map(lambda v: np.asarray(v, float), (anchor, mass, score))
    if (a.ndim != 1 or not len(a) or b.shape != a.shape or c.shape != a.shape
            or not all(np.isfinite(x).all() for x in (a, b, c, np.asarray([lo, hi, hi-lo])))
            or (b <= 0.).any() or not np.isfinite(b.sum()) or hi <= lo):
        raise ValueError("Invalid interval, anchor or mass")
    e = fractions(share, a.shape)
    width = hi-lo
    a = ((a.clip(lo, hi)-lo)/width).clip(0., 1.)
    w = b*(1.-e)
    constant = np.sum(b*((c-1.).clip(min=0.)*a+(-1.-c).clip(min=0.)*(1.-a)))
    if not np.isfinite(constant):
        raise ValueError("Unrepresentable objective")
    ix = np.argsort(a, kind="stable")
    ix = ix[w[ix] > 0.]
    point = np.where(c >= 1., 0., np.where(c <= -1., 1., a)) if recover else None
    if not len(ix):
        curve = Curve(lo, hi, np.empty(0), np.array([lo+.5*width]))
        return Sweep(curve, float(width*constant), None if not recover else lo+width*point)
    s, r = breakpoints(c[ix], e[ix])
    start = np.where(s > -1., 1, np.where(r <= -1., -1, 0)).astype(np.int64)
    # Resolve coincident events by signal, removal first within a signal.
    both = np.column_stack((s, r)).ravel()
    idx = np.flatnonzero((both > -1.) & (both < 1.))
    idx = idx[np.lexsort((idx % 2, ix[idx//2], both[idx]))]
    levels = both[idx]
    event = ((1+idx//2)*(1-2*(idx % 2))).astype(np.int64)
    cuts = np.empty(len(event)+1)
    val = np.empty_like(cuts)
    rc = library().interval_scan(len(ix), len(event), a[ix], w[ix], start, event, cuts, val)
    if rc or not np.isfinite(val).all() or not np.isfinite(cuts).all() or (np.diff(cuts) > 0.).any():
        raise ArithmeticError(f"Invalid interval sweep ({rc})")
    value = constant+np.sum(val*np.diff(np.r_[-1., levels, 1.]))
    curve = Curve(lo, hi, levels, lo+width*cuts)
    if not recover:
        return Sweep(curve, float(value*width), None)
    # Differentiation of the optimum with respect to the signed ratios.
    delta = np.bincount(idx//2, weights=-np.diff(val), minlength=len(ix))
    moved = (c[ix] > -1.) & (c[ix] < 1.)
    ind = ix[moved]
    point[ind] -= delta[moved]/w[ind]
    if np.any((point < -1.e-7) | (point > 1.+1.e-7)) or not np.isfinite(point).all():
        raise ArithmeticError("Unstable finite-sample reconstruction")
    return Sweep(curve, float(value*width), lo+width*point.clip(0., 1.))


def solve(problem, price, share):
    """Finite-sample optimum including signals absent from particular intervals."""
    if problem.reference.shape[1] != 1:
        raise ValueError("The sweep requires a deterministic anchor")
    p = problem.priced(price)
    lo, hi = problem.edges[:-1], problem.edges[1:]
    # For comparisons outside interval j the absolute loss is linear.
    end = np.cumsum(p, axis=1)
    middle = .5*end[:, -1:]
    prior = np.column_stack((np.zeros(len(p)), end[:, :-1]))
    later = np.column_stack((np.cumsum(p[:, ::-1], axis=1)[:, :-1][:, ::-1], np.zeros(len(p))))
    # Fix both projections at a median boundary using the same cumulative
    # sum. Two independent signed ratios can both round into (-1, 1).
    d = prior-later
    d = np.where(prior >= middle, np.maximum(d, p),
                 np.where(end <= middle, np.minimum(d, -p), d))
    e = fractions(share, p.shape)
    a = problem.reference[:, 0]
    x = np.where(prior >= middle, lo, hi)
    value = float(np.sum(np.where(p == 0., d*(a[:, None].clip(lo, hi)-x), 0.)))
    for j, _, ix in problem.blocks():
        z = scan(a[ix], p[ix, j], d[ix, j]/p[ix, j], e[ix, j], lo[j], hi[j])
        x[ix, j] = z.point
        value += z.value
    point = lo[0]+np.sum(x-lo, axis=1)
    np.testing.assert_allclose(point[:, None].clip(lo, hi), x, atol=2.e-8, rtol=1.e-12)
    return point, value


def attained(problem, x, share):
    """Exact worst gains for an unknown common law plus private replacements."""
    if problem.reference.shape[1] != 1:
        raise ValueError("Expected a deterministic anchor")
    e = fractions(share, problem.joint.shape)
    a = problem.reference[:, 0]
    point = np.asarray(x, float)
    if point.shape != a.shape or not np.isfinite(point).all():
        raise ValueError("Expected one action per row")
    gains = np.zeros(problem.joint.shape[1])
    for j, _, ix in problem.blocks():
        y = problem.knots(j, ix)
        diff = np.abs(a[ix, None]-y)-np.abs(point[ix, None]-y)
        b = problem.joint[ix, j]
        common = np.einsum("i,ij->j", b*(1.-e[ix, j]), diff).min()
        private = np.sum(b*e[ix, j]*diff.min(axis=1))
        gains[j] += common+private
    return gains


if __name__ == "__main__":
    build()
