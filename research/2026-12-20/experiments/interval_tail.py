"""P256. Worst paired difference of tail means with interval-valued labels."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from experiments.paired_shortfall import Peak, Tail, worst


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache")/("interval_tail.dylib" if sys.platform == "darwin" else "interval_tail.so")


def build():
    LIB.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=LIB.parent) as folder:
        tmp = Path(folder)/LIB.name
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                        "-shared", "-Wall", "-Wextra", str(SOURCE), "-o", str(tmp)], check=True)
        tmp.replace(LIB)


@lru_cache
def library():
    if not LIB.exists() or LIB.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        build()
    lib = ct.CDLL(str(LIB.resolve()))
    f = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.interval_tail.argtypes = [ct.c_int64]*2+[f, f, ct.c_double, ct.c_double, f]
    lib.interval_tail.restype = ct.c_int
    return lib


@dataclass(frozen=True)
class Adversary:
    value: float
    labels: np.ndarray
    strike: float
    peak: Peak
    rows: int
    knots: int


def inputs(candidate, reference, lower, upper, weights, lo, hi):
    a, b, l, u = (np.asarray(z, float) for z in (candidate, reference, lower, upper))
    if (a.ndim != 1 or not len(a) or any(z.shape != a.shape for z in (b, l, u))
            or not np.isfinite([a, b, l, u]).all() or np.any(l > u)
            or not 0. < lo <= hi <= 1.):
        raise ValueError("Expected finite aligned reports, closed intervals and a valid band")
    w = np.asarray(weights, float)
    if w.ndim == 1:
        w = w[None, :]
    if (w.ndim != 2 or w.shape[1] != len(a) or not len(w) or not np.isfinite(w).all()
            or np.any(w < 0.) or np.any(w.max(axis=1) == 0.)):
        raise ValueError("Need nonnegative weight rows with positive total mass")
    w = w/w.max(axis=1, keepdims=True)
    return a, b, l, u, w/w.sum(axis=1, keepdims=True)


def extreme(a, b, lower, upper, s):
    """For reference strike s select a shared label, simultaneously for all t."""
    z = np.clip(b, lower, upper)
    r = np.maximum(abs(b-z), s)
    left = np.minimum(z, np.maximum(lower, b-r))
    right = np.maximum(z, np.minimum(upper, b+r))
    return np.where(abs(a-left) >= abs(a-right), left, right)


def paired(loss, old, weights, lo, hi):
    return worst([Tail.fit(loss, w) for w in weights],
                 [Tail.fit(old, w) for w in weights], lo, hi)


def cutoff(x, weights, p):
    """A lower bound for all population quantiles, with numerical slack."""
    if p >= 1.:
        return 0.
    order = np.argsort(-x, kind="stable")
    q = p+64.*len(x)*np.finfo(float).eps
    if q >= 1.:
        return 0.
    k = max(np.searchsorted(np.cumsum(w[order]), q) for w in weights)
    return 0. if k == len(x) else x[order[k]]


def paths(a, b, l, u, w, hi, prune):
    center = np.clip(b, l, u)
    d = abs(b-center)
    low, high = abs(b-l), abs(b-u)
    far = np.maximum(low, high)
    last = np.maximum(abs(a-l), abs(a-u))
    good = (w > 0.).any(axis=0)
    if prune:
        # Every admissible tail has enough mass elsewhere for each removed
        # row to be irrelevant on BOTH sides. Keep its weight at zero loss.
        old = cutoff(d, w, hi)
        new = cutoff(abs(a-np.clip(a, l, u)), w, hi)
        good &= (far >= old) | (last >= new)
    pts = np.column_stack((d[good], far[good], np.minimum(low, high)[good],
                           abs(a[good]-center[good]), last[good]))
    v = w[:, good].T
    if not good.all():
        pts = np.vstack((pts, np.zeros(5)))
        v = np.vstack((v, w[:, ~good].sum(axis=1)))
    if not np.isfinite(pts).all():
        raise ArithmeticError("Loss overflow")
    return pts, np.ascontiguousarray(v), good


def solve(candidate, reference, lower, upper, weights, lo=.01, hi=.05, *, prune=True):
    """Weights have shape (populations, rows). Return a joint maximizing witness."""
    a, b, l, u, w = inputs(candidate, reference, lower, upper, weights, lo, hi)
    with np.errstate(over="ignore"):
        pts, v, good = paths(a, b, l, u, w, hi, prune)
    scale = float(pts.max()) or 1.
    out = np.full(3, np.nan)
    rc = library().interval_tail(len(pts), len(w), (pts/scale).ravel(), v.ravel(),
                                 lo, hi, out)
    if rc or not np.isfinite(out).all():
        raise ArithmeticError(f"Interval sweep failed with status {rc}")
    value, strike = float(out[0]*scale), float(out[1]*scale)
    labels = extreme(a, b, l, u, strike)
    if not ((l <= labels) & (labels <= u)).all():
        raise ArithmeticError("Label witness outside its interval")
    # Recompute on realized losses via P240. Reuse zero-loss aggregation.
    x = abs(a[good]-labels[good])
    y = abs(b[good]-labels[good])
    if len(pts) != len(x):
        x, y = np.r_[x, 0.], np.r_[y, 0.]
    peak = paired(x, y, v.T, lo, hi)
    if not np.isfinite(value) or abs(peak.value-value) > 1.e-8*scale:
        raise ArithmeticError(f"Unattained interval maximum {value} vs {peak.value}")
    return Adversary(value, labels, strike, peak, int(good.sum()), int(out[2]))


if __name__ == "__main__":
    build()
