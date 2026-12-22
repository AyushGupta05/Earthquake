"""P257. Exact worst MAE differences with one variable label per earthquake."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache")/("event_interval.dylib" if sys.platform == "darwin" else "event_interval.so")
MODES = ("all", "fixed", "moving")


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
    i = np.ctypeslib.ndpointer(np.int64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.event_curves.argtypes = [ct.c_int64]*2+[i, f, f, f, f]
    lib.event_peaks.argtypes = [ct.c_int64]*2+[i, f, ct.c_int64, i, f, f, f, f]
    lib.event_curves.restype = lib.event_peaks.restype = ct.c_int
    return lib


def vector(x, dtype=float):
    return np.require(x, dtype=dtype, requirements=("C", "A"))


def select(total, mass, forced):
    """Maximize selected total divided by selected mass, including required rows."""
    v, w, required = np.asarray(total, float), np.asarray(mass, float), np.asarray(forced)
    if (v.ndim != 1 or not len(v) or w.shape != v.shape or required.shape != v.shape
            or required.dtype.kind != "b" or not np.isfinite([v, w]).all() or np.any(w <= 0.)):
        raise ValueError("Invalid candidate contributions")
    used = required.copy()
    optional = np.flatnonzero(~required)
    if optional.size:
        order = optional[np.argsort(-v[optional]/w[optional], kind="stable")]
        start = int(not required.any())
        numer = v[required].sum()+np.r_[0., np.cumsum(v[order])]
        denom = w[required].sum()+np.r_[0., np.cumsum(w[order])]
        ratio = numer[start:]/denom[start:]
        k = start+int(np.argmax(ratio))
        used[order[:k]] = True
    value = float(v[used].sum()/w[used].sum())
    if not np.isfinite(value):
        raise ArithmeticError("Invalid maximum")
    return used, value


@dataclass(frozen=True)
class Outcome:
    delta: float
    labels: np.ndarray   # one per sorted event, including the excluded events
    included: np.ndarray
    forced: int
    possible: int


class Curves:
    """On every event precompute the excess loss, continuous with linear pieces."""
    def __init__(self, candidate, baseline, labels, event, threshold, weights=None, *, decimal=0):
        a, b, y = (np.asarray(z, float) for z in (candidate, baseline, labels))
        w = np.ones_like(y) if weights is None else np.asarray(weights, float)
        events = np.asarray(event)
        if (not np.isfinite(threshold) or y.ndim != 1 or not len(y)
                or any(z.shape != y.shape for z in (a, b, w, events))
                or not np.isfinite([a, b, y, w]).all() or np.any(w < 0.)
                or events.dtype.kind not in "iu" or decimal not in (0, 10, 100, 1000)):
            raise ValueError("Expected finite matched reports and integer event ids")
        ids, idx, inv, counts = np.unique(events, return_index=True, return_inverse=True,
                                          return_counts=True)
        if not np.array_equal(y[idx][inv], y):
            raise ValueError("Each event needs one label")
        self.ids, self.inv = ids, inv
        self.n = len(a)
        self.all = np.arange(len(ids), dtype=np.int64)
        self.mass = np.bincount(inv, weights=w)
        if not np.isfinite(self.mass).all() or np.any(self.mass <= 0.):
            raise ValueError("Expected positive finite weight on every event")
        self.threshold = float(threshold)
        self.centers = y[idx]
        self.dist = self.centers-self.threshold
        if decimal:
            codes = np.rint(self.centers*decimal)
            if (not (self.threshold*decimal).is_integer()
                    or np.max(abs(codes/decimal-self.centers)) > 2.e-6):
                raise ValueError("Incompatible label grid")
            self.centers = codes/decimal
            self.dist = (codes-self.threshold*decimal)/decimal
        self.high = self.dist >= 0.
        self.offsets = vector(np.r_[0, np.cumsum(counts)], np.int64)
        self.table = np.empty(6*len(a), float)
        order = np.argsort(inv, kind="stable")
        rc = library().event_curves(self.n, len(ids), self.offsets, vector(a[order]),
                                    vector(b[order]), vector(w[order]), self.table)
        if rc or not np.isfinite(self.table).all():
            raise ArithmeticError(f"Event profiles failed with status {rc}")

    def peaks(self, lo, hi, which=None):
        """Return optimal labels and weighted excess totals on arbitrary intervals."""
        idx = self.all if which is None else np.asarray(which)
        l, u = vector(lo), vector(hi)
        if (idx.ndim != 1 or idx.dtype.kind not in "iu" or idx.shape != l.shape
                or u.shape != l.shape or not np.isfinite([l, u]).all() or np.any(l > u)
                or np.any(idx < 0) or np.any(idx >= len(self.ids))):
            raise ValueError("Invalid subintervals or event indices")
        opt, total = np.empty_like(l), np.empty_like(l)
        if self.table.size != 6*self.n or self.offsets.shape != (len(self.ids)+1,):
            raise ValueError("Invalid event table")
        rc = library().event_peaks(self.n, len(self.ids), self.offsets, self.table,
                                   len(idx), vector(idx, np.int64), l, u, opt, total)
        if rc or not np.isfinite(total).all():
            raise ArithmeticError(f"Event maximization failed with status {rc}")
        return opt, total

    def worst(self, radius, mode, *, right=False):
        """Right limit lets an event exactly at the lower cutoff optionally exit."""
        if not 0. <= radius < np.inf or mode not in MODES:
            raise ValueError("Invalid radius or membership mode")
        if mode == "all":
            ind = self.all
        elif mode == "fixed":
            ind = np.flatnonzero(self.high)
        else:
            ind = np.flatnonzero(self.dist >= -radius)
        if not ind.size:
            raise ValueError("No possible evaluated earthquake")
        y = self.centers[ind]
        l, u = y-radius, y+radius
        mandatory = np.ones(len(ind), bool)
        if mode == "moving":
            d = self.dist[ind]
            mandatory = d > radius if right else d >= radius
            l = np.where(d <= radius, self.threshold, np.maximum(self.threshold, l))
            u = np.where(d == -radius, self.threshold, np.maximum(self.threshold, u))
        opt, v = self.peaks(l, u, ind)
        used, delta = select(v, self.mass[ind], mandatory)
        included = np.zeros(len(self.ids), bool)
        keep = ind[used]
        included[keep] = True
        labels = self.centers-radius
        if mode == "moving":
            # If a real open endpoint rounds onto the cutoff, round it down.
            labels = np.minimum(labels, np.nextafter(self.threshold, -np.inf))
        labels[keep] = opt[used]
        return Outcome(delta, labels, included, int(mandatory.sum()), len(ind))

    def radius(self, mode, maximum=.25, tolerance=1.e-7):
        """Bracket first failure on [0, maximum]. Uses strict improvement for high MAE."""
        if mode not in MODES or not 0. < tolerance <= maximum < np.inf:
            raise ValueError("Invalid search or membership mode")
        def passes(v):
            return v <= 0. if mode == "all" else v < 0.
        low, upper = 0., float(maximum)
        f, g = self.worst(low, mode).delta, self.worst(upper, mode).delta
        if not passes(f):
            return dict(left=0., right=0., low=f, high=f, status="nominal_fail")
        if passes(g):
            return dict(left=maximum, right=maximum, low=g, high=g, status="through_cap")
        if mode == "moving":
            r = self.worst(0., mode, right=True).delta
            if r >= 0.:
                return dict(left=0., right=0., low=f, high=r, status="immediate")
        while upper-low > tolerance:
            mid = low+(upper-low)*.5
            if mid in (low, upper):
                raise ArithmeticError("Radius tolerance exceeds available precision")
            v = self.worst(mid, mode).delta
            if passes(v):
                low, f = mid, v
            else:
                upper, g = mid, v
        return dict(left=low, right=upper, low=f, high=g, status="bracketed")


if __name__ == "__main__":
    build()
