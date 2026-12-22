"""P271. Couple estimated stop-loss values and an inclusive cutoff probability."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from experiments.mean_intervals import Curve
from experiments.threshold_means import finite


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache")/("mean_repair.dylib" if sys.platform == "darwin" else "mean_repair.so")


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
    f = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    i = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.repair.argtypes = [ct.c_size_t, ct.c_int, f, f, f, f, i, f, f, f, f]
    lib.repair.restype = ct.c_int
    return lib


@dataclass(frozen=True)
class Interval:
    x: np.ndarray
    cut: np.ndarray
    mean: np.ndarray
    shaped: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    survival: np.ndarray
    radius: np.ndarray
    width: np.ndarray

    def decision(self, anchor, blend=.5):
        if not 0. <= blend <= 1. or anchor.shape != self.mean.shape or not np.isfinite(anchor).all():
            raise ValueError("Invalid location or interpolation")
        c = (1.-blend)*self.lower+blend*self.upper
        return Curve(self.x, self.cut, anchor, self.mean, c, self.survival)


def repair(x, cut, mean, cost, survival):
    x, mean, cost, survival = (np.require(v, dtype=float, requirements=["C", "A"])
                               for v in (x, mean, cost, survival))
    cut = np.asarray(cut)
    finite(x, mean, cost, survival)
    if (x.ndim != 2 or len(x) == 0 or x.shape[1] < 3 or x.shape[1] >= 2**31
            or x.shape != cost.shape or mean.shape != (len(x),) or mean.shape != survival.shape
            or cut.shape != mean.shape or cut.dtype.kind not in "iu" or np.any(cut < 1)
            or np.any(cut >= x.shape[1]-1) or np.any(x[:, 1:] < x[:, :-1])
            or np.any((mean < x[:, 0]) | (mean > x[:, -1]))
            or np.any((survival < 0.) | (survival > 1.))):
        raise ValueError("Invalid support, threshold or conditional statistics")
    cut = np.require(cut, dtype=np.int32, requirements=["C", "A"])
    a, l, h = (np.empty_like(x) for _ in range(3))
    info = np.empty((len(x), 3))
    rc = library().repair(len(x), x.shape[1], x, cost, mean, survival, cut, a, l, h, info)
    if rc:
        raise ValueError("The cutoff must be interior to the distinct nodes")
    finite(a, l, h, info)
    s, radius, w = info.T
    return Interval(x, cut, mean, a, l, h, s, radius, w)


def from_curve(curve):
    return repair(curve.x, curve.index, curve.mu, curve.calls, curve.high)


def violations(interval, initial):
    """Return errors in value units. Avoid differentiating across nearly coincident nodes."""
    q = interval
    x = q.x
    diff = np.diff(x)
    row = np.arange(len(x))
    d = x-x[row, q.cut][:, None]
    checks = [abs(q.survival-initial)*q.width-q.radius, q.lower-q.upper,
              -q.radius, -q.survival, q.survival-1.]
    for g in (q.lower, q.upper):
        checks.extend([abs(g[:, 0]-q.mean+x[:, 0]), abs(g[:, -1]),
                       abs(g-q.shaped)-q.radius[:, None],
                       g[row, q.cut][:, None]-d*q.survival[:, None]-g,
                       np.diff(g), -np.diff(g)-diff])
        # Use distinct neighbors for repeated grid entries.
        for i in range(1, x.shape[1]-1):
            left = np.where(x[:, :i] < x[:, i:i+1], np.arange(i), 0).max(axis=1)
            right = np.where(x[:, i+1:] > x[:, i:i+1], np.arange(i+1, x.shape[1]),
                             x.shape[1]-1).min(axis=1)
            u, v = x[row, left], x[row, right]
            beta = np.divide(x[:, i]-u, v-u, out=np.zeros(len(x)), where=v > u)
            checks.append(g[:, i]-(1.-beta)*g[row, left]-beta*g[row, right])
    finite(*checks)
    return max(0., max(float(np.max(v)) for v in checks))


if __name__ == "__main__":
    build()
