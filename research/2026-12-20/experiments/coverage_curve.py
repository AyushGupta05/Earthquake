"""Robust paired-loss curves for one proposed direction under unequal group coverage."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np


SOURCE = Path(__file__).with_suffix(".cpp")
LIBRARY = Path(".cache/coverage_curve"+(".dylib" if sys.platform=="darwin" else ".so"))
INTEGER = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
VECTOR = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
MODES = {"all":0, "rows":1, "events":2}


def build():
    LIBRARY.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra",
                    str(SOURCE), "-o", str(LIBRARY)], check=True)


@lru_cache
def scanner():
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
        raise RuntimeError("First build with python -m experiments.coverage_curve")
    fn = ct.CDLL(str(LIBRARY.resolve())).coverage
    fn.argtypes = [ct.c_int, VECTOR, VECTOR, INTEGER, ct.c_double, ct.c_int, VECTOR, VECTOR, VECTOR]
    fn.restype = ct.c_int
    return fn


@dataclass
class Envelope:
    initial: float
    limit: float
    peak: float
    knots: np.ndarray
    jumps: np.ndarray

    def value(self, s):
        """Vectorized curve evaluation with no dense queries-by-rows array."""
        x = np.asarray(s, dtype=float)
        if not (np.isfinite(x).all() and (x>=0.).all() and (x<=1.).all()):
            raise ValueError("Expected step on [0,1]")
        j = np.searchsorted(self.knots, x)
        a = self.initial-np.r_[0., np.cumsum(self.jumps)][j]
        b = np.r_[0., np.cumsum(self.jumps*self.knots)][j]
        return a*x + b


class Leaf:
    """Costs normalized to unit movement weight, not to unit row count."""
    def __init__(self, u, mass, size):
        u, mass, size = map(np.asarray, (u, mass, size))
        if (u.ndim!=1 or len(u)==0 or len(u)>100_000_000 or mass.shape!=u.shape or size.shape!=u.shape
                or not np.isfinite(u).all() or not np.isfinite(mass).all() or not np.isfinite(size).all()
                or (u<0).any() or (u>1).any() or (mass<0).any() or mass.max()<=0.
                or (size<1).any() or (size>np.iinfo(np.int32).max).any() or (size!=np.floor(size)).any()):
            raise ValueError("Invalid exposure curve")
        order = np.argsort(size, kind="stable")[::-1]
        self.n = np.ascontiguousarray(size[order], dtype=np.int32)
        self.u = np.ascontiguousarray(u[order], dtype=float)
        w = np.ascontiguousarray(mass[order], dtype=float)
        w /= w.max()
        self.mass = w/w.sum()

    def envelope(self, margin=.06, kind="all"):
        if kind not in MODES or not 0. <= margin <= 1.:
            raise ValueError("Unknown profile or invalid margin")
        n = len(self.u)
        keys, changes = np.empty(2*n), np.empty(2*n)
        info = np.empty(3)
        used = scanner()(n, self.u, self.mass, self.n, margin, MODES[kind], info, keys, changes)
        if (not 0 <= used < 2*n or not np.isfinite(info).all()
                or not 0. <= info[1] <= 1. or not 0. <= info[2] <= 1.):
            raise ValueError("Invalid coverage solution")
        return Envelope(*info, keys[:used], changes[:used])

    def steps(self):
        main = self.envelope()
        plain = self.envelope(0.)
        rows = self.envelope(kind="rows").limit
        events = self.envelope(kind="events").limit
        ends = min(rows, events)
        if main.limit > ends+1.e-7 or main.limit > plain.limit+1.e-7:
            raise ArithmeticError("Non-nested feasible steps")
        return np.array([main.limit, rows, events, ends, plain.limit, plain.peak])


if __name__=="__main__":
    build()
