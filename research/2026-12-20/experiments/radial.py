"""P263. Conditional MAE change under central probability and sequence constraints."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from experiments.event_interval import vector


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache")/("radial.dylib" if sys.platform == "darwin" else "radial.so")
CLASSES = {"all":0, "low":-1, "high":1}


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
    lib.radial_score.argtypes = [ct.c_int64]*3+[i, i]+[f]*4+[ct.c_double]*3+[ct.c_int]*2+[f, f]
    lib.radial_score.restype = ct.c_int
    return lib


@dataclass(frozen=True)
class Result:
    value: float
    gradient: np.ndarray
    used: float
    forced: float
    possible: float
    pieces: int
    iterations: int
    replay: float
    residual: float


class Population:
    """Reuse the grouping, baseline and uncertainty parameters across many actions."""
    def __init__(self, baseline, centers, event, sequence, weights, threshold, radius, *,
                 gamma=1.25, hard=False, separate=False):
        b, c, w = (np.asarray(v, float) for v in (baseline, centers, weights))
        e, g = np.asarray(event), np.asarray(sequence)
        if (b.ndim != 1 or not len(b) or any(v.shape != b.shape for v in (c, w, e, g))
                or any(v.dtype.kind not in "iu" for v in (e, g)) or np.any(w <= 0.)
                or not np.isfinite([b, c, w]).all() or not np.isfinite(threshold)
                or not 0. <= radius < np.inf or not 1. <= gamma < np.inf):
            raise ValueError("Expected a finite population with positive weights and integer groups")
        _, ix, inv, counts = np.unique(e, return_index=True, return_inverse=True, return_counts=True)
        if not np.array_equal(c, c[ix][inv]) or not np.array_equal(g, g[ix][inv]):
            raise ValueError("Each event needs a single label and sequence")
        if separate:
            ix = inv = np.arange(len(e))
            counts = np.ones(len(e), int)
        self.order = np.argsort(inv, kind="stable")
        self.offsets = vector(np.r_[0, np.cumsum(counts)], np.int64)
        seq, ids = np.unique(g[ix], return_inverse=True)
        self.groups, self.sequence = len(seq), vector(ids, np.int64)
        self.c, self.b = vector(c[ix]), vector(b[self.order])
        self.w = vector(w[self.order]/w.sum())
        if not np.isfinite(self.w).all() or np.any(self.w <= 0.):
            raise ArithmeticError("Invalid normalized weights")
        self.t, self.radius, self.gamma, self.hard = threshold, radius, gamma, bool(hard)

    def worst(self, action, kind):
        """Return None when no positive lower bound on class mass is available."""
        a = np.asarray(action, float)
        if kind not in CLASSES or a.shape != self.b.shape or not np.isfinite(a).all():
            raise ValueError("Unrecognized class or invalid forecasts")
        if (self.offsets.shape != (len(self.c)+1,) or self.sequence.shape != self.c.shape
                or self.w.shape != self.b.shape or self.order.shape != self.b.shape):
            raise ValueError("Invalid grouped population")
        out, grad = np.empty(8, float), np.empty_like(a)
        status = library().radial_score(len(a), len(self.c), self.groups, self.offsets, self.sequence,
                  vector(a[self.order]), self.b, self.w, self.c, self.t, self.radius,
                  self.gamma, int(self.hard), CLASSES[kind], out, grad)
        if status == 3:
            return None
        if (status or not np.isfinite(out).all() or not np.isfinite(grad).all()
                or not 0. < out[2] <= out[3]+1.e-10 or out[1] < out[2]-1.e-10
                or out[1] > self.gamma*out[3]+1.e-10 or abs(grad).sum() > 1.+1.e-10
                or out[6] > 1.e-10 or out[7] > 1.e-12):
            raise ArithmeticError(f"Unverified radial maximization, status {status}")
        result = np.empty_like(grad)
        result[self.order] = grad
        return Result(float(out[0]), result, *map(float, out[1:4]), int(out[4]), int(out[5]),
                      float(out[6]), float(out[7]))


if __name__ == "__main__":
    build()
