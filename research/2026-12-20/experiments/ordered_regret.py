"""P236. Test whether a robust forecast can move down at a higher price."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import subprocess
import sys

import numpy as np


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache")/("ordered_regret.dylib" if sys.platform == "darwin" else "ordered_regret.so")
RULES = ("sum", "max", "two")


def build():
    LIB.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                    "-shared", "-Wall", "-Wextra", str(SOURCE), "-o", str(LIB)], check=True)


@lru_cache
def library():
    if not LIB.exists() or LIB.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        build()
    lib = ct.CDLL(str(LIB.resolve()))
    f = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    i = np.ctypeslib.ndpointer(np.int64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.ordered_regret.argtypes = [ct.c_int64]*4+[f, i, f, f]
    lib.ordered_regret.restype = ct.c_int
    return lib


def scan(probability, cuts, prices):
    """Output in bin-index units. Layout is row, cut, price, normalization, rule."""
    p = np.ascontiguousarray(probability, dtype=float)
    t = np.asarray(cuts)
    k = np.ascontiguousarray(prices, dtype=float)
    if (p.ndim != 3 or not len(p) or p.shape[1] != 5 or not 2 <= p.shape[2] <= 256 or
            np.any(p < 0.) or not np.isfinite(p).all() or
            t.ndim != 1 or not len(t) or not np.issubdtype(t.dtype, np.integer) or
            np.any((t < 0) | (t > p.shape[2])) or
            k.ndim != 1 or not len(k) or np.any((k < 1.) | (k > 256.)) or
            not np.isfinite(k).all() or np.any(np.diff(k) <= 0.)):
        raise ValueError("Need five aligned histograms, cut indices and increasing prices")
    z = p.sum(axis=2, keepdims=True)
    if (z <= 0.).any() or not np.isfinite(z).all():
        raise ValueError("Expected positive probability in every model")
    p = p/z
    t = np.ascontiguousarray(t, np.int64)
    out = np.empty((len(p), len(t), len(k), 2, len(RULES)))
    status = library().ordered_regret(len(p), p.shape[2], len(t), len(k), p.ravel(),
                                      t, k, out.ravel())
    if status or not np.isfinite(out).all() or out.min() < 0. or out.max() > p.shape[2]-1:
        raise ArithmeticError("Invalid ordered-regret result")
    return out


def segment(low, high):
    a, b = np.asarray(low, float), np.asarray(high, float)
    if (a.shape != b.shape or a.ndim != 2 or np.any(a < 0.) or np.any(b < 0.) or
            not np.isfinite([a, b]).all() or np.any(a.sum(axis=1) <= 0.) or
            np.any(b.sum(axis=1) <= 0.)):
        raise ValueError("Expected two batches of probabilities")
    a = a/a.sum(axis=1, keepdims=True)
    b = b/b.sum(axis=1, keepdims=True)
    w = np.linspace(0., 1., 5)[None, :, None]
    return (1.-w)*a[:, None, :]+w*b[:, None, :]


if __name__ == "__main__":
    build()
