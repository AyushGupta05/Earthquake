"""P156. Predictable control variates for all action pairs with a common safeguard.

Build the dependency-free C++17 kernel with python -m experiments.edge_oracle.
Scores are always relative to the first action, whose gain is exactly zero.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np

SOURCE = Path(__file__).with_name("edge_scan.cpp")
LIBRARY = Path(".cache/edge_scan.dylib" if sys.platform=="darwin" else ".cache/edge_scan.so")
MODES = ("pair", "unguarded", "model", "scalar", "reference", "centered", "tight")
COLS = ("rejected", "correction", "limit", "energy", "time", "pair_inconsistency", "pair_weight")
DOUBLE = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
ORDER = np.ctypeslib.ndpointer(dtype=np.int64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))


def build():
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra",
                    str(SOURCE), "-o", str(LIBRARY)], check=True)


@lru_cache
def library():
    if not LIBRARY.is_file() or LIBRARY.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build with python -m experiments.edge_oracle first")
    func = ct.CDLL(str(LIBRARY.resolve())).edge_scan
    func.argtypes = [ct.c_int]*4+[DOUBLE, DOUBLE, ORDER, DOUBLE, DOUBLE]+[ct.c_double]*3+[DOUBLE]*2
    func.restype = ct.c_int
    return func


def grid(n):
    k = np.arange(int(np.ceil(np.log(4.+4.*np.sqrt(n))**2))+1, dtype=float)
    return np.exp(np.sqrt(k))/4., np.log(2.*(k+1.)*(k+2.))


def radius(n, a, energy, time):
    """B(Q,U) as a real number in sum units."""
    if not a:
        return 0.
    r, logw = grid(n)
    return (2.*a*(1.+r)*(logw+np.log1p(time))+energy/(4.*a*r)).min()


def estimate(actual, supplied, order, envelope, local=None):
    """Compute all variants. The optional local bound is diagnostic only.

    Contributions include n times the normalized weight. envelope is a
    prespecified per-contrast bound before division by sqrt(m). local
    contains one tighter bound for each pair in lexicographic order.
    """
    y, h = (np.require(x, dtype=np.float64, requirements=["C", "A"])
            for x in (actual, supplied))
    ix = np.asarray(order)
    if (y.ndim != 2 or not 1 <= y.shape[0] < 2**31 or not 2 <= y.shape[1] <= 512
            or h.shape != y.shape or y[:, 0].any() or h[:, 0].any()
            or not np.isfinite(y).all() or not np.isfinite(h).all()
            or not 0. < envelope < np.inf):
        raise ValueError("Need bounded gains against the first forecast")
    n, m = y.shape
    if (ix.ndim != 2 or not 1 <= len(ix) < 2**31 or ix.shape[1] != n
            or ix.dtype.kind not in "iu" or not (np.sort(ix, axis=1) == np.arange(n)).all()):
        raise ValueError("Full permutations of the groups required")
    ix = np.require(ix, dtype=np.int64, requirements=["C", "A"])
    if (np.ptp(y, axis=1) > envelope).any() or (np.ptp(h, axis=1) > envelope).any():
        raise ValueError("Contrast outside the planned envelope")
    edges = m*(m-1)//2
    a = envelope*np.sqrt(edges/m)
    ref = envelope*np.sqrt(m-1)
    tight = a
    if local is not None:
        cap = np.asarray(local, float)
        if (cap.shape != (edges,) or not np.isfinite(cap).all()
                or cap.min() < 0. or cap.max() > envelope):
            raise ValueError("Invalid per-edge bound")
        tight = np.sqrt(np.mean(cap**2)*edges/m)
        # A diagnostic bound may depend on all predictors. Check it
        # without materializing the full groups-by-edges tensor.
        i, j = np.triu_indices(m, 1)
        for z in (y,h):
            for start in range(0, n, 1024):
                part = z[start:start+1024]
                if np.any(np.abs(part[:, i]-part[:, j]) > cap+1.e-9*max(1., envelope)):
                    raise ValueError("Invalid realized bound")
    r, logw = grid(n)
    out = np.empty((len(ix), len(MODES), m))
    report = np.empty((len(ix), len(MODES), len(COLS)))
    err = library()(n, m, len(r), len(ix), y, h, ix, r, logw, a, ref, tight, out, report)
    if err or not np.isfinite(out).all() or not np.isfinite(report).all():
        raise ArithmeticError(f"Edge calculation failed ({err})")
    if (report[:, :, 5].min() < -1.e-8 or report[:, :, 5].max() > 1.+1.e-8
            or report[:, :, 6].min() < 0. or report[:, :, 6].max() > 1.+1.e-8):
        raise ArithmeticError("Invalid projection or average coefficient")
    direct = y.mean(0)
    answers = {}
    logs = []
    for k, name in enumerate(MODES):
        raw = report[:, k]
        gap = (raw[:, 1]-raw[:, 2]).max()/n
        if name != "unguarded" and gap > 2.e-9*max(1., envelope):
            raise ArithmeticError("Excess cumulative correction")
        z = direct-(out[:, k]-out[:, k, :1])/n
        if not np.isfinite(z).all() or np.any(z[:, 0]):
            raise ArithmeticError("Invalid score anchor")
        answers[name] = z.mean(0)
        if name == "pair":
            answers["first"] = z[0].copy()
        logs.append(dict(variant=name, groups=n, orders=len(ix), max_gap=gap,
                         **dict(zip(COLS,raw.mean(0)))))
    answers["direct"] = direct
    answers["supplied"] = h.mean(0)
    return answers, logs


if __name__ == "__main__":
    build()
