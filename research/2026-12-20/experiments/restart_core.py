"""Native batched P170-172 kernels. See restart.trace for reference updates."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.restart import RULES, inputs, radius


SOURCE = Path(__file__).with_name("restart_scan.cpp")
LIBRARY = Path(".cache/restart_scan.dylib" if sys.platform == "darwin" else
               ".cache/restart_scan.so")
F = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
I = np.ctypeslib.ndpointer(dtype=np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))
DIAGNOSTICS = ("measured", "paused", "resumed", "distance")


def build():
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                    "-shared", "-Wall", "-Wextra", str(SOURCE), "-o", str(LIBRARY)],
                   check=True)


@lru_cache
def library():
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build with python -m experiments.restart_core first")
    lib = ct.CDLL(str(LIBRARY.resolve()))
    lib.restart_scan.argtypes = [ct.c_int64]*3+[F, F, F, I, F, F]
    lib.menu_scan.argtypes = [ct.c_int64]*3+[ct.c_double]*3+[F, F, F, F]
    lib.restart_scan.restype = lib.menu_scan.restype = ct.c_int
    return lib


def menu_variance(f, actions, threshold, expected):
    """Trace in centered coordinates. Last axis is [sharp, exact histogram]."""
    q, p, e = (np.require(a, dtype=np.float64, requirements=["C", "A"])
               for a in (actions, f.p, expected))
    if (q.ndim != 2 or q.shape[1] < 2 or q.shape[0] != f.n
            or p.shape != (f.n, f.k) or e.shape != (f.n, 2, q.shape[1])
            or not np.isfinite([f.lower, f.width, threshold]).all() or f.width <= 0.
            or not all(np.isfinite(a).all() for a in (q, p, e))
            or (p < 0.).any() or not np.allclose(p.sum(1), 1., atol=1.e-11, rtol=0.)):
        raise ValueError("Check histograms, menu and expected gain array")
    out = np.empty((f.n, 2, 2))
    err = library().menu_scan(*q.shape, f.k, f.lower, f.width, threshold, q, p, e, out)
    if err or not np.isfinite(out).all() or out.min() < -1.e-12:
        raise ArithmeticError(f"Menu integration failed ({err})")
    if np.any(out[:, :, 0]+1.e-11*(1.+out[:, :, 0]) < out[:, :, 1]):
        raise ArithmeticError("Menu law did not dominate histogram variance")
    return np.maximum(out, 0.)


def scan(observed, supplied, variance, order):
    """Return estimates and diagnostics in order by permutation, rule and column."""
    y, h, v = inputs(observed, supplied, variance)
    ix = np.asarray(order)
    n, d = y.shape
    if (ix.ndim != 2 or not len(ix) or ix.shape[1] != n or ix.dtype.kind not in "iu"
            or not np.array_equal(np.sort(ix, axis=1), np.broadcast_to(np.arange(n), ix.shape))):
        raise ValueError("Need one or more permutations of the original row indices")
    ix = np.require(ix, dtype=np.int64, requirements=["C", "A"])
    out = np.empty((len(ix), len(RULES), d))
    stats = np.empty((len(ix), len(RULES), len(DIAGNOSTICS)))
    err = library().restart_scan(n, d, len(ix), y, h, v, ix, out, stats)
    if err or not np.isfinite(out).all() or not np.isfinite(stats).all():
        raise ArithmeticError(f"Restart scan failed ({err})")
    # Independent pathwise check of both hard rules and the primary rule.
    s = np.einsum("ij,ij->", y, y)
    limits = dict(main=min(radius(s, n, .125), np.sqrt(8.*v[:, 0].sum())),
                  fixed=radius(s, n, .25), adaptive=radius(s, n, 1., True),
                  root=np.sqrt(s))
    for key, limit in limits.items():
        if stats[:, RULES.index(key), 3].max() > limit+2.+n*2.e-10:
            raise ArithmeticError(f"Exceeded movement bound for {key}")
    return out+h.sum(0), stats


if __name__ == "__main__":
    build()
