"""P164–167. Exact conditional variance and panels under uniform histogram bins."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.assignment import F
from experiments.exchange_numeric import posterior


SOURCE = Path(__file__).with_name("excess_scan.cpp")
LIBRARY = Path(".cache/excess_scan.dylib" if sys.platform == "darwin" else ".cache/excess_scan.so")


def build():
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra",
                    str(SOURCE), "-o", str(LIBRARY)], check=True)


@lru_cache
def library():
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build with python -m experiments.excess_core first")
    fn = ct.CDLL(str(LIBRARY.resolve())).excess_scan
    fn.argtypes = [ct.c_int64]*4+[ct.c_double]*3+[F]*10
    fn.restype = ct.c_int
    return fn


@dataclass(frozen=True)
class Panels:
    gains: np.ndarray
    squares: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    envelope: float
    n: int


def panels(law, y, weights, actions, t, uniform, expected=None):
    """Weighted data followed by simulated panels. Weights have mean one.

    Expected, if supplied, must equal posterior(law, actions, t). The main
    program supplies it to avoid repeated integration on identical inputs.
    """
    if expected is None:
        expected = posterior(law, actions, t)
    y, w, q, p, cdf, expected, uniform = [
        np.require(a, dtype=np.float64, requirements=["C", "A"])
        for a in (y, weights, actions, law.p, law.cdf, expected, uniform)]
    n, k = law.n, law.k
    if (n < 1 or k < 1 or y.shape != (n,) or w.shape != (n,) or np.any(w <= 0.)
            or not np.isclose(w.mean(), 1., rtol=1.e-10, atol=1.e-12)
            or q.ndim != 2 or q.shape[0] != n or q.shape[1] < 2
            or expected.shape != (n, 2, q.shape[1]) or np.any(expected[:, :, 0])
            or uniform.ndim != 2 or uniform.shape[1] != n
            or np.any((uniform < 0.) | (uniform >= 1.))
            or p.shape != (n, k) or cdf.shape != (n, k+1) or np.any(p < 0.)
            or not all(np.isfinite(v).all() for v in
                       (y, w, q, t, p, cdf, expected, uniform))):
        raise ValueError("Invalid array for gain evaluation")
    states, m = len(uniform)+1, q.shape[1]
    out = np.empty((states, 2, m))
    sq = np.empty((states, 2))
    v = np.empty(2)
    code = library()(n, m, k, states, law.lower, law.width, float(t),
                     y, w, q, p, cdf, expected, uniform, out, sq, v)
    if code or not all(np.isfinite(a).all() for a in (out, sq, v)):
        raise ArithmeticError(f"Panel evaluation failed ({code})")
    if np.any(out[:, :, 0]) or np.any(v < 0.) or np.any(sq < 0.):
        raise ArithmeticError("Invalid measured gains or variance")
    mean = np.average(expected, axis=0, weights=w)
    # Center relative to candidate 0 first to handle exactly constant menus.
    diff = q-q[:, [0]]
    a = float(np.max(w*np.linalg.norm(diff-diff.mean(1, keepdims=True), axis=1)))
    if np.any(sq > n*a*a*(1.+1.e-10)+1.e-16):
        raise ArithmeticError("Second moment exceeds range of actions")
    return Panels(out, sq, mean, v, a, n)


def strata(law, y, length, seed):
    """Independent conditional draws for the remaining strata, shape (L-1,n).

    The actual observation is retained at column zero in the extended panel.
    Stratum labels for simulated entries are shuffled independently per row.
    UniformBins is continuous. Any observations outside its support enter the
    nearest end stratum and keep their true value in the measured panel.
    """
    if not isinstance(length, (int, np.integer)) or length < 1:
        raise ValueError("Invalid number of strata")
    index = np.floor(law.prob(y)*length).astype(int).clip(0, length-1)
    rng = np.random.default_rng(seed)
    jitter = rng.random((law.n, length))
    perm = rng.permuted(np.broadcast_to(np.arange(length-1), (law.n, length-1)), axis=1)
    perm += (perm >= index[:, None])
    q = (perm+np.take_along_axis(jitter, perm, axis=1))/length
    # Preserve the half-open interval against roundoff at the rightmost edge.
    return np.minimum(q, np.nextafter(1., 0.)).T.copy()


if __name__ == "__main__":
    build()
