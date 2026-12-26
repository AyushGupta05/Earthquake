"""P188. Compiled evaluation for factors between 1/32 and 32."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.resolvent import _matrix, gauss, grid, relative_bound

SOURCE = Path(__file__).with_name("resolvent_scan.cpp")
LIBRARY = Path(".cache/resolvent_scan.dylib" if sys.platform == "darwin"
               else ".cache/resolvent_scan.so")
F = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
CAP = 1.e8


def build():
    LIBRARY.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
                    "-shared", "-Wall", "-Wextra", str(SOURCE), "-o", str(LIBRARY)],
                   check=True)


@lru_cache
def library():
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime_ns < SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build with python -m experiments.resolvent_native first")
    lib = ct.CDLL(str(LIBRARY.resolve()))
    lib.resolvent_scan.argtypes = [ct.c_int64]*3+[ct.c_double]+[F]*5
    lib.resolvent_scan.restype = ct.c_int
    return lib


def integrate(factors, *, midpoint=False, exact=False):
    """Capped integrals for each deletion and the complete panel.

    The complete-panel control increases the polynomial degree by one.
    Reuse those nodes on the omitted panels, retaining the older, conservative
    tolerance for their budget adjustment. No positivity claim for zero inputs
    is needed as the odds ratios used here lie in [1/16,16].
    """
    a = np.require(_matrix(factors).T, dtype=np.float64, requirements=["C", "A"])
    columns, n = a.shape
    if midpoint:
        u, v, p = (np.array([k], dtype=float) for k in (.5, .5, 1.))
    else:
        m = grid(n, exact).count
        if n > 1 and relative_bound(n-1, m) > grid(n-1, exact).error:
            raise ArithmeticError("Unexpected increase in quadrature error")
        nodes, left, weights = gauss(m)
        order = np.argsort(np.abs(nodes-.5), kind="stable")
        u, v, p = nodes[order], left[order], weights[order]
    out = np.empty((columns, n+1), dtype=float)
    code = library().resolvent_scan(n, columns, len(p), CAP, a, u, v, p, out)
    if code == 3:
        raise ValueError("Factors outside the supported range")
    if code or not ((out >= 0.) & (out <= CAP)).all() or (not midpoint and (out == 0.).any()):
        raise ArithmeticError(f"Invalid integral (code {code})")
    if n == 1:
        out[:, 0] = 1.
    return out[:, :n].T, out[:, -1]


if __name__ == "__main__":
    build()
