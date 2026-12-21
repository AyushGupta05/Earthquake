"""P102. Allow error increases up to a fraction of reference underprediction."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.continuum import INTS, POLICIES, Profile, paired
from experiments.price_core import VEC
from experiments.scale_rule import _geometry


SOURCE = Path(__file__).with_suffix(".cpp")
CLOCK = SOURCE.with_name("expiry.hpp")
LIB = Path(".cache/miss_budget"+(".dylib" if sys.platform == "darwin" else ".so"))


def build():
    LIB.parent.mkdir(exist_ok=True, parents=True)
    path = LIB.with_name(f"pending-{os.getpid()}-{LIB.name}")
    subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-Wall", "-Wextra",
                    str(SOURCE), "-o", str(path)], check=True)
    path.replace(LIB)


@lru_cache(None)
def native():
    if not LIB.is_file() or LIB.stat().st_mtime < max(f.stat().st_mtime for f in (SOURCE, CLOCK)):
        raise RuntimeError("Build first with python -m experiments.miss_budget")
    lib = ct.CDLL(str(LIB.resolve()))
    lib.allowance_fit.argtypes = [ct.c_int]*3+[ct.c_double]*3+[VEC]*5+[INTS, VEC, VEC, INTS]
    lib.allowance_fit.restype = ct.c_int
    return lib


def train(r, u, y, w, size, eta, cap=1., lipschitz=2., eps=.05, kind="all"):
    _, s = _geometry([0., 1.], cap, lipschitz, eps)
    r, u = paired(r, u, cap, s)
    y, w, size = [np.require(a, dtype=float, requirements=["C", "A"]) for a in (y, w, size)]
    if (any(a.shape != r.shape for a in (y, w, size)) or not np.isfinite([y, w, size]).all()
            or not 0. <= eta <= 1.e3 or kind not in POLICIES or not 0. < w.sum() < np.inf
            or (w < 0.).any() or (size < 1.).any() or (np.floor(size) != size).any()
            or len(r) >= 2**28):
        raise ValueError("Need a nonnegative allowance, counts and aligned, weighted observations")
    w = w/w.sum()
    n, ix = np.unique(size, return_inverse=True)
    at, values, info = np.empty_like(r), np.empty_like(r), np.zeros(3, np.int32)
    count = native().allowance_fit(len(r), len(n), POLICIES.index(kind), s, eps, eta,
                                    r, u, y, w, n, ix.astype(np.int32), at, values, info)
    if count < 0:
        raise ArithmeticError("Allowance sweep failed with code "+str(count))
    return Profile(at[:count], values[:count], cap, lipschitz), dict(
        queries=int(info[0]), trims=int(info[1]), peak=int(info[2]), resets=count)


if __name__ == "__main__":
    build()
