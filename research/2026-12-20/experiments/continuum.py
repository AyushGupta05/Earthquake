"""P100. Greatest empirical correction under every monotone change of scale."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.price_core import VEC
from experiments.scale_rule import _geometry


SOURCE = Path(__file__).with_suffix(".cpp")
CLOCK = SOURCE.with_name("expiry.hpp")
LIB = Path(".cache/continuum"+(".dylib" if sys.platform == "darwin" else ".so"))
INTS = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
POLICIES = ("row", "endpoints", "all")


def build():
    LIB.parent.mkdir(exist_ok=True, parents=True)
    path = LIB.with_name(f"pending-{os.getpid()}-{LIB.name}")
    subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-Wall", "-Wextra",
                    str(SOURCE), "-o", str(path)], check=True)
    path.replace(LIB)


@lru_cache(None)
def native():
    if not LIB.is_file() or LIB.stat().st_mtime < max(f.stat().st_mtime for f in (SOURCE, CLOCK)):
        raise RuntimeError("Build first using python -m experiments.continuum")
    lib = ct.CDLL(str(LIB.resolve()))
    lib.continuous_fit.argtypes = [ct.c_int]*3+[ct.c_double]*2+[VEC]*5+[INTS, VEC, VEC, INTS]
    lib.continuous_fit.restype = ct.c_int
    return lib


def paired(r, u, cap, slope):
    r, u = [np.require(x, dtype=float, requirements=["C", "A"]) for x in (r, u)]
    if (r.ndim != 1 or not len(r) or u.shape != r.shape or not np.isfinite([r, u]).all()
            or (r > u).any() or np.any(u-r > cap+8.*np.finfo(float).eps*np.maximum(1., abs(u)))
            or np.any(slope*(u-r) >= 1.)):
        raise ValueError("Use finite ordered forecasts on the stated strip")
    return r, u


@dataclass(frozen=True)
class Profile:
    # For z strictly above at[j], the fraction is initially right[j].
    at: np.ndarray
    right: np.ndarray
    cap: float
    lipschitz: float

    def __post_init__(self):
        _, s = _geometry([0., 1.], self.cap, self.lipschitz, 0.)
        a, q = [np.array(x, float, copy=True) for x in (self.at, self.right)]
        if (a.ndim != 1 or q.shape != a.shape or not np.isfinite([a, q]).all()
                or np.any(np.diff(a) <= 0.) or (q < 0.).any() or (q > 1.).any()
                or np.any(np.diff(q) > s*np.diff(a)+1.e-12)):
            raise ValueError("Invalid left-continuous crossing profile")
        # Remove microscopic upward jumps from the conversion to float64.
        for j in range(1, len(q)):
            q[j] = min(q[j], q[j-1]+s*(a[j]-a[j-1]))
        if not np.isfinite(s*np.diff(a)).all():
            raise ValueError("Overflow on the magnitude axis")
        a.setflags(write=False)
        q.setflags(write=False)
        object.__setattr__(self, "at", a)
        object.__setattr__(self, "right", q)

    @property
    def slope(self):
        return (1.-1./self.lipschitz)/self.cap

    def export(self):
        return dict(protocol=100, at=self.at.tolist(), right=self.right.tolist(),
                    cap=float(self.cap), lipschitz=float(self.lipschitz))

    @classmethod
    def restore(cls, obj):
        if obj["protocol"] != 100:
            raise ValueError("Incorrect method")
        return cls(*(obj[k] for k in ("at", "right", "cap", "lipschitz")))

    def fraction(self, z):
        z = np.asarray(z, float)
        if not np.isfinite(z).all():
            raise ValueError("Expected finite thresholds")
        if not len(self.at):
            return np.ones_like(z)
        j = np.searchsorted(self.at, z, side="left")-1
        k = np.maximum(j, 0)
        return np.where(j < 0, 1., np.minimum(1., self.right[k]+self.slope*(z-self.at[k])))

    def predict(self, r, u):
        r, u = paired(r, u, self.cap, self.slope)
        m = len(self.at)
        if m == 0:
            return u.copy()
        slope = self.slope
        d = u-r
        left = np.r_[1., np.minimum(1., self.right[:-1]+slope*np.diff(self.at))]
        lo, hi = np.zeros(len(r), int), np.full(len(r), m, int)
        for _ in range(m.bit_length()):
            mid = (lo+hi)//2
            j = np.minimum(mid, m-1)
            reached = r+d*left[j] >= self.at[j]
            lo = np.where((lo < hi) & reached, mid+1, lo)
            hi = np.where(~reached, mid, hi)
        # The report lies between reset lo-1 and reset lo, including either end.
        k = np.maximum(lo-1, 0)
        start = self.at[k]
        upper = np.where(lo == m, u, self.at[np.minimum(lo, m-1)])
        point = r+d*((self.right[k]+slope*(r-start))/(1.-d*slope))
        value = np.where(lo == 0, u, np.maximum(start, point))
        return np.clip(np.minimum(value, upper), r, u)


def train(r, u, y, w, size, cap=1., lipschitz=2., eps=.05, kind="all"):
    _, s = _geometry([0., 1.], cap, lipschitz, eps)
    r, u = paired(r, u, cap, s)
    y, w, size = [np.require(x, dtype=float, requirements=["C", "A"]) for x in (y, w, size)]
    if (kind not in POLICIES or any(a.shape != r.shape for a in (y, w, size))
            or not np.isfinite([y, w, size]).all() or (w < 0.).any() or not 0. < w.sum() < np.inf
            or (size < 1.).any() or (np.floor(size) != size).any() or len(r) >= 2**28):
        raise ValueError("Aligned labels, nonnegative weights and event counts required")
    n, ix = np.unique(size, return_inverse=True)
    at, values = np.empty_like(r), np.empty_like(r)
    info = np.zeros(3, np.int32)
    count = native().continuous_fit(len(r), len(n), POLICIES.index(kind), s, eps, r, u, y, w,
                                    n, ix.astype(np.int32), at, values, info)
    if count < 0:
        raise ArithmeticError("Failed scale sweep with code "+str(count))
    result = Profile(at[:count], values[:count], cap, lipschitz)
    return result, dict(events=int(info[0]), trims=int(info[1]), peak=int(info[2]), resets=count)


if __name__ == "__main__":
    build()
