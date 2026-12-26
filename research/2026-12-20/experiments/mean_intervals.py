"""P269. A conditional mean inverse on action intervals with continuous outcomes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments import threshold_means as tm
from experiments import mean_stack as ms
from experiments.landmark import block_split


POSITIVE = np.array([.05, .1, .15, .25, .35, .5, .7, 1., 1.5, 2., 3., 20.])
OFFSETS = np.r_[-POSITIVE[::-1], 0., POSITIVE]
RATIO = 2.**(np.arange(17)/2.)
K = 4.
MODES = ("inverse", "forward", "direct", "survival")


def grid(anchor, threshold):
    shift = threshold-anchor
    tm.finite(anchor, threshold)
    if (np.ndim(threshold) or anchor.ndim != 1 or not len(anchor)
            or (abs(shift) >= OFFSETS[-1]).any()):
        raise ValueError("Expected a finite decision threshold inside each action grid")
    x = np.sort(np.column_stack((np.broadcast_to(OFFSETS, (len(shift), len(OFFSETS))), shift)))
    return x, np.searchsorted(OFFSETS, shift)


def training_targets(z, lo, hi):
    """Weight and response for the stop-loss secant. The residual z is unrounded."""
    tm.finite(z, lo, hi)
    if z.ndim != 1 or lo.shape != z.shape or hi.shape != z.shape or (hi < lo).any():
        raise ValueError("Inconsistent interval regression targets")
    v = np.divide(z-lo, hi-lo, out=(z >= hi).astype(float), where=hi > lo)
    v = np.clip(v, 0., 1.)
    d = 1.+(K-1.)*v
    return v, d, (z+(K-1.)*(hi*v+np.maximum(z-hi, 0.)))/d


def estimate(train, held, y, w, group, t):
    b, x = train
    anchor, future = held
    z = y-b
    if (y.shape != b.shape or w.shape != y.shape or group.shape != y.shape
            or len(x) != len(y) or len(future) != len(anchor) or np.any(abs(z) > OFFSETS[-1])):
        raise ValueError("Calibration record outside support or missing")
    u, _ = grid(b, t)
    split = block_split(group)
    def regress(target, weights):
        return np.concatenate(ms.cross(x, future, target, weights, split))
    n = len(y)+len(anchor)
    means = np.empty((n, len(OFFSETS)))
    probability = np.empty_like(means)
    for i in range(len(OFFSETS)):
        v, d, response = training_targets(z, u[:, i], u[:, i+1])
        means[:, i] = regress(response, w*d)
        probability[:, i] = regress(v, w)
    inclusive = regress((y >= t).astype(float), w)
    return dict(means=means, probability=probability, inclusive=inclusive)


def sweep(x, mu, m):
    """Variable grids can have one repeated point at the high cutoff."""
    if (x.shape != (len(mu), m.shape[1]+1) or m.shape[0] != len(mu)
            or np.any(x[:, 1:] < x[:, :-1])):
        raise ValueError("Invalid row-wise grid or regression panel")
    tm.finite(x, mu, m)
    z = np.empty_like(x, dtype=float)
    z[:, 0] = K*(mu-x[:, 0])
    ratio = np.empty(len(mu))
    for i in range(m.shape[1]):
        lo, hi, v = x[:, i], x[:, i+1], m[:, i]
        ratio[:] = hi == lo
        np.divide(v-hi, v-lo, out=ratio, where=v > hi)
        z[:, i+1] = ratio*z[:, i]
    neg = x[:, -1]-mu
    z[:, -1] -= neg
    for i in reversed(range(m.shape[1])):
        lo, hi, v = x[:, i], x[:, i+1], m[:, i]
        ratio[:] = hi == lo
        np.divide(lo-v, hi-v, out=ratio, where=v < lo)
        neg = ratio*neg
        z[:, i] -= neg
    C = (z+x-mu[:, None])/(K-1.)
    C = np.clip(C, np.maximum(mu[:, None]-x, 0.), x[:, -1:]-x)
    return z, C


def integral(x, probability):
    """Integral of the piecewise-constant predicted survival curve."""
    if x.shape != (len(probability), probability.shape[1]+1) or np.any(np.diff(x) < 0):
        raise ValueError("Inconsistent probability regressions")
    interval = np.clip(probability, 0., 1.)*np.diff(x)
    return np.column_stack((np.cumsum(interval[:, ::-1], axis=1)[:, ::-1], np.zeros(len(x))))


@dataclass(frozen=True)
class Curve:
    x: np.ndarray
    index: np.ndarray
    anchor: np.ndarray
    mu: np.ndarray
    calls: np.ndarray
    high: np.ndarray

    def losses(self):
        n = len(self.anchor)
        rows = np.arange(n)
        t = self.x[rows, self.index]
        ct = self.calls[rows, self.index]
        ordinary = self.x+2.*self.calls-self.mu[:, None]
        rare = (abs(self.x-t[:, None])*self.high[:, None]
                +2.*np.where(self.x >= t[:, None], self.calls, ct[:, None])-ct[:, None])
        tm.finite(ordinary, rare)
        return ordinary, rare

    def menu(self):
        a, h = self.losses()
        rows = np.arange(len(a))
        reports = np.empty((len(a), len(RATIO)))
        for j, price in enumerate(RATIO):
            best = np.argmin(a+(price-1.)*h, axis=1)
            reports[:, j] = self.anchor+self.x[rows, best]
        return reports


def curves(base, estimates, t):
    """Issue four variants without receiving any outcomes."""
    anchor = base["anchor"]
    x, cut = grid(anchor, t)
    n = len(anchor)
    if (any(base[key].shape != (n,) for key in ("squared", "up4", "down4"))
            or estimates["inclusive"].shape != (n,)
            or any(estimates[k].shape != (n, len(OFFSETS)) for k in ("means", "probability"))):
        raise ValueError("Mismatched mean regressions")
    tm.finite(*(estimates[k] for k in ("means", "probability", "inclusive")),
              *(base[k] for k in ("squared", "up4", "down4")))
    def bound(v):
        return np.clip(v, OFFSETS[0], OFFSETS[-1])
    mu, plus, minus = (bound(base[k]-anchor) for k in ("squared", "up4", "down4"))
    z, c = sweep(x, mu, bound(estimates["means"]))
    r = np.arange(n)
    shift = x[r, cut]
    probs = []
    for reverse in (minus-shift, np.zeros_like(mu)):
        s = tm.recover_probability(plus-shift, reverse, z[r, cut], mu-shift, K)
        probs.append(s)
    direct = np.clip(estimates["inclusive"], 0., 1.)
    surv = integral(x, estimates["probability"])
    # For the direct integral the implied mean is the call at the lowest point plus that point.
    return {key:Curve(x, cut, anchor, center, call, s) for key, center, call, s in
            (("inverse", mu, c, probs[0]), ("forward", mu, c, probs[1]),
             ("direct", mu, c, direct), ("survival", surv[:, 0]+x[:, 0], surv, direct))}
