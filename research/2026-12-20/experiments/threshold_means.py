"""P267. Decode absolute-error decisions from independently fitted weighted means."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def finite(*args):
    if not all(np.isfinite(x).all() for x in args):
        raise ValueError("Expected finite arguments")


def coordinates(grid, threshold, k):
    """For each adjacent pair, the upper end is the first upweighted label."""
    x = np.asarray(grid, dtype=float)
    finite(x, threshold, k)
    if (x.ndim != 1 or len(x) < 2 or not np.all(x[1:] > x[:-1])
            or np.ndim(k) or k <= 1. or np.ndim(threshold)):
        raise ValueError("Use an increasing grid and a scalar multiplier above one")
    i = int(np.searchsorted(x, threshold))
    if i == 0 or i >= len(x) or x[i] != threshold:
        raise ValueError("The high cutoff must have a grid point below it and be represented")
    return x, i


def probabilities(x, mass):
    p = np.asarray(mass, dtype=float)
    finite(p)
    if p.ndim != 2 or len(p) == 0 or p.shape[1] != len(x) or (p < 0.).any():
        raise ValueError("Expected nonnegative probability rows")
    total = p.sum(axis=1, keepdims=True)
    if not np.allclose(total, 1., rtol=0., atol=1.e-10):
        raise ValueError("Rows must sum to one")
    return p/total


def profile(grid, mass, threshold, k=4.):
    """Compute the population targets. Rows can be unrelated conditional laws."""
    x, i = coordinates(grid, threshold, k)
    p = probabilities(x, mass)
    def upper(v):
        return np.cumsum(v[:, :0:-1], axis=1)[:, ::-1]
    s, z = upper(p), upper(p*x)
    mu = (p*x).sum(axis=1)
    weighted = (mu[:, None]+(k-1.)*z)/(1.+(k-1.)*s)
    reverse = (k*mu-(k-1.)*z[:, i-1])/(k-(k-1.)*s[:, i-1])
    finite(mu, weighted, reverse)
    return mu, weighted, reverse


def contract(x, mu, m, k):
    """Propagate the positive part from the left, negative part from the right."""
    z = np.empty((len(mu), len(x)))
    z[:, 0] = k*(mu-x[0])
    ratio = np.zeros(len(mu))
    for j, (lo, hi) in enumerate(zip(x, x[1:])):
        v = m[:, j]
        ratio.fill(0.)
        np.divide(v-hi, v-lo, out=ratio, where=v > hi)
        z[:, j+1] = ratio*z[:, j]
    neg = x[-1]-mu
    z[:, -1] -= neg
    for j in range(len(x)-2, -1, -1):
        v = m[:, j]
        ratio.fill(0.)
        np.divide(x[j]-v, x[j+1]-v, out=ratio, where=v < x[j])
        neg = ratio*neg
        z[:, j] -= neg
    return z


def recover_probability(above, below, z, mu_shift, k):
    """Use the equation whose estimated mean lies farther from the threshold."""
    r = k-1.
    use_upper = abs(above) >= abs(below)
    # Use z_plus + z_minus = (k+1)*(mu-T). Fit slope*s = intercept.
    slope = np.where(use_upper, r*above, -r*below)
    intercept = np.where(use_upper, z-above, (k+1.)*mu_shift-z-k*below)
    # Clip the numerator before division to avoid overflow for tiny slopes.
    num = np.clip(intercept*np.sign(slope), 0., abs(slope))
    return np.divide(num, abs(slope), out=np.full(len(num), .5), where=slope != 0.)


@dataclass(frozen=True)
class Decision:
    x: np.ndarray
    cut: int
    mean: np.ndarray
    call: np.ndarray
    survival: np.ndarray

    def losses(self):
        """Ordinary and high-contribution MAE at every candidate. No prevalence divisor."""
        x, i, c = self.x, self.cut, self.call
        ordinary = x[None, :]-self.mean[:, None]+2.*c
        high = (abs(x-x[i])*self.survival[:, None]
                +2.*c[:, np.maximum(np.arange(len(x)), i)]-c[:, i:i+1])
        finite(ordinary, high)
        return ordinary, high

    def choose(self, price):
        """Minimize over grid actions. Use the smallest action in case of an exact tie."""
        price = np.asarray(price, float)
        finite(price)
        if price.shape not in ((), self.mean.shape) or (price < 0.).any():
            raise ValueError("Expect a nonnegative premium, scalar or one per case")
        ordinary, high = self.losses()
        obj = ordinary+price.reshape(-1, 1)*high
        finite(obj)
        return self.x[np.argmin(obj, axis=1)]


def decode(grid, mu, weighted, reverse, threshold, k=4.):
    """Decode even when no common probability distribution realizes the reports."""
    x, i = coordinates(grid, threshold, k)
    y, m, b = (np.asarray(a, dtype=float) for a in (mu, weighted, reverse))
    finite(y, m, b)
    if (y.ndim != 1 or not len(y) or y.shape != b.shape
            or m.shape != (len(y), len(x)-1)):
        raise ValueError("Expected n means, n by K forward reports and n reverse reports")
    y, m, b = (np.clip(a, x[0], x[-1]) for a in (y, m, b))
    z = contract(x, y, m, k)
    s = recover_probability(m[:, i-1]-threshold, b-threshold,
                            z[:, i], y-threshold, k)
    c = (z-y[:, None]+x)/(k-1.)
    c = np.clip(c, np.maximum(y[:, None]-x, 0.), x[-1]-x)
    finite(z, c, s)
    return Decision(x.copy(), i, y, c, s)


def constants(k):
    finite(k)
    if np.ndim(k) or k <= 1.:
        raise ValueError("Use a multiplier above one")
    return (2.*k+1.)/(k-1.), 5.*k*(k+1.)/(k-1.)**2


def regret_bound(k, price):
    """Coefficient on the maximum absolute mean error for unnormalized risk."""
    b, a = constants(k)
    price = np.asarray(price, float)
    finite(price)
    if (price < 0.).any():
        raise ValueError("Negative high-class premium")
    return 4.*(1.+price)*b+price*(2.*(1.+price)*a+(4.+2.*price)*b)
