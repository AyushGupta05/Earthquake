"""Exact worst relative stop-loss scan for upward actions under conditional density bands.

All statements from this file are about an empirical panel and the specified
model. This code never turns fitted density ratios into statistical guarantees.
"""
from dataclasses import dataclass

import numpy as np

from experiments.dominance import Dominance
from experiments.projection import UniformBins


def normal_weights(w, n):
    w = np.asarray(w, float)
    if w.shape != (n,) or not np.isfinite(w).all() or (w <= 0).any() or not n:
        raise ValueError("Invalid design weights")
    return w/w.sum()


def error_band(rule, weight, alpha=.95, beta=.99, iterations=36):
    """Bracket all possible reference-error quantiles of orders [alpha, beta]."""
    if not (0 < alpha <= beta < 1) or iterations < 1:
        raise ValueError("Invalid quantile range")
    w = normal_weights(weight, len(rule.r))
    r, rho, f = rule.r, rule.rho, rule.F
    width = max(float((r-f.lower).max()), float((f.lower+f.width*f.k-r).max()))
    def invert(level, upper):
        a, b = 0., width
        for _ in range(iterations):
            v = .5*(a+b)
            p = (f.prob(r+v)-f.prob(r-v)).clip(0, 1)
            if upper:
                s = np.minimum(rho*p, 1-(1-p)/rho)
            else:
                s = np.maximum(p/rho, 1-rho*(1-p))
            if np.sum(w*s) < level:
                a = v
            else:
                b = v
        # Return outward brackets even for empty bins.
        return a if upper else b
    return invert(alpha, True), invert(beta, False)


def relative_stop(rule, a, v):
    a = rule.F.vector(a)
    if (a < rule.r).any() or not np.isfinite(v) or v < 0:
        raise ValueError("Need nonnegative threshold and upward actions")
    r = rule.r
    return rule.area(a-v)-rule.area(r-v)+rule.area(a+v)-rule.area(r+v)-(a-r)


def density_jumps(rule):
    """Knots and signed density jumps of U for each piecewise-uniform law."""
    p, f = rule.F.p, rule.F
    rho = rule.rho[:, None]
    level = 1/(1+rho)
    # At a bin boundary use the appropriate one-sided densities. At most
    # one bin contains an interior likelihood-ratio switch.
    left = (p/f.width)*np.where(f.cdf[:, :-1] < level, rho, 1/rho)
    right = (p/f.width)*np.where(f.cdf[:, 1:] <= level, rho, 1/rho)
    knots = np.empty((f.n, f.k+2))
    knots[:, :-1] = f.lower+np.arange(f.k+1)*f.width
    knots[:, -1] = rule.switch
    jumps = np.zeros_like(knots)
    jumps[:, :-2] += left
    jumps[:, 1:-1] -= right
    jumps[:, -1] = np.sum(right-left, axis=1)
    return knots, jumps


@dataclass(frozen=True)
class Maximum:
    value: float
    where: float
    cuts: int
    endpoint_error: float


def maximum(rule, action, weight, lo, hi):
    """Maximize aggregate excess over every threshold in [lo,hi] by a spline sweep."""
    if not (0 <= lo <= hi < np.inf):
        raise ValueError("Bad scan range")
    w = normal_weights(weight, len(rule.r))
    a = rule.F.vector(action)
    if (a < rule.r).any():
        raise ValueError("One-sided postprocessor required")
    m = a > rule.r
    if not m.any():
        return Maximum(0., lo, 0, 0.)
    # Unchanged rows contribute zero. Retain their weight in the denominator.
    if not m.all():
        rule = Dominance(UniformBins(rule.F.p[m], rule.F.lower, rule.F.width),
                         rule.r[m], rule.t[m], rule.rho[m])
        a, w = a[m], w[m]
    r = rule.r
    c0 = np.sum(w*relative_stop(rule, a, lo))
    if hi == lo:
        return Maximum(c0, lo, 0, 0.)
    d0 = np.sum(w*(-rule.cdf(a-lo)+rule.cdf(r-lo)+rule.cdf(a+lo)-rule.cdf(r+lo)))
    knots, jumps = density_jumps(rule)
    jumps *= w[:, None]
    shifts, changes, curvature = [], [], 0.
    for x, sign in ((a, 1), (r, -1)):
        for direction in (-1, 1):
            position = (knots-x[:, None])*direction
            mult = sign*direction
            curvature += mult*np.sum(jumps[position <= lo])
            keep = (position > lo) & (position < hi) & (jumps != 0)
            shifts.append(position[keep])
            changes.append(mult*jumps[keep])
    shifts, changes = np.concatenate(shifts), np.concatenate(changes)
    order = shifts.argsort()
    # Zero-length duplicate segments cause zero increments even for tied knots.
    locations = np.r_[lo, shifts[order], hi]
    h = np.diff(locations)
    second = np.cumsum(np.r_[curvature, changes[order]])
    derivative = np.cumsum(np.r_[d0, second*h])[:-1]
    values = np.cumsum(np.r_[c0, h*(derivative+.5*second*h)])
    best = int(values.argmax())
    vmax, arg = values[best], locations[best]
    inside = (second < 0) & (derivative > 0) & (derivative+second*h < 0)
    if inside.any():
        offset = -derivative[inside]/second[inside]
        val = values[:-1][inside]+.5*offset*derivative[inside]
        i = int(val.argmax())
        if val[i] > vmax:
            vmax, arg = val[i], locations[:-1][inside][i]+offset[i]
    err = abs(values[-1]-np.sum(w*relative_stop(rule, a, hi)))
    if err > 5.e-10 or not np.isfinite(vmax):
        raise ArithmeticError("Excess spline inconsistent with its endpoint")
    return Maximum(vmax, arg, len(shifts), err)


def contract(rule, proposed, w, band, iterations=18):
    """Largest affordable point on a fixed ray, with conservative numerical slack."""
    change = proposed-rule.r
    if (change < 0).any() or (proposed > rule.cap).any():
        raise ValueError("Inadmissible target")
    def legal(s):
        if s == 0:
            return True
        return maximum(rule, rule.r+s*change, w, *band).value <= -1.e-12*s
    if legal(1):
        return 1.
    a, b = 0., 1.
    for _ in range(iterations):
        s = .5*(a+b)
        if legal(s):
            a = s
        else:
            b = s
    return a
