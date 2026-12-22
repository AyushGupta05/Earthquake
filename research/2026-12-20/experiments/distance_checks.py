"""P273. Finite score checks and examples for the cutoff-response characterization."""
from __future__ import annotations

from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd


DEST = Path("results/distance_score")
POWERS = (.25, .5, .75, 1., 2.)
MODES = (*POWERS, "signed", "zero")


def response(x, mode):
    if mode == "zero":
        return np.zeros_like(x)
    if mode == "signed":
        return x
    if mode not in POWERS:
        raise ValueError("Unspecified power")
    return abs(x)**mode


def norm_ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0.)


def rate(delta, power):
    d = np.asarray(delta, float)
    if (d < 0.).any() or not np.isfinite(d).all() or power not in POWERS:
        raise ValueError("Invalid score or power")
    if power == .5:
        return np.sqrt(d*np.maximum(1., -np.log(np.maximum(d, np.finfo(float).tiny))))
    return d**min(power, .5, .5/power)


def bound(delta, power):
    """The constants in the proof, plus the trivial diameter bound for large scores."""
    d = np.asarray(delta, float)
    root = np.sqrt(d)
    if power > .5:
        b = root*power*np.sqrt(17./(2.*power-1.))
    else:
        h = np.clip(d, np.finfo(float).tiny, 1.)
        area = -np.log(h) if power == .5 else (h**(2.*power-1.)-1.)/(1.-2.*power)
        b = np.where(d == 0., 0., 5.*h**power+root*power*np.sqrt(17.*area))
    scale = (4.*(b+4.*root)/3.)**(1./max(1., power))
    return np.minimum(4., 12.*np.sqrt(2.)*root+4.*scale)


def multiply(x, y):
    return np.einsum("ij,jk->ik", x, y, optimize=False)


def finite(ticks=8):
    """Independently compute loss by outcomes and compare all ordered pairs."""
    if type(ticks) is not int or not 1 <= ticks <= 8:
        raise ValueError("Use a positive number of ticks up to eight")
    x = np.array([-1., -.25, 0., .25, 1.])
    p = np.array([np.bincount(v, minlength=len(x)) for v in
                  combinations_with_replacement(range(len(x)), ticks)], float)/ticks
    keep = x >= 0.
    w = 1.+3.*keep
    s = p[:, keep].sum(axis=1)
    h = (p*abs(x)).sum(axis=1)
    d = (p*w).sum(axis=1)
    f = np.cumsum(p, axis=1)[:, :-1]
    crps = (((f[:, None, :]-(x[:, None] <= x[:-1]))**2)*np.diff(x)).sum(axis=2)
    crps_gap = (((f[:, None, :]-f[None, :, :])**2)*np.diff(x)).sum(axis=2)
    risk = multiply(p*(1.+keep), abs(x[:, None]-x))
    choice = np.argmin(risk, axis=1)
    regret = risk[:, choice]-risk.min(axis=1)[:, None]
    scaled = h[:, None]*abs(s[:, None]-s)
    gap = regret-12.*np.sqrt(2.*crps_gap)-4.*scaled
    if not np.all(gap <= 1.e-12):
        raise ArithmeticError("Raw decision bound failed")
    for mode in MODES:
        a = (p*w*response(x, mode)).sum(axis=1)/d
        by_obs = crps + w*(a[:, None]-response(x, mode))**2
        expected = multiply(p, by_obs.T)
        direct = expected-expected.diagonal()[:, None]
        delta = crps_gap + d[:, None]*(a[:, None]-a)**2
        error = np.max(abs(direct-delta))
        if not error < 1.e-12 or (delta[~np.eye(len(p), dtype=bool)] <= 0.).any():
            raise ArithmeticError("Excess identity or strict propriety failed")
        row = dict(mode=mode, pairs=delta.size, identity=error, regret=regret.max(),
                   raw_violation=np.max(gap), ratio=norm_ratio(regret, np.sqrt(delta)).max())
        if mode in POWERS:
            limit = bound(delta, mode)
            row["violation"] = np.max(regret-limit)
            row["fraction"] = norm_ratio(regret, limit).max()
            if not row["violation"] <= 1.e-12:
                raise ArithmeticError("Calibrated decision bound failed")
        if mode == 1.:
            cost = crps_gap+scaled**2
            row["to_cost"] = norm_ratio(cost, delta).max()
            row["to_score"] = norm_ratio(delta, cost).max()
            # 3 H |ds|/4 <= sqrt(17 D0) + 4 sqrt(D).
            # |dQ dA| <= sqrt(17 D0) + 12 H |ds| and dP <= 4.
            if row["to_cost"] > 1.+(4.*(np.sqrt(17.)+4.)/3.)**2 or row["to_score"] > 1.+4.*161.:
                raise ArithmeticError("Score comparison failed")
        yield row


def pair(x, p, q, mode):
    """Integrate atomic laws without subtracting nearly equal expected scores."""
    x, p, q = map(lambda a:np.asarray(a, float), (x, p, q))
    if (x.ndim != 1 or not len(x) or p.shape != x.shape or q.shape != x.shape
            or not np.isfinite([x, p, q]).all() or (abs(x) > 1.).any()
            or (p < 0.).any() or (q < 0.).any()
            or not np.allclose([p.sum(), q.sum()], 1., atol=1.e-14, rtol=0.)):
        raise ValueError("Invalid test laws")
    idx = np.argsort(x)
    x, p, q = x[idx], p[idx], q[idx]
    high = x >= 0.
    w, value = 1.+3.*high, response(x, mode)
    def report(law):
        return (law*w*value).sum()/(law*w).sum()
    a = report(p)-report(q)
    cdf = np.sum(np.cumsum(p-q)[:-1]**2*np.diff(x))
    delta = cdf + (p*w).sum()*a*a
    def losses(law):
        return ((law*(1.+high))[:, None]*abs(x[:, None]-x)).sum(axis=0)
    truth, guess = losses(p), losses(q)
    def median(law):
        mass = law*(1.+high)
        return np.searchsorted(np.cumsum(mass), .5*mass.sum())
    i, j = median(p), median(q)
    if truth[i] > truth.min()+1.e-13 or guess[j] > guess.min()+1.e-13:
        raise ArithmeticError("Cumulative median fails the direct loss check")
    regret = truth[j]-truth[i]
    row = dict(mode=mode, crps=cdf, report_gap=abs(a), delta=delta,
               high_gap=abs(p[high].sum()-q[high].sum()), truth=x[i], issued=x[j],
               regret=regret, sqrt_ratio=regret/np.sqrt(delta) if delta else 0.)
    if mode in POWERS:
        row["rate_ratio"] = regret/rate(delta, mode) if delta else 0.
        if not regret <= bound(delta, mode)+1.e-12:
            raise ArithmeticError("Example violates the bound")
    return row


def transfer(n, power, negative=False):
    """Change a distribution within one half and counterbalance the ratio at zero."""
    h, e, c = 2.**-n, 2.**(-4*n-32), .01
    if power == .5:
        # Survival sqrt(h/x_j) across each dyadic interval.
        x = h*2.**np.arange(n+1)
        v = -np.diff(np.r_[1., np.sqrt(h/x[:-1]), 0.])
        expected = n*h
    elif power < .5:
        x, v, expected = np.array([h, 2.*h]), np.array([0., 1.]), h
    else:
        x = np.array([.5, 1.])
        v = np.array([1.-np.sqrt(h), np.sqrt(h)])
        expected = .5*h
    u = np.zeros_like(v)
    u[0] = 1.
    start, s, mass, coef = (1., .6, .4, 1.) if negative else (-1., .2, .6, 4.)
    b0 = mass*(4. if negative else 1.)
    b1, b2 = (b0+coef*c*np.sum(law*x**power) for law in (u, v))
    shift = (1.+3.*s)*(b2-b1)/(3.*(b1+b2))
    def dist(law, high):
        plus = high-(mass if negative else c)
        return np.r_[mass, 1.-mass-c-plus, plus, c*law]
    nodes = np.r_[start, -e, e, -x if negative else x]
    row = pair(nodes, dist(u, s-shift), dist(v, s+shift), power)
    if (row["issued"] != (e if negative else -e) or row["truth"] != start
            or not 0. < shift < .04 or abs(row["regret"]-shift*(1.-e)) > 2.e-14
            or not np.isclose(row["crps"], c*c*expected+8.*e*shift**2, rtol=1.e-9, atol=0.)):
        raise ArithmeticError("Half-interval witness does not match the construction")
    return row


def cases():
    for n in range(4, 25, 2):
        h, e = 2.**-n, 2.**(-4*n-32)
        for power in POWERS[:-1]:
            for sign in (False, True):
                yield dict(n=n, case="negative" if sign else "positive",
                           **transfer(n, power, sign))
        # With a single positive atom J=-2, so t=3/7.
        row = pair([h, -e, e], [3./7., 4./7., 0.], [3./7., 0., 4./7.], 2.)
        if row["issued"] != e or row["truth"] != h or abs(row["regret"]-(h-e)*2./7.) > 1.e-13:
            raise ArithmeticError("Compressed witness mismatch")
        yield dict(n=n, case="compressed", **row)
        for mode in ("signed", "zero"):
            # The common part has equal up-weighted first moments about zero.
            row = pair([-1., -h, h, 1.], [.6, .25, 0., .15], [.6, 0., .25, .15], mode)
            if abs(row["regret"]-(.05+1.05*h)) > 1.e-13:
                raise ArithmeticError("Signed witness mismatch")
            yield dict(n=n, case="singular", **row)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in (("simplex", finite()), ("witnesses", cases())):
        frame = pd.DataFrame(data)
        frame.to_csv(DEST/(name+".csv"), index=False, float_format="%.17g")
        print(name, len(frame))
