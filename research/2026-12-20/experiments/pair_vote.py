"""P135. Price two pieces of evidence when a sequence or a station can recur.

Only the calibration panel is passed to fit(). It returns one global fraction
per decision rule, used unchanged at every time on every evaluation record.
"""
from __future__ import annotations

import numpy as np

from experiments.pair_bounds import bounds, regret
from experiments.useful_vote import movement, share


def lengths(y, w, p, e, t):
    """Weighted useful and harmful mass per observation, summed over deadlines."""
    y, w, p, e = (np.asarray(z, float) for z in (y, w, p, e))
    good, total = movement(y, w, p, e, t)
    size = abs(e-p)
    direction = (.5*(size + abs(p-y[:, None]) - abs(e-y[:, None]))).clip(0., size)
    a = w * (y >= t)
    data = np.stack((a * direction.sum(1), a * (size-direction).sum(1)))
    if not np.isfinite(data).all() or not np.isfinite(data.sum()):
        raise ArithmeticError("Invalid calibration mass")
    np.testing.assert_allclose([data[0].sum(), data.sum()], [good.sum(), total.sum()],
                               atol=1.e-12, rtol=1.e-10)
    return data, float(share(good.sum(), total.sum()))


def dense(x, n):
    x = np.asarray(x)
    if x.shape != (n,) or x.dtype.kind not in "iuUS":
        raise ValueError("Expected one integer or text identifier per observation")
    return np.unique(x, return_inverse=True)[1]


def independent_kept(row, col, mass):
    """Same-color iid mass left after deleting pairs with either repeated ID."""
    active = np.flatnonzero(mass > 0.)
    if not len(active):
        return 0.
    i, j = row[active], col[active]
    _, cell = np.unique(np.column_stack((i, j)), axis=0, return_inverse=True)
    def assign(labels, values):
        return np.bincount(labels, weights=values)[labels]
    # Count compatibility first. This avoids cancellation for a star.
    ones = np.ones(len(active))
    count = len(active) - assign(i, ones) - assign(j, ones) + assign(cell, ones)
    if not np.any(count):
        return 0.
    w = mass[active]
    other = w.sum() - assign(i, w) - assign(j, w) + assign(cell, w)
    # Keep this bounded nonnegative sum out of the BLAS vector product.
    # On the audit Mac the latter flagged spurious floating-point exceptions.
    kept = np.sum(w * np.where(count > 0, np.maximum(0., other), 0.))
    if not np.isfinite(kept):
        raise ArithmeticError("Invalid agreement mass after deletion")
    return float(kept)


def fit(y, w, p, e, t, sequence, station, event):
    data, iid = lengths(y, w, p, e, t)
    n = data.shape[1]
    seq, sta, ev = (dense(z, n) for z in (sequence, station, event))
    mass = float(data.sum())
    positive = data.sum(0) > 0.
    common = dict(panel=n, movers=int(positive.sum()), mass=mass,
                  sequences=len(np.unique(seq[positive])), stations=len(np.unique(sta[positive])),
                  events=len(np.unique(ev[positive])))
    actions = dict(iid=iid, single=0., half=.5, anchor=0., tilt=1.)
    free = ("P135", "seq_only", "site_only", "event_site")
    if mass == 0.:
        actions.update(dict.fromkeys((*free, "worst_loss", "unrestricted", "drop"), 0.))
        return actions, dict(**common, drop_fallback=True, empty=True)
    good, bad = data[:, positive] / mass
    seq, sta, ev = (a[positive] for a in (seq, sta, ev))
    h = float(np.clip(good.sum(), 0., 1.))
    mix_max = min(h, 1.-h)
    wide = regret(h, 0., mix_max)
    a, b = (independent_kept(seq, sta, x) for x in (good, bad))
    fallback = a+2.*b == 0.
    actions.update(single=float(share(h, 1., draws=1)), unrestricted=wide["minimax"],
                   drop=iid if fallback else a/(a+2.*b))
    common.update(h=h, mixed_iid=h*(1.-h), mixed_max=mix_max,
                  drop_good=a, drop_bad=b, drop_fallback=fallback, empty=False,
                  unrestricted_regret=wide["regret"])
    # A dummy axis with a single category puts no constraint on its pairs.
    only = np.zeros(len(seq), int)
    for key, (row, col) in zip(free, ((seq, sta), (seq, only), (only, sta), (ev, sta)), strict=True):
        interval = bounds(row, col, good, bad)
        lo, hi = interval.low, interval.high
        result = regret(h, lo.c, hi.c)
        actions[key] = result["minimax"]
        common.update({key+"_lo":lo.c, key+"_hi":hi.c, key+"_cells":interval.cells,
                       key+"_cuts":lo.cuts+hi.cuts, key+"_rounds":lo.rounds+hi.rounds,
                       key+"_violation":max(lo.maximum_violation,hi.maximum_violation)})
        if key == "P135":
            actions["worst_loss"] = result["worst_loss"]
            common.update({k:v for k,v in result.items() if k not in ("minimax", "worst_loss")})
    return actions, common


def apply(anchor, tilt, fraction):
    u, v = np.asarray(anchor, float), np.asarray(tilt, float)
    if (u.shape != v.shape or u.ndim != 2 or not u.size or not np.isfinite([u, v]).all()
            or not np.isscalar(fraction) or not 0. <= fraction <= 1.):
        raise ValueError("Expected two finite, aligned endpoints and one valid fraction")
    return u + fraction*(v-u)
