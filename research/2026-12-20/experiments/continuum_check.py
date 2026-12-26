"""P101. Independent threshold costs directly from point predictions."""
import numpy as np

from experiments.exposure_policy import support


def threshold_costs(r, x, y, w, sizes, eps, kind, batch=2048):
    r, x, y, w, sizes = [np.asarray(v, float) for v in (r, x, y, w, sizes)]
    if (r.ndim != 1 or not len(r) or any(v.shape != r.shape for v in (x, y, w, sizes))
            or not np.isfinite([r, x, y, w, sizes]).all() or (x < r).any()
            or w.min() < 0 or not 0. < w.sum() < np.inf or np.any(sizes < 1.)
            or np.any(sizes != np.floor(sizes)) or not 0. <= eps < .5 or batch < 1
            or kind not in ("row", "endpoints", "all")):
        raise ValueError("Ordered moves, labels, valid weights and counts required")
    # All amounts are normalized by original design mass, never by active mass.
    # Include the sizes of inactive events in the multiplier convention.
    w = w/w.sum()
    levels, groups = np.unique(sizes, return_inverse=True)
    ids = (x > r) & (w > 0.)
    a, b, m = r[ids], x[ids], w[ids]
    lower_end = np.clip(y[ids], a, b)
    zero = np.empty(0, float)
    if not len(a):
        return zero, zero, zero, zero
    start = -(1.-2.*eps)*m
    z, inverse = np.unique(np.r_[a, lower_end, b], return_inverse=True)
    add = np.r_[start, m-start, -m]
    raw = np.cumsum(np.bincount(inverse, weights=add, minlength=len(z)))[:-1]
    widths = np.diff(z)
    if kind == "row":
        risk = raw
    elif kind == "endpoints":
        weight = levels[0]/sizes[ids]
        event = np.bincount(inverse, weights=add*np.tile(weight, 3), minlength=len(z))
        risk = np.maximum(raw, np.cumsum(event)[:-1])
    else:
        at = np.argsort(inverse, kind="stable")
        index, group, delta = inverse[at], np.tile(groups[ids], 3)[at], add[at]
        risk = np.empty_like(raw)
        change = np.zeros(len(levels), float)
        for i in range(0, len(raw), batch):
            stop = min(i+batch, len(raw))
            sl = slice(*np.searchsorted(index, [i, stop]))
            vals = np.zeros((stop-i, len(levels)), float)
            vals[0] = change
            np.add.at(vals, (index[sl]-i, group[sl]), delta[sl])
            np.cumsum(vals, axis=0, out=vals)
            change = vals[-1].copy()
            risk[i:stop], _ = support(levels, vals)
    if np.any(risk < raw-1.e-11):
        raise ArithmeticError("Missing equal-row profile in check")
    change = np.sum(w*((1.-eps)*(abs(x-y)-abs(r-y))+eps*(x-r)))
    if abs(np.sum(raw*widths)-change) > 1.e-10:
        raise ArithmeticError("Integrated threshold charges do not reproduce the loss")
    return z[:-1], z[1:], raw, risk


def diagnose(r, x, y, w, sizes, eps=0., kind="row"):
    l, h, raw, risk = threshold_costs(r, x, y, w, sizes, eps, kind)
    widths = h-l
    # Never discard a short interval when calculating integrated loss.
    hplus = float(np.sum(widths*np.maximum(raw, 0.)))
    gminus = float(np.sum(widths*np.maximum(-raw, 0.)))
    bad = risk > 1.e-11
    visible = bad & (widths > 1.e-11)
    margin = np.where(widths > 1.e-11, risk, 0.)
    return dict(ranges=len(raw), adverse=int(bad.sum()), visible=int(visible.sum()),
                microscopic=int(np.sum(bad & ~visible)),
                adverse_width=float(widths[bad].sum()),
                adverse_peak=float(risk.max(initial=0.)),
                adverse_resolved=float(margin.max(initial=0.)),
                adverse_integral=float(np.sum(widths*np.maximum(0., risk))),
                loss=hplus-gminus, losses=hplus, savings=gminus, double=2.*hplus-gminus,
                five=5.*hplus-gminus, ratio=gminus/hplus if hplus else float("inf"))
