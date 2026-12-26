"""P97. Maximal scale-safe correction under unknown observation multiplicity weights."""
import numpy as np

from experiments.exposure_policy import support
from experiments.scale_rule import Scale, _geometry, _inputs, last_offset


def witness(size, coefficient, loss, kind):
    """Worst unnormalized charge and a maximizing row multiplier."""
    totals = np.bincount(coefficient, weights=loss, minlength=len(size))
    value, rule = support(size, totals, kind)
    return float(value), rule[coefficient]


def separate(start, rate, width, target, weight, multiplicity, limit, floor, eps, kind):
    """Each violated vertex rules out a whole upper portion, even across holes."""
    size, group = np.unique(multiplicity, return_inverse=True)
    lower = size[0]/multiplicity
    measure = float(np.sum(weight*width))
    count = 0
    # Two support envelopes, one for the original objective and one
    # for the finite-precision check weighted by available movement.
    bound = (3*len(start)+1)*(8*len(size)+1)+3
    while count < bound:
        count += 1
        step = np.clip(rate*(limit-start), 0., width)
        loss = weight*(step-2.*(1.-eps)*np.minimum(step, target))
        cost, rule = witness(size, group, loss, kind)
        point = float(np.sum(loss*rule))
        if abs(cost-point) > 1.e-11*measure:
            raise ArithmeticError("Support and adverse weights disagree")
        if cost <= 2.e-11*measure:
            # Verify a relative tolerance even for downweighted size buckets.
            adjusted = loss-2.e-11*weight*width
            upper, other = witness(size, group, adjusted, kind)
            if upper <= 1.e-14*np.sum(weight*width*lower):
                return limit, dict(queries=count, sizes=len(size),
                       worst=cost, sample=float(loss.sum()), event=float(np.sum(loss/multiplicity)),
                       available=measure, movement=float(np.sum(weight*step)))
            rule = other
        offset = last_offset(start, rate, width, target, weight*rule, limit, eps)
        next_limit = max(floor, offset)
        if next_limit >= limit:
            raise ArithmeticError("Support witness failed to shrink a violating interval")
        limit = next_limit
    raise ArithmeticError("More separation steps than allowed by the envelope bound")


def train(r, u, y, weight, size, knots, cap=1., lipschitz=2., contamination=.05, kind="all"):
    t, s = _geometry(knots, cap, lipschitz, contamination)
    r, u = _inputs(r, u, t, cap, s)
    y, w, sizes = [np.asarray(a, float) for a in (y, weight, size)]
    if (kind not in ("all", "endpoints", "row")
            or any(a.shape != r.shape or not np.isfinite(a).all() for a in (y, w, sizes))
            or w.min() < 0. or not 0. < w.sum() < np.inf or np.any(sizes < 1.)
            or not np.array_equal(sizes, np.floor(sizes))):
        raise ValueError("Require aligned labels, design weights and observed count classes")
    offsets, logs, limit = [], [], 1.
    for l, h in zip(t[:-1], t[1:]):
        ix = (r < h) & (u > l) & (u > r) & (w > 0.)
        floor = -s*(h-l)
        if ix.any():
            x = r[ix]
            d = u[ix]-x
            low = np.maximum(l, x)
            width = np.minimum(h, u[ix])-low
            rate = d/(1.-s*d)
            start = (low-x)/d-s*(low-l)
            target = np.clip(y[ix]-low, 0., width)
            val, row = separate(start, rate, width, target, w[ix], sizes[ix], limit, floor,
                                contamination, kind)
        else:
            val = limit
            row = dict(queries=0, sizes=0, worst=0., sample=0., event=0.,
                       available=0., movement=0.)
        offsets.append(val)
        logs.append(dict(left=l, right=h, limit=limit, offset=val, n=int(ix.sum()), **row))
        limit = float(np.clip(val+s*(h-l), 0., 1.))
    return Scale(t, offsets, cap, lipschitz, contamination), logs
