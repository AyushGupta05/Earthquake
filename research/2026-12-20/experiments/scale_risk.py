"""P95. Partition actual losses and compute robustness to changes of label scale."""
import numpy as np

from experiments.proximal import vectors


def lengths(x, y, t):
    """Integrate interval lengths per bin without expanding a rows-by-bins array."""
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    n = len(t)-1
    if lo.min() < t[0] or hi.max() > t[-1]:
        raise ValueError("Distance outside the chosen scale")
    i = np.searchsorted(t[1:], lo, side="right").clip(0, n-1)
    j = np.searchsorted(t[1:], hi, side="right").clip(0, n-1)
    # The first piece always belongs to bin i. Later full bins use a
    # range addition. The last piece is zero when hi is exactly a knot.
    first = np.bincount(i, weights=np.minimum(t[i+1], hi)-lo, minlength=n)
    diff = j != i
    last = np.bincount(j[diff], weights=(hi-t[j])[diff], minlength=n)
    count = np.bincount(i[diff]+1, minlength=n)-np.bincount(j[diff], minlength=n)
    return first+last+np.cumsum(count)*np.diff(t)


def diagnostics(r, pred, y, t):
    r, pred, y = vectors(r, pred, y)
    knots = np.asarray(t, float)
    if (not len(r) or knots.ndim != 1 or len(knots) < 2 or not np.isfinite(knots).all()
            or (np.diff(knots) <= 0.).any()):
        raise ValueError("Expected ordered knots and observations")
    touched = lengths(r, pred, knots)/len(r)
    projected = np.clip(y, np.minimum(r, pred), np.maximum(r, pred))
    gained = lengths(r, projected, knots)/len(r)
    # The change equals travel minus twice the travel toward the true label.
    delta = touched-2.*gained
    actual = float(np.mean(abs(pred-y)-abs(r-y)))
    gap = abs(delta.sum()-actual)
    if gap > 1.e-10:
        raise ArithmeticError("Interval loss differences do not sum to the overall change")
    positive = float(np.maximum(delta, 0.).sum())
    saved = float(np.maximum(-delta, 0.).sum())
    stats = dict(positive=positive, saved=saved, worst_cell=delta.max(),
                 worse=int((delta > 1.e-12).sum()), better=int((delta < -1.e-12).sum()),
                 overall=actual, ratio=saved/positive if positive else np.inf,
                 double=2.*positive-saved, five=5.*positive-saved, check=gap)
    cells = [dict(left=l, right=h, movement=z, change=v)
             for l, h, z, v in zip(knots[:-1], knots[1:], touched, delta)]
    return stats, cells
