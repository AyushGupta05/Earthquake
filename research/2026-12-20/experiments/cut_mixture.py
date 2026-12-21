"""P89. Deterministic convex mixtures of interval rules, with ordered compression."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from experiments.proximal import HIGH, LOW, ladder, pairs


def count(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < 1 or value > 4096):
        raise ValueError("Expected a positive integer up to 4096")
    return int(value)


def _quantile_columns(cuts, weight, n):
    """One common set of midpoint ranks, with exact ties for the supplied floats."""
    # Shared integer units prevent equal masses in permuted columns from
    # crossing different sides of the same requested quantile by roundoff.
    ratio = [float(x).as_integer_ratio() for x in weight]
    unit = max(d for _, d in ratio)
    w = [a * (unit // d) for a, d in ratio]
    total = sum(w)
    flat = cuts.reshape(len(cuts), -1)
    out = np.empty((n, flat.shape[1]))
    for j, v in enumerate(flat.T):
        order = np.argsort(v, kind="stable")
        end = 0
        cumulative = 0
        for i in order:
            cumulative += w[i]
            # 2*n*cumulative >= total*(2*r+1) iff the chosen rank
            # r lies in the first 'stop' midpoint probabilities.
            stop = (2*n*cumulative + total) // (2*total)
            out[end:stop, j] = v[i]
            end = stop
        if end != n:
            raise ArithmeticError("Incomplete ordered mixture")
    return out.reshape((n, *cuts.shape[1:]))


def actions(a, b, levels, atoms):
    """Yield scalar forecasts for the supplied pairs, one array per policy."""
    a, b = pairs(a, b)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    z = ladder(lo, hi, levels[1:])
    up = a <= b
    for atom in atoms:
        x = np.empty_like(lo)
        for active, cuts in ((up, atom[0]), (~up, atom[1])):
            x[active] = np.minimum(z[active], cuts).max(axis=1)
        yield np.maximum(lo, x)


@dataclass(frozen=True)
class Mixture:
    """One row per rule. The first direction is a < b, the second is b < a."""

    levels: np.ndarray
    cuts: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        t, c, w = (np.array(x, dtype=float, copy=True)
                   for x in (self.levels, self.cuts, self.weights))
        if (t.ndim != 1 or len(t) < 2 or t[0] != 0 or t[-1] != 1
                or not (np.diff(t) > 0).all()):
            raise ValueError("Invalid common fraction grid")
        if (w.ndim != 1 or not w.size or not np.isfinite(w).all() or w.min() < 0
                or not np.isfinite(w.sum()) or w.sum() <= 0):
            raise ValueError("Expected finite nonnegative weights with positive sum")
        if (c.shape != (len(w), 2, len(t)-1) or not np.isfinite(c).all()
                or c.min() < LOW or c.max() > HIGH or (np.diff(c, axis=-1) > 0).any()):
            raise ValueError("Expected ordered bounded cuts for both orientations")
        for name, x in zip(("levels", "cuts", "weights"), (t, c, w)):
            x.setflags(write=False)
            object.__setattr__(self, name, x)

    def predict(self, a, b):
        a, b = pairs(a, b)
        out = np.zeros_like(a)
        for w, x in zip(self.weights / self.weights.sum(), actions(a, b, self.levels, self.cuts)):
            out += w * (x - a)
        return (a + out).clip(np.minimum(a, b), np.maximum(a, b))

    def compress(self, n):
        """M equally weighted ordered rules. Uniform error <= |a-b| / (2M)."""
        n = count(n)
        return Mixture(self.levels, _quantile_columns(self.cuts, self.weights, n),
                       np.ones(n, dtype=float))

    def export(self):
        return dict(levels=self.levels.tolist(), cuts=self.cuts.tolist(),
                    weights=self.weights.tolist())

    @classmethod
    def restore(cls, data):
        return cls(*(data[k] for k in ("levels", "cuts", "weights")))
