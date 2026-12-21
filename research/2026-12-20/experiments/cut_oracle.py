"""P89. Linear minimization on the entire ordered-cut class for a fixed grid."""
import numpy as np

from experiments.cut_mixture import Mixture, actions
from experiments.proximal import HIGH, LOW, ladder, pairs, vectors


class OrderedCuts:
    def __init__(self, lo, hi, levels, default):
        self.default = default
        self.steps = len(levels) - 1
        if not len(lo):
            self.knots = None
            return
        z = ladder(lo, hi, levels)
        xy = np.r_[LOW, z.ravel(), HIGH]
        self.knots, ix = np.unique(xy, return_inverse=True)
        self.index = np.ascontiguousarray(ix[1:-1].reshape(z.shape).T)
        self.length = np.diff(self.knots)

    def minimize(self, coefficient):
        """Return a nonincreasing cut vector and minimum linear cost above lo."""
        if self.knots is None or not np.any(coefficient):
            return np.full(self.steps, self.default), 0.
        scores = []
        start = np.bincount(self.index[0], weights=coefficient, minlength=len(self.knots))
        for step in self.index[1:]:
            end = np.bincount(step, weights=coefficient, minlength=len(self.knots))
            # Integrate sum_i coefficient_i on [z_ij, z_i,j+1).
            value = np.empty(len(self.knots))
            value[0] = 0.
            np.cumsum(np.cumsum((start-end)[:-1]) * self.length, out=value[1:])
            if scores:
                value += np.minimum.accumulate(scores[-1][::-1])[::-1]
            scores.append(value)
            start = end
        cursor = 0
        path = []
        for value in reversed(scores):
            cursor += int(np.argmin(value[cursor:]))
            path.append(self.knots[cursor])
        return np.array(path[::-1]), float(scores[-1].min())


class LinearOracle:
    """Minimize a linear score of forecast change from a, with no use of labels."""

    def __init__(self, a, b, levels, family="full"):
        if family not in ("full", "scalar", "oriented"):
            raise ValueError("Invalid rule family")
        self.a, self.b = pairs(a, b)
        n = len(levels) - 1
        if n < 1 or not len(self.a):
            raise ValueError("Nonempty bank and grid required")
        base = np.repeat(np.array([[LOW, HIGH], [HIGH, LOW]])[:, :, None], n, axis=2)
        if family != "scalar":
            base = np.concatenate((base, np.full((1, 2, n), LOW), np.full((1, 2, n), HIGH)))
        first = Mixture(levels, base, np.ones(len(base)))
        self.levels = first.levels
        self.initial = first.cuts
        self.shifts = np.asarray([x - self.a for x in
                                  actions(self.a, self.b, self.levels, self.initial)])
        self.lo = np.minimum(self.a, self.b)
        self.parts = []
        if family == "full":
            for active, default in ((self.a < self.b, LOW), (self.b < self.a, HIGH)):
                select = np.flatnonzero(active)
                hi = np.maximum(self.a[select], self.b[select])
                self.parts.append((select, OrderedCuts(self.lo[select], hi, self.levels, default)))

    def search(self, coefficient):
        g, _ = vectors(coefficient, self.a)
        if not self.parts:
            values = np.einsum("ij,j->i", self.shifts, g)
            i = int(values.argmin())
            return self.initial[i], self.shifts[i], float(values[i])
        value = float(np.sum(g * (self.lo - self.a)))
        path = []
        for ix, part in self.parts:
            cuts, delta = part.minimize(g[ix])
            path.append(cuts)
            value += delta
        path = np.array(path)
        x = next(actions(self.a, self.b, self.levels, [path])) - self.a
        score = float(np.sum(g * x))
        if not np.isfinite([value, score]).all() or abs(value-score) > 1.e-8 * (1.+abs(score)):
            raise ArithmeticError("Linear oracle did not reproduce its objective")
        return path, x, min(score, value)
