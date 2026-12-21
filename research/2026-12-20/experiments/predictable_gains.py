"""P154–155. Use every measurement while updating evidence only between groups."""
from dataclasses import dataclass

import numpy as np

from experiments.exchange_numeric import posterior
from experiments.predictable import NAMES, estimate, norms, permutations

ODDS = np.array([1./16., .25, .5, 2., 4., 16.])


def group_sum(x, labels):
    """Sum over the first dimension of an array in sorted group order."""
    if x.ndim == 1:
        return np.bincount(labels, weights=x)
    if len(labels) == 0 or x.ndim != 2:
        raise ValueError("Expected a column or a matrix")
    return np.column_stack([np.bincount(labels, weights=a) for a in x.T])


def auxiliary(cdf, tail, above, high, labels, w):
    """Each test is a mean-one bet under the given continuous marginal laws."""
    mass = group_sum(w, labels)
    tests = []
    for level in ((.99, .999) if high else (.25, .5, .75)):
        hits = group_sum(w*(cdf >= level), labels) / mass
        tests.append((1.+hits[:, None]*(ODDS-1.)) / (1.+(1.-level)*(ODDS-1.)))
    if high:
        bets = (1.+above[:, None]*(ODDS-1.)) / (1.+tail[:, None]*(ODDS-1.))
        tests.append(group_sum(bets*w[:, None], labels) / mass[:, None])
    return np.log(np.column_stack(tests))


@dataclass
class Design:
    expected: np.ndarray
    tail: np.ndarray
    cdf: np.ndarray

    @classmethod
    def from_bins(cls, f, actions, y, t):
        """Integrate first. Only the CDF evaluated at y depends on observations."""
        expected = posterior(f, actions, t)
        tail = (1.-f.prob(t)).clip(0., 1.)
        empty = np.all((f.p == 0.) | ((f.lower+f.width*(np.arange(f.k)+1)) <= t), axis=1)
        tail[empty] = 0.
        return cls(expected, tail, f.prob(y).clip(0., 1.))

    def part(self, i):
        return Design(self.expected[i], self.tail[i], self.cdf[i])

    def apply(self, actions, y, t, groups, w, seed):
        q, y, g, w = (np.asarray(a) for a in (actions, y, groups, w))
        n = len(y)
        if (not n or y.shape != (n,) or q.ndim != 2 or q.shape[0] != n or q.shape[1] < 2
                or any(a.shape != (n,) for a in (self.tail, self.cdf, g, w))
                or self.expected.shape != (n, 2, q.shape[1]) or (w <= 0.).any()
                or not np.isfinite([y, w, g, self.tail, self.cdf]).all()
                or not np.isfinite(q).all() or not np.isfinite(self.expected).all()
                or not np.isfinite(t) or (self.tail < 0.).any() or (self.tail > 1.).any()
                or (self.cdf < 0.).any() or (self.cdf > 1.).any() or self.expected[:, :, 0].any()):
            raise ValueError("Misaligned groups, predictions or gain expectations")
        w = w.astype(float)
        w /= w.sum()
        values, labels = np.unique(g, return_inverse=True)
        order = permutations(len(values), seed)
        gap = norms(q[:, 1:]-q[:, [0]])
        loss = np.abs(q-y[:, None])
        gain = loss[:, [0]]-loss[:, 1:]
        above = y >= t
        ans = {key: np.zeros((2, q.shape[1])) for key in NAMES}
        stats = []
        for j, endpoint in enumerate(("all", "high")):
            prob = self.tail if j else np.ones(n)
            observed = group_sum(w[:, None]*(gain*above[:, None] if j else gain), labels)
            h = self.expected[:, j, 1:]
            model = group_sum(w[:, None]*h, labels)
            length = norms(h)
            if np.any(length > prob*gap + 2.e-9*np.maximum(1., gap)):
                raise ArithmeticError("Integrated gain exceeds its support")
            bound = group_sum(w*(gap+length), labels).max()
            variance = group_sum(w*np.sqrt((prob*gap**2-length**2).clip(min=0.)), labels)**2
            factors = auxiliary(self.cdf, self.tail, above, bool(j), labels, w)
            result, log = estimate(observed, model, variance, bound, factors, order)
            for key, a in result.items():
                ans[key][j, 1:] = a
            stats.append(dict(endpoint=endpoint, **log))
        return ans, stats
