"""P216. The complete overall/high improvement frontier for two classes."""
from dataclasses import dataclass

import numpy as np

from experiments.universal_rank import lower


def geometry(distribution):
    """Price of crossing each gap between consecutive atoms, with zero-mass cases."""
    if len(distribution.atoms) != 2:
        raise ValueError("Need two ordered classes")
    a, b = distribution.weights
    u, v = (np.cumsum(t)[:-1].clip(0., 1.) for t in (a, b))
    # Moving right costs b0*left per unit distance in the lower class.
    # Moving right gains b1*right per unit distance in the upper class.
    left = np.r_[2.*u-1., np.ones(len(b))]
    right = np.r_[np.ones(len(a)), 1.-2.*v]
    key = distribution.key
    critical = np.full((len(key), len(left)), np.inf)
    live = (left > 0.) & (right > 0.)
    with np.errstate(over="ignore"):
        critical[:, live] = key[:, None]*(left[live]/right[live])
    critical[:, left <= 0.] = 0.
    first, last = distribution.probs.T
    # When the other mass vanishes, use the lower median within the
    # remaining class, including when a cumulative probability is 1/2.
    critical[last == 0.] = np.where(left < 0., 0., np.inf)
    critical[first == 0.] = np.where(right > 0., 0., np.inf)
    return np.column_stack(distribution.atoms), critical, left, right


@dataclass
class Decision:
    price: float
    share: float = 0.

    def apply(self, distribution, anchor=None):
        if self.price == 0. and anchor is not None:
            return np.asarray(anchor, float).copy()
        if not (np.isfinite(self.price) and self.price >= 1. and 0. <= self.share <= 1.):
            raise ValueError("Invalid price or interpolation")
        q, critical, _, _ = geometry(distribution)
        rows = np.arange(len(q))
        lo = (critical < self.price).sum(1)
        a = q[rows, lo]
        if not self.share:
            return a
        hi = (critical <= self.price).sum(1)
        return a+self.share*(q[rows, hi]-a)


@dataclass
class Frontier:
    """Initial point and all maximal segments. Gains are in original mass units."""
    overall: np.ndarray
    high: np.ndarray
    prices: np.ndarray

    def choose(self):
        """Maximize G^2 H on G,H >= 0. Use the mean optimum without high gains."""
        g, h = self.overall, self.high
        if len(g) == 1:
            if g[0] > 0. and h[0] >= 0.:
                return Decision(1.), np.array([g[0], h[0]])
            return Decision(0.), np.zeros(2)
        loss, benefit = -np.diff(g), np.diff(h)
        # Critical prices are positive. Adjacent endpoints can be
        # indistinguishable in floating point at very small jumps.
        use = (loss > 0.) & (benefit > 0.)
        share = np.ones(len(loss))
        share[use] = (g[:-1][use]/loss[use]-2.*h[:-1][use]/benefit[use])/3.
        share = share.clip(0., 1.)
        a = g[:-1]-loss*share
        b = h[:-1]+benefit*share
        scores = np.where((a > 0.) & (b > 0.), a**2*b, 0.)
        i = int(np.argmax(scores))
        # Also compare the discrete vertices. This covers horizontal
        # segments introduced by numerical cancellation.
        vertices = np.where((g > 0.) & (h > 0.), g**2*h, 0.)
        j = int(np.argmax(vertices))
        if max(scores[i], vertices[j]) <= 0.:
            if np.all(h == 0.) and g[0] > 0.:
                return Decision(1.), np.array([g[0], h[0]])
            return Decision(0.), np.zeros(2)
        if vertices[j] >= scores[i]:
            decision = Decision(self.prices[j-1], 1.) if j else Decision(1.)
            return decision, np.array([g[j], h[j]])
        return Decision(self.prices[i], share[i]), np.array([a[i], b[i]])


def path(policy, design, distribution=None):
    """Sort all breakpoints once. No repeated optimization at trial prices."""
    dist = policy.issue(design) if distribution is None else distribution
    q, cuts, left, right = geometry(dist)
    before = q[np.arange(len(q)), (cuts < 1.).sum(axis=1)]
    initial = lower(policy.constant, design.mass, dist, before)
    dx = np.diff(q, axis=1)
    i, j = np.nonzero((dx > 0.) & np.isfinite(cuts) & (cuts >= 1.))
    if not len(i):
        return Frontier(np.array([initial.sum()]), initial[1:], np.empty(0))
    ks = cuts[i, j]
    perm = np.argsort(ks, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(ks[perm]))+1]
    price = ks[perm[starts]]
    d = dx[i, j]
    improve = d*design.mass[i, 1]*right[j]
    cost = d*design.mass[i, 0]*left[j]
    high = np.add.reduceat(improve[perm], starts)
    loss = np.add.reduceat((cost-improve)[perm], starts).clip(min=0.)
    return Frontier(initial.sum()-np.r_[0., np.cumsum(loss)],
                    initial[1]+np.r_[0., np.cumsum(high)], price)
