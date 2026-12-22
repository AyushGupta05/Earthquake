"""P221. Learn the surrogate law for all class prices from independent designs.

Only the design variables are observed. No held-out label or fitted price is
required. All input masses are the bounded payoff multipliers of a single
draw, not its empirical sampling frequency.
"""
from dataclasses import dataclass

import numpy as np

from experiments.universal_rank import Distribution, costs


class Tree:
    """Parallel maximizing dyadic trees with row-specific feasible intervals."""
    def __init__(self, means, left, right, n, factor):
        depth = (int(n).bit_length()-1)//2
        width = 1 << depth
        bins = np.minimum((width*np.clip(means, 0., 1.)).astype(int), width-1)
        # First available rank in each bin. A nonexistent leaf has fixed
        # probability zero at its first branching ancestor.
        first = np.searchsorted(bins, np.arange(width))
        end = np.r_[first[1:], len(means)]
        representative = np.maximum(left[:, None], first)
        valid = representative < np.minimum(right[:, None]+1, end)
        if not valid.any(1).all():
            raise ValueError("An allowed interval is empty")
        self.row = np.arange(len(left))[:, None]
        self.points = np.unique(representative[valid])
        self.indices = np.searchsorted(self.points, np.where(valid, representative, self.points[0]))
        self.levels = []
        for j in reversed(range(depth)):
            a, b = valid[:, ::2], valid[:, 1::2]
            share = np.where(a, np.where(b, .5, 0.), 1.)
            eta = factor/np.sqrt(n*2.**(-j))
            self.levels.append((share, a & b, eta))
            valid = a | b
        self.root = np.ones((len(left), 1))

    def laws(self):
        p = self.root
        for share, _, _ in reversed(self.levels):
            w = np.empty((len(p), p.shape[1]*2))
            w[:, 1::2] = p*share
            w[:, ::2] = p-w[:, 1::2]
            p = w
        out = np.zeros((len(p), len(self.points)))
        np.add.at(out, (self.row, self.indices), p)
        return out

    def update(self, reward):
        values = reward[self.row, self.indices]
        for share, free, eta in self.levels:
            a, b = values[:, ::2], values[:, 1::2]
            slope = b-a
            values = a+share*slope
            np.clip(share+eta*slope*free, 0., 1., out=share)
        return values[:, 0]


def best_response(rank_law, tau, weight, left, right):
    """Ordered tilted medians. Columns of tau represent different input scores.

    The response for any nondecreasing Q is Q at the returned integer ranks.
    Each window may have a different quantile level. Restricting the selected
    rank to its window preserves order and cannot worsen its objective.
    """
    gaps = rank_law.shape[1]-1
    # The slope in a gap is proportional to CDF minus requested level.
    # At a gap, the smaller windows staying on the left form a prefix.
    # Removing this prefix saves its total slope. Use the shortest maximizer.
    f = np.cumsum(weight[:, None]*rank_law, axis=1)[:, :gaps]
    cumulative = np.cumsum(f, axis=0)
    target = np.cumsum(weight[:, None]*tau, axis=0)
    gain = cumulative[:, None, :]-target[:, :, None]
    stop = np.argmax(gain, axis=0)
    stop = np.where(np.take_along_axis(gain, stop[None, :, :], axis=0)[0] > 0.,
                    stop+1, 0)
    choice = np.sum(stop[:, None, :] <= np.arange(len(weight))[None, :, None], axis=-1)
    return np.clip(choice, left, right)


@dataclass
class AtomRule:
    """Each input score range maps a physical grid to ordered window atoms."""
    length: int
    cuts: np.ndarray
    ranks: np.ndarray
    weights: np.ndarray
    coefficients: np.ndarray

    def issue(self, key, q):
        if q.shape[1] != self.length:
            raise ValueError("Changed number of ranks")
        slot = np.searchsorted(self.cuts, key)
        out = np.empty((len(q), len(self.weights)))
        for h in np.unique(slot):
            rows = slot == h
            out[rows] = np.einsum("ik,wk->iw", q[rows][:, self.ranks], self.coefficients[h])
        if np.any(np.diff(out, axis=1) < -1.e-10):
            raise ArithmeticError("Crossing window atoms")
        return np.maximum.accumulate(out, axis=1).clip(q[:, :1], q[:, -1:])


@dataclass
class Fitted:
    ends: np.ndarray
    rules: tuple

    def issue(self, design):
        if not np.array_equal(self.ends, design.ends):
            raise ValueError("Changed interval boundaries")
        z = tuple(r.issue(design.key, q) for r, q in zip(self.rules, design.knots))
        return Distribution(z, tuple(r.weights for r in self.rules), design.probabilities, design.key)


def fit_class(key, q, a, b, band, first, second):
    """First sample sets the geometry. Second sample plays the defect game."""
    n = len(first)
    weights, left, right = band.intervals()
    # A deterministic rank in every window already gives zero defect.
    if (left == right).all():
        ranks = np.unique(left)
        return AtomRule(q.shape[1], np.empty(0), ranks, weights,
                        (left[:, None] == ranks).astype(float)[None, :, :])
    # An entire interval has a common physical scale.
    lo, width = q[0, 0], q[0, -1]-q[0, 0]
    q, a = (q-lo)/width, (a-lo)/width
    keys, counts = np.unique(key[first], return_counts=True)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    order = np.argsort(key[first], kind="stable")
    value = costs(order, starts, q[first], a[first], b[first]/n)
    # One threshold tree and one rank tree for each CDF window.
    ends = np.full(len(weights), len(keys))
    prefix = Tree(np.r_[0., np.cumsum(counts)/n], ends*0, ends, n, .25)
    ranks = Tree(q[first].mean(0), left, right, n, .5)
    z = prefix.points
    if z[0] != 0:
        raise ArithmeticError("Missing empty prefix")
    cuts = keys[z[1:]-1]
    table = np.array([value[z, l:r+1].min(axis=1) for l, r in zip(left, right)])
    # Add the allowed endpoints as potential response atoms. They need
    # not appear as pure strategies in the coarsened opponent's support.
    points = np.unique(np.r_[ranks.points, left, right])
    mapped = np.searchsorted(points, ranks.points)
    low = np.searchsorted(points, left)
    high = np.searchsorted(points, right)
    slots = np.searchsorted(cuts, key)
    mass = np.zeros((len(weights), len(points)))
    h, w = np.arange(len(z))[:, None], np.arange(len(weights))[None, :]
    coefs = np.zeros((len(z), len(weights), len(points)))
    for i in second:
        threshold = prefix.laws()
        tau = (1.-np.cumsum(threshold, axis=1)).clip(0., 1.)
        mass[:, mapped] = ranks.laws()
        choice = best_response(mass, tau, weights, low, high)
        coefs[h, w, choice] += 1.
        slot = slots[i]
        x = q[i, points[choice[slot]]]
        signs = np.where(np.arange(len(z)) > slot, -1., 1.)
        prefix.update(2.*table+b[i]*(x-a[i])[:, None]*signs)
        y = q[i, ranks.points]
        ranks.update(b[i]*(abs(x[:, None]-y)-abs(a[i]-y)))
    return AtomRule(q.shape[1], cuts, points, weights, coefs/n)


def fit(design, bands, sample=None):
    """Fit from an even ordered sample, optionally drawn from a table of types."""
    count = len(design.anchor)
    draw = np.arange(count) if sample is None else np.asarray(sample)
    if (draw.ndim != 1 or draw.dtype.kind not in "iu" or len(draw) % 2
            or len(draw) < 2 or (draw < 0).any() or (draw >= count).any()):
        raise ValueError("Need two equal nonempty samples")
    if (design.mass > 1.).any() or len(bands) != design.classes:
        raise ValueError("Need bounded masses and a band for each class")
    first, second = np.split(draw, 2)
    rules = []
    for (q, a, b), band in zip(design.views(0.), bands):
        if q.shape[1] != len(band.lower)+1:
            raise ValueError("Incompatible rank grid")
        rules.append(fit_class(design.key, q, a, b, band, first, second))
    return Fitted(design.ends.copy(), tuple(rules))


def defect(design, bands, dist):
    """Exact maximum prefix discrepancy in each window, mixed by its probability."""
    if not (len(bands) == len(dist.weights) == len(dist.atoms) == design.classes):
        raise ValueError("Incompatible class counts")
    order = np.argsort(design.key, kind="stable")
    key = design.key[order]
    starts = np.r_[0, 1+np.flatnonzero(key[1:] != key[:-1])]
    out = []
    for j, ((q, a, b), band) in enumerate(zip(design.views(0.), bands)):
        weights, left, right = band.intervals()
        x = dist.atoms[j]
        if (not np.array_equal(weights, dist.weights[j]) or x.shape != (len(q), len(weights))
                or not np.isfinite(x).all() or np.any(np.diff(x, axis=1) < -1.e-10)
                or q.shape[1] != len(band.lower)+1
                or np.any(x < q[:, :1]) or np.any(x > q[:, -1:])):
            raise ValueError("Invalid ordered atoms or different windows")
        value = costs(order, starts, q, a, b)
        move = (x-a[:, None])*b[:, None]
        partial = np.add.reduceat(move[order], starts, axis=0)
        change = move.sum(0)-2.*np.vstack((np.zeros(len(weights)), np.cumsum(partial, axis=0)))
        err = 0.
        base = np.einsum("i,ij->j", b, abs(q-a[:, None]))
        for k, (p, l, r) in enumerate(zip(weights, left, right)):
            ceiling = np.max(2.*value[:, l:r+1].min(1)+change[:, k])
            loss = np.einsum("i,ij->j", b, abs(q[:, l:r+1]-x[:, k, None]))
            floor = (base[l:r+1]-loss).min()
            if floor > ceiling+1.e-8*max(1., b.sum()):
                raise ArithmeticError("Negative defect")
            err += p*max(0., ceiling-floor)
        out.append(err)
    return np.array(out)
