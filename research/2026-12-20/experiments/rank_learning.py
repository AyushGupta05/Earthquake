"""P211. Learn an inductive rank decision with a multiscale adversary."""
from dataclasses import dataclass

import numpy as np

from experiments.rank_games import events, grid, parts, probabilities, vector


class Forest:
    """One binary tree on the allowed ranks of each CDF probability interval.

    The trees share a partition based on average physical variation. Nodes
    with only one nonempty child are skipped, retaining the original depths.
    """
    def __init__(self, mean, band, n):
        mean = vector(mean, len(band.lower)+1)
        if (n < 1 or mean.min() < 0. or mean.max() > 1. or (np.diff(mean) < 0.).any()):
            raise ValueError("Expected a nondecreasing mean and positive horizon")
        depth = int(n).bit_length()//2
        if (1 << (2*depth)) > n:
            depth -= 1
        bins = np.minimum((mean*(1 << depth)).astype(int), (1 << depth)-1)
        mass, left, right = band.intervals()
        self.weight = mass
        levels = [[] for _ in range(depth)]
        leaves = []
        size = 0

        def build(l, r, j):
            nonlocal size
            if bins[l] == bins[r]:
                index = size
                size += 1
                leaves.append((index, l))
                return index
            step = depth-j-1
            middle = ((bins[l] >> step) | 1) << step
            if (bins[l] >> step) == (bins[r] >> step):
                return build(l, r, j+1)
            split = np.searchsorted(bins, middle)
            a, b = build(l, split-1, j+1), build(split, r, j+1)
            index = size
            size += 1
            levels[j].append((index, a, b))
            return index

        self.roots = np.array([build(int(l), int(r), 0) for l, r in zip(left, right)])
        self.levels = []
        for j, triples in enumerate(levels):
            if triples:
                nodes, first, second = np.asarray(triples, int).T
                eta = .5/np.sqrt(n*2.**(-j))
                self.levels.append((nodes, first, second, eta))
        self.leaves, ranks = np.asarray(leaves, int).T
        # Keep physical endpoints even if the band never selects them.
        self.ranks = np.unique(np.r_[0, ranks, len(mean)-1])
        self.columns = np.searchsorted(self.ranks, ranks)
        self.share = np.full(size, .5)
        self.work = np.zeros(size)

    def law(self):
        y = self.work
        y[self.roots] = self.weight
        for node, left, right, _ in self.levels:
            y[right] = self.share[node]*y[node]
            y[left] = y[node]-y[right]
        return np.bincount(self.columns, weights=y[self.leaves], minlength=len(self.ranks))

    def update(self, loss):
        """Use both children's pre-update payoffs, then change the mixing fraction."""
        y = self.work
        y[self.leaves] = loss[self.columns]
        for node, left, right, eta in reversed(self.levels):
            slope = y[right]-y[left]
            y[node] = y[left]+self.share[node]*slope
            self.share[node] = (self.share[node]-eta*slope).clip(0., 1.)
        return np.sum(y[self.roots]*self.weight)


@dataclass
class Average:
    count: int
    ranks: np.ndarray
    thresholds: np.ndarray

    def predict(self, knots, anchor, score, private=0.):
        """Return a single physical action. This averages all best responses."""
        q = grid(knots)
        n = len(q)
        if q.shape[1] != self.count:
            raise ValueError("Rank grid changed")
        a = vector(anchor, n).clip(q[:, 0], q[:, -1])
        s, r = events(vector(score, n), probabilities(private, n))
        below, above = parts(q[:, self.ranks], a)
        result = a.copy()
        for j, values in enumerate(self.thresholds):
            def wins(key):
                first = np.searchsorted(values, key)
                last = np.searchsorted(values, key, side="right")
                return (first+last)*(.5/len(values))
            result += (1.-wins(r))*above[:, j]-wins(s)*below[:, j]
        return result.clip(q[:, 0], q[:, -1])


@dataclass
class Run:
    policy: Average
    earned: float
    trace: np.ndarray | None


def learn(problem, sample=None, trace=False):
    """Rows are independent draws, or sample is an ordered list of type indices.

    The first half chooses the partition. Each subsequent row is used once.
    The mass in a row is its bounded payoff multiplier, not its sampling probability.
    """
    p = problem
    q = p.knots
    b = p.mass
    if np.max(b) > 1. or np.max(abs(p.score)) > 1. or np.min(q) < 0. or np.max(q) > 1.:
        raise ValueError("Normalize outcomes, prices and payoff multipliers first")
    draw = np.arange(len(q)) if sample is None else np.asarray(sample)
    if (draw.ndim != 1 or draw.dtype.kind not in "iu" or np.any(draw < 0)
            or np.any(draw >= len(q)) or len(draw) < 2 or len(draw) % 2):
        raise ValueError("Need two equal nonempty samples")
    n = len(draw)//2
    count = np.bincount(draw[:n].astype(int), minlength=len(q))
    mean = np.einsum("i,ij->j", count/n, q).clip(0., 1.)
    forest = Forest(np.maximum.accumulate(mean), p.band, n)
    values = q[:, forest.ranks]
    a, c, e = p.anchor, p.score, p.private
    s, r = events(c, e)
    down, up = parts(values, a)
    thresholds = np.empty((n, len(forest.ranks)-1))
    history = np.zeros((n, q.shape[1])) if trace else None
    earned = 0.
    for t, i in enumerate(draw[n:]):
        law = forest.law()
        if trace:
            history[t, forest.ranks] = law
        v = (1.-2.*np.cumsum(law)[:-1]).clip(-1., 1.)
        thresholds[t] = v
        move = np.sum(up[i]*((r[i] < v)+.5*(r[i] == v))
                      -down[i]*((s[i] > v)+.5*(s[i] == v)))
        x = np.clip(a[i]+move, values[i, 0], values[i, -1])
        gains = b[i]*((1.-e[i])*(abs(a[i]-values[i])-abs(x-values[i]))
                      +c[i]*(a[i]-x)-e[i]*abs(a[i]-x))
        earned += forest.update(gains)
    policy = Average(q.shape[1], forest.ranks, np.sort(thresholds.T, axis=1))
    return Run(policy, earned/n, history)
