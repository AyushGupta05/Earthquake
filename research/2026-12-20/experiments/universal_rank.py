"""P216. One fitted distribution per signal for every positive class price.

The policy stores score cutoffs and fractions, never the training signals.
Class probabilities are input separately from the frequency of a signal.
"""
from dataclasses import dataclass

import numpy as np

from experiments.rank_games import Band, grid, vector


def ratio(low, high):
    with np.errstate(over="ignore"):
        return np.divide(low, high, out=np.full_like(low, np.inf), where=high > 0.)


def order_key(p):
    """A smaller key means larger relative probability on higher classes."""
    if p.shape[1] == 2:
        return ratio(p[:, 0], p[:, 1])
    if np.any(p <= 0.):
        raise ValueError("Use positive probabilities with more than two classes")
    row = p/p.sum(1, keepdims=True)
    key = -np.sum(row*np.arange(p.shape[1]), axis=1)
    order = np.argsort(key, kind="stable")
    log_odds = np.diff(np.log(p[order]), axis=1)
    change = np.diff(log_odds, axis=0)
    if (change > 1.e-11).any() or (abs(change[np.diff(key[order]) == 0.]) > 1.e-11).any():
        raise ValueError("Class likelihood ratios are not ordered")
    return key


@dataclass
class Design:
    anchor: np.ndarray
    probabilities: np.ndarray
    knots: tuple
    weights: np.ndarray | None = None

    def __post_init__(self):
        p = self.probabilities = np.asarray(self.probabilities, float)
        if (p.ndim != 2 or p.shape[1] < 2 or p.shape[1] != len(self.knots)
                or not p.size or np.any(p < 0.) or not np.isfinite(p).all()
                or np.any(p.sum(axis=1) <= 0.) or not np.isfinite(p.sum())):
            raise ValueError("Invalid class probabilities")
        self.key = order_key(p)
        n = len(p)
        self.anchor = vector(self.anchor, n)
        self.weights = np.ones(n) if self.weights is None else vector(self.weights, n)
        self.mass = p*self.weights[:, None]
        if (self.weights <= 0.).any() or not np.isfinite(self.mass.sum()):
            raise ValueError("Invalid sampling weights")
        self.knots = tuple(grid(q) for q in self.knots)
        ends = [self.knots[0][0, 0]]
        for q in self.knots:
            if (len(q) != n or not np.all(q[:, 0] == ends[-1])
                    or not np.all(q[:, -1] == q[0, -1]) or ends[-1] >= q[0, -1]):
                raise ValueError("Expected adjacent classes with common endpoints")
            ends.append(q[0, -1])
        self.ends = np.array(ends)

    @property
    def classes(self):
        return len(self.knots)

    def part(self, rows):
        return Design(self.anchor[rows], self.probabilities[rows],
                      tuple(q[rows] for q in self.knots), self.weights[rows])

    def views(self, private):
        if private and (self.classes != 2 or not .5 <= private <= 1.):
            raise ValueError("Private certification requires two classes and at least half")
        for j, q in enumerate(self.knots):
            a = self.anchor.clip(self.ends[j], self.ends[j+1])
            if private:
                q = (np.minimum if j else np.maximum)(q, a[:, None])
            yield q, a, self.mass[:, j]

    def gains(self, bands, x, private=0.):
        """Original payoffs. This check does not use the constructed distributions."""
        x = vector(x, len(self.anchor))
        if (len(bands) != self.classes or not 0. <= private <= 1.
                or any(len(box.lower)+1 != q.shape[1] for box, q in zip(bands, self.knots))):
            raise ValueError("Incompatible ambiguity model")
        out = np.empty(self.classes)
        for j, (box, (q, a, b)) in enumerate(zip(bands, self.views(0.))):
            values = np.einsum("i,ij->j", b, abs(self.anchor[:, None]-q)-abs(x[:, None]-q))
            common = sum(s*values[l:r+1].min() for s, l, r in zip(*box.intervals()))
            local = np.sum(b*(abs(self.anchor-a)-abs(x-a)))
            out[j] = (1.-private)*common+private*local
        return out


@dataclass
class Window:
    """For each drop in rank, store a score and a fraction of the tied group."""
    ranks: np.ndarray
    keys: np.ndarray
    fractions: np.ndarray

    def issue(self, key, q):
        ix = np.searchsorted(self.keys, key)
        rows = np.arange(len(q))
        out = q[rows, self.ranks[ix]].copy()
        # A tied group can span multiple changes. Integrate the optimal
        # label along the group's fractional traversal, not the rank index.
        after = np.searchsorted(self.keys, key, side="right")
        use = np.flatnonzero(ix < after)
        while len(use):
            j = ix[use]
            out[use] += (1.-self.fractions[j])*(q[use, self.ranks[j+1]]-q[use, self.ranks[j]])
            ix[use] += 1
            use = use[ix[use] < after[use]]
        return out


def first(cost, small, big):
    """First transition to the smaller rank in an interpolated prefix scan."""
    if cost[0, small] <= cost[0, big]:
        return -1, 0.
    lo, hi = 0, len(cost)-1
    if cost[hi, small] > cost[hi, big]:
        return hi, 1.
    while hi > lo+1:
        mid = (lo+hi)//2
        if cost[mid, small] <= cost[mid, big]:
            hi = mid
        else:
            lo = mid
    before = cost[lo, small]-cost[lo, big]
    after = cost[hi, big]-cost[hi, small]
    return lo, before/(before+after)


def build_window(cost, keys, start, stop):
    """Lower envelope in fractional prefix order. Each rank enters at most once."""
    ranks, changes = [], []
    for j in range(stop, start-1, -1):
        while ranks:
            at = first(cost, j, ranks[-1])
            if at > changes[-1]:
                break
            changes.pop()
            ranks.pop()
        if not ranks:
            at = (-1, 0.)
        if at[0] < len(keys):
            ranks.append(j)
            changes.append(at)
    indices = np.array([g for g, _ in changes[1:]], int)
    return Window(np.array(ranks, int), keys[indices],
                  np.array([s for _, s in changes[1:]]))


def costs(order, starts, q, a, b):
    """C_g(r), with the entire tied group entering at the same time."""
    residual = (b[:, None]*(q-a[:, None]))[order]
    plus = np.add.reduceat(residual.clip(min=0.), starts, axis=0)
    minus = np.add.reduceat((-residual).clip(min=0.), starts, axis=0)
    v = np.zeros((len(starts)+1, q.shape[1]))
    np.cumsum(plus, axis=0, out=v[1:])
    v[:-1] += np.cumsum(minus[::-1], axis=0)[::-1]
    return v


@dataclass
class Rule:
    length: int
    weights: np.ndarray
    windows: tuple

    def issue(self, key, q, a, j, private):
        if q.shape[1] != self.length:
            raise ValueError("Changed rank grid")
        if private == 1.:
            return a[:, None]
        out = np.column_stack([w.issue(key, q) for w in self.windows])
        if private:
            out = np.column_stack((out, a)) if j else np.column_stack((a, out))
        if np.any(np.diff(out, axis=1) < -1.e-9):
            raise ArithmeticError("Rank window order reversed")
        return np.maximum.accumulate(out, axis=1).clip(q[:, :1], q[:, -1:])


@dataclass
class Distribution:
    atoms: tuple
    weights: tuple
    probs: np.ndarray
    key: np.ndarray

    def median(self, price, upper=False):
        d = len(self.atoms)
        lam = vector(price, d)
        if np.any(lam <= 0.):
            raise ValueError("Class prices must be positive")
        mass = np.column_stack([self.probs[:, j, None]*(v*lam[j])
                                for j, v in enumerate(self.weights)])
        s = np.cumsum(mass, axis=1)
        total = s[:, -1:]
        if not np.isfinite(total).all() or np.any(total <= 0.):
            raise ValueError("Invalid effective mass")
        ix = ((s <= .5*total) if upper else (s < .5*total)).sum(axis=1)
        return np.column_stack(self.atoms)[np.arange(len(s)), ix]


@dataclass
class Policy:
    ends: np.ndarray
    private: float
    rules: tuple
    constant: np.ndarray

    def issue(self, design):
        if not np.array_equal(self.ends, design.ends):
            raise ValueError("Changed class boundaries")
        z = tuple(rule.issue(design.key, q, a, j, self.private)
                  for j, (rule, (q, a, _)) in enumerate(zip(self.rules, design.views(self.private))))
        return Distribution(z, tuple(r.weights for r in self.rules), design.probabilities, design.key)

    @property
    def changes(self):
        return sum(len(w.keys) for r in self.rules for w in r.windows)


def lower(constant, mass, distribution, x):
    """Lower gain on the design used to construct the policy."""
    x = vector(x, len(mass))
    out = np.array(constant, float, copy=True)
    for j, (q, w) in enumerate(zip(distribution.atoms, distribution.weights)):
        out[j] -= np.einsum("i,ij,j->", mass[:, j], abs(q-x[:, None]), w)
    return out


def fit(design, bands: tuple[Band, ...], private=0.):
    """Compress the all-price reduction. No label outcomes enter this function."""
    if len(bands) != design.classes:
        raise ValueError("Expected one band for each class")
    order, indices = np.unique(design.key, return_inverse=True)
    perm = np.argsort(indices, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(indices[perm]))+1]
    rules, constant = [], []
    for j, ((q, a, b), band) in enumerate(zip(design.views(private), bands)):
        if len(band.lower) != q.shape[1]-1:
            raise ValueError("Changed rank grid")
        offset = np.sum(b*abs(design.anchor-a))
        weights, left, right = band.intervals()
        if private == 1.:
            rules.append(Rule(q.shape[1], np.ones(1), ()))
            constant.append(offset)
            continue
        cost = costs(perm, starts, q, a, b)
        windows = []
        for mass, lo, hi in zip(weights, left, right):
            windows.append(build_window(cost, order, lo, hi))
            boundary = cost[[0, -1], lo:hi+1]
            offset += (1.-private)*mass*boundary.min(axis=1).sum()
        prob = weights*(1.-private)
        if private:
            prob = np.r_[prob, private] if j else np.r_[private, prob]
        rules.append(Rule(q.shape[1], prob, tuple(windows)))
        constant.append(offset)
    return Policy(design.ends.copy(), private, tuple(rules), np.array(constant))
