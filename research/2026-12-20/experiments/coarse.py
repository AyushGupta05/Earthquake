"""P202. Protecting forecasts with ordered label intervals and shared laws.

The numerical problem takes a known, unnormalized joint mass on signals and
classes. In class j all active signals in the same block share an unknown law
on [edge[j],edge[j+1]]. A randomized reference is independent of the within-
block label given the signal. Each signal receives one deterministic action.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Problem:
    edges: np.ndarray
    joint: np.ndarray
    reference: np.ndarray
    lottery: np.ndarray | None = None
    groups: np.ndarray | None = None

    def __post_init__(self):
        e = self.edges = np.asarray(self.edges, float)
        p = self.joint = np.asarray(self.joint, float)
        a = self.reference = np.asarray(self.reference, float)
        if (p.ndim != 2 or not min(p.shape) or not np.isfinite(p).all() or (p < 0.).any()
                or not np.isfinite(p.sum()) or (p.sum(1) <= 0.).any()):
            raise ValueError("Need a nonnegative observation table with positive row totals")
        n, k = p.shape
        if e.shape != (k+1,) or not np.isfinite(e).all() or np.any(np.diff(e) <= 0.):
            raise ValueError("Need strictly ordered interval boundaries")
        if a.ndim == 1:
            a = self.reference = a[:, None]
        if (a.ndim != 2 or not a.shape[1] or a.shape[0] != n or not np.isfinite(a).all()
                or (a < e[0]).any() or (a > e[-1]).any()):
            raise ValueError("Need a bounded reference lottery in every row")
        w = np.ones_like(a) if self.lottery is None else np.asarray(self.lottery, float)
        if (w.shape != a.shape or not np.isfinite(w).all() or (w < 0.).any()
                or not np.isfinite(w.sum(1)).all() or not np.all(w.sum(1) > 0.)):
            raise ValueError("Invalid lottery weights")
        self.lottery = w/w.sum(1, keepdims=True)
        g = np.zeros(p.shape, int) if self.groups is None else np.asarray(self.groups)
        if g.shape != p.shape or not np.issubdtype(g.dtype, np.integer):
            raise ValueError("Each signal and class needs an integer block")
        self.groups = g

    def priced(self, price):
        w = np.asarray(price, float)
        if w.shape != (self.joint.shape[1],) or np.any(w <= 0.) or not np.isfinite(w).all():
            raise ValueError("Need strictly positive class prices")
        a = self.joint*w
        if not np.isfinite(a.sum()) or not np.array_equal(a > 0., self.joint > 0.):
            raise ValueError("Unrepresentable priced mass")
        return a

    def blocks(self):
        for j in range(self.joint.shape[1]):
            active = np.flatnonzero(self.joint[:, j] > 0.)
            ids = self.groups[active, j]
            ix = np.argsort(ids, kind="stable")
            parts, starts = np.unique(ids[ix], return_index=True)
            for label, rows in zip(parts, np.split(active[ix], starts[1:])):
                yield j, int(label), rows

    def knots(self, j, rows):
        l, u = self.edges[j:j+2]
        return np.unique(np.r_[l, u, self.reference[rows].clip(l, u).ravel()])

    def gains(self, action):
        """Exact class infima. Evaluate all reference knots for small problems."""
        a = np.asarray(action, float)
        if a.shape != (len(self.joint),) or not np.isfinite(a).all():
            raise ValueError("A finite point per signal is required")
        out = np.zeros(self.joint.shape[1])
        for j, _, ix in self.blocks():
            y = self.knots(j, ix)
            ref = np.einsum("ij,ijk->ik", self.lottery[ix],
                            np.abs(self.reference[ix, :, None] - y))
            diff = ref - np.abs(a[ix, None] - y)
            out[j] += np.einsum("i,ij->j", self.joint[ix, j], diff).min()
        return out


@dataclass
class Allocation:
    means: np.ndarray
    cut: np.ndarray

    def adverse(self, lo, hi, rank):
        """CDF increments of a least favorable label law on this block."""
        r = np.unique(rank)
        if not np.isfinite(r).all() or len(r) != len(self.cut)+1:
            raise ValueError("Rank grid does not match quantile blocks")
        return np.r_[lo, self.cut, hi], np.diff(np.r_[0., r.clip(0., 1.), 1.])


def allocate(values, mass, rank, capacity):
    """Means of consecutive quantile blocks, grouping equal ranks before sorting."""
    v, w, r, b = (np.asarray(a, float) for a in (values, mass, rank, capacity))
    if (v.ndim != 1 or not len(v) or r.ndim != 1 or not len(r) or w.shape != v.shape
            or b.shape != r.shape or not all(np.isfinite(a).all() for a in (v, w, r, b))
            or (b <= 0.).any() or (w < 0.).any() or not 0. < w.sum() < np.inf
            or not np.isfinite(b.sum())):
        raise ValueError("Invalid source or target quantile masses")
    order = np.argsort(v, kind="stable")
    order = order[w[order] > 0.]
    val = v[order]
    levels, ids = np.unique(r, return_inverse=True)
    f = np.cumsum(w[order])
    g = np.cumsum(np.bincount(ids, weights=b, minlength=len(levels)))
    f /= f[-1]
    g /= g[-1]
    # Divide at the union of both sets of boundaries. An atom may span
    # several targets. Integrate by positive increments to avoid cancellation.
    edges = np.union1d(f, g)
    width = np.diff(np.r_[0., edges])
    src = np.searchsorted(f, edges)
    dst = np.searchsorted(g, edges)
    total = np.bincount(dst, weights=width, minlength=len(g))
    sums = np.bincount(dst, weights=width*val[src], minlength=len(g))
    split = val[np.searchsorted(f, g)]
    mean = np.divide(sums, total, out=split.copy(), where=total > 0.)
    return Allocation(mean[ids], split[:-1])


def fraction(table):
    """Local quantile of the weighted median, extended outside the active interval."""
    end = np.cumsum(table, axis=1)
    start = np.column_stack((np.zeros(len(table)), end[:, :-1]))
    middle = .5*end[:, -1:]
    local = np.divide(middle-start, table, out=np.zeros_like(table), where=table > 0.)
    # At flat stretches use the leftmost median. Empty classes before it
    # have full interval projection, those after it have zero projection.
    return np.where(start >= middle, 0., np.where(end <= middle, 1., local.clip(0., 1.)))


@dataclass
class Answer:
    point: np.ndarray
    local: np.ndarray
    transported: np.ndarray
    laws: dict


def solve(problem, price):
    """Exact supported solution, up to floating point arithmetic."""
    p = problem.priced(price)
    r = fraction(p)
    l, u = problem.edges[:-1], problem.edges[1:]
    matched = np.broadcast_to(l, p.shape).copy()
    laws = {}
    for j, group, ix in problem.blocks():
        val = problem.reference[ix].clip(l[j], u[j]).ravel()
        w = p[ix, j]
        rank = r[ix, j]
        a = allocate(val, (problem.lottery[ix]*w[:, None]).ravel(), rank, w)
        matched[ix, j] = a.means
        laws[j, group] = a.adverse(l[j], u[j], rank)
    clips = np.where(r <= 0., l, np.where(r >= 1., u, matched))
    point = problem.edges[0] + np.sum(clips-l, axis=1)
    np.testing.assert_allclose(point[:, None].clip(l, u), clips, atol=2.e-11, rtol=1.e-12)
    return Answer(point, r, matched, laws)


def two_bounds(problem):
    """Low and high endpoints of the box generating the two-class frontier.

    Positive mass in both cells of every row keeps the endpoint construction
    unambiguous. Conditional partitions may differ between the two classes.
    """
    if problem.joint.shape[1] != 2 or (problem.joint <= 0.).any():
        raise ValueError("Need two positive classes")
    out = np.empty_like(problem.joint)
    ratio = problem.joint[:, 1] / problem.joint[:, 0]
    if (ratio <= 0.).any() or not np.isfinite(ratio).all():
        raise ValueError("Unrepresentable ratios")
    for j, _, ix in problem.blocks():
        lo, hi = problem.edges[j:j+2]
        v = problem.reference[ix].clip(lo, hi).ravel()
        w = problem.joint[ix, j]
        a = allocate(v, (problem.lottery[ix]*w[:, None]).ravel(), ratio[ix], w)
        out[ix, j] = a.means
    return out


def upper_bound(problem, price, laws, evaluation=None):
    """Best attainable gain against specific label laws, optionally evaluate a rule."""
    table = problem.priced(price)
    atoms, weights = [], []
    for j, group, ix in problem.blocks():
        y, w = (np.asarray(a, float) for a in laws[j, group])
        if (y.ndim != 1 or w.shape != y.shape or not np.isfinite(y).all()
                or not np.isfinite(w).all() or (y < problem.edges[j]).any()
                or (y > problem.edges[j+1]).any() or (w < 0.).any()
                or abs(w.sum()-1.) > 1.e-10):
            raise ValueError("Invalid adversarial probabilities")
        q = np.zeros((len(table), len(y)))
        q[ix] = table[ix, j, None]*w
        atoms.append(y)
        weights.append(q)
    y = np.concatenate(atoms)
    w = np.column_stack(weights)
    order = np.argsort(y)
    total = np.cumsum(w[:, order], axis=1)
    median = y[order[(total < .5*total[:, -1:]).sum(1)]]
    ref = np.einsum("ij,ijk->ik", problem.lottery, np.abs(problem.reference[:, :, None]-y))

    def gain(x):
        return np.sum(w*(ref-np.abs(x[:, None]-y)))

    value = gain(median)
    if evaluation is None:
        return value
    return value, gain(np.asarray(evaluation, float))
