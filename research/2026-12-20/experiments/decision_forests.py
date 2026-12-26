"""P250 tabular forecast inputs and an unbinned first-bank leaf median."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestRegressor

from experiments import transfer
from experiments.projection import UniformBins


SEED = 3911000


@dataclass(frozen=True)
class Scale:
    low: float
    step: float
    threshold: float

    @classmethod
    def from_fit(cls, y, threshold):
        a = np.asarray(y, float)
        if (a.ndim != 1 or not len(a) or not np.isfinite(a).all() or np.ptp(a) <= 0.
                or not a.min() <= threshold <= a.max()):
            raise ValueError("Bad training scale")
        return cls(float(a.min()), float(np.ptp(a)/10.), float(threshold))

    @property
    def cut(self):
        return (self.threshold-self.low)/self.step

    @property
    def shifted(self):
        return float(np.clip(round(self.cut-1., 1), -.9, 8.9))

    def units(self, x):
        return (x-self.low)/self.step

    def shift(self, v):
        return (v-self.cut)+self.shifted

    def native(self, v):
        return np.where(v == self.cut, self.threshold, self.low+self.step*v)

    def restore(self, shifted):
        return self.native((shifted-self.shifted)+self.cut)


def weighted_median(fit_leaf, query_leaf, y, chunks=256):
    """Equal mass per tree, uniform over every training member of a reached leaf."""
    if (fit_leaf.ndim != 2 or len(fit_leaf) != len(y) or not len(y)
            or not np.isfinite(y).all() or query_leaf.ndim != 2 or not len(query_leaf)
            or fit_leaf.shape[1] != query_leaf.shape[1] or chunks < 1
            or not fit_leaf.shape[1] or min(fit_leaf.min(), query_leaf.min()) < 0):
        raise ValueError("Incompatible leaves")
    n, nt = fit_leaf.shape
    height = 1+np.maximum(fit_leaf.max(axis=0), query_leaf.max(axis=0))
    offsets = np.cumsum(height)-height
    order = np.argsort(y, kind="stable")
    # Membership rows index all nodes of all trees. Columns are sorted by response.
    ix = (fit_leaf[order]+offsets).ravel()
    count = np.bincount(ix, minlength=int(height.sum()))
    membership = csr_matrix((1./count[ix], (ix, np.repeat(np.arange(n), nt))),
                            shape=(len(count), n))
    membership.sort_indices()
    answer = np.empty(len(query_leaf))
    for start in range(0, len(query_leaf), chunks):
        rows = query_leaf[start:start+chunks]+offsets
        if np.any(count[rows] == 0):
            raise ValueError("Empty training leaf")
        left = csr_matrix((np.ones(rows.size), rows.ravel(), np.arange(len(rows)+1)*nt),
                          shape=(len(rows), len(count)))
        prob = (left @ membership).tocsr()
        prob.sum_duplicates()
        prob.sort_indices()
        for j, (a, b) in enumerate(zip(prob.indptr[:-1], prob.indptr[1:], strict=True)):
            cdf = np.cumsum(prob.data[a:b])
            if abs(cdf[-1]-nt) > 1.e-8:
                raise ArithmeticError("Incomplete leaf mass")
            k = np.searchsorted(cdf, cdf[-1]*.5)
            # Resolve numerically ambiguous half-mass ties using the integer leaf counts.
            near = [m for m in (k-1, k) if 0 <= m < len(cdf) and abs(cdf[m]-.5*nt) < 1.e-8]
            if near:
                m = near[0]
                pos = prob.indices[a+m]
                mass = Fraction(0)
                for leaf in rows[j]:
                    lo, hi = membership.indptr[leaf:leaf+2]
                    num = np.searchsorted(membership.indices[lo:hi], pos, side="right")
                    mass += Fraction(int(num), int(hi-lo))
                k = m if 2*mass >= nt else m+1
            answer[start+j] = y[order[prob.indices[a+k]]]
    return answer


def banks(x, y, held):
    """Identical tree settings and bin convention to the previous P250 input generator."""
    if (x.ndim != 2 or held.ndim != 2 or x.shape[1] != held.shape[1] or y.shape != (len(x),)
            or len(x) < 2 or not len(held) or not all(np.isfinite(a).all() for a in (x, y, held))
            or not np.ptp(y) > 0.):
        raise ValueError("Invalid forest inputs")
    combined = np.vstack((x, held))
    train = np.arange(len(x))
    ids = np.rint(100*(y-y.min())/np.ptp(y)).astype(int)
    # leaf_forecast indexes y only on 'train'. No held-out labels are passed.
    raw = [transfer.leaf_forecast(combined, y, train, ids, spec, SEED+i)[len(x):].copy()
           for i, spec in enumerate(transfer.BANKS)]
    pool = np.mean(raw, axis=0, dtype=float)
    _, proportion, minimum = transfer.BANKS[0]
    first = RandomForestRegressor(n_estimators=64, random_state=SEED,
                                  max_features=proportion, min_samples_leaf=minimum, n_jobs=1)
    first.fit(x, y)
    fit_leaf, test_leaf = first.apply(x), first.apply(held)
    median = weighted_median(fit_leaf, test_leaf, y)
    return [a.astype("f4") for a in (pool, *raw)], median


def bins(a):
    return UniformBins(a, lower=-.05)


def features(prob, scale):
    """Six two-sided summaries of each of the six distributions in P274 units."""
    if len(prob) != 6 or any(a.shape != (len(prob[0]), 101) for a in prob):
        raise ValueError("Expected the pool plus five banks")
    cols = []
    for a in prob:
        f = bins(a)
        mean = np.einsum("ij,j->i", f.p, np.arange(101)/10.)
        cols.extend((scale.shift(f.quantile(.5)), scale.shift(f.quantile(.25)),
                     scale.shift(f.quantile(.75)), scale.shift(mean),
                     np.clip(1.-f.prob(scale.cut-1.), 0., 1.),
                     np.clip(1.-f.prob(scale.cut), 0., 1.)))
    return np.asarray(np.column_stack(cols), dtype="f4")
