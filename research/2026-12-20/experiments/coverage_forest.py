"""A forest of paired-loss curves. Multiplicity and event IDs are training-only."""
from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from experiments.coverage_curve import Leaf
from experiments.probe import design
from experiments.quantile_rule import ceiling, score


METHODS = ("P17","P17_rows","P17_events","P17_endpoints","P17_no_margin","P17_peak")


def movement(f, r, t, prevalence):
    if not 0 < prevalence < 1:
        raise ValueError("A smoothed prevalence is required")
    r = f.vector(r)
    s = score(f,t)
    candidate = f.quantile(.55+.4*s/(s+prevalence))
    d = np.clip(candidate, r, ceiling(r,t))-r
    return np.where(d>1.e-9, d, 0.)


def pairs(group, repeats=12):
    rng = np.random.default_rng(27183)
    levels, row = np.unique(group, return_inverse=True)
    if len(levels)<2 or repeats<1:
        raise ValueError("At least two independent partitions and one pair required")
    for _ in range(repeats):
        a = (rng.permutation(len(levels))%2)[row].astype(bool)
        for train in (a, ~a):
            yield train, int(rng.integers(1, 2**31-1))


@dataclass
class Partition:
    tree: object
    actions: np.ndarray

    def predict(self, x):
        if self.tree is None:
            return np.broadcast_to(self.actions[0], (len(x),len(METHODS)))
        return self.actions[self.tree.apply(x)]


def fit_leaf(ix, u, w, n, all_controls):
    val = np.zeros(len(METHODS))
    if len(ix):
        leaf = Leaf(u[ix], w[ix], n[ix])
        if all_controls:
            val = leaf.steps()
        else:
            val[0] = leaf.envelope().limit
    return val


def partition(x, u, w, n, train, seed, controls):
    """Learn the split and set leaf coefficients on disjoint sequence sets."""
    fit = np.flatnonzero(train & (w>0.))
    val = np.flatnonzero(~train & (w>0.))
    if len(fit)<320 or len(val)==0:
        return Partition(None, fit_leaf(val, u, w, n, controls)[None,:])
    model = DecisionTreeRegressor(max_features=.4, max_leaf_nodes=24,
                                  min_samples_leaf=160, random_state=seed)
    model.fit(x[fit], 2*u[fit]-1., sample_weight=w[fit]/np.sqrt(n[fit]))
    actions = np.zeros((model.tree_.node_count,len(METHODS)))
    assignment = model.apply(x[val])
    for leaf in np.unique(assignment):
        ix = val[assignment==leaf]
        actions[leaf] = fit_leaf(ix, u, w, n, controls)
    return Partition(model, actions)


@dataclass
class CoverageForest:
    cutoff: float
    prevalence: float
    full: list
    small: list
    unsplit: float

    def issue(self, f, r, spec, static):
        """Only uses the current record's forecast and current prefix features."""
        r = f.vector(r)
        d = movement(f, r, self.cutoff, self.prevalence)
        x = design(f, r, self.cutoff, spec, static)
        acts = np.zeros((len(r),len(METHODS)))
        mini = np.zeros(len(r))
        for part in self.full:
            acts += part.predict(x["P15"])
        for part in self.small:
            mini += part.predict(x["posterior"])[:,0]
        steps = dict(zip(METHODS, (acts/len(self.full)).T))
        steps.update(P17_posterior=mini/len(self.small), P17_unsplit=self.unsplit, P17_raw=1.)
        return {k:r+d*s for k,s in steps.items()}


def fit(f, r, t, spec, static, y, design_weight, size, sequence, repeats=12):
    y, w, r = map(f.vector, (y, design_weight, r))
    n = np.asarray(size)
    group = np.asarray(sequence)
    if (group.shape!=y.shape or n.shape!=y.shape or (w<=0).any() or (n<1).any()
            or not np.isfinite(group).all() or not np.isfinite(n).all() or (n!=np.floor(n)).any()):
        raise ValueError("Need observed group counts, sequence IDs and positive design weights")
    p = float((w[y>=t].sum()+.5)/(w.sum()+1.))
    d = movement(f, r, t, p)
    x = design(f, r, t, spec, static)
    u = np.clip((y-r)/np.maximum(d,1.e-9),0.,1.)
    mass = d*w
    full, small = [], []
    for train, seed in pairs(group, repeats):
        full.append(partition(x["P15"], u, mass, n, train, seed, True))
        small.append(partition(x["posterior"], u, mass, n, train, seed, False))
    unsplit = fit_leaf(np.flatnonzero(mass>0), u, mass, n, False)[0]
    return CoverageForest(t, p, full, small, unsplit)
