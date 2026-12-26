"""P214. Decisions robust to uncertainty in two conditional rank distributions."""
from dataclasses import dataclass

import numpy as np
import torch

from experiments import coarse_policy as old
from experiments import rank_games as game
from experiments import rank_physical
from experiments.coarse_policy import PRICES, combine, gains_at, rates
from experiments.exchange_numeric import select
from experiments.frontier import wmed

GAPS = 32
U = (np.arange(GAPS)+.5)/GAPS
PRIMARY = "P214"
CENTER = "P214_center"
UNIFORM = "P214_uniform"
PHYSICAL = "P212"
FULL = old.FULL
VERSIONS = (PRIMARY, CENTER, UNIFORM, PHYSICAL, old.PRIMARY)
MATCHED = ("P214_fixed", "P214_nominal", "P214_median")
METHODS = (*VERSIONS, *MATCHED, FULL)


def cut_fraction(law, threshold):
    pos = (threshold-law.lower)/law.width
    if abs(pos-round(pos)) <= 4.*np.finfo(float).eps*max(1., abs(pos)):
        pos = float(round(pos))
    return (pos-np.arange(law.k)).clip(0., 1.)


def conditional(law, start, stop, lo, hi):
    """Sum each side directly. Subtracting from one invents mass in empty tails."""
    mass = law.p*(stop-start)
    cdf = np.zeros_like(law.cdf)
    np.cumsum(mass, axis=1, out=cdf[:, 1:])
    total = cdf[:, -1].copy()
    levels = total[:, None]*(np.arange(1, GAPS)/GAPS)
    index = torch.searchsorted(torch.from_numpy(cdf),
                               torch.from_numpy(levels)).numpy().clip(1, law.k)-1
    row = law.rows[:, None]
    delta = levels-cdf[row, index]
    # Fractions here are in full bin widths, even at the split bin.
    p = law.p[row, index]
    frac = np.divide(delta, p, out=np.zeros_like(p), where=p > 0.).clip(0., 1.)
    q = np.empty((law.n, GAPS+1))
    q[:, 0], q[:, -1] = lo, hi
    q[:, 1:-1] = (law.lower+law.width*(index+start[index]+frac)).clip(lo, hi)
    return total, np.maximum.accumulate(q, axis=1)


@dataclass
class Map:
    threshold: float
    low: np.ndarray
    high: np.ndarray
    knots: tuple

    @classmethod
    def make(cls, law, threshold):
        lo, hi = law.lower, law.lower+law.width*law.k
        if not lo < threshold < hi or not law.n:
            raise ValueError("Expected observations and an interior cutoff")
        cut = cut_fraction(law, threshold)
        p, low = conditional(law, np.zeros_like(cut), cut, lo, threshold)
        q, high = conditional(law, cut, np.ones_like(cut), threshold, hi)
        return cls(float(threshold), p/(p+q), q/(p+q), (low, high))

    def scores(self, k):
        """Clipped signed price ratios. Force the cutoff on equal class weights."""
        if k < 1. or not np.isfinite(k):
            raise ValueError("Invalid high price")
        low = self.low
        high = k*self.high
        return (-np.divide(high, low, out=np.ones_like(low), where=low > high),
                np.divide(low, high, out=np.ones_like(low), where=high > low))

    def masses(self, w):
        return w*self.low, w*self.high

    def gains(self, a, x, w, bands):
        """Evaluate directly at the unprojected actions, including exterior terms."""
        lower = []
        for q, b, band in zip(self.knots, self.masses(w), bands):
            diff = abs(a[:, None]-q)-abs(x[:, None]-q)
            g = np.einsum("i,ij->j", b, diff)
            mass, start, stop = band.intervals()
            lower.append(sum(t*g[l:r+1].min() for t, l, r in zip(mass, start, stop)))
        return np.array([sum(lower), lower[1]])


def band(center, radius=0.):
    d = 4.*radius*center*(1.-center)
    return game.Band(center-d, center+d)


def calibrate(law, table, y, seq, w):
    """Shrink each conditional PIT with sequence-effective calibration size."""
    seq = np.asarray(seq)
    if seq.shape != (law.n,):
        raise ValueError("Missing sequence identifiers")
    labels = game.vector(y, law.n)
    upper = labels >= table.threshold
    cut = cut_fraction(law, table.threshold)
    pos = ((labels-law.lower)/law.width)[:, None]
    covered = (pos-np.arange(law.k)).clip(0., 1.)
    # Avoid cancellation even when the upper class has only a trace of mass.
    extent = np.where(upper[:, None], 1.-cut, cut)
    part = np.where(upper[:, None], np.maximum(covered-cut, 0.), np.minimum(covered, cut))
    span = np.sum(law.p*extent, axis=1)
    used = np.sum(law.p*part, axis=1)
    frac = np.divide(used, span, out=np.full_like(span, .5), where=span > 0.).clip(0., 1.)
    center, radius, size = [], [], []
    for use in (~upper, upper):
        z, m = U, 0.
        if use.any():
            weights = w[use]/w[use].sum()
            codes = np.unique(seq[use], return_inverse=True)[1]
            m = 1./np.sum(np.bincount(codes, weights=weights)**2)
            empirical = np.sum(weights[:, None]*(frac[use, None] <= U), axis=0)
            z = (m*empirical+64.*U)/(m+64.)
        center.append(z)
        radius.append(min(.1, 1./np.sqrt(m+64.)))
        size.append(m)
    return {PRIMARY:tuple(band(z, r) for z, r in zip(center, radius)),
            CENTER:tuple(band(z) for z in center),
            UNIFORM:tuple(band(U, r) for r in radius)}, size


def fixed(cdf):
    """Use the lower weighted median at an interior jump tie."""
    return game.Rule(1.-2.*cdf, np.zeros_like(cdf))


@dataclass
class Pair:
    price: float
    rules: tuple

    def predict(self, table, anchor):
        x = [r.predict(q, anchor, c) for r, q, c in
             zip(self.rules, table.knots, table.scores(self.price))]
        return np.where(table.low >= self.price*table.high, x[0], x[1])


def support(table, k, anchor, w, bands):
    """Optimize and independently verify the two priced worst gains."""
    total = 0.
    rules = []
    p = table.low
    imbalance = p-k*table.high
    for j, (q, b, c, box) in enumerate(zip(table.knots, table.masses(w),
                                            table.scores(k), bands)):
        a = anchor.clip(q[:, 0], q[:, -1])
        excess = (imbalance.clip(min=0.)*(a-table.threshold) if j
                  else (-imbalance).clip(min=0.)*(table.threshold-a))
        total += np.sum(w*excess)
        use = b > 0.
        if not use.any():
            rules.append(fixed(.5*(box.lower+box.upper)))
            continue
        problem = game.Problem(q[use], a[use], b[use]*(k if j else 1.),
                               c[use], 0., box)
        if np.array_equal(box.lower, box.upper):
            rule = fixed(box.lower)
            total += problem.worst(rule.predict(problem.knots, problem.anchor, problem.score))
        else:
            result = game.solve(problem)
            rule = result.rule
            total += result.value
        rules.append(rule)
    model = Pair(k, tuple(rules))
    point = model.predict(table, anchor)
    g, h = table.gains(anchor, point, w, bands)
    diff = abs(g+(k-1.)*h-total)
    if not np.isfinite(diff) or diff > 2.e-8*max(1., abs(total)):
        raise ArithmeticError("Fitted rank rule failed the priced support check")
    return model, np.array([g, h]), diff


def report(name, plan, gains, attained, violation, moved):
    i, j, share = plan
    return dict(method=name, first=PRICES[max(0, i)], second=PRICES[max(0, j)],
                share=share, lower=gains[0], lower_high=gains[1],
                inductive=attained[0], inductive_high=attained[1], violation=violation,
                moved=moved)


def train(name, table, a, w, bands):
    models, path = {}, []
    scores = np.zeros((2, len(PRICES)))
    violation = 0.
    for index, k in enumerate(PRICES[1:], 1):
        model, scores[:, index], err = support(table, k, a, w, bands)
        models[index] = model
        g, h = scores[:, index]
        path.append(dict(method=name, price=k, gain=g, high_gain=h, support=g+(k-1.)*h,
                         violation=err))
        violation = max(violation, err)
    objective = scores[0]+(PRICES[1:, None]-1.)*scores[1]
    violation = max(float(np.max(objective.max(1)-np.diagonal(objective[:, 1:]))), violation)
    if violation > 2.e-8:
        raise ArithmeticError("Nonoptimal supported prices")
    plan = select(scores)
    chosen = {i:models[i] for i, _ in rates(plan) if i}
    policy = old.Policy(name, plan, chosen, {}, path)
    g = gains_at(scores, plan)
    x = policy.predict(table, a)
    actual = table.gains(a, x, w, bands)
    if np.any(actual < g-2.e-8):
        raise ArithmeticError("Mixed prediction missed the lower gains")
    policy.report = report(name, plan, g, actual, violation, np.mean(abs(x-a) > 1.e-9))
    return policy


@dataclass
class Repair:
    price: float
    edges: np.ndarray
    rules: dict

    def predict(self, table, anchor):
        if not np.array_equal(self.edges, table.edges):
            raise ValueError("Changed physical intervals")
        ix, c = table.coordinates(self.price)
        x = anchor.clip(table.edges[ix], table.edges[ix+1])
        for j in np.unique(ix):
            use = ix == j
            if j in self.rules:
                x[use] = self.rules[j].predict(anchor[use], c[use], old.EPS)
        return np.where(c >= 1., table.edges[ix], np.where(c <= -1., table.edges[ix+1], x))


def repair(legacy, table, a, weight):
    """Reissue only the selected P206 prices. Use the original sweep's weights."""
    w = weight/weight.sum()
    models, path = {}, []
    scores = np.zeros((2, len(PRICES)))
    violation = 0.
    for i, model in legacy.selected.items():
        k = model.price
        ix, c = table.coordinates(k)
        rules = {}
        for j, curve in enumerate(model.curves):
            if curve is None:
                continue
            b = w*(table.cdf[:, j+1]-table.cdf[:, j])*(1. if j < table.split else k)
            use = (b > 0.) & ((ix == j) | ((ix > j) & (a < curve.hi))
                            | ((ix < j) & (a > curve.lo)))
            cost = np.where(ix < j, 1., np.where(ix > j, -1., c))
            rules[j] = rank_physical.recover(curve, a[use], b[use], cost[use], old.EPS)
        value = model.gain+(k-1.)*model.high
        decision = models[i] = Repair(k, table.edges, rules)
        x = decision.predict(table, a)
        scores[:, i] = table.gains(a, x, weight, old.EPS)
        g, h = scores[:, i]
        err = abs(g+(k-1.)*h-value)
        if not np.isfinite(err) or err > 2.e-8*max(1., abs(value)):
            raise ArithmeticError("Inconsistent physical recovery")
        violation = max(violation, err)
        path.append(dict(method=PHYSICAL, price=k, gain=g, high_gain=h,
                         support=value, violation=err, previous=model.gain,
                         previous_high=model.high))
    policy = old.Policy(PHYSICAL, legacy.plan, models, {}, path)
    x = policy.predict(table, a)
    actual = table.gains(a, x, weight, old.EPS)
    guaranteed = gains_at(scores, legacy.plan)
    if np.any(actual < guaranteed-2.e-8):
        raise ArithmeticError("Mixed physical prediction missed its lower gains")
    policy.report = report(PHYSICAL, legacy.plan, guaranteed, actual, violation,
                           np.mean(abs(x-a) > 1.e-9))
    return policy


@dataclass
class Rules:
    rules: dict
    centers: tuple
    continuous: tuple
    cutoff: float

    def apply(self, law, anchor):
        a = game.vector(anchor, law.n)
        table = Map.make(law, self.cutoff)
        physical = old.Table.make(law, self.cutoff)
        out = {name:z.predict(physical if name in (old.PRIMARY, PHYSICAL) else table, a)
               for name, z in self.rules.items()}
        plan = self.rules[PRIMARY].plan
        for name, rules in (("P214_fixed", self.centers), ("P214_nominal", (fixed(U),)*2)):
            terms = {i:Pair(PRICES[i], rules).predict(table, a) for i, _ in rates(plan) if i}
            out[name] = combine(terms, a, plan)
        used = sorted({i for p in (plan, self.continuous) for i, _ in rates(p) if i})
        terms = dict(zip(used, wmed(law, self.cutoff, PRICES[used]).T)) if used else {}
        out["P214_median"] = combine(terms, a, plan)
        out[FULL] = combine(terms, a, self.continuous)
        return out


def fit(law, threshold, anchor, weight, y, seq):
    table = Map.make(law, threshold)
    a, w = (game.vector(x, law.n) for x in (anchor, weight))
    if np.any(w <= 0.) or not np.isfinite(w.sum()):
        raise ValueError("Observation weights must be positive")
    p = w/w.sum()
    boxes, size = calibrate(law, table, y, seq, p)
    rules = {name:train(name, table, a, p, box) for name, box in boxes.items()}
    physical = old.Table.make(law, threshold)
    legacy = old.train(old.PRIMARY, physical, a, w, old.EPS)
    rules[old.PRIMARY] = legacy
    rules[PHYSICAL] = repair(legacy, physical, a, w)
    for z in rules.values():
        z.report.update(effective_low=size[0], effective_high=size[1])
    return Rules(rules, tuple(fixed(b.lower) for b in boxes[CENTER]),
                 old.full_plan(law, threshold, a, w), threshold)
