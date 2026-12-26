"""P206. Select and issue a point from a coarse conditional distribution."""
from dataclasses import dataclass

import numpy as np

from experiments.exchange_numeric import posterior, select
from experiments.frontier import wmed
from experiments.interval_transfer import Curve, scan
from experiments.lattice_rule import RATIOS

PRICES = np.r_[0., RATIOS[RATIOS >= 1.]]
EPS = .125
WIDTH = .5
PRIMARY = "P206"
VERSIONS = {PRIMARY:EPS, "P206_shared":0., "P206_private":1.}
MATCHED = ("P206_median", "P206_uniform", "P206_project", "P206_half",
           "P206_fine", "P206_wide")
FULL = "P206_full"


def boundaries(f, cutoff, width):
    lo, hi = f.lower, f.lower+f.k*f.width
    if not np.isfinite([lo, hi, cutoff, width]).all() or not (lo < cutoff < hi and width > 0.):
        raise ValueError("Expected an interior cutoff and positive interval width")
    m = int(np.ceil((hi-lo)/width))
    if m > 4096:
        raise ValueError("Too many intervals")
    knots = cutoff+width*np.arange(-m, m+1)
    use = ((knots > lo+1.e-12) & (knots < hi-1.e-12)) | (knots == cutoff)
    return np.r_[lo, knots[use], hi]


def vector(x, n):
    v = np.asarray(x, float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError("Expected one finite value per row")
    return v


@dataclass
class Table:
    edges: np.ndarray
    cdf: np.ndarray
    split: int

    @classmethod
    def make(cls, law, cutoff, width=WIDTH):
        edges = boundaries(law, cutoff, width)
        pos = ((edges-law.lower)/law.width).clip(0., law.k)
        i = pos.astype(int).clip(0, law.k-1)
        f = law.cdf[:, i]+law.p[:, i]*(pos-i)
        f[:, 0], f[:, -1] = 0., 1.
        cdf = np.maximum.accumulate(f.clip(0., 1.), axis=1)
        return cls(edges, cdf, int(np.searchsorted(edges, cutoff)))

    @property
    def n(self):
        return len(self.cdf)

    @property
    def low(self):
        return self.cdf[:, self.split]

    def coordinates(self, k):
        """Local, clipped signed slope at the weighted median class only."""
        if not np.isfinite(k) or k < 1.:
            raise ValueError("Expected high multiplier >= 1")
        half = .5*(self.low+k*(1.-self.low))
        target = np.where(half <= self.low, half, self.low+(half-self.low)/k).clip(0., 1.)
        j = (self.cdf[:, 1:] < target[:, None]).sum(1)
        row = np.arange(self.n)
        before, after = self.cdf[row, j], self.cdf[row, j+1]
        if not np.all(after > before):
            raise ArithmeticError("Empty weighted median interval")
        u = ((target-before)/(after-before)).clip(0., 1.)
        return j, 1.-2.*u

    def support(self, k, anchor, weight, eps):
        """Optimize one price. Rows already on the optimal side of a nonmedian
        interval exert zero one-sided cost and can be omitted from its sweep.
        """
        a = vector(anchor, self.n)
        w = vector(weight, self.n)
        if (not np.isfinite(eps) or not 0. <= eps <= 1. or np.any(w <= 0.)
                or not np.isfinite(w.sum()) or not len(a)
                or a.min() < self.edges[0]-1.e-6 or a.max() > self.edges[-1]+1.e-6):
            raise ValueError("Invalid anchor, mass or private fraction")
        a = a.clip(self.edges[0], self.edges[-1])
        w = w/w.sum()
        choice, score = self.coordinates(k)
        point = np.full(self.n, np.nan)
        models = []
        total, high = 0., 0.
        low = self.low
        for j, (l, u) in enumerate(zip(self.edges[:-1], self.edges[1:])):
            use = np.flatnonzero((choice == j) | ((choice > j) & (a < u))
                                | ((choice < j) & (a > l)))
            if not len(use):
                models.append(None)
                continue
            f0, f1 = self.cdf[use, j], self.cdf[use, j+1]
            m = choice[use]
            base = a[use].clip(l, u)
            row = w[use]
            current = row*(f1-f0)*(1. if j < self.split else k)
            down, up = m < j, m > j
            c = np.where(down, 1., np.where(up, -1., score[use]))
            x = np.where(down, l, np.where(up, u, base))
            live = current > 0.
            variable = 0.
            if eps < 1. and np.any(live):
                z = scan(base[live], current[live], c[live], eps, l, u)
                x[live] = z.point
                variable = z.value
                models.append(z.curve)
            else:
                x = np.where(c >= 1., l, np.where(c <= -1., u, x))
                models.append(None)
            # Add the excess of the linear coefficient over unit magnitude.
            # It does not affect the sorted events. Avoid division by tiny mass.
            lower = low[use]
            upper = 1.-lower
            full = lower+k*upper
            if j >= self.split:
                f0 = lower+k*(f0-lower)
                f1 = lower+k*(f1-lower)
            value = variable+np.sum(row*((2.*f0-full).clip(min=0.)*(base-l)
                                         +(full-2.*f1).clip(min=0.)*(u-base)))
            gain_high = (np.sum(row*upper*(x-base)) if j < self.split
                         else (value-np.sum(row*lower*(base-x)))/k)
            total += value
            high += gain_high
            point[use[m == j]] = x[m == j]
        if not np.isfinite(point).all():
            raise ArithmeticError("No class assigned")
        return Fit(k, self.edges, eps, models, total-(k-1.)*high, high), point

    def gains(self, anchor, point, weight, eps):
        """Realized worst improvement of a point rule on the fitted problem."""
        a, x, w = (vector(v, self.n) for v in (anchor, point, weight))
        if (w <= 0.).any() or not 0. <= eps <= 1.:
            raise ValueError("Invalid gain inputs")
        w = w/w.sum()
        gain = np.zeros(len(self.edges)-1)
        for j, (l, u) in enumerate(zip(self.edges[:-1], self.edges[1:])):
            b = w*(self.cdf[:, j+1]-self.cdf[:, j])
            use = (b > 0.) & (a != x)
            if not use.any():
                continue
            b, ref, p = b[use], a[use], x[use]
            # For y inside this interval the outside distances are constants.
            delta = np.sum(b*(abs(ref-l)-abs(p-l)))
            ref, p = ref.clip(l, u), p.clip(l, u)
            private = delta+np.sum(b*(p-ref-np.abs(p-ref)))
            knots = np.r_[ref, p]
            order = np.argsort(knots, kind="stable")
            slope = np.cumsum(np.r_[2.*b, -2.*b][order])
            area = np.cumsum(np.diff(knots[order])*slope[:-1])
            common = delta+min(0., float(area.min()))
            gain[j] = (1.-eps)*common+eps*private
        return np.array([gain.sum(), gain[self.split:].sum()])


class Issuance(Curve):
    """Treat a re-normalized copy of a training knot as the same price.

    This tolerance affects the inductive readout only. The support problem
    still uses the original unrounded signed ratios.
    """
    def at(self, key):
        lo = np.searchsorted(self.levels, key-1.e-11)
        hi = np.searchsorted(self.levels, key+1.e-11, side="right")
        middle = .5*(self.cuts[lo]+self.cuts[hi])
        return np.where(key <= -1., self.hi, np.where(key >= 1., self.lo, middle))


@dataclass
class Fit:
    price: float
    edges: np.ndarray
    eps: float
    curves: list
    gain: float
    high: float

    def predict(self, table, anchor, coordinates=None):
        if not np.array_equal(self.edges, table.edges):
            raise ValueError("Changed grouping of label intervals")
        a = vector(anchor, table.n)
        ix, c = table.coordinates(self.price) if coordinates is None else coordinates
        x = a.clip(self.edges[ix], self.edges[ix+1])
        for j in np.unique(ix):
            rows = ix == j
            if self.curves[j] is not None:
                z = self.curves[j]
                rule = Issuance(z.lo, z.hi, z.levels, z.cuts)
                x[rows] = rule.issue(a[rows], c[rows], self.eps)
        return np.where(c >= 1., self.edges[ix], np.where(c <= -1., self.edges[ix+1], x))


def rates(plan):
    i, j, share = plan
    return [(a, s) for a, s in ((max(i, 0), 1.-share), (max(j, 0), share)) if s > 0.]


def gains_at(scores, plan):
    return sum(s*scores[:, i] for i, s in rates(plan))


def combine(terms, anchor, plan):
    return sum(s*(anchor if not i else terms[i]) for i, s in rates(plan))


@dataclass
class Policy:
    name: str
    plan: tuple
    selected: dict
    report: dict
    path: list

    def predict(self, table, anchor):
        return combine({k:v.predict(table, anchor) for k, v in self.selected.items()},
                       anchor, self.plan)


def train(name, table, anchor, w, eps, log=True):
    anchor = vector(anchor, table.n)
    models = {}
    scores = np.zeros((2, len(PRICES)))
    path = []
    for index, k in enumerate(PRICES[1:], 1):
        model, _ = table.support(k, anchor, w, eps)
        models[index] = model
        scores[:, index] = [model.gain, model.high]
        if log:
            path.append(dict(method=name, price=k, gain=model.gain, high_gain=model.high,
                             support=model.gain+(k-1.)*model.high))
    # All optimal supported projections must beat every other feasible plan
    # on their own price, including the reference. Also check the gain sign.
    objective = scores[0]+(PRICES[1:, None]-1.)*scores[1]
    residual = float(np.max(objective.max(1)-np.diagonal(objective[:, 1:])))
    if residual > 1.e-8:
        raise ArithmeticError("Nonoptimal support value")
    plan = select(scores)
    chosen = {i:models[i] for i, _ in rates(plan) if i}
    g, h = gains_at(scores, plan)
    first, second, share = plan
    meta = dict(method=name, first=PRICES[max(0, first)], second=PRICES[max(0, second)],
                share=share, lower=g, lower_high=h, violation=residual)
    policy = Policy(name, plan, chosen, meta, path)
    if log:
        q = policy.predict(table, anchor)
        gain, high = table.gains(anchor, q, w, eps)
        meta.update(inductive=gain, inductive_high=high,
                    moved=float(np.mean(np.abs(q-anchor) > 1.e-9)))
    return policy


def full_plan(f, t, anchor, w):
    q = np.column_stack((anchor, wmed(f, t, PRICES[1:])))
    return select(np.average(posterior(f, q, t), axis=0, weights=w))


@dataclass
class Rules:
    rules: dict
    other: dict
    continuous: tuple
    cutoff: float

    def apply(self, law, anchor, pool=None, raw=None):
        a = vector(anchor, law.n)
        table = Table.make(law, self.cutoff)
        outputs = {}
        for name, model in self.rules.items():
            if name == "P206_pool":
                outputs[name] = model.predict(table, pool)
            elif name == "P206_raw":
                outputs[name] = model.predict(Table.make(raw, self.cutoff), a)
            else:
                outputs[name] = model.predict(table, a)
        plan = self.rules[PRIMARY].plan
        for name, (width, items) in self.other.items():
            b = Table.make(law, self.cutoff, width)
            outputs[name] = combine({i:f.predict(b, a) for i, f in items.items()}, a, plan)
        uniform, project = {}, {}
        for i, _ in rates(plan):
            if not i:
                continue
            ix, c = table.coordinates(PRICES[i])
            l, u = table.edges[ix], table.edges[ix+1]
            uniform[i] = l+.5*(1.-c)*(u-l)
            project[i] = np.where(c >= 1., l, np.where(c <= -1., u, a.clip(l, u)))
        outputs["P206_uniform"] = combine(uniform, a, plan)
        outputs["P206_project"] = combine(project, a, plan)
        used = sorted({i for p in (plan, self.continuous) for i, _ in rates(p) if i})
        terms = dict(zip(used, wmed(law, self.cutoff, PRICES[used]).T)) if used else {}
        outputs["P206_median"] = combine(terms, a, plan)
        outputs[FULL] = combine(terms, a, self.continuous)
        outputs["P206_half"] = .5*(a+outputs["P206_median"])
        return outputs


def fit(law, threshold, anchor, weight, pool=None, raw=None, log=True):
    table = Table.make(law, threshold)
    rules = {name:train(name, table, anchor, weight, eps, log) for name, eps in VERSIONS.items()}
    if pool is not None:
        rules["P206_pool"] = train("P206_pool", table, pool, weight, EPS, log)
    if raw is not None:
        if raw.n != law.n:
            raise ValueError("Changed calibration rows")
        rules["P206_raw"] = train("P206_raw", Table.make(raw, threshold), anchor, weight, EPS, log)
    plan = rules[PRIMARY].plan
    other = {}
    for name, width in (("P206_fine", .25), ("P206_wide", 1.)):
        b = Table.make(law, threshold, width)
        items = {i:b.support(PRICES[i], anchor, weight, EPS)[0] for i, _ in rates(plan) if i}
        other[name] = (width, items)
    return Rules(rules, other, full_plan(law, threshold, anchor, weight), threshold)
