"""P222–223. Exact two-class path evaluation and held-out selection."""
from dataclasses import dataclass

import numpy as np

from experiments.path_learning import defect
from experiments.universal_path import Decision, geometry
from experiments.universal_rank import Design, Distribution, build_window, costs


def distribution(d, bands, atoms):
    return Distribution(tuple(atoms), tuple(b.intervals()[0] for b in bands),
                        d.probabilities, d.key)


def anchors(d, bands):
    return distribution(d, bands, (np.broadcast_to(a[:, None], (len(a), len(band.intervals()[0])))
                                   for (_, a, _), band in zip(d.views(0.), bands)))


def center(d, bands):
    return distribution(d, bands, (.5*(q[:, l]+q[:, r]) for q, (_, l, r)
                                  in zip(d.knots, (b.intervals() for b in bands))))


def coarse(train, d, bands, bins):
    """Merge nearby input scores only in the fitted envelopes."""
    if d.classes != 2 or bins < 1:
        raise ValueError("Expected a positive number of bins and two classes")

    def key(data):
        p = data.probabilities
        return np.floor(bins*p[:, 0]/p.sum(1)).clip(0, bins-1)

    scores = key(train)
    target = key(d)
    order = np.argsort(scores, kind="stable")
    keys, counts = np.unique(scores, return_counts=True)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    atoms = []
    for (q, a, b), band, new in zip(train.views(0.), bands, d.knots):
        c = costs(order, starts, q, a, b)
        z = np.column_stack([build_window(c, keys, l, r).issue(target, new)
                             for _, l, r in zip(*band.intervals())])
        if np.any(np.diff(z, axis=1) < -1.e-9):
            raise ArithmeticError("Coarsening reversed window order")
        atoms.append(np.maximum.accumulate(z, axis=1).clip(new[:, :1], new[:, -1:]))
    return distribution(d, bands, atoms)


def mix(d, bands, a, b, share):
    if not 0. <= share <= 1.:
        raise ValueError("Invalid atom interpolation")
    return distribution(d, bands, (np.clip(x+share*(y-x), np.minimum(x, y), np.maximum(x, y))
                                   for x, y in zip(a.atoms, b.atoms)))


def frequencies(base, p):
    """Trim unobserved rows and scale by normalized sampling probabilities."""
    p = np.asarray(p, float)
    if (p.shape != base.key.shape or (p < 0.).any()
            or not np.isfinite(p.sum()) or p.sum() <= 0.):
        raise ValueError("Invalid sample frequencies")
    use = np.flatnonzero(p > 0.)
    return Design(base.anchor[use], base.probabilities[use], tuple(q[use] for q in base.knots),
                  base.weights[use]*p[use]/p.sum()), use


def subset(d, bands, full, use):
    return distribution(d, bands, (q[use] for q in full.atoms))


def select(d, bands, use, candidates):
    """Score on held-out designs, minimizing the worst price-weighted bound.

    Candidate distributions cover the full set of types. Only entries for
    the validation sample enter this decision. First candidate wins ties.
    """
    table = {}
    for name, model in candidates.items():
        y = subset(d, bands, model, use)
        e = defect(d, bands, y)
        # Normalized prices range from (1/2,1/2) to (0,1).
        score = max(e.mean(), e[1])
        point = Decision(1.).apply(y)
        value = .5*d.gains(bands, point).sum()
        table[name] = (score, value)
    return min(table, key=lambda k: table[k][0]), max(table, key=lambda k: table[k][1]), table


@dataclass
class Curve:
    breaks: np.ndarray
    gains: np.ndarray

    def compare(self, truth):
        if not np.array_equal(self.breaks, truth.breaks):
            raise ValueError("Use identical class probabilities and window weights")
        gap = truth.gains-self.gains
        # Each row is constant in actions on one price interval. The
        # normalized support difference is affine between consecutive t.
        t = self.breaks/(1.+self.breaks)
        left, right = np.r_[.5, t], np.r_[t, 1.]
        start = gap[:, 0]*(1.-left)+gap[:, 1]*left
        stop = gap[:, 0]*(1.-right)+gap[:, 1]*right
        if min(start.min(), stop.min()) < -1.e-8:
            raise ArithmeticError("Surpassed the true oracle")
        return dict(worst=max(0., start.max(), stop.max()), initial=max(0., start[0]),
                    mean=max(0., np.sum((start+stop)*(right-left))),
                    initial_gain=self.gains[0].mean(), initial_high=self.gains[0, 1])


def sweep(d, bands, dist):
    """All lower medians for prices (1,k), k>=1, plus all right limits.

    Accumulate changes to the physical pure-rank payoffs. Take window
    minima only after the changes of the tied group have been combined.
    """
    if not np.array_equal(d.key, dist.key) or len(bands) != 2:
        raise ValueError("Incompatible two-class model")
    z, cut, _, _ = geometry(dist)
    initial = z[np.arange(len(z)), np.sum(cut < 1., axis=1)]
    row, j = np.nonzero((cut >= 1.) & np.isfinite(cut))
    values = cut[row, j]
    order = np.argsort(values, kind="stable")
    breaks, counts = np.unique(values, return_counts=True)
    start = np.r_[0, np.cumsum(counts)[:-1]]
    row, j = row[order], j[order]
    answer = np.zeros((len(breaks)+1, 2))
    for h, (q, band) in enumerate(zip(d.knots, bands)):
        b = d.mass[:, h]
        gains = np.empty((len(breaks)+1, q.shape[1]))
        gains[0] = np.einsum("i,ij->j", b, abs(q-d.anchor[:, None])-abs(q-initial[:, None]))
        if len(row):
            delta = abs(q[row]-z[row, j, None])-abs(q[row]-z[row, j+1, None])
            changes = np.add.reduceat(b[row, None]*delta, start, axis=0)
            gains[1:] = gains[0]+np.cumsum(changes, axis=0)
        for w, l, r in zip(*band.intervals()):
            answer[:, h] += w*gains[:, l:r+1].min(1)
    return Curve(breaks, answer)
