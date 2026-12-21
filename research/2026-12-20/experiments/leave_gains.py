"""P178-179. Leave-one-group-out shrinkage of centered absolute-risk differences."""
from dataclasses import dataclass

import numpy as np

from experiments.leave_out import RULES, estimate, log_products
from experiments.predictable import norms
from experiments.predictable_gains import group_sum, ODDS
from experiments.restart_gains import Panel as Previous, center, BASE

NAMES = (*RULES, *BASE, "P172")


def normalized_comparisons(f, q, y, t, design):
    """Signed gains mapped to [0,1]. Handle near-identical actions explicitly.

    In the increasing direction the normalized gain is a clipped ramp. Its
    expectation integrates survival along the gap, using max(t,x) for
    thresholded gains. Switch to local integration for very short gaps.
    """
    ref = q[:, [0]]
    low, high = np.minimum(q[:, 1:], ref), np.maximum(q[:, 1:], ref)
    length = high-low
    positive = q[:, 1:] > ref
    same = length == 0.
    denom = np.where(same, 1., length)
    up = ((y[:, None]-low)/denom).clip(0., 1.)
    observed = np.where(same, .5, np.where(positive, up, 1.-up))
    mass = np.column_stack([np.ones(len(y)), design.tail])
    supplied = .5*(mass[:, :, None]+design.expected[:, :, 1:]/denom[:, None])
    # For gaps < 1e-4 times the bin width, one cut and at most one bin
    # boundary are inside the gap. Integrate the piecewise affine survival.
    i, j = np.nonzero((length < f.width*1.e-4) & ~same)
    if len(i):
        l, r = low[i, j], high[i, j]
        k = np.floor((l-f.lower)/f.width).astype(np.int64)+1
        edge = (f.lower+f.width*k).clip(l, r)
        knots = np.sort(np.stack([l, r, edge, np.full_like(l, t).clip(l, r)]), axis=0)
        z = knots[:-1]+.5*np.diff(knots, axis=0)
        for endpoint in (0, 1):
            pos = np.maximum(z, t) if endpoint else z
            u = ((pos-f.lower)/f.width).clip(0., f.k)
            loc = np.minimum(u.astype(np.int64), f.k-1)
            cdf = f.cdf[i, loc]+(u-loc)*f.p[i, loc]
            avg = np.sum(np.diff(knots, axis=0)*(1.-cdf), axis=0)/(r-l)
            supplied[i, endpoint, j] = np.where(positive[i, j], avg, mass[i, endpoint]-avg)
    if (np.any(supplied < -1.e-8) or np.any(supplied > mass[:, :, None]+1.e-8)
            or not np.isfinite(supplied).all()):
        raise ArithmeticError("Invalid normalized gain probability")
    return observed, supplied.clip(0., mass[:, :, None])


def evidence_data(observed, supplied, mass, labels, w, expected_mass, *, local=False):
    """Omitted log products as in P178, or individual group factors for P188."""
    count = group_sum(w, labels)
    relative = w/count[labels]
    # Each vector element is one choice of candidate, sign and odds.
    # Keep only one small batch of odds multipliers in memory at once.
    sort = np.argsort(labels, kind="stable")
    start = np.flatnonzero(np.r_[True, np.diff(labels[sort]) != 0])
    result = []
    for gamma in ODDS:
        a = gamma-1.
        for z, model in ((observed, supplied), (mass[:, None]-observed, None)):
            if model is None:
                model = expected_mass[:, None]-supplied
            f = ((1.+a*z)/(1.+a*model))*relative[:, None]
            avg = np.add.reduceat(f[sort], start, axis=0)
            result.append(avg if local else log_products(avg))
    return result


def mask_data(u, p, above, tail, labels, w, high, *, local=False):
    active = above.astype(float) if high else np.ones(len(w))
    mass = tail if high else np.ones(len(w))
    result = evidence_data(u*active[:, None], p, active, labels, w, mass, local=local)
    if high:
        a = ODDS-1.
        f = (1.+active[:, None]*a)/(1.+mass[:, None]*a)
        count = group_sum(w, labels)
        group = group_sum(f*w[:, None], labels)/count[:, None]
        result.append(group if local else log_products(group))
    return np.column_stack(result)


@dataclass
class Panel:
    baseline: Previous
    observed: np.ndarray
    supplied: np.ndarray

    @classmethod
    def from_bins(cls, f, q, y, t):
        base = Previous.from_bins(f, q, y, t)
        u, p = normalized_comparisons(f, q, y, t, base.prior)
        return cls(base, u, p)

    @property
    def prior(self):
        return self.baseline.prior

    def part(self, ix):
        return Panel(self.baseline.part(ix), self.observed[ix], self.supplied[ix])

    def apply(self, q, y, t, groups, weights, seed):
        old, old_stats = self.baseline.apply(q, y, t, groups, weights, seed)
        out = {k:old[k] for k in BASE}
        out["P172"] = old["main"]
        q, y, w = (np.asarray(a, float) for a in (q, y, weights))
        w = w/w.sum()
        if self.observed.shape != (len(q), q.shape[1]-1) or self.supplied.shape != (
                len(q), 2, q.shape[1]-1):
            raise ValueError("Menu comparisons are out of alignment")
        values, labels = np.unique(groups, return_inverse=True)
        envelope = group_sum(w*norms(center(q-q[:, [0]])), labels)
        loss = np.abs(q-y[:, None])
        gain = center(loss[:, [0]]-loss)
        above = y >= t
        for k in RULES:
            out[k] = np.zeros_like(out["model"])
        checks = []
        for j, ep in enumerate(("all", "high")):
            observed = group_sum(w[:, None]*(gain*above[:, None] if j else gain), labels)
            h = center(self.prior.expected[:, j])
            model = group_sum(w[:, None]*h, labels)
            v = [old_stats[j][key] for key in ("v_menu", "v_group")]
            logs = mask_data(self.observed, self.supplied[:, j], above, self.prior.tail,
                             labels, w, bool(j))
            estimates, info = estimate(observed, model, envelope, v, logs)
            for k, value in estimates.items():
                out[k][j] = value-value[0]
            checks.append(dict(endpoint=ep, groups=len(values), v_menu=v[0], v_group=v[1],
                               tests=logs.shape[1], **info))
        if set(out) != set(NAMES) or not np.isfinite(list(out.values())).all():
            raise ArithmeticError("Invalid estimates")
        return out, checks
