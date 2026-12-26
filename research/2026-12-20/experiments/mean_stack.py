"""P268. Stronger point controls for distributional prediction from station reports."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.landmark import block_split
from experiments.mean_inputs import REPORTS


CONTROL = ("anchor", "squared", "absolute", "up4", "up16", "up64", "down4")
SHARES = {"P268":.5, "P268_min":0., "P268_quarter":.25, "P268_more":.75, "P268_all":1.}


def fit(x, y, weight, loss="squared_error"):
    if (y.ndim != 1 or weight.shape != y.shape or x.ndim != 2 or len(x) != len(y)
            or not len(y) or (weight <= 0.).any() or not np.isfinite([y, weight]).all()
            or not np.isfinite(x).all()):
        raise ValueError("Expected finite weighted regression data")
    tree = HistGradientBoostingRegressor(
        loss=loss, learning_rate=.07, max_iter=72, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=2., early_stopping=False, random_state=268)
    return tree.fit(x, y, sample_weight=weight/weight.mean())


def cross(x, held, y, weight, split, loss="squared_error"):
    """Out-of-block calibration predictions and one full refit for unseen sequences."""
    if (split.shape != (len(y),) or set(split) != {0, 1, 2} or x.ndim != 2
            or held.ndim != 2 or not len(held) or held.shape[1] != x.shape[1]
            or not np.isfinite(held).all()):
        raise ValueError("Expected three calibration blocks and a separate evaluation panel")
    oof = np.full(len(y), np.nan)
    for b in (0, 1, 2):
        use = split != b
        model = fit(x[use], y[use], weight[use], loss)
        oof[~use] = model.predict(x[~use])
    model = fit(x, y, weight, loss)
    out = np.concatenate([model.predict(held[i:i+20000]) for i in range(0, len(held), 20000)])
    if not np.isfinite(oof).all() or not np.isfinite(out).all():
        raise ArithmeticError("Incomplete calibration or test predictions")
    return oof, out


def controls(train, test, y, w, group, t):
    """Only calibration labels and calibration sequence identifiers enter the fit."""
    b, x = train
    a, held = test
    if (b.shape != y.shape or len(a) != len(held) or group.shape != y.shape
            or w.shape != y.shape or not np.isfinite(t)):
        raise ValueError("Different training roles")
    split = block_split(group)
    cal, out = {"anchor":b}, {"anchor":a}
    for name in CONTROL[1:]:
        loss = "absolute_error" if name == "absolute" else "squared_error"
        mass = w
        if name.startswith("up"):
            mass = w*np.where(y >= t, float(name[2:]), 1.)
        if name == "down4":
            mass = w*np.where(y < t, 4., 1.)
        u, v = cross(x, held, y-b, mass, split, loss)
        cal[name], out[name] = b+u, a+v
    return cal, out


@dataclass(frozen=True)
class Mix:
    first: str
    second: str
    beta: float

    def issue(self, points):
        a, b = points[self.first], points[self.second]
        if not 0. <= self.beta <= 1. or a.shape != b.shape or not np.isfinite([a, b]).all():
            raise ValueError("Invalid point combination")
        if self.beta in (0., 1.):
            return a if self.beta == 0. else b
        return a+self.beta*(b-a)


def frontier(ordinary, high, cap):
    """Minimize a linear upper bound on high error under the ordinary cap."""
    if (ordinary.ndim != 1 or ordinary.shape != high.shape or not len(ordinary)
            or not np.isfinite([ordinary, high]).all() or not np.isfinite(cap)
            or cap < ordinary.min()):
        raise ValueError("Invalid comparison or infeasible cap")
    small, large = np.flatnonzero(ordinary <= cap), np.flatnonzero(ordinary > cap)
    options = [(high[i], ordinary[i], i, i, 0.) for i in small]
    for i in small:
        for j in large:
            beta = (cap-ordinary[i])/(ordinary[j]-ordinary[i])
            upper = (1.-beta)*high[i]+beta*high[j]
            options.append((upper, cap, i, j, float(beta)))
    h, a, i, j, beta = min(options)
    return i, j, beta, float(a), float(h)


def select(cal, y, t, w, shares=SHARES, anchors=REPORTS):
    """Use calibration errors only. Retain a specified fraction of the best overall gain."""
    names = tuple(cal)
    values = np.column_stack(list(cal.values()))
    if (not anchors or not set(anchors).issubset(names) or y.shape != (len(values),)
            or w.shape != y.shape or not len(y) or not np.isfinite(values).all()
            or not np.isfinite(t) or not np.isfinite([y, w]).all() or np.any(w <= 0.)):
        raise ValueError("Bad calibration candidates")
    err = abs(values-y[:, None])
    ordinary = np.average(err, weights=w, axis=0)
    big = y >= t
    high = (np.average(err[big], weights=w[big], axis=0) if big.any() else np.zeros(len(names)))
    ref = float(min(ordinary[names.index(v)] for v in anchors))
    best = float(ordinary.min())
    plans, logs = {}, []
    for rule, share in shares.items():
        if not 0. <= share <= 1.:
            raise ValueError("Invalid spending share")
        cap = float(np.clip(best+share*(ref-best), best, ref))
        i, j, rate, a, h = frontier(ordinary, high, cap)
        plan = Mix(names[i], names[j], rate)
        plans[rule] = plan
        loss = abs(plan.issue(cal)-y)
        real = np.average(loss, weights=w)
        tail = np.average(loss[big], weights=w[big]) if big.any() else 0.
        if real > cap+1.e-10 or real > a+1.e-10 or tail > h+1.e-10:
            raise ArithmeticError("Invalid convex risk envelope")
        logs.append(dict(method=rule, share=share, first=plan.first, second=plan.second, beta=rate,
                         best=best, reference=ref, cap=cap, bound=a, high_bound=h, cal=real,
                         high_cal=tail, high_n=int(big.sum())))
    return plans, logs
