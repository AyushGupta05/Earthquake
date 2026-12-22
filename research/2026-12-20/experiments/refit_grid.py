"""P233. Nested calibration of one loss contrast followed by two price batches."""
from dataclasses import dataclass

import numpy as np

from experiments import secant
from experiments.exchange_numeric import posterior
from experiments.frontier import wmed
from experiments.landmark import block_split
from experiments.ordered_pool import readout
from experiments.predictable_policy import cross
from experiments.probe import warp
from experiments.report_grid import first_batch, fixed_grid, last_batch, values


PRIMARY = "P233"
FOLDER = "refit_risk"
N = 11
LIMIT = 32.
DIAG = np.linspace(0., 1., 65)
GRIDS = ("adaptive", "fixed", "equal", "log", "old")
LAW = ("learned", "half", "full", "zero")
RECIPES = {
    PRIMARY: ("learned", "adaptive"),
    **{f"P233_{k}": ("learned", k) for k in GRIDS[1:]},
    **{f"P233_{k}_old": (k, "old") for k in LAW[1:]},
    **{f"P233_{k}": (k, "adaptive") for k in ("half", "full")},
}
CHECK = "P233_half_old"
MATCH = {CHECK: "P228_central", "P233_zero_old": "P228_base"}
METHODS = (*RECIPES, "P233_model", "P233_direct", "P233_same_half", "P233_same_full",
           "P233_ratio1", "P233_ratio4")
SAVE = (PRIMARY, "P233_old", "P233_fixed", "P233_half", "P233_full")
BASELINES = (("secant_risk", ("P228", "P228_central", "P228_uniform", "P228_probe", "P228_base")),)


def amount(prediction, response, load, weights):
    """Fit the second scalar only to rows outside the original tree fit."""
    h, a, b, w = [np.asarray(v, dtype=float) for v in (prediction, response, load, weights)]
    if (h.ndim != 1 or not len(h) or not (a.shape == b.shape == w.shape == h.shape)
            or not np.isfinite([h, a, b, w]).all() or np.any(abs(h) > 1.)
            or np.any(b < 0.) or np.any(w <= 0.)):
        raise ValueError("Invalid scalar recalibration data")
    keep = b > 1.e-7
    den = np.sum(w[keep]*b[keep]*h[keep]**2)
    if den == 0.:
        return 0.
    return float(np.clip(np.sum(w[keep]*a[keep]*h[keep])/den, 0., 1.))


def infer(tree, x):
    return np.zeros(len(x)) if tree is None else np.clip(tree.predict(x), -1., 1.)


def nested(x, weights, response, load, split):
    """Yield independent training-only maps for three held-out blocks and a refit."""
    if (split.shape != (len(x),) or set(split) != {0, 1, 2}):
        raise ValueError("Expected exactly three nonempty blocks")

    def train(mask):
        return secant.regress(x[mask], weights[mask], response[mask], load[mask])

    singles = [train(split == j) for j in range(3)]
    outer = np.full(len(x), np.nan)
    for b in (0, 1, 2, -1):
        use = split != b
        tree = train(use)
        if b == -1:
            inner = outer
        else:
            outer[~use] = infer(tree, x[~use])
            inner = np.full(len(x), np.nan)
            for j in range(3):
                if j != b:
                    m = split == j
                    inner[m] = infer(singles[3-b-j], x[m])
        c = amount(inner[use], response[use], load[use], weights[use])
        yield b, use, tree, c


def factor(p, t):
    """High-label multiplier for normalized overall and ratio-32 risks."""
    t = np.asarray(t, float)
    if not 0. <= p <= 1. or not np.all((0. <= t) & (t <= 1.)):
        raise ValueError("Invalid prevalence or cost")
    return 1.+(LIMIT-1.)*t/((1.-t)*(1.+(LIMIT-1.)*p)+t)


def coordinates(gains, p, width):
    """Common coordinate translation and scale place both costs in [0,1]."""
    a, b = gains
    out = np.column_stack([a, (a+(LIMIT-1.)*b)/(1.+(LIMIT-1.)*p)])
    return .5-out/(2.*width)


def model_risks(law, t, w, p, ratios):
    q = wmed(law, t, ratios)
    if ratios[0] != 1.:
        raise ValueError("Expected a shared ordinary decision")
    g = np.average(posterior(law, q, t), weights=w, axis=0)
    return coordinates(g, p, law.width*law.k)


def diagnostic(g, variants, width):
    """Maximum excess above a dense comparison on the same 65 prices."""
    unit = 2.*width
    dense = values(g, DIAG).diagonal()
    return {k: unit*max(0., float(np.max(values(a, DIAG).min(axis=1)-dense)))
            for k, a in variants.items()}


def costs(law, t, w, price_fit, assess=False):
    p = float(np.average((1.-law.prob(t)).clip(0., 1.), weights=w))
    radius = 0.
    grids = {"old": secant.RATIOS}
    if price_fit:
        first = first_batch(N)
        observed = model_risks(law, t, w, p, factor(p, first))
        second = last_batch(first, observed, N-len(first))
        full = np.sort(np.r_[first, second.new])
        grids["adaptive"] = factor(p, full)
        radius = 2.*law.k*law.width*second.bound
    stats = dict(prevalence=p, proposed_bound=radius)
    if assess:
        if not price_fit:
            raise ValueError("Need the adaptive menu for diagnostics")
        grids.update(fixed=factor(p, fixed_grid(N, True)),
                     equal=factor(p, np.linspace(0., 1., N)),
                     log=np.geomspace(1., LIMIT, N))
        probe = model_risks(law, t, w, p, factor(p, DIAG))
        table = {k: model_risks(law, t, w, p, grids[k]) for k in GRIDS}
        by_menu = diagnostic(probe, table, law.k*law.width)
        if by_menu["adaptive"] > radius+1.e-6:
            raise ArithmeticError("Fitted regret exceeded the model calculation")
        stats.update({"fitted_"+k: v for k, v in by_menu.items()})
    return grids, stats


def candidate(law, ref, pool, t, ratios):
    return np.column_stack([ref, pool, wmed(law, t, ratios)])


def observed_risks(q, y, w, t, width):
    high = y >= t
    loss = abs(q-y[:, None])
    gain = loss[:, [0]]-loss
    p = float(np.average(high, weights=w))
    return coordinates(np.average([gain, gain*high[:, None]], weights=w, axis=1), p, width)


def held_out(law, grids, t, w, y, p):
    """Evaluation only. Compare to issued dense decisions on the same held-out block."""
    width = law.k*law.width
    v = wmed(law, t, factor(p, DIAG))
    diag = observed_risks(v, y, w, t, width)
    table = {k: observed_risks(wmed(law, t, grids[k]), y, w, t, width) for k in GRIDS}
    return {"measured_"+k: value for k, value in diagnostic(diag, table, width).items()}


def coefficients(c):
    return dict(learned=c, half=.5, full=1., zero=0.)


def fit_blocks(f, ref, pool, x, y, t, w, split):
    num, load = secant.contrast(f, y, t, [1.])
    theta = {k: np.full(f.n, np.nan) for k in LAW}
    q = {k: np.full((f.n, N+2), np.nan) for k in RECIPES}
    log = []
    for b, use, tree, c in nested(x, w, num[:, 0], load[:, 0], split):
        row = dict(block=b, n_train=int(use.sum()), coefficient=c)
        train = secant.subset(f, use)
        h = infer(tree, x)
        menus = {}
        for name, strength in coefficients(c).items():
            fitted = warp(train, strength*h[use])
            grids, info = costs(fitted, t, w[use], name != "zero", name == "learned")
            menus[name] = grids
            if name == "learned":
                row.update(info)
                row.update({f"ratio_{i}": r for i, r in enumerate(grids["adaptive"])})
            if b != -1:
                theta[name][~use] = strength*h[~use]
                validation = warp(secant.subset(f, ~use), theta[name][~use])
                for key, (source, grid) in RECIPES.items():
                    if source == name:
                        q[key][~use] = candidate(validation, ref[~use], pool[~use], t, grids[grid])
                if name == "learned":
                    row.update(held_out(validation, grids, t, w[~use], y[~use], info["prevalence"]))
        log.append(row)
    if not np.isfinite(list(q.values())).all() or not np.isfinite(list(theta.values())).all():
        raise ArithmeticError("Incomplete out-of-sequence predictions")
    return tree, c, menus, q, theta, log


@dataclass
class Rule:
    tree: object
    c: float
    t: float
    plans: dict
    logs: list
    checks: list

    def apply(self, f, ref, pool, inputs):
        x = inputs["P15"]
        h = infer(self.tree, x)
        out = {}
        for name, strength in coefficients(self.c).items():
            law = warp(f, strength*h)
            for key, (source, ratios, plan) in self.plans.items():
                if name == source:
                    q = candidate(law, ref, pool, self.t, ratios)
                    out[key] = readout(q, ref, plan)
        return out


def gains(law, q, y, t, w, groups, split):
    direct = abs(q[:, [0]]-y[:, None])-abs(q-y[:, None])
    obs = np.average([direct, direct*(y >= t)[:, None]], weights=w, axis=1)
    result, _ = cross(law, q, y, w, groups, t, split, "refit", obs)
    return dict(main=result["refit"], model=result["refit_model"], direct=obs)


def fit(f, ref, pool, y, t, w, groups, inputs):
    ref, pool, y, w = (f.vector(a) for a in (ref, pool, y, w))
    x = inputs["P15"]
    if (np.shape(groups) != (f.n,) or (w <= 0.).any() or not np.isfinite(t)
            or len(x) != f.n):
        raise ValueError("Invalid roles")
    split = block_split(groups)
    tree, c, menus, q, theta, log = fit_blocks(f, ref, pool, x, y, t, w, split)
    plans, rows = {}, []
    for key, (source, grid) in RECIPES.items():
        scores = gains(warp(f, theta[source]), q[key], y, t, w, groups, split)
        for kind, g in scores.items():
            if key != PRIMARY and kind != "main":
                continue
            method = key if kind == "main" else PRIMARY+"_"+kind
            i, j, a = secant.select(g)
            ratios = menus[source][grid]
            plans[method] = (source, ratios, (i, j, a))
            both = (1.-a)*g[:, max(0, i)]+a*g[:, max(0, j)]
            labels = ["mix", "pool", *(f"k{r:.12g}" for r in ratios)]
            rows.append(dict(method=method, first=labels[max(0, i)], second=labels[max(0, j)],
                             gain=both[0], high_gain=both[1], share=a,
                             coefficient=coefficients(c)[source]))
    for name in ("half", "full"):
        plans["P233_same_"+name] = (name, *plans[PRIMARY][1:])
    for ratio in (1., 4.):
        plans[f"P233_ratio{ratio:g}"] = ("learned", [ratio], (2, 2, 0.))
    if set(plans) != set(METHODS):
        raise ArithmeticError("Incomplete recipe set")
    return Rule(tree, c, t, plans, rows, log)
