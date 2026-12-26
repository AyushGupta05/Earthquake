"""P228. Estimate a histogram correction from the price-averaged loss contrast."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments import probe
from experiments.class_design import Menu
from experiments.exchange_numeric import posterior
from experiments.frontier import wmed
from experiments.landmark import block_split
from experiments.ordered_pool import choose, readout
from experiments.predictable_policy import cross
from experiments.projection import UniformBins


RATIOS = np.array([1., 1.25, 1.5, 2., 3., 4., 6., 8., 12., 16., 32.])
CANDIDATES = ("mix", "pool", *(f"k{v:g}" for v in RATIOS))
PRICING = ("designed", "uniform", "central", "last", "mean")
TREES = (*PRICING, "score", "probe")
LAWS = (*TREES, "base", "full")
PRIMARY = "P228"
NAMES = {k: (PRIMARY if k == "designed" else f"{PRIMARY}_{k}") for k in LAWS}
SCORES = ("direct", "model", "plugin", "half")
METHODS = (*NAMES.values(), *(f"{PRIMARY}_{k}" for k in SCORES),
           "P228_price_base", "P228_price_central", "P228_fixed1", "P228_fixed4")


def price_weights(y, w, threshold):
    """Normalize by mean record weight before half-count smoothing."""
    if (y.ndim != 1 or not len(y) or w.shape != y.shape or not np.isfinite([y, w]).all()
            or np.any(w <= 0.) or not np.isfinite(threshold)):
        raise ValueError("Invalid sample to estimate prices")
    p = (np.sum(w[y >= threshold])/w.mean()+.5)/(len(y)+1.)
    prices = RATIOS*p/(1.-p+RATIOS*p)
    design = Menu(prices).solve()
    mass = design.masses/design.cost
    mid = np.sum(mass*prices)
    ratio = (1.-p)*mid/(p*(1.-mid))
    n = len(prices)
    matrix = np.zeros((n+1, len(PRICING)))
    matrix[:-1, 0] = mass
    matrix[:-1, 1] = 1./n
    matrix[0, 2] = matrix[n-1, 3] = matrix[-1, 4] = 1.
    # At ratio k the two coefficients are 1 and k divided by 1-p+k*p.
    # The last column uses a single decision at the mean normalized price.
    ratios = np.r_[RATIOS, ratio]
    log = dict(prevalence=p, cost=design.cost, lower=design.lower, mean_ratio=ratio,
               **{f"mass_{k:g}": row for k, row in zip(RATIOS, mass, strict=True)})
    return ratios, matrix/(1.-p+p*ratios[:, None]), log


def moments(f, a, b, ratios, threshold):
    """Integrate every paired loss exactly under one histogram."""
    n = len(ratios)
    z = posterior(f, np.column_stack((a, b)), threshold)
    # Posterior returns gains vs its first column, so subtract in reverse.
    v = z[:, :, n:]-z[:, :, :n]
    return v[:, 0]+(ratios-1.)*v[:, 1]


def contrast(f, y, threshold, ratios):
    """Positive scores favor the higher tilted law. B measures response per theta."""
    ratios = np.asarray(ratios, dtype=float)
    if (ratios.ndim != 1 or not len(ratios) or not np.isfinite(ratios).all()
            or (ratios < 1.).any() or (ratios > 33.).any() or not np.isfinite(threshold)):
        raise ValueError("Invalid ratios or threshold")
    y = f.vector(y)
    low, high = probe.warp(f, -1.), probe.warp(f, 1.)
    a, b = (wmed(h, threshold, ratios) for h in (low, high))
    minus, plus = (moments(h, a, b, ratios, threshold) for h in (low, high))
    if (np.min(b-a) < -1.e-8 or np.min(plus) < -1.e-9 or np.max(minus) > 1.e-9):
        raise ArithmeticError("Endpoint ordering or optimality failed")
    observed = abs(a-y[:, None])-abs(b-y[:, None])
    observed *= np.where((y >= threshold)[:, None], ratios, 1.)
    return observed-.5*(plus+minus), np.maximum(0., .5*(plus-minus))


def bin_score(f, y):
    score = f.cdf[:, :-1]+f.cdf[:, 1:]-1.
    info = np.sum(f.p*score**2, axis=1)
    bins = f._position(f.vector(y))[0]
    return score[f.rows, bins], info


def regress(x, weights, numerator, loading):
    keep = loading > 1.e-7
    if not keep.any():
        return None
    w = weights[keep]*loading[keep]
    model = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=.07, max_iter=80, max_leaf_nodes=15,
        min_samples_leaf=30, l2_regularization=1., early_stopping=False, random_state=3175)
    return model.fit(x[keep], numerator[keep]/loading[keep], sample_weight=w/w.mean())


@dataclass
class Calibrator:
    trees: dict
    probe: object

    def coefficients(self, inputs):
        x = inputs["P15"]
        out = {k: (np.zeros(len(x)) if tree is None else
                   .5*np.clip(tree.predict(x), -1., 1.)) for k, tree in self.trees.items()}
        out["probe"] = (np.zeros(len(x)) if self.probe.tree is None else
                        .5*np.clip(self.probe.tree.predict(x), -1., 1.))
        out["base"] = np.zeros(len(x))
        out["full"] = 2.*out["designed"]
        return out


def train(f, ref, y, t, w, inputs):
    ratios, mat, report = price_weights(y, w, t)
    delta, slope = contrast(f, y, t, ratios)
    num, load = (np.einsum("ij,jk->ik", v, mat) for v in (delta, slope))
    pairs = {k: (num[:, j], load[:, j]) for j, k in enumerate(PRICING)}
    pairs["score"] = bin_score(f, y)
    trees = {}
    for k, (z, b) in pairs.items():
        trees[k] = regress(inputs["P15"], w, z, b)
        report[k+"_mean_loading"] = np.average(b, weights=w)
        report[k+"_omitted"] = int((b <= 1.e-7).sum())
    other = probe.fit(f, ref, t, inputs, y, w, "P15")
    return Calibrator(trees, other), report


def subset(f, mask):
    return UniformBins(f.p[mask], f.lower, f.width)


def fit_calibration(f, ref, y, t, w, inputs, split):
    theta = {k: np.full(f.n, np.nan) for k in LAWS}
    logs = []
    for j in (0, 1, 2, -1):
        use = split != j
        if not use.any():
            raise ValueError("Empty training role")
        g, record = train(subset(f, use), ref[use], y[use], t, w[use],
                          {"P15": inputs["P15"][use]})
        logs.append(dict(block=j, n_train=int(use.sum()), **record))
        if j == -1:
            break
        val = g.coefficients({"P15": inputs["P15"][~use]})
        for name in theta:
            theta[name][~use] = val[name]
    if not np.isfinite(list(theta.values())).all():
        raise ArithmeticError("Missing out-of-group calibration")
    return g, theta, logs


def menu(f, ref, pool, t):
    return np.column_stack((ref, pool, wmed(f, t, RATIOS)))


def select(gain):
    if gain.shape != (2, len(CANDIDATES)) or not np.isfinite(gain).all() or gain[:, 0].any():
        raise ValueError("Unrecognized menu")
    if not np.any(gain[1]):
        k = int(np.argmax(gain[0]))
        return k, k, 0.
    return choose(-gain, np.zeros(2), True)


def score(law, ref, pool, y, t, w, groups, split):
    q = menu(law, ref, pool, t)
    x = abs(q[:, [0]]-y[:, None])-abs(q-y[:, None])
    direct = np.average([x, x*(y >= t)[:, None]], axis=1, weights=w)
    scores, _ = cross(law, q, y, w, groups, t, split, "secant", direct)
    return {"main": scores["secant"], "direct": direct,
            **{k: scores["secant_"+k] for k in ("model", "plugin", "half")}}


@dataclass
class Policy:
    model: Calibrator
    t: float
    plans: dict
    logs: list
    checks: list

    def apply(self, f, ref, pool, inputs):
        theta = self.model.coefficients(inputs)
        out = {}
        for name in LAWS:
            h = probe.warp(f, theta[name]) if name != "base" else f
            q = menu(h, ref, pool, self.t)
            for key, (source, plan) in self.plans.items():
                if source == name:
                    out[key] = readout(q, ref, plan)
        return out


def fit(f, ref, pool, y, t, w, groups, inputs):
    ref, pool, y, w = (f.vector(x) for x in (ref, pool, y, w))
    if (np.shape(groups) != (f.n,) or (w <= 0.).any() or not np.isfinite(t)
            or len(inputs["P15"]) != f.n):
        raise ValueError("Invalid calibration roles")
    split = block_split(groups)
    trained, theta, checks = fit_calibration(f, ref, y, t, w, inputs, split)
    plans, logs = {}, []
    for name in LAWS:
        h = probe.warp(f, theta[name]) if name != "base" else f
        scores = score(h, ref, pool, y, t, w, groups, split)
        for kind, g in scores.items():
            if kind != "main" and name != "designed":
                continue
            method = NAMES[name] if kind == "main" else PRIMARY+"_"+kind
            i, j, a = select(g)
            plans[method] = (name, (i, j, a))
            both = g[:, max(i, 0)]*(1.-a)+g[:, max(j, 0)]*a
            logs.append(dict(method=method, first=CANDIDATES[max(0, i)],
                             second=CANDIDATES[max(0, j)], share=a, gain=both[0],
                             high_gain=both[1], theta=np.average(theta[name], weights=w),
                             absolute=np.average(abs(theta[name]), weights=w)))
    for label in ("base", "central"):
        plans["P228_price_"+label] = label, plans[PRIMARY][1]
    for k in (1, 4):
        idx = CANDIDATES.index(f"k{k}")
        plans[f"P228_fixed{k}"] = "designed", (idx, idx, 0.)
    if set(plans) != set(METHODS):
        raise ArithmeticError("Incomplete secant control set")
    return Policy(trained, t, plans, logs, checks)
