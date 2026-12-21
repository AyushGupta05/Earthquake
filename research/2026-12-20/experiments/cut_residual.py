"""P90. Propose a signed move and calibrate its size against two group losses."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.cut_game import solve
from experiments.cut_mixture import Mixture
from experiments.projection import UniformBins
from experiments.prox_risk import premium, norm_group
from experiments.proximal import HIGH, LOW, pairs, train, vectors
from experiments.station_trees import Forest, pack


SIZES = (1, 4, 16)


def covariates(a, anchor, tilt, free, expert, pooled, threshold, static, spec, wave):
    """Single-report features. No information from another deadline or event."""
    a, u, v, r, e = vectors(a, anchor, tilt, free, expert)
    if (not len(a) or pooled.shape != (len(a), 101) or not np.isfinite(threshold)
            or any(np.ndim(x) != 2 or len(x) != len(a) for x in (static, spec, wave))):
        raise ValueError("One aligned prefix is required")
    f = UniformBins(pooled)
    p = f.quantile(.5)
    columns = [a, u, v, p, r, e, f.quantile(.1), f.quantile(.25), f.quantile(.75),
               f.quantile(.9), 1.-f.prob(threshold), f.prob(a), f.prob(r), f.prob(e)]
    for x, y in ((a, u), (a, v), (a, p), (a, r), (a, e), (p, r), (p, e), (e, r)):
        columns.extend((x-y, abs(x-y)))
    z = np.column_stack((*columns, static, spec, wave))
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite waveform or posterior statistics")
    return z


def halves(sequence):
    _, group = np.unique(sequence, return_inverse=True)
    order = np.random.default_rng(90).permutation(group.max() + 1)
    return order[group] % 2


def endpoint(a, movement):
    return (a + np.clip(movement, -.35, .35)).clip(LOW, HIGH)


def residuals(a, z, y, w, side, high, extra):
    """No calibration record used to fit its own residual tree."""
    proposal = np.zeros(len(a))
    trees = []
    for k in (0, 1):
        ix, te = side != k, side == k
        if not ix.any() or not te.any() or not high.any():
            return a.copy(), []
        weight = w[ix]
        rate = weight[high[ix]].sum()/weight.sum()
        mult = min(32., extra/rate) if rate > 0. else 0.
        weight = weight*(1.+mult*high[ix])
        weight = weight/weight.mean()
        fit = HistGradientBoostingRegressor(loss="absolute_error", max_iter=64,
                  min_samples_leaf=80, max_leaf_nodes=15, learning_rate=.08,
                  l2_regularization=1., max_bins=127, early_stopping=False, random_state=89)
        fit.fit(z[ix], y[ix]-a[ix], sample_weight=weight)
        trees.append(pack(fit))
        proposal[te] = fit.predict(z[te])
    return endpoint(a, proposal), trees


@dataclass
class Calibrator:
    trees: list
    rule: Mixture

    @classmethod
    def restore(cls, meta, fast=False):
        if meta["version"] != 90 or len(meta["trees"]) not in (0, 2):
            raise ValueError("Invalid residual correction")
        return cls([Forest(p, fast) for p in meta["trees"]], Mixture.restore(meta["rule"]))

    def predict(self, a, z):
        a, _ = pairs(a, a)
        if z.ndim != 2 or len(z) != len(a) or not np.isfinite(z).all():
            raise ValueError("Need aligned features")
        if not self.trees:
            return a.copy()
        out = [self.rule.predict(a, endpoint(a, tree.predict(z))) for tree in self.trees]
        return (out[0]+out[1])*.5


def excess(pred, base, y, w):
    delta = abs(pred-y)-abs(base-y)
    mass = w.sum()
    return float(np.sum(w * delta)/mass) if mass > 0 else np.nan


def calibrate(a, z, y, w, seq, threshold):
    a, _ = pairs(a, a)
    y, w, _ = vectors(y, w, a)
    if (not len(a) or z.ndim != 2 or len(z) != len(a) or not np.isfinite(z).all()
            or np.shape(seq) != a.shape or w.min() <= 0. or not np.isfinite(w.sum())
            or not np.isfinite(threshold)):
        raise ValueError("Invalid calibration records")
    side = halves(seq)
    high = y >= threshold
    b, trees = residuals(a, z, y, w, side, high, .02)
    q, plain = residuals(a, z, y, w, side, high, 0.)
    rows = np.stack((w, w*high))
    group = np.unique(seq, return_inverse=True)[1]

    def penalty(target):
        move = abs(target-a)*w
        return min(.05, norm_group(move, group)/move.sum()) if move.sum() > 0 else 0.

    beta = penalty(b)
    def fit(target=b, weight=rows, charge=beta, family="full"):
        return solve(a, target, y, weight, steps=4, penalty=charge, family=family,
                     tolerance=.0001, iterations=64)

    main = fit()
    models = {"P90": main.model}
    records = {}
    for name, solution, target in (
            ("P90", main, b), ("scalar", fit(family="scalar"), b),
            ("oriented", fit(family="oriented"), b), ("no_charge", fit(charge=0.), b),
            ("all_only", fit(weight=w[None, :], charge=0.), b),
            ("plain_game", fit(q, charge=penalty(q)), q)):
        models[name] = solution.model
        pred = solution.model.predict(a, target)
        records[name] = dict(upper=solution.value, lower=solution.lower, gap=solution.gap,
                converged=solution.converged, steps=solution.iterations, columns=solution.columns,
                support=len(solution.model.weights), rows=solution.rows,
                d_all=excess(pred, a, y, w), d_high=excess(pred, a, y, w*high),
                movement=float(np.average(abs(pred-a), weights=w)))
    for m in SIZES:
        models[f"compress_{m}"] = main.model.compress(m)
    price, cost, _ = premium(a, b, y, w, seq, threshold)
    for name, weight, charge in (("one_mae", w, 0.), ("one_price", price, cost)):
        one = train(a, b, y, weight, 0., charge, steps=4)
        models[name] = Mixture(one.up.levels, [[one.up.left, one.down.left]], [1.])
    frozen = dict(version=90, trees=trees, rule=main.model.export())
    stats = dict(n=len(a), high=int(high.sum()), groups=int(group.max()+1), penalty=beta,
                 high_groups=len(np.unique(group[high])), all_distance=float(np.sum(w*abs(b-a))),
                 high_distance=float(np.sum(w*high*abs(b-a))), fallback=not trees)
    return frozen, plain, models, records, stats


def evaluate(a, z, frozen, plain, models, fast=False):
    """Score every control on exactly this one deadline without seeing any labels."""
    a, _ = pairs(a, a)
    effect = {}
    residual = Calibrator.restore(frozen, fast)
    seen = dict.fromkeys(SIZES, 0.)
    absolute = dict.fromkeys(SIZES, 0.)
    if len(residual.trees) != len(plain):
        raise ValueError("Both residual designs must cover the same halves")
    for k in range(2):
        b = endpoint(a, residual.trees[k].predict(z)) if residual.trees else a
        q = endpoint(a, Forest(plain[k], fast).predict(z)) if plain else a
        predictions = {name:model.predict(a, q if name == "plain_game" else b)
                       for name, model in models.items()}
        predictions.update(residual=b, quarter=a+.25*(b-a), half=a+.5*(b-a), plain=q)
        width = abs(b-a)
        for m in SIZES:
            error = abs(predictions[f"compress_{m}"]-predictions["P90"])
            excess_max = float(np.max(error-width/(2*m)))
            if excess_max > 1.e-12:
                raise ArithmeticError("Disagreement compression bound failed")
            ratio = np.divide(error, width, out=np.zeros_like(error), where=width>1.e-10)
            seen[m] = max(seen[m], float(ratio.max()))
            absolute[m] = max(absolute[m], float(error.max()))
        for name, x in predictions.items():
            effect[name] = effect.get(name, 0.) + .5*x
    checks = {f"max_fraction_{m}": seen[m] for m in SIZES}
    checks.update({f"max_distance_{m}": absolute[m] for m in SIZES})
    return effect, checks
