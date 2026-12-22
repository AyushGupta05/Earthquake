"""P222–223. All-price transfer and independent validation for known laws."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments import path_learning as learn
from experiments import path_validation as valid
from experiments import rank_population, universal_checks
from experiments.universal_rank import Band, Design, fit


def step(m):
    """Positive probabilities. At price one the normalized payoff is P218 / 4."""
    task, p = rank_population.step(m)
    odds = -task.score
    z = np.column_stack((np.ones(2*m), odds))
    weights = .5*z.sum(axis=1)
    low, high = task.knots, np.tile([1., 2.], (2*m, 1))
    d = Design(task.anchor, z/z.sum(1, keepdims=True), (low, high), weights)
    return d, (task.band, Band([1.], [1.])), p


def fixed(key):
    base, bands = universal_checks.scenario(2*key+3, 2, 24, 8, (1, 0, 3, 4)[key])
    # Retain the actual population probabilities as separate frequencies.
    d = Design(base.anchor, base.probabilities, base.knots)
    return d, bands, base.weights


def oracle(d, bands, p):
    pop, use = valid.frequencies(d, p)
    if len(pop.key) != len(d.key):
        raise ValueError("Need positive population mass on every type")
    truth = fit(pop, bands).issue(pop)
    if np.max(learn.defect(pop, bands, truth)) > 1.e-9:
        raise ArithmeticError("Population rule failed the prefix test")
    return pop, valid.sweep(pop, bands, truth)


def empirical_step(x, counts, initial):
    m = len(counts)//2
    down, up = np.split(counts, 2)
    moved = np.minimum(down, up)
    l, r = np.split(x.median([1., 1.]), 2)
    np.testing.assert_allclose(down*(1.-l), moved, atol=1.e-8)
    np.testing.assert_allclose(up*r, moved, atol=1.e-8)
    ratio = moved/np.maximum(down, 1.)
    delta = 1./(8.*m)
    gamma = -np.arange(1, m+1)/(2.*m)
    cap = (delta-np.sum((1.-gamma)*(5.*ratio-1.))/(6.*m))/4.
    if initial > cap+1.e-9:
        raise AssertionError("Empirical optimizer beats completion bound")
    return cap


def evaluate(d, bands, p, pop, truth, kind, key, n, seed):
    if n % 6:
        raise ValueError("Require equal thirds and two halves")
    rng = np.random.default_rng([222, n, key, seed])
    sample = rng.choice(len(p), n, p=p)
    train, validation = np.split(sample, [2*n//3])
    counts = np.bincount(sample, minlength=len(p))
    full, _ = valid.frequencies(d, counts)
    initial, _ = valid.frequencies(d, np.bincount(train, minlength=len(p)))
    hold, use = valid.frequencies(d, np.bincount(validation, minlength=len(p)))
    exact = fit(initial, bands).issue(d)
    learned = learn.fit(d, bands, train).issue(d)
    choices = {
        "short": exact, "tree": learned, "reference": valid.anchors(d, bands),
        "center": valid.center(d, bands),
        "coarse": valid.coarse(initial, d, bands, int(np.sqrt(len(train)))),
        "averaged": valid.mix(d, bands, exact, learned, .5),
        "shrink": valid.mix(d, bands, exact, valid.anchors(d, bands), .5)
    }
    bound, ordinary, scores = valid.select(hold, bands, use, choices)
    all_models = {**choices, "full": fit(full, bands).issue(d),
                  "full_tree": learn.fit(d, bands, sample).issue(d)}
    results = {}
    for name, y in all_models.items():
        curve = valid.sweep(pop, bands, y)
        perf = curve.compare(truth)
        eps = learn.defect(pop, bands, y)
        maximum = max(eps.mean(), eps[1])
        if perf["worst"] > maximum+1.e-8:
            raise AssertionError("Failed all-price bound")
        results[name] = dict(perf, defect=maximum, val_defect=scores.get(name, (np.nan,))[0],
                             val_gain=scores.get(name, (None, np.nan))[1])
    cap = np.nan
    if kind == "step":
        np.testing.assert_allclose(truth.gains[0].mean(), 1./(96.*key), atol=1.e-9)
        cap = empirical_step(all_models["full"], counts, results["full"]["initial_gain"])
    rows = []
    for label, name in [*((j, j) for j in results), ("selected", bound), ("one", ordinary)]:
        rows.append(dict(kind=kind, key=key, n=n, seed=seed, method=label, selected=name,
                         oracle_initial=truth.gains[0].mean(), cap=cap,
                         breaks=len(truth.breaks), **results[name]))
    return rows


def cases():
    for m in (2, 8, 32, 128, 512):
        yield "step", m, 6*m, 64
    for key in range(4):
        for n in (12, 48, 192, 768, 3072):
            yield "fixed", key, n, 32


def summarize(path, data):
    path.mkdir(exist_ok=True, parents=True)
    keys = ["kind", "key", "n", "seed", "method"]
    data = data.sort_values(keys)
    if data.duplicated(keys).any():
        raise ValueError("Duplicate experiment identifiers")
    g = data.groupby(["kind", "key", "n", "method"])
    columns = ["worst", "initial", "mean", "defect", "initial_gain", "initial_high",
               "oracle_initial", "val_defect", "val_gain", "cap"]
    out = g[columns].mean()
    out["se"] = g.worst.sem()
    out["count"] = g.worst.count()
    selected = data[data.method.isin(["selected", "one"])]
    by = selected.groupby(["kind", "key", "n", "method", "selected"]).size().reset_index(name="count")
    for name, table in (("samples", data), ("summary", out.reset_index()), ("choices", by)):
        table.to_csv(path/(name+".csv"), index=False, float_format="%.17g")
    print("rows", len(data), flush=True)


def run(cache, stride, offset):
    prefix = cache/f"part-{offset}-of-{stride}.csv"
    cache.mkdir(exist_ok=True, parents=True)
    t = perf_counter()
    started = False
    for kind, key, n, reps in cases():
        d, bands, p = step(key) if kind == "step" else fixed(key)
        population, truth = oracle(d, bands, p)
        results = []
        for seed in range(offset, reps, stride):
            results.extend(evaluate(d, bands, p, population, truth, kind, key, n, seed))
        if results:
            pd.DataFrame(results).to_csv(prefix, index=False, mode="a" if started else "w",
                                         header=not started, float_format="%.17g")
            started = True
        print(kind, key, n, len(results), round(perf_counter()-t, 2), flush=True)


def combine(cache, stride, dest):
    rows = [pd.read_csv(cache/f"part-{i}-of-{stride}.csv", float_precision="round_trip")
            for i in range(stride)]
    methods = "short tree reference center coarse averaged shrink full full_tree selected one".split()
    expected = {(kind, key, n, seed, name) for kind, key, n, reps in cases()
                for seed in range(reps) for name in methods}
    data = pd.concat(rows, ignore_index=True)
    if set(zip(data.kind, data.key, data.n, data.seed, data.method)) != expected:
        raise ValueError("Incomplete or unexpected experiments")
    summarize(dest, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/path_learning"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/path_population"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.offset < args.stride <= 32:
        parser.error("Use 0 <= offset < stride <= 32")
    if not args.combine:
        run(args.cache, args.stride, args.offset)
    if args.combine or args.stride == 1:
        combine(args.cache, args.stride, args.dest)
