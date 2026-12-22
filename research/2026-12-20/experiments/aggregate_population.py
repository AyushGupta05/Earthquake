"""P224. Held-out convex mixtures and true population oracle on the P223 draws."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import path_validation as val
from experiments import path_population as study
from experiments import path_learning as learn
from experiments.path_aggregate import Discrepancy, Regret, optimize, pool
from experiments.universal_rank import fit


NAMES = "short tree reference center coarse averaged shrink".split()
EXTRA = "chosen combined bound oracle".split()


def library(d, bands, p, key, n, seed):
    ix = np.random.default_rng([222, n, key, seed]).choice(len(d.key), n, p=p)
    tr, va = np.split(ix, [2*n//3])
    initial, _ = val.frequencies(d, np.bincount(tr, minlength=len(d.key)))
    hold, use = val.frequencies(d, np.bincount(va, minlength=len(d.key)))
    x = fit(initial, bands).issue(d)
    y = learn.fit(d, bands, tr).issue(d)
    ref = val.anchors(d, bands)
    models = (x, y, ref, val.center(d, bands),
              val.coarse(initial, d, bands, int(np.sqrt(len(tr)))),
              val.mix(d, bands, x, y, .5), val.mix(d, bands, x, ref, .5))
    return models, hold, use


def evaluate(d, bands, p, pop, truth, kind, key, n, seed, old):
    models, hold, use = library(d, bands, p, key, n, seed)
    inputs = [val.subset(hold, bands, y, use) for y in models]
    regret = Regret(hold, bands, inputs)
    discrepancy = Discrepancy(hold, bands, inputs)
    actual = Regret(pop, bands, models)
    # All training and validation choices precede the population diagnostic.
    task = optimize(regret)
    upper = optimize(discrepancy)
    i = int(task.vertices.argmin())
    solutions = [(np.eye(len(models))[i], None), (task.weights, task), (upper.weights, upper)]
    diagnostic = optimize(actual)
    solutions.append((diagnostic.weights, diagnostic))
    # Earlier baseline rows share exactly the same synthetic draws, models
    # and evaluation inputs. Check both population and held-out scores.
    previous = old.loc[(kind, key, n, seed)]
    a = previous.loc[NAMES, "worst"].to_numpy()
    b = previous.loc[NAMES, "val_defect"].to_numpy()
    np.testing.assert_allclose(diagnostic.vertices, a, atol=1.e-10, rtol=1.e-10)
    np.testing.assert_allclose(upper.vertices, b, atol=1.e-10, rtol=1.e-10)
    rows = []
    for label, (weights, result) in zip(EXTRA, solutions):
        dist = pool(pop, bands, models, weights)
        perf = val.sweep(pop, bands, dist).compare(truth)
        held = regret.evaluate(weights)[0]
        score = discrepancy.evaluate(weights)[0]
        if min(perf["worst"]-diagnostic.lower, held-task.lower, score-upper.lower) < -1.e-8:
            raise ArithmeticError("Witness lower bound violated")
        if score < held-1.e-8:
            raise ArithmeticError("Actual held-out regret exceeds its bound")
        if result is not None:
            value = dict(combined=held, bound=score, oracle=perf["worst"])[label]
            np.testing.assert_allclose(value, result.value, atol=1.e-10, rtol=1.e-10)
        rows.append(dict(kind=kind, key=key, n=n, seed=seed, method=label, **perf,
                         validation=held, val_defect=score, best_vertex=a.min(),
                         lower=result.lower if result else np.nan,
                         gap=result.gap if result else np.nan,
                         planes=len(result.planes) if result else 0,
                         support=int(np.sum(weights > 1.e-8)),
                         **{"w_"+k:v for k, v in zip(NAMES, weights)}))
    return rows


def run(cache, previous, stride, offset):
    cache.mkdir(exist_ok=True, parents=True)
    path = cache/f"part-{offset}-of-{stride}.csv"
    keys = ["kind", "key", "n", "seed", "method"]
    old = pd.read_csv(previous, float_precision="round_trip").set_index(keys).sort_index()
    t = perf_counter()
    started = False
    for kind, key, n, reps in study.cases():
        d, bands, p = study.step(key) if kind == "step" else study.fixed(key)
        population, truth = study.oracle(d, bands, p)
        records = []
        for seed in range(offset, reps, stride):
            records.extend(evaluate(d, bands, p, population, truth, kind, key, n, seed, old))
        if records:
            pd.DataFrame(records).to_csv(path, mode="a" if started else "w",
                                         header=not started, index=False, float_format="%.17g")
            started = True
        print(kind, key, n, len(records), round(perf_counter()-t, 2), flush=True)


def combine(cache, stride, dest):
    data = pd.concat([pd.read_csv(cache/f"part-{j}-of-{stride}.csv", float_precision="round_trip")
                      for j in range(stride)], ignore_index=True)
    expected = {(kind, key, n, seed, method) for kind, key, n, reps in study.cases()
                for seed in range(reps) for method in EXTRA}
    keys = ["kind", "key", "n", "seed", "method"]
    if data.duplicated(keys).any() or set(zip(*(data[k] for k in keys))) != expected:
        raise ArithmeticError("Experiments missing or repeated")
    data = data.sort_values(keys)
    g = data.groupby(["kind", "key", "n", "method"])
    tab = g.mean(numeric_only=True).drop(columns="seed")
    tab["se"] = g.worst.sem()
    tab["max_gap"] = g.gap.max()
    tab["count"] = g.worst.count()
    dest.mkdir(exist_ok=True, parents=True)
    for name, frame in (("samples", data), ("summary", tab.reset_index())):
        frame.to_csv(dest/(name+".csv"), index=False, float_format="%.17g")
    print(len(data), data.gap.max(), data.planes.max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/path_aggregate"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/aggregate_population"))
    parser.add_argument("--previous", type=Path, default=Path("results/path_learning/samples.csv"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.offset < args.stride <= 32:
        parser.error("Use a valid offset and stride up to 32")
    with threadpool_limits(1):
        if not args.combine:
            run(args.cache, args.previous, args.stride, args.offset)
        if args.combine or args.stride == 1:
            combine(args.cache, args.stride, args.dest)
