"""Exact small-grid checks of the deterministic witness for split transfer."""
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ray_bounds import anchor, thresholds


def masks(n):
    return np.array(list(product((0, 1), repeat=n)), dtype=np.int64)


def paths(d, steps):
    choices = [list(combinations_with_replacement(range(e, -e-1, -1), steps)) for e in d]
    for row in product(*choices):
        yield np.array(row, dtype=np.int64).T


def lattice(d, steps=3):
    """All paths with integer coordinates. Fixed-size and Bernoulli designs."""
    select = masks(len(d))
    totals = select.sum(axis=1)
    design = np.array([np.ones(len(select), bool), totals == len(d)//2])
    sizes = design.sum(axis=1)
    points = np.array(list(product(*(range(-e, e+1) for e in d))), dtype=np.int64)
    c = np.arange(sum(d)+1)
    losses = (points @ (1-select.T) < 0).astype(np.int64)
    maxima = np.array([(losses[points.sum(axis=1) == b] @ design.T).max(axis=0) for b in c])
    worst = np.zeros_like(maxima)
    total = 0
    for x in paths(d, steps):
        observed = x @ select.T
        withheld = x @ (1-select.T)
        failed = ((observed[:, None, :] > c[None, :, None]) & (withheld[:, None, :] < 0)).any(0)
        for j in np.flatnonzero(failed.any(1)):
            w = anchor(x, d, j)
            if (w.sum() != j or (np.abs(w) > d).any() or (w != np.round(w)).any()
                    or (failed[j] & (w @ (1-select.T) >= 0)).any()):
                raise AssertionError("No integer witness")
        worst = np.maximum(worst, failed @ design.T.astype(np.int64))
        total += 1
    np.testing.assert_array_equal(maxima, worst)
    for i, b in enumerate(c):
        for j, mode in enumerate(("coin", "fixed")):
            yield dict(bounds="/".join(map(str, d)), design=mode, sequences=len(d),
                       steps=steps, paths=total, splits=sizes[j], cutoff=b,
                       worst_failures=worst[i, j], static_failures=maxima[i, j])


def check_bounds(d):
    """Direct count of one-sided sign tails for all lattice vectors of these sizes."""
    select = masks(len(d))
    a = np.array(list(product(*(range(e+1) for e in d))), dtype=np.int64)
    r = a @ (2*select.T-1)
    for p in (.2, .1, .05, .025, .01, .001, .05/150):
        b = thresholds(d, p)
        # Only the three concentration thresholds bound arbitrary signs.
        # The deterministic cutoff excludes transfers with an empty remainder.
        concentration = min(b.cubic, b.cosh, b.subgaussian)
        actual = (r > concentration).mean(axis=1).max()
        if actual > p or b.necessary > b.threshold+1.e-12:
            raise AssertionError("Invalid level")
        yield dict(bounds="/".join(map(str, d)), level=p, vectors=len(r), signs=len(select),
                   max_sign_tail=actual, cutoff=b.threshold, **vars(b))


def run(dest):
    checks = []
    for d in ((1,), (1, 1), (1, 0, 2), (1, 2, 2), (1, 1, 1, 1), (1, 1, 1, 2)):
        checks.extend(lattice(d))
    rates = []
    for d in ((1,), (1, 2), (1, 1, 0, 3), (1, 1, 2, 3, 4, 6), (1,)*10, (1,)*7+(11, 20)):
        rates.extend(check_bounds(d))
    table, bound = pd.DataFrame(checks), pd.DataFrame(rates)
    dest.mkdir(exist_ok=True, parents=True)
    table.to_csv(dest/"witness.csv", index=False)
    bound.to_csv(dest/"cutoffs.csv", index=False)
    print("Paths", table.groupby("bounds").paths.max().sum(), "comparisons", len(table))
    print("Bound checks", len(bound))


if __name__ == "__main__":
    run(Path("results/rays"))
