"""P213. Verify the continuous rule on finite tables and time its application."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments import rank_games as ranks
from experiments.interval_transfer import scan
from experiments.rank_checks import direct
from experiments.rank_physical import solve, gain


def inputs(seed, mode, size=None):
    rng = np.random.default_rng([213, seed, mode])
    n = size or int(rng.integers(1, 17))
    a = rng.random(n)
    w = rng.uniform(.01, 1., n)
    c = rng.uniform(-1.3, 1.3, n)
    e = rng.random(n)
    if mode == 1:
        e[:] = .125
    if mode == 2:
        e[:] = 1.
    if mode in (3, 4, 5, 6):
        a = np.rint(a*8.)/8.
        w = np.rint(w*5.)+1.
        c = np.rint(c*4.)/4.
        e = rng.choice([0., .25, .5, .75, 1.], size=n)
    if mode in (3, 6):
        e[:] = 0.
    if mode == 5:
        a = a+rng.normal(size=n)*1.e-15
        c = c+rng.normal(size=n)*1.e-15
    if mode == 6:
        c[:] = -.25
    if mode == 7:
        a = np.repeat(a, 2)
        w = np.repeat(w, 2)
        c = np.repeat(c, 2)
        e = np.repeat(e, 2)
    lo, hi = (0., 1.) if mode % 2 else (-.55, 9.55)
    return lo+(hi-lo)*a.clip(0., 1.), w/w.sum(), c, e, lo, hi


def table(a, b, c, e, lo, hi):
    q = np.unique(np.r_[lo, a, hi])
    return ranks.Problem(np.tile(q, (len(a), 1)), a, b, c, e, ranks.Band.unrestricted(len(q)-1))


def compare(seed, mode, use_lp=True):
    a, b, c, e, lo, hi = inputs(seed, mode)
    a = a.clip(lo, hi)
    z = solve(a, b, c, e, lo, hi)
    legacy = scan(a, b, c, e, lo, hi)
    old = gain(legacy.curve.issue(a, c, e), a, b, c, e)
    orig = gain(legacy.point, a, b, c, e)
    p = table(a, b, c, e, lo, hi)
    exact = ranks.solve(p)
    checks = [z.value, orig, gain(z.point, a, b, c, e), exact.value]
    if use_lp:
        lp, x = direct(p)
        checks.extend([lp, p.worst(x)])
    else:
        lp = np.nan
    perm = np.random.default_rng([seed, mode]).permutation(len(a))
    again = solve(a[perm], b[perm], c[perm], e[perm], lo, hi)
    checks.append(again.value)
    harm = max(z.value-old, 0.)
    movement = abs(again.point-z.point[perm]).max()
    first = z.rule.predict(a[:1], c[:1], e[:1])[0]
    delta = max(z.error, np.ptp(checks), abs(first-z.point[0]), old-z.value)
    if delta > 2.e-8 or (mode == 7 and np.any(z.point[::2] != z.point[1::2])):
        raise AssertionError((seed, mode, delta))
    return dict(seed=seed, mode=mode, n=len(a), value=z.value, legacy=orig, applied=old,
                loss=harm, dense=exact.value, direct=lp, permuted=movement, gap=delta)


def timing(n):
    a, b, c, e, lo, hi = inputs(7, 1, n)
    build, issue = [], []
    for _ in range(3):
        start = perf_counter()
        z = solve(a, b, c, e, lo, hi)
        build.append(perf_counter()-start)
        start = perf_counter()
        z.rule.predict(a, c, e)
        issue.append(perf_counter()-start)
    return dict(rows=n, knots=len(z.rule.knots), build=np.median(build),
                apply=np.median(issue), discrepancy=z.error)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([compare(i, m, i < 32) for i in range(192) for m in range(8)])
    df.to_csv(out/"support.csv", index=False, float_format="%.17g")
    print(df.groupby("mode").agg({"direct":"count", "loss":"max", "permuted":"max", "gap":"max"}))
    df = pd.DataFrame([timing(2**i) for i in (10, 13, 16, 18)])
    df.to_csv(out/"timing.csv", index=False, float_format="%.17g")
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/physical_checks"))
    run(parser.parse_args().out)
