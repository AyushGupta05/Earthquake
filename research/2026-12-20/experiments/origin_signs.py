"""P162–163. Exact discrete path law and scalable rare-event simulation."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.assignment_checks import operator
from experiments.origin import count_radius, adaptive_radius


PARITY = np.array([[1, -1, 0], [-1, 1, 0]])


def project(paths, radius):
    """Scalar form of (2), batched over paths in rows. Bisection on the score."""
    r = np.broadcast_to(np.asarray(radius, float), paths.shape)
    lo = paths.min(1, keepdims=True)
    hi = paths.max(1, keepdims=True)
    for _ in range(48):
        c = (lo+hi)*.5
        score = np.clip(paths-c, -r, r).sum(1, keepdims=True)
        lo = np.where(score > 0., c, lo)
        hi = np.where(score > 0., hi, c)
    move = np.clip(paths-.5*(lo+hi), -r, r)
    if np.max(np.abs(move.mean(1))) > 2.e-13:
        raise ArithmeticError("Mean drift")
    return paths-move


def estimators(paths, k, n):
    """Every row contains an entire path, with no information about the origin."""
    length = paths.shape[1]
    mean = paths.mean(1, keepdims=True)
    spread = paths.std(1, keepdims=True)
    count = count_radius(k, n, 1., length)[:, None]
    raw = adaptive_radius(k, n, 1., length)[:, None]
    # |X Y|^2 is the high indicator. The second moment is invariant but
    # the centered empirical sum depends on the state.
    scatter = np.maximum(0., (k[:, None]-n*paths**2)*n/(n-1))
    centered = adaptive_radius(scatter, n, 1., length, centered=True)
    yield "direct", paths
    yield "average", np.broadcast_to(mean, paths.shape)
    yield "naive", paths-np.clip(paths-mean, -spread, spread)
    for name, r in (("count", count), ("limited", count_radius(k, n, 1., min(4, length))[:, None]),
                    ("raw", raw), ("centered", centered), ("empirical", spread), ("tight", .5*spread)):
        yield name, project(paths, r)


def null_fraction(n, length):
    """Risk of the path average divided by risk of direct averaging at independence."""
    lam = 1.-(n//2)/(n-1)
    lag = np.arange(1, length)
    psi = (length+2.*np.sum((length-lag)*lam**lag))/length**2
    return 1./n+(1.-1./n)*psi


def enumerate_paths(n, length, pi, used):
    """Exact Markov chain of 2 by 3 tables with uniform matching. n <= 4 here."""
    if n not in (2, 3, 4) or not 1 <= length <= 5 or not 0. < pi < 1. or abs(used) >= 1.:
        raise ValueError("Small nondegenerate panels required")
    f = 1.+used*PARITY
    z, m = operator(n, f)
    rows = np.eye(6, dtype=int)[z].sum(1)
    types, first, tags = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    indicator = np.eye(len(types))[tags]
    transition = m[first]@indicator
    # All full states with the same counts have the same count transition.
    np.testing.assert_allclose(m@indicator, transition[tags], atol=1.e-14)
    prob = (.5*f*np.array([pi/2., pi/2., 1.-pi])).ravel()[z].prod(1)
    mass = np.bincount(tags, weights=prob)
    flow = mass[:, None]*transition
    np.testing.assert_allclose(flow, flow.T, atol=1.e-14)
    seq = np.arange(len(types))[:, None]
    for _ in range(length-1):
        p = transition[seq[:, -1]]
        i, j = np.nonzero(p)
        seq = np.column_stack([seq[i], j])
        mass = mass[i]*p[i, j]
    sign = PARITY.ravel()
    plus = types[:, sign == 1].sum(1)[seq]
    minus = types[:, sign == -1].sum(1)[seq]
    k = plus+minus
    if not np.all(k == k[:, :1]):
        raise ArithmeticError("Number of high labels changed")
    np.testing.assert_allclose(mass.sum(), 1., atol=1.e-13)
    return (plus-minus)/n, k[:, 0], mass, plus, minus


def exact(n, length, pi, used, alternatives):
    """Reweight the correct stationary path by the likelihood at each possible origin."""
    paths, k, mass, plus, minus = enumerate_paths(n, length, pi, used)
    tables = dict(estimators(paths, k, n))
    for rho in alternatives:
        weight = (mass[:, None]/length*((1.+rho)/(1.+used))**plus
                  *((1.-rho)/(1.-used))**minus)
        np.testing.assert_allclose(weight.sum(0), 1./length, atol=1.e-13)
        truth = pi*rho
        mse = {}
        for name, x in tables.items():
            mu = np.sum(weight*x)
            risk = np.sum(weight*(x-truth)**2)
            mse[name] = risk
            if name == "direct":
                np.testing.assert_allclose([mu, risk], [truth, (pi-truth**2)/n], atol=2.e-13)
            yield dict(n=n, length=length, pi=pi, used=used, actual=rho, paths=len(k),
                       rule=name, mean=mu, truth=truth, bias=mu-truth, mse=risk,
                       drift=np.max(np.abs(x.mean(1)-paths.mean(1))),
                       max_move=np.max(np.abs(x-paths)))
        if used == rho:
            for name in tables.keys()-{"naive"}:
                if not mse["average"]-1.e-13 <= mse[name] <= mse["direct"]+1.e-13:
                    raise ArithmeticError("Pathwise risk contraction failed")
        if used == rho == 0.:
            np.testing.assert_allclose(mse["average"], pi/n*null_fraction(n, length), atol=2.e-13)


def _sample_two(rng, n, pos, neg, draws):
    """Take labels (+1, -1, or 0) without replacement from a sign stratum."""
    # NumPy rejects some zero-sized hypergeometric populations.
    first = rng.hypergeometric(pos, np.maximum(n-pos, (n == 0).astype(int)), draws)
    rest = n-pos
    second = rng.hypergeometric(neg, np.maximum(rest-neg, (rest == 0).astype(int)), draws-first)
    return first, second


def swap_step(rng, n, nx, pos, neg, a, b):
    """Count update under supplied compatibility one, even n.

    There are nx positive input signs, pos positive labels and neg negative
    labels in total. Of these, a positives and b negatives currently sit on
    positive inputs. Half the mixed-sign pairs switch labels on average.
    """
    # Split the matching into two random halves. Count the paired plus/plus
    # inputs, then the mixed-sign pairs. Conditional on the switched count,
    # each sign contributes an independent uniform subset of that size.
    left = rng.hypergeometric(nx, n-nx, n//2)
    same = rng.hypergeometric(nx-left, n//2-nx+left, left)
    switched = rng.binomial(nx-2*same, .5)
    pa, pb = _sample_two(rng, nx, a, b, switched)
    ma, mb = _sample_two(rng, n-nx, pos-a, neg-b, switched)
    return a-pa+ma, b-pb+mb


def samples(n, length, pi, rho, reps, seed):
    if n < 2 or n % 2 or length < 1 or not 0. <= pi <= 1. or abs(rho) > 1. or reps < 2:
        raise ValueError("Use an even sample size and valid masses")
    rng = np.random.default_rng(seed)
    table = .5*(1.+rho*PARITY)*np.array([pi/2., pi/2., 1.-pi])
    a0, b0, c, p, q, _ = rng.multinomial(n, table.ravel(), size=reps).T
    nx, pos, neg = a0+b0+c, a0+p, b0+q
    origins = rng.integers(length, size=reps)
    ids = np.arange(reps)
    paths = np.empty((reps, length))
    paths[ids, origins] = (2*(a0-b0)-pos+neg)/n
    a, b = a0, b0
    for step in range(1, length):
        # Fill the left branch before starting afresh at the origin to go right.
        start = step == origins+1
        a = np.where(start, a0, a)
        b = np.where(start, b0, b)
        a, b = swap_step(rng, n, nx, pos, neg, a, b)
        column = np.where(step <= origins, origins-step, step)
        paths[ids, column] = (2*(a-b)-pos+neg)/n
    return paths, pos+neg, origins


def simulate(n, m, length, rho, reps, seed):
    pi = m/n
    paths, k, origins = samples(n, length, pi, rho, reps, seed)
    ids = np.arange(reps)
    direct = paths[ids, origins]
    truth = pi*rho
    unit = pi/n
    risks = {}
    for name, values in estimators(paths, k, n):
        val = values[ids, origins]
        sq = (val-truth)**2/unit
        risks[name] = sq
        d = sq-risks.get("average", sq)
        se = np.sqrt(reps)
        row = dict(n=n, m=m, length=length, rho=rho, truth=truth, rule=name, reps=reps,
                   bias=(val-truth).mean(), bias_se=val.std(ddof=1)/se,
                   risk=sq.mean(), risk_se=sq.std(ddof=1)/se, unit=unit,
                   vs_average=(d.mean() if "average" in risks else np.nan),
                   difference_se=(d.std(ddof=1)/se if "average" in risks else np.nan),
                   movement=np.abs(val-direct).mean(),
                   max_movement=np.abs(val-direct).max(),
                   active=(abs(val-paths.mean(1)) > 1.e-12).mean(),
                   stationary_average=null_fraction(n, length) if rho == 0. else np.nan)
        if name == "count":
            if np.any(abs(val-direct) > count_radius(k, n, 1., length)+2.e-13):
                raise ArithmeticError("Observed movement exceeds its bound")
        if name == "direct" or (name == "average" and rho == 0.):
            expected = 1.-pi*rho**2 if name == "direct" else null_fraction(n, length)
            if abs(sq.mean()-expected) > 8.*row["risk_se"]+1.e-8:
                raise ArithmeticError("Inconsistent simulation")
        yield row


def main(dest, reps):
    dest.mkdir(parents=True, exist_ok=True)
    tic = monotonic()
    z = [v for n in (3, 4) for assumed in (0., .8, -.5)
         for v in exact(n, 5, .5, assumed, (0., .8, -.5))]
    pd.DataFrame(z).to_csv(dest/"exact.csv", index=False, float_format="%.14g")
    rows = []
    for n, m in ((128, 8), (1024, 64), (8192, 64), (8192, 1024), (65536, 8192), (65536, 65536)):
        for length in (8, 64, 512):
            scale = np.sqrt(2.*np.log(min(m, length))/m)
            for num, rho in enumerate((0., min(.99, scale), min(.99, 2.*scale), .8)):
                if num == 2 and rho == min(.99, scale):
                    continue
                values = simulate(n, m, length, rho, reps, [162, n, m, length, num])
                rows.extend(dict(condition=("null", "critical", "double", "strong")[num], **item)
                            for item in values)
            print(n, m, length, len(rows), round(monotonic()-tic, 2), flush=True)
    pd.DataFrame(rows).to_csv(dest/"simulation.csv", index=False, float_format="%.14g")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dest", type=Path, default=Path("results/origin_checks"))
    parser.add_argument("--reps", type=int, default=4096)
    args = parser.parse_args()
    with threadpool_limits(1):
        main(args.dest, args.reps)
