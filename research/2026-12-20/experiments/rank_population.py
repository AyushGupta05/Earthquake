"""P218. Empirical optima, population game values and a rank learner."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, multinomial, poisson

from experiments import rank_games as games
from experiments.rank_learning import learn


def weighted(base, weight):
    weight = np.asarray(weight, float)
    mask = weight > 0.
    return games.Problem(base.knots[mask], base.anchor[mask], base.mass[mask]*weight[mask],
                         base.score[mask], base.private[mask], base.band)


def step(m):
    j = np.arange(1, m+1)
    q = (np.arange(m+1) >= j[:, None]).astype(float)
    a = np.r_[np.ones(m), np.zeros(m)]
    gamma = -j/(2.*m)
    delta = 1./(8.*m)
    c = np.r_[gamma+delta, gamma-delta]
    p = np.r_[np.full(m, 5.), np.ones(m)]/(6.*m)
    b = games.Problem(np.tile(q, (2, 1)), a, np.ones(2*m), c, 0., games.Band.unrestricted(m))
    return b, p


def two(n, sign):
    problem = games.Problem([[0., 1.], [0., 1.]], [1., 0.], [1., 1.],
                            [.5, -.5], 0., games.Band.unrestricted(1))
    p = .5+sign/(8.*np.sqrt(n))
    return problem, np.array([p, 1.-p])


def arbitrary(key):
    rng = np.random.default_rng([218, key])
    n, k = 16, 23
    q = np.column_stack((np.zeros(n), np.sort(rng.random((n, k-1)), axis=1), np.ones(n)))
    a = rng.random(n)
    c = rng.uniform(-1., 1., n)
    if key == 1:
        band = games.Band.unrestricted(k)
    else:
        z = np.sort(rng.random((2, k)), axis=1)
        band = games.Band(z.min(0), z.max(0))
    p = rng.uniform(.3, 1., n)
    e = rng.uniform(0., .6, n) if key == 3 else 0.
    base = games.Problem(q, a, rng.uniform(.5, 1., n), c, e, band)
    return base, p/p.sum()


def evaluate(base, prob, n, seed, kind, key):
    ix = np.random.default_rng([218, n, seed, key]).choice(len(prob), n, p=prob)
    counts = np.bincount(ix, minlength=len(prob))
    population = weighted(base, prob)
    empirical = weighted(base, counts/n)
    optimum = games.solve(population)
    erm = games.solve(empirical)
    x = erm.rule.predict(base.knots, base.anchor, base.score, base.private)
    fit = learn(base, ix)
    learned = fit.policy.predict(base.knots, base.anchor, base.score, base.private)
    val = population.worst(learned)
    observed = population.worst(x)
    if max(val, observed) > optimum.value+1.e-9:
        raise AssertionError("Better than the exact population maximum")
    out = dict(kind=kind, key=key, n=n, seed=seed, support=len(prob), ranks=base.knots.shape[1],
               tree=len(fit.policy.ranks), value=optimum.value, empirical=erm.value,
               original=observed, online=val, regret_empirical=optimum.value-observed,
               regret_online=optimum.value-val, value_error=abs(erm.value-optimum.value))
    if kind == "step":
        m = key
        d, r = np.split(counts, 2)
        give, take = 1.-x[:m], x[m:]
        moved = np.minimum(d, r)
        delta = 1./(8.*m)
        np.testing.assert_allclose(erm.value, 2.*delta*moved.sum()/n, atol=1.e-10)
        np.testing.assert_allclose(optimum.value, delta/3., atol=1.e-10)
        np.testing.assert_allclose(d*give, moved, atol=1.e-9)
        np.testing.assert_allclose(r*take, moved, atol=1.e-9)
        # At the largest rank set every missing donor movement to zero
        # and even allow every recipient to move all the way to one.
        forced = np.divide(moved, d, out=np.zeros(m), where=d > 0.)
        gamma = -np.arange(1, m+1)/(2.*m)
        bound = np.sum((gamma-1.)*(5.*forced-1.)+6.*delta)/(6.*m)
        if observed > bound+1.e-9:
            raise AssertionError("Improper empirical completion bound")
        out.update(upper_all_optima=bound, negative=float(observed < 0.),
                   forced_negative=float(bound < 0.), observed_donor=forced.mean())
    if kind == "two":
        np.testing.assert_allclose(optimum.value, prob.min(), atol=1.e-10)
    return out


def lower_bound(n):
    _, p = two(n, 1)
    k = np.arange(n+1)
    density = binom.pmf(k, n, p[0])
    error = .5*np.sum(np.minimum(density, density[::-1]))
    lower = error/(8.*np.sqrt(n))
    return dict(n=n, error=error, bound=lower, scaled=lower*np.sqrt(n))


def truncation(m):
    # Finite partial expectation is a lower bound on forced donor movement.
    d, r = np.meshgrid(np.arange(1, 13), np.arange(1, 7))
    if m:
        n = 6*m
        valid = d+r <= n
        z = np.stack((d[valid], r[valid], n-d[valid]-r[valid]), axis=-1)
        probs = multinomial.pmf(z, n=n, p=[5./n, 1./n, 1.-1./m])
        partial = np.sum(probs*np.minimum(1., r[valid]/d[valid]))
        delta = 1./(8.*m)
        coefficient = 1.+(m+1.)/(4.*m)
    else:
        probs = poisson.pmf(d, 5)*poisson.pmf(r, 1)
        partial = np.sum(probs*np.minimum(1., r/d))
        delta, coefficient = 0., 1.25
    return dict(m=m, limit=not m, donor_lower=partial,
                upper=delta-coefficient*(5.*partial-1.)/6.)


def summarize(raw):
    keys = ["kind", "key", "n"]
    rows = []
    for (kind, key, n), x in raw.groupby(keys):
        row = dict(kind=kind, key=key, n=n, repeats=len(x), value=x.value.mean(),
                   sample_value_error=x.value_error.mean())
        for var in ("original", "online", "regret_empirical", "regret_online",
                    "upper_all_optima", "negative", "forced_negative", "observed_donor"):
            sample = x[var].astype(float)
            row[var] = sample.mean()
            row[var+"_se"] = sample.sem()
        rows.append(row)
    return pd.DataFrame(rows)


def run(dest):
    dest.mkdir(exist_ok=True, parents=True)
    sizes = (8, 32, 128, 512, 2048)
    count = (2, 8, 32, 128, 512)

    def save(name, x):
        x.to_csv(dest/(name+".csv"), index=False, float_format="%.17g")

    lower = pd.DataFrame([lower_bound(n) for n in sizes])
    bound = pd.DataFrame([truncation(m) for m in (*count, 2048, 0)])
    save("two", lower)
    save("forced", bound)
    print(lower.to_string(index=False), bound.to_string(index=False))
    records = []
    for m in count:
        problem, p = step(m)
        for seed in range(64):
            records.append(evaluate(problem, p, 6*m, seed, "step", m))
        print("step", m, len(records), flush=True)
    for n in sizes:
        for sign in (-1, 1):
            problem, p = two(n, sign)
            for seed in range(64):
                records.append(evaluate(problem, p, n, seed, "two", sign+2))
        for mode in (1, 2, 3):
            problem, p = arbitrary(mode)
            for seed in range(32):
                records.append(evaluate(problem, p, n, seed, "fixed", mode))
        print("n", n, len(records), flush=True)
    raw = pd.DataFrame(records)
    save("samples", raw)
    table = summarize(raw)
    save("summary", table)
    print(table[["kind", "key", "n", "value", "original", "online", "forced_negative"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/rank_learning"))
    run(parser.parse_args().dest)
