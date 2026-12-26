"""P164. Finite-law variance checks and direct integration of signed risks."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from experiments.excess import limits, fraction


def cov(z, p):
    centered = z-np.einsum("i,ij->j", p, z)
    return np.einsum("i,ij,ik->jk", p, centered, centered)


def radial(k):
    """Discontinuous fractions, overshooting and a nonparallel correction."""
    for n, p in enumerate((.5, .1, .01, .0001)):
        prob = np.array([p, 1.-p])
        x = np.array([[1., 0.], [-p/(1.-p), 0.]])
        base = cov(x, prob)
        gamma = k/(k+1)
        for name, c in (
            ("boundary", 2.*gamma*x), ("past_boundary", 2.01*gamma*x),
            ("jump", np.where((x[:, :1] > 0.), gamma*x, 0.)),
            ("rotate", gamma*x[:, ::-1]), ("average", gamma*x),
        ):
            cc = cov(c, prob)
            v = cov(x-c, prob)+cc/k
            lo = base/(k+1)
            np.testing.assert_allclose(v, lo+(1.+1./k)*cov(c-gamma*x, prob), atol=1.e-14)
            upper, lower = (np.linalg.eigvalsh(mat).min() for mat in (base-v, v-lo))
            if lower < -1.e-12 or ((upper < -1.e-12) != (name in ("rotate", "past_boundary"))):
                raise ArithmeticError("Unexpected covariance sign")
            yield dict(case=n, k=k, p=p, rule=name, min_upper=upper, min_lower=lower)


def width(n, p, x=48.):
    return np.sqrt(2.*n*p*(1.-p)*x)+2.*x/3.


def probabilities(n, m, rho):
    """Count all likely high totals and positive counts within them.

    The Bernstein windows omit probability at most 4 exp(-48). Small n has
    full support. This is deterministic integration, with no simulated draws.
    """
    p = m/n
    if not 0. < p < 1. or not -1. < rho < 1.:
        raise ValueError("Use interior probabilities")
    delta = width(n, p)
    counts = np.arange(max(0, int(np.floor(m-delta))), min(n, int(np.ceil(m+delta)))+1)
    w = binom.pmf(counts, n, p)
    sign = (1.+rho)/2.
    for i in range(0, len(counts), 120):
        k = counts[i:i+120]
        span = width(k, sign)
        low = np.maximum(0, np.floor(k*sign-span).astype(int))
        high = np.minimum(k, np.ceil(k*sign+span).astype(int))
        a, b = np.nonzero(np.arange(1+np.max(high-low))[None, :] <= (high-low)[:, None])
        pos = low[a]+b
        mass = w[i+a]*binom.pmf(pos, k[a], sign)
        yield k, a, (2.*pos-k[a])/n, mass


@lru_cache(maxsize=256)
def moments(n, m, rho, model_m, model_rho):
    """Integrate one-panel moments about the analytic center, without k-fold products."""
    true = m*rho/n
    target = model_m*model_rho/n
    var = model_m*(1.-(model_m/n)*model_rho**2)/n**2
    totals = {}
    weight = 0.
    for k, a, points, mass in probabilities(n, m, rho):
        d = points-target
        weight += mass.sum()
        def integrate(name, c):
            e = d-c
            values = [np.sum(v*mass) for v in (e, e*e, c, c*c)]
            totals[name] = totals.get(name, 0.)+np.array(values)
        integrate("direct", np.zeros_like(d))
        integrate("full", d)
        integrate("half", .5*d)
        integrate("ratio", d*fraction(var, d*d))
        integrate("clip", d*fraction(np.sqrt(var), abs(d)))
        for name in ("safe", "raw"):
            r = limits(k, n, 1., name)[a]
            integrate(name, np.clip(d, -r, r))
    np.testing.assert_allclose(weight, 1., rtol=0., atol=1.e-11)
    result = {}
    for name, row in totals.items():
        e, ee, c, cc = row/weight
        np.testing.assert_allclose(e+c, true-target, atol=2.e-13)
        result[name] = (e, max(ee-e**2, 0.), c, max(cc-c**2, 0.))
    return result, weight


def comparisons(n, m, rho, model_m, model_rho):
    current, mass = moments(n, m, rho, model_m, model_rho)
    simulated, mass_q = moments(n, model_m, model_rho, model_m, model_rho)
    truth = m*rho/n
    target = model_m*model_rho/n
    correct = m == model_m and rho == model_rho
    baseline = (m/n-truth**2)/n
    def record(name, k, bias, noise):
        risk = bias*bias+noise
        return dict(n=n, m=m, rho=rho, model_m=model_m, model_rho=model_rho,
                    correct=correct, rule=name, draws=k, truth=truth, forecast=target,
                    coverage=mass, model_coverage=mass_q, bias=bias, variance=noise,
                    mse=risk, direct=baseline, relative=risk/baseline,
                    oracle_gap=n*n*risk, normalized=risk*n*n/m)
    yield record("direct", 0, 0., baseline)
    yield record("analytic", 0, target-truth, 0.)
    for rule in ("half", "ratio", "clip", "raw", "safe"):
        ep, vp, cp, _ = current[rule]
        eq, vq, cq, varc = simulated[rule]
        bend = ep-eq+target-truth
        np.testing.assert_allclose(bend, cq-cp, atol=4.e-13)
        yield record(rule+"_naive", 0, -cp, vp)
        for draws in (1, 64):
            ctrl, exc = vp+varc/draws, vp+vq/draws
            if correct:
                np.testing.assert_allclose(bend, 0., atol=1.e-14)
                if ctrl > baseline*(1.+1.e-9) or ctrl < baseline/(draws+1)*(1.-1.e-9):
                    raise ArithmeticError("Recentered variance outside range")
                if rule == "safe" and exc > min(.725*baseline, 34.*np.exp(-6.)/n**2)+1.e-20:
                    raise ArithmeticError("One-panel bound failed")
            yield record(rule+"_control", draws, bend, ctrl)
            yield record(rule+"_excess", draws, bend, exc)


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    data = [v for k in (1, 2, 64) for v in radial(k)]
    pd.DataFrame(data).to_csv(dest/"directions.csv", index=False, float_format="%.15g")
    rows = []
    for n, m in ((4, 2), (32, 2), (128, 8), (1024, 64), (8192, 1024), (65536, 8192),
                 (1048576, 1024)):
        theta = np.sqrt(2.*np.log(m)/m)
        for tag, rho in (("independent", 0.), ("critical", theta), ("double", min(.98, 2.*theta)),
                         ("strong", .8), ("half_tilt", .5)):
            for model_m, r in ((m, 0.), (m, .5), (m*.25, .5), (min(4.*m, n*.9), .5)):
                rows.extend(dict(case=tag, **row) for row in comparisons(n, m, rho, model_m, r))
        print(n, m, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(dest/"signed.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dest", type=Path, default=Path("results/excess_checks"))
    with threadpool_limits(1):
        main(parser.parse_args().dest)
