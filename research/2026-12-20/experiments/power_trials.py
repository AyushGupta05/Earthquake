"""P182. Exact finite designs and numerical count experiments, in sum units."""
import argparse
from pathlib import Path
from itertools import product
import math

import numpy as np
import pandas as pd
from scipy.stats import binom

from experiments import leave_out, power_rule


def counts(n, q):
    """Sum binomial probabilities on all small supports and truncate large ones."""
    if int(n) != n or n < 1 or not 0. <= q <= 1.:
        raise ValueError("Invalid binomial inputs")
    width = n if n <= 4096 else 200.+16.*math.sqrt(n*q*(1.-q))
    start = max(0, math.floor(n*q-width))
    end = min(n, math.ceil(n*q+width))
    k = np.arange(start, end+1, dtype=float)
    mass = binom.pmf(k, n, q)
    if not np.isclose(mass.sum(), 1., atol=2.e-9, rtol=0.):
        raise ArithmeticError("Lost probability mass")
    return k, mass/mass.sum()


def binary(n, q, x0, x1, a, eta):
    """Two possible residuals. Rows report estimates of their expected sum."""
    if not max(abs(x0), abs(x1)) <= 1.:
        raise ValueError("Need unit-bounded residuals")
    k, prob = counts(n, q)
    d = k*x1+(n-k)*x0
    s = k*x1*x1+(n-k)*x0*x0
    # Evaluate each leave-out panel by count. Ignore empty cells.
    left = power_rule.weights(np.abs(k*x1+np.maximum(0., n-k-1)*x0),
                              k*x1*x1+np.maximum(0., n-k-1)*x0*x0, a, eta)
    right = power_rule.weights(np.abs(np.maximum(0., k-1)*x1+(n-k)*x0),
                               np.maximum(0., k-1)*x1*x1+(n-k)*x0*x0, a, eta)
    answers = {name: k*x1*right[name]+(n-k)*x0*left[name] for name in left}
    current = power_rule.weights(abs(d), s, a, eta)["combined"]
    answers.update(current=current*d, direct=d, supplied=np.zeros_like(d))
    # Call it an override only when the guard changes a weight on a nonzero row.
    override = (((k > 0) & (x1 != 0.) & (right["combined"] > right["smooth_part"])) |
                ((n-k > 0) & (x0 != 0.) & (left["combined"] > left["smooth_part"])))
    upper = power_rule.limit(s, a, eta)
    if not np.all(np.abs(answers["combined"]-d) <= upper+1.e-9*(1.+upper)):
        raise ArithmeticError("Combined estimate exceeded its deterministic limit")
    mean = n*((1.-q)*x0+q*x1)
    v = n*((1.-q)*x0*x0+q*x1*x1)
    variance = n*q*(1.-q)*(x1-x0)**2
    fraction = eta/(1.+v)**(2.*a-1.)
    rows = []
    for name, z in answers.items():
        error = z-mean
        bias = np.sum(prob*error)
        risk = np.sum(prob*error**2)
        movement = np.abs(z-d)
        if name == "direct":
            np.testing.assert_allclose(risk, variance, rtol=2.e-8, atol=1.e-10)
        if name in ("smooth", "guard", "combined") and mean == 0.:
            if abs(bias) > 2.e-8 or risk > fraction*variance+1.e-9:
                raise ArithmeticError("Invalid moment at exact null")
        rows.append(dict(n=n, q=q, x0=x0, x1=x1, a=a, eta=eta, method=name, v=v,
                         truth=mean, variance=variance, bias=bias, mse=risk,
                         mse_ratio=risk/variance if variance else np.nan, budget=fraction,
                         measured_change=np.sum(prob*movement),
                         guard_changes=np.sum(prob*override),
                         max_fraction=np.max(movement/upper), first_count=int(k[0]),
                         last_count=int(k[-1])))
    return rows


def sparse():
    # Errors in both the rate of large observations and the predicted group mean.
    n = 4096
    for expected, supplied in ((0, 0), (0, 64), (0, 512), (1, 1), (8, 8), (8, 1),
                               (8, 128), (64, 8), (64, 64), (128, 8), (512, 8),
                               (512, 512), (1024, 1)):
        for a, eta in product((.5, .75, 1., 1.5), (.01, .25, 1.)):
            h = supplied/n
            yield from (dict(true_count=expected, model_count=supplied, **row)
                        for row in binary(n, expected/n, -h, 1.-h, a, eta))


def signs():
    # n active groups and arbitrary extra deterministic zero groups. The norm sum
    # R is n, allowing a direct comparison to the sharp asymptotic risk scale.
    for n in (8, 32, 128, 512, 4096, 65536, 1048576):
        for a, eta in product((.5, .75, 1., 1.5), (.01, .25, 1.)):
            price = math.log(1./eta)+(2.*a-1.)*math.log1p(n)
            center = math.sqrt(2.*price/n)
            upper = 2.*price*n
            for label, rho in (("null", 0.), ("local", .5*center),
                               ("boundary", center), ("beyond", 2.*center),
                               ("persistent", .25), ("strong", 1.)):
                if rho > 1. or (center == 0. and label in ("local", "boundary", "beyond")):
                    continue
                for row in binary(n, .5*(1.+rho), -1., 1., a, eta):
                    yield dict(case=label, rho=rho, asymptotic=upper,
                               price_ratio=row["mse"]/upper if upper else np.nan, **row)


def cancellation():
    """P176 with zero measurements, opposite predictions, and no assumption of a null."""
    for eta in (1., .25, .01):
        u, r = leave_out.radius(np.array([0.]), eta)
        u, r = float(u[0]), float(r[0])
        # Without the B term, a small imbalance puts the ramp halfway into its
        # active region, and omitting one model term can move it in either direction.
        mid = 2*round((r+2.+math.sqrt(u)/2.)/2.)
        for n, gap in product((128, 1024, 16384, 262144), (0, mid, 2*mid)):
            if gap > n:
                continue
            pos, neg = (n+gap)//2, (n-gap)//2
            for raw in (False, True):
                b = 0. if raw else float(n)
                share = leave_out.guarded(np.abs(np.array([gap-1., gap+1.])),
                                          np.zeros(2), b, eta)
                z = pos*(1.-share[0])-neg*(1.-share[1])
                cap = r+2.+18.*math.sqrt(u)
                if not raw and abs(z) > cap+1.e-9:
                    raise ArithmeticError("P176 movement bound failed")
                yield dict(n=n, eta=eta, model_energy=not raw, imbalance=gap, target=mid,
                           positive_share=share[0], negative_share=share[1],
                           measured_sum=0., returned_sum=z, limit=cap,
                           fraction=abs(z)/cap)


def vectors():
    """Wrong supplied means including nearly cancelling directions and missing gains."""
    rng = np.random.default_rng(182)
    for n, dim in ((7, 2), (512, 5), (4096, 3)):
        for rate in (0., .01, .3, 1.):
            for sign in (-1., 1.):
                y = rng.normal(size=(n, dim))
                y[:, 0] += 1.
                y /= np.linalg.norm(y, axis=1)[:, None]
                y *= (rng.uniform(size=n) < rate)[:, None]
                h = np.zeros_like(y)
                h[:, 0] = sign
                if sign < 0.:
                    h[::2] *= -1.
                b = np.sum(h*h)
                gap = y-h
                q = np.einsum("ij,ij->i", y, y)
                d = np.linalg.norm(leave_out.omit(gap), axis=1)
                s = leave_out.omit(q)
                for eta in (.25, 1.):
                    w = leave_out.guarded(d, s, b, eta)
                    movement = np.linalg.norm(np.einsum("i,ij->j", 1.-w, gap))
                    u, r = leave_out.radius(q.sum(), eta)
                    cap = r+2.+18.*np.sqrt(u)
                    if movement > cap+1.e-9:
                        raise ArithmeticError("P176 vector limit failed")
                    for a in (.5, .75, 1., 1.5):
                        m, weights, bound = power_rule.estimate(y, h, 2., a, eta)
                        delta = np.linalg.norm(m-y.mean(0))
                        if delta > bound+1.e-9:
                            raise ArithmeticError("P182 vector limit failed")
                        yield dict(n=n, dim=dim, rate=rate, sign=sign, eta=eta, a=a,
                                   share=w.mean(), fraction=movement/cap, combined=weights.mean(),
                                   combined_fraction=delta/bound)


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, function in (("sparse", sparse), ("signs", signs), ("cancellation", cancellation),
                           ("vectors", vectors)):
        rows = pd.DataFrame(list(function()))
        rows.to_csv(dest/(name+".csv"), index=False, float_format="%.16g")
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/power_trials"))
    run(parser.parse_args().dest)
