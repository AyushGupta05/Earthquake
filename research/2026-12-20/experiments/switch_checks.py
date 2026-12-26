"""P183. Independent calculations of the covariance cost of a full switch."""
from itertools import product
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from experiments import evidence_switch as sw


def moments(prob, value):
    """Direct scalar conditional variances, enumerating all assignments."""
    prob = np.asarray(prob, dtype=float)
    x = np.asarray(value, dtype=float).reshape((2,)*len(prob))
    mass = np.ones_like(x)
    for j, p in enumerate(prob):
        shape = [1]*len(prob)
        shape[j] = 2
        mass *= np.array([1.-p, p]).reshape(shape)
    second = np.sum(mass*x*x)
    variation = 0.
    for j, p in enumerate(prob):
        gap = np.diff(x, axis=j)
        variation += np.sum(mass*p*(1.-p)*gap**2)
    return second, variation, second+variation


def binary_ratio(k, p, by_count):
    """Actual ratio for the estimator with one extra binary observation."""
    n = k+1
    j = np.arange(n+1)
    prob = binom.pmf(j, n, p)
    w = np.asarray(by_count)
    # A success is multiplied by the weight at count j-1. A failure uses count j.
    z = (1.-p)*j*w[np.maximum(j-1, 0)] - p*(n-j)*w[np.minimum(j, k)]
    variance = n*p*(1.-p)
    bias = np.sum(prob*z)
    if abs(bias) > 1.e-10:
        raise ArithmeticError("Null bias")
    return (np.sum(prob*z*z)-bias*bias)/variance


def sharp():
    for k, eta, zero in product((1, 2, 4, 8, 31, 127, 4095),
                                (.99, .9, .75, .5, .25, .1, .01, .0001), (False, True)):
        rule = sw.calibrate(k, eta, zero)
        t, r = rule.threshold, rule.floor
        p, q = math.exp(-t/k), math.exp(-t)
        w = np.full(k+1, r)
        w[-1] = 1.
        risk = binary_ratio(k, p, w)
        second = q+(1.-q)*r*r
        sensitivity = q*k*(1.-p)*(1.-r)**2
        np.testing.assert_allclose([risk, second+sensitivity], eta, rtol=2.e-10)
        p_half = math.exp(-.99*t/k)
        if zero:
            critical = sw.at_level(k, t, zero=True, critical=True).power
            w[-1] = math.exp(-.01*t*.5*critical)
            below = binary_ratio(k, p_half, w)
            if below <= eta:
                raise ArithmeticError("Power below critical did not break the budget")
        else:
            critical, below = np.nan, np.nan
        yield dict(k=k, eta=eta, zero=zero, log_threshold=t, product=math.exp(t),
                   floor=r, power=rule.power, neutral=float(rule(0.)),
                   second=second, sensitivity=sensitivity, variance_ratio=risk,
                   critical=critical, half_critical_ratio=below)


def finite():
    """Fully enumerate independent, nonidentically distributed groups."""
    rng = np.random.default_rng(183)
    for k in range(1, 9):
        patterns = np.asarray(list(product((0, 1), repeat=k)))
        for case in range(40):
            p = rng.uniform(.001, .999, k)
            q = rng.uniform(0., 1., k)
            if case % 4 == 0:
                q[::2] = 1.
            if case % 4 == 1:
                q = p
            scale = rng.uniform(.7, 1., k) if case % 5 == 0 else np.ones(k)
            l = np.where(patterns, q/p, (1.-q)/(1.-p))*scale
            evidence = np.prod(l, axis=1)
            logs = np.log(evidence, out=np.full_like(evidence, -np.inf), where=evidence > 0.)
            for eta, zero in product((.99, .75, .25, .01), (True, False)):
                rule = sw.calibrate(k, eta, zero)
                second, sensitivity, cost = moments(p, rule(logs))
                if cost > eta+1.e-11:
                    raise ArithmeticError("Single-test guarantee exceeded")
                yield dict(k=k, case=case, eta=eta, zero=zero, second=second,
                           sensitivity=sensitivity, cost=cost, ratio=cost/eta)


def union():
    """Compare tests computed after deletion and with one fixed bank beforehand."""
    for k in (5, 9, 13, 17, 33, 65, 129, 257):
        for shared in (True, False):
            count = np.arange(k+1)
            event = ((count % 4 == 0) | (count % 4 == 3)) if shared else count % 2 == 0
            ln_size = (k-1)*math.log(2.)
            for t in (1., 2., 3., 5.):
                q = math.exp(-t)
                w = np.sqrt(2.*q)*event
                actual = binary_ratio(k, .5, w)
                direct = q*(1.+k/(4 if shared else 2))
                np.testing.assert_allclose(actual, direct, rtol=1.e-12)
                b = sw.at_level(k, t)
                lifted = binary_ratio(k, .5, b.floor+(1.-b.floor)*w)
                full = math.exp(sw.log_price(t, k))
                single = math.exp(sw.log_price(t, k, True))
                bound = q*(1.-k*math.expm1(-(t+ln_size)/k))
                if actual > bound+1.e-12:
                    raise ArithmeticError("Mixture guarantee exceeded")
                yield dict(k=k, shared=shared, t=t, log_tests=ln_size, ratio=actual,
                           direct=direct, single=single, bound=bound,
                           entropy=q*(1.+t+ln_size), floor_ratio=lifted, floor_single=full)


def vector():
    """Null covariance of actual estimators with correlated, contradictory tests."""
    rng = np.random.default_rng(184)
    for n in range(2, 9):
        bits = np.asarray(list(product((0, 1), repeat=n)))
        for case in range(6):
            p = rng.uniform(.03, .97, n)
            mass = np.prod(np.where(bits, p, 1.-p), axis=1)
            slope = rng.standard_normal((n, 2))
            slope = np.column_stack([slope, slope[:, 0]-slope[:, 1]])
            x = (bits-p)[:, :, None]*slope
            direct = x.sum(1)
            var = np.einsum("n,ni,nj->ij", mass, direct, direct)
            one = np.where(bits, 1./p, 0.)
            other = np.where(bits, 0., 1./(1.-p))
            # The third column is a deliberately duplicated constant or zero factor.
            tests = np.stack([one, other, np.full_like(one, case % 2), one], axis=2)
            pos = tests > 0.
            # Independent reference products by explicit deletion.
            values = np.stack([np.prod(np.delete(tests, i, axis=1), axis=1)
                               for i in range(n)], axis=1)
            logs = np.log(values, out=np.full_like(values, -np.inf), where=values > 0.)
            if not np.array_equal(np.isfinite(logs),
                                  np.stack([np.delete(pos, i, 1).all(1) for i in range(n)], 1)):
                raise ArithmeticError("Incorrect log products")
            for name, f in (("combined", sw.combined),
                            ("zero", lambda z: sw.combined(z, zero=True)),
                            ("averaged", sw.averaged)):
                w = np.stack([f(z) for z in logs])
                z = np.einsum("ni,nij->nj", w, x)
                bias = np.einsum("n,ni->i", mass, z)
                cov = np.einsum("n,ni,nj->ij", mass, z, z)
                eig = np.linalg.eigvalsh(.25*var-cov)
                if np.linalg.norm(bias) > 1.e-11 or eig[0] < -1.e-10:
                    raise ArithmeticError("Vector covariance or bias failure")
                yield dict(n=n, case=case, method=name, bias=np.linalg.norm(bias),
                           minimum=eig[0], trace_fraction=np.trace(cov)/np.trace(var))


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, source in (("sharp", sharp), ("finite", finite), ("union", union),
                         ("vector", vector)):
        frame = pd.DataFrame(list(source()))
        frame.to_csv(dest/(name+".csv"), index=False, float_format="%.16g")
        print(name, len(frame), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/switch_checks"))
    run(parser.parse_args().dest)
