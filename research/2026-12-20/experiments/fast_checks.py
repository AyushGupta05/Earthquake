"""P190. Numerical checks with deterministic failure cases and known sampling laws."""
import argparse
from itertools import product
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.stats import binom

from experiments import fast_switch as rule
from experiments import resolvent as baseline
from experiments.switch_checks import binary_ratio


def divergence(z):
    return (1.-z)**2/(2.*np.maximum(1., z))


def stability():
    rng = np.random.default_rng(190)
    for n, case, level in product((2, 8, 32, 128, 2048, 16384), range(8), (.01, .25, .8)):
        xi, gamma, t = rule.parameters(n, level)
        for rep in range(5):
            count = rng.multinomial(n, np.full(min(n, 8), 1./min(n, 8)))
            count = count[count > 0]
            u = rng.uniform(.1, 1., size=len(count))
            x = (np.zeros_like(u), np.ones_like(u), np.full_like(u, math.exp(t/(n-1))),
                 np.exp(4.*u-2.), np.exp(1200.*u-660.), np.where(u > .5, 0., 16.),
                 np.exp(.2*u-.1), np.maximum(0., 28.*u-10.))[case]
            full, deleted = rule.deleted(x, count, t)
            cost = np.einsum("i,i->", count, divergence(deleted/full))
            a = 1.+max(1., t)
            if cost > a+2.e-8:
                raise ArithmeticError("Deletion bound failed")
            multiplier = gamma*math.exp(t)
            w = min(1., full*multiplier)
            wi = np.minimum(1., deleted*multiplier)
            clipped = np.einsum("i,i->", count, divergence(wi/w))
            if clipped > cost+1.e-8:
                raise ArithmeticError("Clipping increased movement")
            yield dict(n=n, case=case, eta=level, replicate=rep, raw=cost, clipped=clipped,
                       limit=a, ratio=cost/a, xi=xi)


def dropout():
    for n, eta, slack in product((8, 32, 128, 512, 2048, 8192), (.25, .01, 1.e-5),
                                 (1.e-2, 1.e-5, None)):
        xi, gamma, t = rule.parameters(n, eta, slack)
        original = baseline.level(n-1, eta)
        p = math.exp(-t/(n-1))
        exact = math.exp(-original/(n-1))
        extra = rule.guard((n-1)*p, (n-1)*p*p, xi)
        modified = max(extra, gamma/n)
        yield dict(n=n, eta=eta, slack=xi/eta, default=slack is None, original=math.exp(original),
                   level=math.exp(t), inflation=math.exp(t-original), exact_risk=(exact*(1.-eta/n))**2,
                   guard=extra, risk=(p*(1.-modified))**2, gamma=gamma)


def vectors():
    rng = np.random.default_rng(1901)
    for n, rep in product((3, 4, 5, 6), range(4)):
        bits = np.array(list(product((0., 1.), repeat=n)))
        p = rng.uniform(.025, .975, n)
        mass = np.prod(np.where(bits, p, 1.-p), axis=1)
        d = rng.normal(size=(n, 12))
        d[:, -2:] = d[:, :2]
        d /= np.linalg.norm(d, axis=1)[:, None]
        obs = (bits-p)[:, :, None]*d
        direct = obs.mean(1)
        cov = np.einsum("s,si,sj->ij", mass, direct, direct)
        factors = np.stack((bits/p, (1.-bits)/(1.-p), .75*bits/p), axis=-1)
        for eta in (.25, .01, .8):
            answers = []
            for y, f in zip(obs, factors):
                a, _, cap = rule.estimate(y, 0.*y, 1., f, eta, prior=[.1, .6, .3])
                if np.linalg.norm(a-y.mean(0)) > cap+1.e-12:
                    raise ArithmeticError("Distance to measurements exceeds bound")
                answers.append(a)
            z = np.array(answers)
            actual = np.einsum("s,si,sj->ij", mass, z, z)
            bias = np.linalg.norm(np.einsum("s,si->i", mass, z))
            minimum = np.linalg.eigvalsh(eta*cov-actual)[0]
            if minimum < -1.e-10 or bias > 1.e-10:
                raise ArithmeticError("Correct-model test failed")
            yield dict(n=n, replicate=rep, eta=eta, bias=bias, minimum=minimum,
                       fraction=np.trace(actual)/np.trace(cov))


def count_switch(n, p, eta, factors):
    """Tabulate one omitted response by number of other successes."""
    xi, gamma, t = rule.parameters(n, eta)
    k = n-1
    j = np.arange(n)
    energy = j*(1.-p)**2+(k-j)*p*p
    guard = rule.guard(np.abs(j-k*p), energy, xi)
    value = np.array([rule.integral(factors, [m, k-m], t) for m in range(n)])
    response = np.minimum(1., gamma*math.exp(t)*value)
    return response, guard


def sparse():
    """Bernoulli count estimates by exact summation over the binomial support."""
    for n, eta in product((32, 128, 512, 4096), (.01, .25)):
        expected = [v for v in (0, 1, 4, 8, 16, 64, 128, 512, 2048) if v <= n]
        for supplied in expected:
            p = supplied/n
            if not 0. < p < 1.:
                continue
            up, ramp = count_switch(n, p, eta, [1./p, 0.])
            down, _ = count_switch(n, p, eta, [0., 1./(1.-p)])
            odds, _ = count_switch(n, p, eta, [16./(1.+15.*p), 1./(1.+15.*p)])
            low, _ = count_switch(n, p, eta, [1./(16.-15.*p), 16./(16.-15.*p)])
            for name, evidence in (("up", up), ("down", down), ("odds", odds),
                                    ("two", .5*(odds+low)), ("guard", 0.*up)):
                weight = np.maximum(evidence, ramp)
                var = binary_ratio(n-1, p, weight)
                if var > eta+1.e-9:
                    raise ArithmeticError("Variance exceeds the budget")
                s = np.arange(n+1)
                # If there are s successes, each sees s-1 other successes.
                step = s*(1.-p)*weight[np.maximum(s-1, 0)]-(n-s)*p*weight[np.minimum(s, n-1)]
                z = supplied+step
                energy = s*(1.-p)**2+(n-s)*p*p
                xi, _, t = rule.parameters(n, eta)
                bound = rule.movement(energy, xi, t)
                if np.any(np.abs(z-s) > bound+1.e-8):
                    raise ArithmeticError("Count bound failed")
                for truth in expected:
                    mass = binom.pmf(s, n, truth/n)
                    def average(values):
                        return np.einsum("i,i->", mass, values)
                    bias = average(z-truth)
                    if supplied == truth and abs(bias) > 1.e-8:
                        raise ArithmeticError("Null bias")
                    yield dict(n=n, eta=eta, method=name, truth=truth, supplied=supplied,
                               model=(supplied-truth)**2, measured=truth*(1.-truth/n),
                               bias=bias, mse=average((z-truth)**2), price=var,
                               active=average((weight[np.maximum(s-1, 0)] > evidence[np.maximum(s-1, 0)])
                                            & (s > 0) |
                                            (weight[np.minimum(s, n-1)] > evidence[np.minimum(s, n-1)])
                                            & (s < n)))


def cancellation(log10n, m=24):
    """Evaluate the two-sign counterexample without storing n groups.

    The variable z = sqrt(n)*(u/2 - d) has a Gaussian envelope. Integrate
    up to 48 standard units on either side of the mode, in unit panels. At
    powers through 256 the omitted tails are below the precision needed in
    these comparisons. Use high precision for the difference of the weights.
    """
    if log10n not in range(4, 257):
        raise ValueError("Supported decimal exponents from 4 to 256")
    with mp.workdps(log10n+45):
        n = 10**log10n
        ell = mp.sqrt(mp.log(n))
        gamma = mp.exp(-ell)*ell/(1.+ell)
        d0 = mp.sqrt(2.*mp.log(mp.sqrt(n)/(4.*gamma*mp.sqrt(2.*mp.pi)))/n)
        pos = int(mp.nint(n*(1.+d0)/2.))
        neg = n-pos
        d = mp.mpf(pos-neg)/n
        root = mp.sqrt(n)
        k = n-1
        # Invert F_k by arbitrary-precision bisection on the log scale.
        low, high = mp.mpf(0), -2.*mp.log(gamma)
        for _ in range(160):
            t = (low+high)/2.
            f = mp.expm1(t*n/k)/(n*mp.expm1(t/k))
            if gamma*f > 1.:
                high = t
            else:
                low = t
        b = mp.exp(t)
        lo, hi = max(-48, -d*root), min(48, (.5-d)*root)
        nodes, _, weights = baseline.gauss(m)
        # Add roots of P_{-i}=B as breakpoints for the softened integrals.
        def logp(z, sign):
            v = d+z/root
            return (pos-(sign > 0))*mp.log1p(v)+(neg-(sign < 0))*mp.log1p(-v)

        def segment_points(sign):
            middle = ((pos-neg-sign)/mp.mpf(n-1)-d)*root
            points = [lo]+list(range(math.floor(lo)+1, math.ceil(hi)))+[hi]
            if logp(middle, sign) > t:
                for end in (lo, hi):
                    if logp(end, sign) < t:
                        left, right = middle, end
                        for _ in range(80):
                            mid = (left+right)/2.
                            if logp(mid, sign) > t:
                                left = mid
                            else:
                                right = mid
                        points.append((left+right)/2.)
            return sorted(set(points))

        # Use a common node set for the two signs so subtraction preserves
        # precision even when the signed difference is tiny.
        points = sorted(set(segment_points(1)+segment_points(-1)))
        ordinary = [mp.mpf(0), mp.mpf(0)]
        stable = [mp.mpf(0), mp.mpf(0)]
        for a, c in zip(points, points[1:]):
            for x, mass in zip(nodes, weights):
                z = a+(c-a)*mp.mpf(float(x))
                du = 2.*mp.mpf(float(mass))*(c-a)/root
                for j, sign in enumerate((1, -1)):
                    y = logp(z, sign)
                    ordinary[j] += du*mp.exp(y)
                    stable[j] += du*(mp.exp(y) if y <= t else b*(1.+y-t))

        def ratio(w):
            plus, minus = [min(1., gamma*x) for x in w]
            mean = (plus-minus)*(1.-d)/2.
            return float(mean*mean*n/(2.*ell))
        return dict(log10n=log10n, nodes=m, ell=float(ell), d=float(d),
                    raw=ratio(ordinary), softened=ratio(stable),
                    raw_plus=float(gamma*ordinary[0]), soft_plus=float(gamma*stable[0]))


def run(dest):
    dest.mkdir(exist_ok=True, parents=True)
    for name, rows in (("dropout", dropout()), ("stability", stability()), ("vector", vectors()),
                       ("sparse", sparse()), ("opposing", (cancellation(k, m)
                         for k, m in product((4, 8, 16, 32, 64, 128, 256), (12, 24))))):
        frame = pd.DataFrame(list(rows))
        frame.to_csv(dest/(name+".csv"), index=False, float_format="%.16g")
        print(name, len(frame), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/fast_checks"))
    run(parser.parse_args().dest)
