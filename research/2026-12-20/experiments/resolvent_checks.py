"""P186-187. Exact binary optimizer, independent covariance and integration checks."""
from fractions import Fraction as R
from pathlib import Path
from itertools import product
from math import comb
import argparse
import math

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from experiments import resolvent as r
from experiments import evidence_switch as previous
from experiments.switch_checks import binary_ratio


def binomial(k, p):
    return [comb(k, s)*p**s*(1-p)**(k-s) for s in range(k+1)]


def exact(k, p):
    """Minimize the actual variance ratio on the k+1-bit law in rational arithmetic."""
    n = k+1
    mass = binomial(n, p)
    # The estimator at s successes uses the weights at s-1 and s.
    a = [(1-p)*s for s in range(n+1)]
    b = [-p*(n-s) for s in range(n+1)]
    diagonal = [mass[s]*b[s]**2+mass[s+1]*a[s+1]**2 for s in range(k+1)]
    upper = [mass[s+1]*a[s+1]*b[s+1] for s in range(k)]
    # The last response is fixed at 1. Eliminate the rest tridiagonally.
    for i, value in enumerate(upper):
        if diagonal[i] <= 0:
            raise ArithmeticError("Nonpositive pivot")
        diagonal[i+1] -= value**2/diagonal[i]
    w = [R(1)]*(k+1)
    for i in reversed(range(k)):
        w[i] = -upper[i]*w[i+1]/diagonal[i]
    energy = diagonal[-1]/(n*p*(1-p))

    # Independent subset average and closed form.
    uniform = [sum(R(comb(s, j), comb(k, j))/p**j for j in range(s+1))/n
               for s in range(k+1)]
    price = n*(1-p)*p**k/(1-p**n)
    if energy != price or w != [price*x for x in uniform] or not all(0 <= x <= 1 for x in w):
        raise ArithmeticError("Optimizer and response disagree")
    second = sum(m*x*x for m, x in zip(binomial(k, p), w))
    sensitivity = k*p*(1-p)*sum(
        m*(y-x)**2 for m, x, y in zip(binomial(k-1, p), w, w[1:]))
    if second+sensitivity != price:
        raise ArithmeticError("Dirichlet cost differs from estimator variance")
    q, d = p**k, k*(1-p)
    floor = q*d/(1-q+q*d)
    product_price = q*(1+d*(1-floor))
    if (price == product_price) != (k == 1) or price > product_price:
        raise ArithmeticError("Product-only comparison failed")
    return dict(k=k, p=float(p), price=float(price), second=float(second),
                sensitivity=float(sensitivity), product_price=float(product_price),
                zero=float(w[0]), one=float(w[1]), penultimate=float(w[-2]),
                equal=(price == product_price))


def optimizers():
    for k, p in product((1, 2, 3, 4, 6, 8, 16, 31, 63),
                        (R(1, 3), R(1, 2), R(2, 3), R(7, 8), R(99, 100))):
        yield exact(k, p)


def threshold():
    for k, eta in product((1, 2, 4, 8, 31, 127, 1023, 4095),
                          (.99, .9, .75, .5, .25, .1, .01, 1.e-5)):
        t = r.level(k, eta)
        p = math.exp(-t/k)
        grid = r.grid(k)
        u, v, a = r.gauss(grid.count)
        s = np.arange(k+1)[:, None]
        z = s*np.log(v+u/p)+(k-s)*np.log(v)+np.log(a)
        integrals = np.exp(logsumexp(z, axis=1))
        # Use the unadjusted budget to test the exact-optimizer formula.
        w = np.minimum(1., eta*integrals)
        variance = binary_ratio(k, p, w)
        np.testing.assert_allclose(variance, eta, rtol=2.e-9)
        np.testing.assert_allclose(eta*integrals[-1], 1., atol=1.e-10, rtol=0.)
        yield dict(k=k, eta=eta, threshold=math.exp(t),
                   product_only=math.exp(previous.calibrate(k, eta).threshold),
                   zero_required=math.exp(previous.calibrate(k, eta, True).threshold),
                   variance=variance, top=eta*integrals[-1],
                   adjusted_top=eta*integrals[-1]*grid.adjustment)


def basis_values(k, x, y):
    """All binomial terms by recurrence from the mode, accounting for node rounding."""
    ix = np.arange(k+1)
    j = int(np.clip(math.floor((k+1)*x), 0, k))
    v = np.ones(k+1)
    s = ix[:j][::-1]
    v[:j] = np.cumprod((s+1.)*y/((k-s)*x))[::-1]
    s = ix[j+1:]
    v[j+1:] = np.cumprod((k-s+1.)*x/(s*y))
    # x and y are two separately rounded real numbers and may not sum to 1 exactly.
    exact_total = math.exp(k*math.log1p(math.fsum((float(x), float(y), -1.))))
    return (exact_total/v.sum())*v


def basis():
    for k in (1, 2, 4, 8, 31, 64, 127, 175, 245, 511, 797, 1023, 2047, 4095,
              4712, 6143, 8191, 16383):
        grid = r.grid(k)
        u, v, a = r.gauss(grid.count)
        avg = np.zeros(k+1)
        for x, y, w in zip(u, v, a):
            avg += w*basis_values(k, x, y)
        error = np.abs((k+1)*avg-1.)
        if error.max() > 2.e-10:
            raise ArithmeticError("Inaccurate quadrature in finite precision")
        yield dict(k=k, nodes=grid.count, exact=k//2+1, price_factor=grid.adjustment,
                   analytic=grid.error, maximum=error.max(), index=np.argmax(error),
                   median=np.median(error), mass=sum(a))


def vectors():
    rng = np.random.default_rng(186)
    for n in (2, 3, 4, 5, 6, 7, 8):
        bits = np.array(list(product((0, 1), repeat=n)))
        for case in range(6):
            p = rng.uniform(.03, .97, n)
            mass = np.prod(np.where(bits, p, 1.-p), axis=1)
            u = np.where(bits, 1./p, 0.)
            v = np.where(bits, 0., 1./(1.-p))
            # Shared rows and highly dependent columns, some with slack in their means.
            f = np.stack([u, v, u, .75*v, np.full_like(v, case % 2)], axis=2)
            if case == 1:
                f = np.zeros_like(f)
            elif case == 2:
                f = np.ones_like(f)
            elif case >= 3:
                f *= rng.uniform(.1, 1., f.shape[1:])[None, :, :]
            tilt = rng.random(f.shape[-1])
            tilt /= tilt.sum()
            components = rng.normal(size=(n, 3))
            components[:, 2] = components[:, 0]-components[:, 1]
            centered = (bits-p)[:, :, None]*components
            direct = centered.sum(1)
            var = np.einsum("n,ni,nj->ij", mass, direct, direct)
            a = np.stack([r.log_integrals(one) for one in f])
            for eta in (.01, .25, 1.):
                w = np.stack([r.weights_from_logs(logs, eta, prior=tilt) for logs in a])
                z = np.einsum("ni,nij->nj", w, centered)
                bias = np.linalg.norm(np.einsum("n,ni->i", mass, z))
                cov = np.einsum("n,ni,nj->ij", mass, z, z)
                minimum = np.linalg.eigvalsh(eta*var-cov)[0]
                if bias > 1.e-11 or minimum < -1.e-10:
                    raise ArithmeticError("Null guarantee failed")
                yield dict(n=n, case=case, eta=eta, bias=bias, minimum=minimum,
                           trace_fraction=np.trace(cov)/np.trace(var))


def parity_values(k, shared):
    s = np.arange(k+1)
    if not shared:
        return 1.+(-1.)**s/(k+1)
    # Conditional average of i^(number of ones) under independent resampling.
    u, v, a = r.gauss(k//2+1)
    c = (1.+1.j)*.5
    r0, r1 = u+c*v, 1.j*u+c*v
    z = np.sum(a*(r1**s[:, None])*(r0**(k-s)[:, None]), axis=1)
    return 1.+z.real-z.imag


def parity():
    for k, shared, eta in product((5, 9, 13, 17, 33, 65, 129, 257), (True, False),
                                  (.1, .25, .5)):
        if shared:
            active = np.isin(np.arange(k+1) % 4, [0, 3])
        else:
            active = np.arange(k+1) % 2 == 0
        w = np.minimum(1., eta*parity_values(k, shared))
        risk = binary_ratio(k, .5, w)
        control = previous.calibrate(k, eta)
        raw = control(np.where(active, math.log(2.), -np.inf))
        if risk > eta+1.e-10:
            raise ArithmeticError("Parity price exceeded")
        if not shared:
            np.testing.assert_allclose(risk, eta**2*(1.+1./(k+1)), rtol=1.e-11)
        yield dict(k=k, shared=shared, eta=eta, risk=risk,
                   raw_ratio=binary_ratio(k, .5, raw), maximum=w.max(), minimum=w.min())


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, source in (("optimizer", optimizers), ("threshold", threshold),
                         ("basis", basis), ("vector", vectors), ("parity", parity)):
        frame = pd.DataFrame(list(source()))
        frame.to_csv(dest/(name+".csv"), index=False, float_format="%.16g")
        print(name, len(frame), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/resolvent_checks"))
    run(parser.parse_args().dest)
