"""P181. Exact polynomial certificates and finite tests of the power bounds."""
import argparse
from functools import lru_cache
from itertools import product
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, poisson


def ridges(a, u):
    """Minimum for the second moment, then for second moment plus sensitivity."""
    if not (math.isfinite(a) and a >= .5 and math.isfinite(u) and u >= max(0., 1.-a)):
        raise ValueError("Use a >= 1/2 and u >= max(0, 1-a)")
    c = 3.*a + .5 + (1. - .5/a)*u
    return c, c+a/4.


def transform(poly, axis, left, right):
    """Clear denominators after x -> (left + right*x)/(1+x), or x -> left+x."""
    import sympy as sp
    degree = poly.degree(poly.gens[axis])

    @lru_cache(None)
    def replace(i):
        r = poly.gens[axis]
        value = ((left+r)**i if right is None else
                 (left+right*r)**i*(1+r)**(degree-i))
        return sp.Poly(value, r).terms()

    out = {}
    for powers, coefficient in poly.terms():
        for (power,), factor in replace(powers[axis]):
            key = list(powers)
            key[axis] = power
            loc = tuple(key)
            out[loc] = out.get(loc, 0) + coefficient*factor
    return sp.Poly.from_dict(out, *poly.gens)


def certificate():
    """Expand the rational upper chords on four domains covering 1/2 <= a <= 2."""
    import sympy as sp
    r, t, b = sp.symbols("R t B")
    split = sp.Rational(9, 5)

    @lru_cache(None)
    def integral(n, k):
        # Integral on the unit cube, k > n. All factors B-i are positive.
        value = sum((-1)**(n-i)*math.comb(n, i)*(b-i)**(n-k)
                    for i in range(n+1)) / math.prod(range(k-n, k))
        return sp.factor(value)

    regions = ((1, True, 11, 14), (1, False, 9, 12), (2, False, 12, 15), (3, False, 15, 18))
    for j, small, degree_r, degree_t in regions:
        a = (j+t)/2
        c = (13*(j+t)+4)/8

        def chord(n, k):
            if small and n == 3:
                return (1-t)*b**j/c**(j+k) + t*b**(j+1)/c**(j+k+1)
            return ((1-t)*b**j*integral(n, j+k)
                    + t*b**(j+1)*integral(n, j+k+1))

        bound = (r**2*(4*a*(2*a+1)*chord(2, 2) + a**2*chord(1, 2))
                 + r**3*a**2*(2*a+2)*(2*a+3)*chord(3, 4))
        top, bottom = sp.fraction(sp.together(9*a**2+4*a-bound))
        low, high = (0, split) if small else (split if j == 1 else 0, None)
        # Every denominator is strictly positive on this region. Verify
        # separately, without inferring the sign from the numerator.
        for name, expr in (("top", top), ("bottom", bottom)):
            polynomial = sp.Poly(expr.subs(b, r+c), r, t)
            if name == "top" and polynomial.degree_list() != (degree_r, degree_t):
                raise ArithmeticError("Unexpected degree of certificate")
            shifted = transform(transform(polynomial, 0, low, high), 1, 0, 1)
            nr, nt = polynomial.degree_list()
            if len(shifted.terms()) != (nr+1)*(nt+1):
                raise ArithmeticError("Incomplete coefficient block")
            for (i, k), value in shifted.terms():
                if not value.is_Rational or value <= 0:
                    raise ArithmeticError("Nonpositive certificate coefficient")
                yield dict(j=j, small=small, part=name, r_power=i, t_power=k,
                           numerator=int(value.p), denominator=int(value.q))


def discrete(x, prob, a, c):
    """Evaluate second moments, both sensitivities and a deletion bound literally."""
    n, atoms, _ = x.shape
    state = np.array(list(product(range(atoms), repeat=n)))
    ii = np.arange(n)
    obs = x[ii, state]
    w = np.prod(prob[ii, state], axis=1)
    d = obs.sum(1)
    q = np.einsum("ijd,ijd->ij", obs, obs)
    r = q.sum(1)
    f = d/(c+r[:, None])**a
    g = np.linalg.norm(f, axis=1)
    moment = np.sum(w*g*g)
    vector = scalar = deletion = 0.
    for i in range(n):
        index = np.moveaxis(np.arange(len(w)).reshape((atoms,)*n), i, -1).reshape(-1, atoms)
        mu = np.einsum("j,ijk->ik", prob[i], f[index])
        vector += np.sum(w[index]*np.sum((f[index]-mu[:, None, :])**2, axis=2))
        center = np.einsum("j,ij->i", prob[i], g[index])
        scalar += np.sum(w[index]*(g[index]-center[:, None])**2)
        absent = (d-obs[:, i])/(c+(r-q[:, i])[:, None])**a
        deletion += np.sum(w*np.sum((f-absent)**2, axis=1))
    return moment, scalar, vector, deletion


def finite_systems():
    rng = np.random.default_rng(181)
    for n, states, dim in ((2, 2, 1), (4, 3, 2), (5, 3, 7), (6, 3, 3)):
        for case in range(4):
            prob = rng.dirichlet(np.full(states, .3), size=n)
            x = rng.normal(size=(n, states, dim))
            x -= np.einsum("ij,ijk->ik", prob, x)[:, None, :]
            x /= np.linalg.norm(x, axis=2).max(1)[:, None, None]
            x *= rng.uniform(.1, 1., size=(n, 1, 1))
            v = np.einsum("ij,ijk,ijk->", prob, x, x)
            for a in (.5, .51, .75, 1., 1.25, 1.5, 2., 2.125, 3., 5., 10.):
                for u in (max(0., 1.-a), 1., 2., 10.*a*a):
                    c0, c1 = ridges(a, u)
                    scale = (u+v)**(2.*a-1.)
                    m = scale*discrete(x, prob, a, c0)[0]
                    b, h, g, d = scale*np.array(discrete(x, prob, a, c1))
                    if not (m <= 1.+1.e-11 and b+d <= 2.+1.e-11
                            and h <= g+1.e-11 and g <= d+1.e-11):
                        raise ArithmeticError("Independent finite law violated a bound")
                    yield dict(n=n, states=states, dim=dim, case=case, a=a, u=u,
                               c0=c0, c1=c1, v=v, second=m, scalar=b+h, vector=b+g,
                               deletion=b+d)


def bernoulli(n, mu, a, u, c):
    """The binomial calculation uses all counts and a separate variance calculation.

    For the Poisson limit truncate the infinite support, check omitted mass,
    and evaluate asymptotic first-order corrections separately.
    """
    if int(mu) != mu or mu <= 0 or (n is not None and mu >= n):
        raise ValueError("Use an integer mean strictly between zero and n")
    if n is None:
        k = np.arange(math.ceil(mu+16.*math.sqrt(mu)+200)+1, dtype=float)
        p = 0.
        mass = poisson.pmf(k, mu)
        shorter = mass[:-1]
    else:
        k = np.arange(n+1, dtype=float)
        p = mu/n
        mass = binom.pmf(k, n, p)
        shorter = binom.pmf(k[:-1], n-1, p)
    v = mu*(1.-p)
    scale = (u+v)**(a-.5)
    f = scale*np.abs(k-mu)/(c+k*(1.-2.*p)+mu*p)**a
    if not np.allclose([mass.sum(), shorter.sum()], 1., atol=2.e-9, rtol=0.):
        raise ArithmeticError("Count probability mass check failed")
    second = np.sum(mass*f**2)
    sensitivity = v*np.sum(shorter*np.diff(f)**2)
    ratio = np.nan
    if n is not None:
        # Actual estimator variance on n+1 inputs with no clipping.
        j = np.arange(n+2)
        total = j*(1.-p)*np.r_[0., f]-(n+1-j)*p*np.r_[f, 0.]
        ratio = np.sum(binom.pmf(j, n+1, p)*total**2)/((n+1)*p*(1.-p))
        np.testing.assert_allclose(ratio, second+sensitivity, atol=5.e-10, rtol=2.e-9)
    return second, sensitivity, ratio


def rare():
    for a, u in ((.5, 1.), (.75, 1.), (1., 1.), (1., 2.), (1.25, .5), (1.5, 0.),
                 (2., 2.), (3., 4.), (5., 1.), (10., 2.)):
        c0, c1 = ridges(a, u)
        for n, grid in ((None, (16, 64, 256, 1024, 8192, 32768)),
                        (20000, (8, 32, 128)), (250000, (128,))):
            for mu in grid:
                for c in (c0-.125, c0, c1, c1+.5):
                    s, d, ratio = bernoulli(n, mu, a, u, c)
                    if not np.isfinite([s, d]).all() or ((c >= c0 and s > 1.+1.e-8)
                                                         or (c >= c1 and s+d > 2.+1.e-8)):
                        raise ArithmeticError("Failed the rare count bound")
                    yield dict(n=n or "Poisson", mu=mu, a=a, u=u, c=c, c0=c0, c1=c1,
                               second=s, sensitivity=d, energy=s+d, direct=ratio,
                               scaled_second=mu*(s-1.), predicted_second=2.*a*(c0-c),
                               scaled_energy=mu*(s+d-2.), predicted_energy=4.*a*(c1-c))


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, fn in (("certificate", certificate), ("finite", finite_systems),
                     ("rare", rare)):
        rows = pd.DataFrame(list(fn()))
        rows.to_csv(dest / (name+".csv"), index=False, float_format="%.16g")
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/power_checks"))
    run(parser.parse_args().dest)
