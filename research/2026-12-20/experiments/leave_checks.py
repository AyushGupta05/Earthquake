"""Exact polynomial certificates and discrete checks for P175 to P177."""
import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, poisson

from experiments.leave_out import coefficients, evidence, log_products, price, RIDGE
from experiments.predictable import norms


def certificate():
    """Prove the final scalar inequality by signs of integer coefficients."""
    import sympy as sp
    t, r = sp.symbols("t r")
    c = sp.Rational(17, 8)
    b = c+r

    def g(z):
        return (2*z-1)/(8*z**2*(z-1)**2)

    top = 2*r/b+4*r**2/(b*(b-1)*(b-2))+r**2*g(b)
    cut = sp.Rational(9, 5)
    for name, value, bound, degree in [
            ("small", cut/(1+t), 3/c**5, 8),
            ("large", cut+t, g(b)-2*g(b-1)+g(b-2), 6)]:
        gap = 2-top-r**3*bound
        numerator, denominator = sp.fraction(sp.cancel(gap.subs(r, value)))
        if sp.degree(numerator, t) != degree:
            raise ArithmeticError("Unexpected certificate degree")
        for piece, expr in [("numerator", numerator), ("denominator", denominator)]:
            for j, a in enumerate(reversed(sp.Poly(expr, t).all_coeffs())):
                if not a.is_Integer or a <= 0:
                    raise ArithmeticError("Did not obtain a positive integer")
                yield dict(region=name, piece=piece, power=j, coefficient=int(a))


def poisson_price(mu, c):
    """The rare-event limit. Truncate 16 standard deviations plus 200 above mu."""
    k = np.arange(math.ceil(mu+16*math.sqrt(mu)+200)+1, dtype=float)
    p = poisson.pmf(k, mu)
    np.testing.assert_allclose(p.sum(), 1., rtol=2.e-9, atol=0.)
    f = np.abs(k-mu)/np.sqrt(k+c)
    a, d = np.sum(p*f**2), mu*np.sum(p[:-1]*np.diff(f)**2)
    return a, d


def binary_price(n, mu, c):
    """Actual moment and conditional variance sum on n centered Bernoulli inputs."""
    p = mu/n
    k = np.arange(n+1, dtype=float)
    f = np.abs(k-mu)/np.sqrt(c+k*(1.-2.*p)+n*p*p)
    a = np.sum(binom.pmf(k, n, p)*f**2)
    d = n*p*(1.-p)*np.sum(binom.pmf(k[:-1], n-1, p)*np.diff(f)**2)
    # Direct variance of the leave-out estimator on n+1 inputs.
    count = np.arange(n+2)
    total = count*(1.-p)*np.r_[0., f]-(n+1-count)*p*np.r_[f, 0.]
    risk = np.sum(binom.pmf(count, n+1, p)*total**2)/((n+1)*p*(1.-p))
    np.testing.assert_allclose(risk, a+d, atol=1.e-9)
    return a, d, risk


def rare():
    for n, grid in [(None, (2, 8, 32, 128, 512, 2048, 8192, 32768)),
                    (20000, (2, 8, 32, 128, 512))]:
        for mu in grid:
            for c in (.5, 1.5, 2., 2.1, RIDGE, 3.):
                if n:
                    a, d, risk = binary_price(n, mu, c)
                else:
                    a, d = poisson_price(mu, c)
                    risk = np.nan
                yield dict(n=n or "Poisson", mu=mu, c=c, second=a, sensitivity=d,
                           energy=a+d, risk_ratio=risk, scaled_first=(a-1.)*mu,
                           scaled_change=(d-1.)*mu, scaled_total=(a+d-2.)*mu)


def product_limit():
    """Attain the constant with independent two-valued test factors.

    At alpha=1/2 the raw power has no finite uniform constant. At all
    smaller powers choose p so that each tilt is of size 2*alpha/(n-1).
    """
    for alpha in (.125, .25, .375, .45, .5):
        k = 1./(1.-2.*alpha) if alpha < .5 else np.inf
        for n in (2, 4, 16, 64, 256, 4096):
            p = math.exp(-2.*alpha*k/(n-1)) if alpha < .5 else .5
            b = p**(1.-2.*alpha)
            a = b**(n-1)
            change = a*(n-1)*(1.-p)
            yield dict(n=n, power=alpha, p=p, second=a, sensitivity=change,
                       energy=a+change, predicted=price(alpha) if alpha < .5 else np.inf)


def enumerate_laws(x, prob, c=RIDGE):
    """Check exact finite expectations with nonidentical vector inputs."""
    n, m, d = x.shape
    rows = np.array(list(itertools.product(range(m), repeat=n)))
    w = np.prod(prob[np.arange(n), rows], axis=1)
    obs = x[np.arange(n), rows]
    np.testing.assert_allclose(np.einsum("ij,ijk->ik", prob, x), 0., atol=1.e-13)
    if not np.all(norms(obs) <= 1.+1.e-12):
        raise ValueError("Rescale the example")
    gap = obs.sum(1)
    r = np.einsum("ijk,ijk->i", obs, obs)
    f = gap/np.sqrt(c+r)[:, None]
    a = np.sum(w*norms(f)**2)
    d2 = proxy = 0.
    for i in range(n):
        order = np.moveaxis(np.arange(len(w)).reshape((m,)*n), i, -1).reshape(-1, m)
        mean = np.einsum("j,ijk->ik", prob[i], f[order])
        d2 += np.sum(w[order]*norms(f[order]-mean[:, None])**2)
        deleted = (gap-obs[:, i])/np.sqrt(c+r-norms(obs[:, i])**2)[:, None]
        proxy += np.sum(w*norms(f-deleted)**2)
    return a, d2, proxy


def examples():
    rng = np.random.default_rng(177)
    for n, states, dim in [(2, 2, 1), (5, 3, 7), (4, 4, 2), (7, 3, 3)]:
        for i in range(8):
            prob = rng.dirichlet(np.full(states, .5), size=n)
            x = rng.uniform(-1., 1., size=(n, states, dim))
            x -= np.einsum("ij,ijk->ik", prob, x)[:, None, :]
            x /= norms(x).max(1)[:, None, None]
            x *= rng.uniform(.1, 1., size=(n, 1, 1))
            for c in (1., 2., RIDGE, 4.):
                a, d, proxy = enumerate_laws(x, prob, c)
                if ((c >= 2. and a > 1.+1.e-12) or d > proxy+1.e-12
                        or (c >= RIDGE and a+proxy > 2.+1.e-12)):
                    raise ArithmeticError("Finite-system moment check failed")
                yield dict(n=n, atoms=states, dimensions=dim, case=i, c=c, second=a,
                           sensitivity=d, proxy=proxy, energy=a+d)


def exact_shares():
    n = 5
    p = np.array([.04, .3, .4, .87, .1])
    points = np.array([[.5, 0.], [.3, -.6], [0., .4], [-.3, -.1], [.5, -.3]])
    points = np.c_[points, points.sum(1)]
    model = p[:, None]*points
    var = np.sum(p*(1.-p)*norms(points)**2)
    values = []
    for bits in itertools.product([0, 1], repeat=n):
        hit = np.array(bits)
        y = hit[:, None]*points
        # Both factors have exact mean one at the specified p.
        tests = np.stack([hit/p, (1.-hit)/(1.-p)], axis=1)
        logs = log_products(tests)
        w = coefficients(y, model, norms(points), [var, var], logs)
        w["observed"] = np.ones(n)
        w["include_product"] = np.full(n, evidence(
            log_products(np.vstack([tests, np.ones(2)]))[-1:])[0])
        d = {name:np.einsum("i,ij->j", a, y-model) for name, a in w.items()}
        values.append((hit, d))
    for shift in (0., .5):
        actual = p+shift*(1.-p)
        mass = np.array([np.prod(np.where(hit, actual, 1.-actual)) for hit, _ in values])
        np.testing.assert_allclose(mass.sum(), 1.)
        theta = np.einsum("i,ij->j", actual-p, points)
        raw = np.einsum("i,ij,ik->jk", actual*(1.-actual), points, points)
        for name in values[0][1]:
            error = np.array([d[name] for _, d in values])-theta
            risk = np.einsum("i,ij,ik->jk", mass, error, error)
            bias = norms(np.einsum("i,ij->j", mass, error))
            eta = dict(small=.0625, big=1., guard=1./(1.+np.sum(p*norms(points)**2/
                       norms(points).max()**2)), observed=1.).get(name, .25)
            slack = np.linalg.eigvalsh(eta*raw-risk).min()
            covered = name not in ("include_product", "current", "unadjusted",
                                   "unregularized", "two", "middle")
            if shift == 0. and covered and (slack < -1.e-11 or bias > 1.e-11):
                raise ArithmeticError("Null guarantee failed")
            yield dict(shift=shift, method=name, bias=bias, risk=np.trace(risk),
                       budget=eta, slack=slack, covered=covered and shift == 0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/leave_checks"))
    dest = parser.parse_args().dest
    dest.mkdir(parents=True, exist_ok=True)
    for label, rows in (("polynomials", certificate()), ("rare", rare()),
                        ("examples", examples()), ("product", product_limit()),
                        ("exact", exact_shares())):
        table = pd.DataFrame(rows)
        table.to_csv(dest/(label+".csv"), index=False, float_format="%.15g")
        print(label, len(table))
