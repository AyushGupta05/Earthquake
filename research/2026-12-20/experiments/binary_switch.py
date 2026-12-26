"""P195. Minimum variance on the fair-sign cube and numeric threshold bounds."""
from __future__ import annotations

import argparse
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


def binomial(n):
    """Return the unnormalized masses of counts 0, ..., n."""
    c = [1]
    for j in range(n):
        c.append(c[-1]*(n-j)//(j+1))
    return c


def count_solution(n, forced):
    """Exact block means V and weights by count among the other signs."""
    cuts = sorted(set(forced))
    if n < 1 or any(not isinstance(j, int) or j < 0 or j >= n for j in cuts):
        raise ValueError("Invalid dimension or edge count")
    counts = binomial(n)
    start, v = 0, []
    for last in cuts+[n]:
        s = sum((2*j-n)*counts[j] for j in range(start, last+1))
        v.extend([F(s, sum(counts[start:last+1]))]*(last+1-start))
        start = last+1
    weights = []
    s = 0
    for j in range(n):
        s -= v[j]*counts[j]
        weights.append(s/((n-j)*counts[j]))
    assert all(0 <= w <= 1 for w in weights) and all(weights[j] == 1 for j in cuts)
    assert [j*a-(n-j)*b for j, (a, b) in
            enumerate(zip([0]+weights, weights+[0]))] == v
    return sum(c*x*x for c, x in zip(counts, v))/(n*2**n), v, weights


def thresholds(n, budget=F(1, 4)):
    """Best sufficient level from (4) and necessary levels from single cuts.

    Work in integers until the final ratios. The necessary mixture level
    uses the uniform prior on the layer immediately above the specified cut.
    """
    if n < 2 or not 0 < budget < 1:
        raise ValueError("Choose at least two signs and a nontrivial budget")
    budget = F(budget)
    counts = binomial(n)
    top = first = second = 0
    power = 2**n
    possible, forced = [], []
    for j in range(n, n//2, -1):
        a = 2*j-n
        remainder = F(second-a*first, n*power)
        if remainder < budget:
            possible.append((a/(budget-remainder), a))
        c = counts[j]
        second += 2*c*a*a
        first += 2*c*a
        top += c
        # For the cut at j-1, Q=top/2**n, p_t=2*j*c/(n*2**n).
        pt = F(2*j*c, n*power)
        ratio = F((j*c)**2, n*top*(power-top))
        if ratio > budget:
            forced.append((F(j, n)/pt, 1/pt, j-1, pt, ratio))
    level, a = min(possible)
    if not forced:
        return dict(n=n, sufficient=float(level), upper_a=a,
                    mixture_obstruction=None, arbitrary_obstruction=None)
    mix, _, cut, p, var = max(forced)
    plain = max(row[1] for row in forced)
    if not mix <= plain < level:
        raise ArithmeticError("Incompatible lower and upper levels")
    return dict(n=n, sufficient=float(level), upper_a=a,
                mixture_obstruction=float(mix), arbitrary_obstruction=float(plain),
                cut=cut, frequency=float(p), ratio=float(var))


def edges(n):
    """Each column is the divergence due to a unit edge current."""
    if not 1 <= n <= 9:
        raise ValueError("Explicit cube for small checks only")
    x = np.array(list(product((-1, 1), repeat=n)))
    pairs = []
    for j in range(n):
        i = np.flatnonzero(x[:, j] < 0)
        pairs.extend(zip(i, i+2**(n-1-j)))
    u, v = np.array(pairs).T
    a = np.zeros((len(x), len(pairs)))
    a[u, np.arange(len(u))] = -1.
    a[v, np.arange(len(v))] = 1.
    return x, u, v, a


def qp(n, forced):
    """Independent bound-constrained least squares in one variable per free edge."""
    x, u, v, a = edges(n)
    if forced.shape != u.shape or forced.dtype != bool:
        raise ValueError("Expected one boolean per edge")
    w = np.ones(len(u))
    if not forced.all():
        def objective(free):
            w[~forced] = free
            value = np.einsum("ij,j->i", a, w)
            return .5*np.sum(value**2), (value[v]-value[u])[~forced]

        start = np.zeros((~forced).sum())
        result = minimize(objective, start, method="L-BFGS-B", jac=True,
                          bounds=[(0., 1.)]*len(start),
                          options={"ftol":0., "gtol":1.e-11, "maxiter":500, "maxls":80})
        if not result.success or not np.isfinite(result.x).all():
            raise ArithmeticError(result.message)
        w[~forced] = result.x
    z = np.einsum("ij,j->i", a, w)
    grad = z[v]-z[u]
    # Violation of a feasible first-order variation on a free edge.
    error = np.maximum(w*grad, (w-1.)*grad)
    if np.max(error[~forced], initial=0.) > 1.e-7:
        raise ArithmeticError("Missing optimality conditions")
    np.testing.assert_array_less(np.sort(z)[::-1].cumsum()-1.e-6,
                                 np.sort(x.sum(1))[::-1].cumsum())
    cap = forced.reshape(n, -1).mean(1).sum()
    if np.abs(z).mean() > cap+1.e-7:
        raise ArithmeticError("Absolute moment exceeded")
    return np.mean(z*z)/n, z, w


def exact_flux(n, forced):
    """All vertex subsets. Reconstruct optimal totals without least squares."""
    if not 1 <= n <= 4:
        raise ValueError("Enumerate vertex subsets only on tiny cubes")
    x, u, v, a = edges(n)
    # For each D, minimize flux by retaining negative crossings and only
    # forced positive crossings. The upper concave envelope gives sorted
    # totals because every strict threshold set attains this flux.
    profiles = [None]*(len(x)+1)
    for bits in range(2**len(x)):
        ix = (bits >> np.arange(len(x))) & 1
        z = ix[v]-ix[u]
        flux = int(z[forced | (z < 0)].sum())
        j = bits.bit_count()
        if profiles[j] is None or flux > profiles[j]:
            profiles[j] = flux
    hull = []
    for i, y in enumerate(profiles):
        while len(hull) >= 2:
            p, b = hull[-2]
            q, c = hull[-1]
            if (c-b)*(i-q) > (y-c)*(q-p):
                break
            hull.pop()
        hull.append((i, y))
    values = []
    for (i, a), (j, b) in zip(hull, hull[1:]):
        values.extend([F(b-a, j-i)]*(j-i))
    return sum(t*t for t in values)/(n*len(x)), values


def common(n, m, j, gate):
    """Uniform prior on j+1 active positives and an upper set of gate vertices."""
    if not 1 <= m <= n or not 0 <= j < m or not 1 <= gate <= 2**(n-m):
        raise ValueError("Invalid gate")
    x, u, v, _ = edges(n)
    r = (x[:, :m] > 0).sum(1)
    g = (np.arange(len(x)) % 2**(n-m)) >= 2**(n-m)-gate
    prior = (r == j+1) & g
    # The deleted density is the sum of masses at the two endpoints.
    cnt = (prior[u].astype(int)+prior[v])*2**(n-1)
    value = F(2**(n-1), int(prior.sum()))
    required = (r[u] == j) & (r[v] == j+1) & g[u]
    if not (cnt[required] == 2**(n-1)).all() or not required.any():
        raise ArithmeticError("Inconsistent projection support")
    pt = F(comb(m-1, j), 2**(m-1))
    gate_mass = F(gate, 2**(n-m))
    if value != F(j+1, m)/(gate_mass*pt):
        raise ArithmeticError("Mixture density mismatch")
    q = F(sum(binomial(m)[j+1:]), 2**m)
    lower = m*m*gate_mass*pt*pt/(4*n*q*(1-gate_mass*q))
    return cnt >= 2**(n-1), value, lower


def verify():
    rng = np.random.default_rng(195)
    for n in (2, 3, 4, 5):
        x, u, _, _ = edges(n)
        r = (x > 0).sum(1)
        for flags in product((False, True), repeat=n):
            cuts = [i for i in range(n) if flags[i]]
            value, z, _ = count_solution(n, cuts)
            mask = np.isin(r[u], cuts)
            num, scores, _ = qp(n, mask)
            np.testing.assert_allclose(scores, np.array(z, float)[r], rtol=0., atol=1.e-7)
            yield dict(n=n, kind="counts", exact=float(value), numeric=num,
                       gap=abs(num-float(value)))
        for _ in range(12):
            mask = rng.random(len(u)) < rng.uniform(.05, .95)
            num, scores, _ = qp(n, mask)
            if n <= 3:
                ratio, vals = exact_flux(n, mask)
                val = float(ratio)
                np.testing.assert_allclose(np.sort(scores)[::-1], np.array(vals, float),
                                           atol=1.e-7, rtol=0.)
            else:
                val = np.nan
            yield dict(n=n, kind="individual", numeric=num, exact=val, gap=abs(num-val))
        for m in range(1, n+1):
            for j in range(m//2, m):
                for gate in sorted(set((1, 2**(n-m)))):
                    mask, cutoff, lower = common(n, m, j, gate)
                    num = qp(n, mask)[0]
                    if num < float(lower)-1.e-9:
                        raise ArithmeticError("Lower bound exceeded the minimum")
                    yield dict(n=n, kind="mixture", m=m, cut=j, gate=gate,
                               cutoff=float(cutoff), lower=float(lower), numeric=num,
                               slack=num-float(lower))


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    cases = pd.DataFrame(verify())
    bounds = pd.DataFrame(thresholds(2**i) for i in range(1, 15))
    for label, frame in (("checks", cases), ("bounds", bounds)):
        frame.to_csv(dest/(label+".csv"), index=False, float_format="%.17g")
        print(label, len(frame), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/binary_switch"))
    with threadpool_limits(1):
        run(parser.parse_args().dest)
