"""P198. Sharp Jensen gaps and loss identification from sparse averages."""
from __future__ import annotations

import argparse
from fractions import Fraction as Rat
from itertools import combinations, combinations_with_replacement
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits


def binomial_peak(k):
    if not isinstance(k, int) or k < 1:
        raise ValueError("Need a positive integer k")
    j = (k-1)//2
    u = Rat(j+1, k+1)
    return u, 2*comb(k-1, j)*u**(j+1)*(1-u)**(k-j)


def binomial_sum(k, t):
    return sum(abs(Rat(i, k)-t)*comb(k, i)*t**i*(1-t)**(k-i) for i in range(k+1))


def coefficient(h):
    return Rat((-1)**(h-1)*comb(2*h-2, h-1), h*2**(2*h-1))


def fourier(h):
    n = 2*h
    return Rat(sum((-1)**j*comb(n, j)*abs(n-2*j) for j in range(n+1)),
               n*2**n)


def hypergeom(m, j, k):
    """Mean absolute deviation of a subset mean with j positive coordinates."""
    weights = (comb(j, i)*comb(m-j, k-i) for i in range(k+1))
    return Rat(sum(w*abs(i*m-j*k) for i, w in enumerate(weights)), k*m*comb(m, k))


def multiset_lp(m, j, k):
    """Use explicit binary rows and all equally weighted k-multisets."""
    items = list(combinations_with_replacement(range(m), k))
    probs = np.array([np.bincount(v, minlength=m)/k for v in items])
    rows = np.array([np.bincount(v, minlength=m) for v in combinations(range(m), j)])
    loss = np.abs(np.einsum("ij,kj->ik", rows, probs)-j/m).mean(0)
    ans = linprog(loss, A_eq=probs.T, b_eq=np.ones(m)/m, method="highs-ds")
    if not ans.success:
        raise ArithmeticError(ans.message)
    return ans.fun


def loss_row(m, k):
    """Sparse absolute risk conditional on a row's total count of plus signs."""
    return np.array([sum(comb(j, i)*comb(m-j, k-i)*abs(2*i-k)
                         for i in range(k+1))/(k*comb(m, k)) for j in range(m+1)])


def identification(m, k):
    """Contrast two distributions matching sparse losses with uniform approximation."""
    if not 1 <= k <= m:
        raise ValueError("Need 1 <= k <= m")
    count = m+1
    grid = np.arange(count)*2./m-1.
    y = np.abs(grid)
    sparse = np.array([loss_row(m, j) for j in range(1, k+1)])
    # Each law sums to one, and its expected equal-subset risks match
    # the other law. Row j integrates over all configurations of j plus signs.
    rows = np.vstack([np.r_[np.ones(count), np.zeros(count)],
                      np.r_[np.zeros(count), np.ones(count)], np.hstack([sparse, -sparse])])
    options = dict(primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9)
    dual = linprog(np.r_[-y, y], A_eq=rows, b_eq=np.r_[1., 1., np.zeros(k)],
                   method="highs-ds", options=options)
    # Fit ALL polynomial degrees up to k in a stable basis.
    terms = np.polynomial.chebyshev.chebvander(grid, k)
    space = np.vstack([terms, -terms])
    fit = linprog(np.r_[np.zeros(k+1), 1.], np.column_stack([space, -np.ones(2*count)]),
                  np.r_[y, -y], bounds=(None, None), method="highs-ds", options=options)
    if not dual.success or not fit.success:
        raise ArithmeticError((m, k, dual.message, fit.message))
    gap = abs(2.*fit.fun+dual.fun)
    error = np.abs(np.einsum("ij,j->i", rows, dual.x)-np.r_[1., 1., np.zeros(k)]).max()
    if max(gap, error) > 1.e-7:
        raise ArithmeticError("Inconsistent identification values")
    return dict(m=m, k=k, width=-dual.fun, polynomial=2.*fit.fun,
                gap=gap, matching=error)


def constants():
    for k in list(range(1, 21))+[25, 32, 64, 128]:
        u, expected = binomial_peak(k)
        value = binomial_sum(k, u)
        if value != expected or fourier(k) != coefficient(k):
            raise ArithmeticError("Exact binomial calculation failed")
        if k <= 32:
            peak = max(binomial_sum(k, Rat(i+1, k+1)) for i in range(k))
            if value != peak:
                raise ArithmeticError("Central interval is not optimal")
        yield dict(k=k, u=str(u), exact=str(expected), value=float(value),
                   fourier_order=2*k, fourier=str(fourier(k)))


def finite():
    for m in list(range(2, 13))+[16, 32, 64, 128]:
        for k in range(1, min(m, 16)+1):
            val, j = max((hypergeom(m, j, k), j) for j in range(m+1))
            num = np.nan
            if m <= 7:
                num = multiset_lp(m, j, k)
                if abs(float(val)-num) > 1.e-9:
                    raise ArithmeticError("Finite calculation failed")
            if val > binomial_peak(k)[1]:
                raise ArithmeticError("Finite value exceeds binomial bound")
            yield dict(m=m, k=k, count=j, exact=str(val), value=float(val), lp=num)


def widths():
    for m in list(range(2, 13))+[16, 32, 64]:
        prev = None
        for k in range(1, min(m, 12)+1):
            out = identification(m, k)
            v = out["width"]
            if (prev is not None and (v > prev+1.e-7 or (k%2 and abs(v-prev) > 1.e-7))):
                raise ArithmeticError("Bad width ordering")
            if k == m and v > 1.e-7:
                raise ArithmeticError("Known risk has positive width")
            if k == 2 and m%4 == 0 and abs(v-.25) > 1.e-7:
                raise ArithmeticError("Pair example failed")
            prev = v
            yield out


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for key, source in (("binomial", constants), ("finite", finite), ("widths", widths)):
        data = pd.DataFrame(list(source()))
        data.to_csv(folder/(key+".csv"), index=False, float_format="%.16g")
        print(key, len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("results/cycle_checks"))
    with threadpool_limits(1):
        run(parser.parse_args().dest)
