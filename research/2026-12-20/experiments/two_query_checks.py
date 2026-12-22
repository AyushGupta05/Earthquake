"""Enumerate the possible first replies and compute each optimal continuation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.two_queries import right_hard, both_hard, next_query, optimal


def harmonic(a, b):
    return np.divide(a*b, a+b, out=np.zeros_like(a+b), where=(a+b) > 0.)


def one_step(a, b):
    """Directly equalize the one-step gaps. No two-stage formulas."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    z = np.divide(a, a+b, out=np.zeros_like(a), where=(a+b) > 0.)
    lo, hi = np.zeros_like(z), np.ones_like(z)
    for _ in range(49):
        q = .5*(lo+hi)
        u = np.minimum(z, 1.-np.sqrt(1.-q))
        v = np.maximum(z, np.sqrt(q))
        left = b*u*(q-u)/(q*(1.-u))
        right = a*(v-q)*(1.-v)/(v*(1.-q))
        take = left < right
        lo = np.where(take, q, lo)
        hi = np.where(take, hi, q)
    return np.maximum(left, right)


def continuation(x, p, s):
    """Optimize either second location for *all* first responses."""
    y = (1.-x)*p+x*s
    l = np.maximum(0., x-y)
    r = np.maximum(0., 1.-x-y)
    left = np.maximum(one_step(p, l), harmonic(r, s))
    right = np.maximum(harmonic(p, l), one_step(r, s))
    return np.minimum(left, right)


def trial(x, k):
    i, j = np.tril_indices(k+1)
    p = x*((i-j)/k)/(1.-x)
    s = j/k
    v = continuation(x, p, s)
    first = right_hard(x)
    tie = both_hard(x)
    value = max(first.value, tie.value)
    discrepancy = 0.
    for reply in (first, tie):
        q, w = next_query(x, reply.pair())
        independent = float(continuation(x, *reply.pair()))
        reflected, cost = next_query(1.-x, reply.pair()[::-1])
        if not (0. < q < 1. and 0. < reflected < 1.):
            raise ArithmeticError("Invalid second query")
        discrepancy = max(discrepancy, abs(w-independent), abs(cost-independent),
                          reply.value-independent, independent-value)
    fine = v.max()
    if discrepancy > 1.e-11 or fine > value+1.e-11 or value-fine > 1./k+1.e-11:
        raise ArithmeticError("Failed sequential comparison")
    return dict(first=x, reply_count=len(i), predicted=value, right=first.value,
                both=tie.value, direct=fine, direct_shortfall=value-fine,
                allowed_shortfall=1./k, witness_discrepancy=discrepancy)


def run(folder, trials, divisions):
    if trials < 1 or divisions < 1:
        raise ValueError("Expected positive experiment sizes")
    folder.mkdir(parents=True, exist_ok=True)
    x, optimum = optimal()
    prices = np.unique(np.r_[np.arange(1, trials+1)/(2.*trials), x, 1./3., .35])
    df = pd.DataFrame([trial(s, divisions) for s in prices])
    if df.predicted.min() < optimum-1.e-12 or df.loc[df.predicted.idxmin(), "first"] != x:
        raise ArithmeticError("Smaller computed value outside proposed minimum")
    df.to_csv(folder/"first.csv", index=False, float_format="%.17g")
    print(x, optimum, "unit error", optimum/2., flush=True)
    print(len(df), int(df.reply_count.sum()), df.direct_shortfall.max(),
          df.witness_discrepancy.max(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("results/two_queries"))
    p.add_argument("--trials", type=int, default=1024)
    p.add_argument("--divisions", type=int, default=64)
    opts = p.parse_args()
    run(opts.dest, opts.trials, opts.divisions)
