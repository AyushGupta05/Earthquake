"""P116. Finite checks for allocating movement under a random split."""
from itertools import product
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, brentq
from scipy.special import logsumexp
from scipy.stats import binom

from experiments.balanced_design import allocate, extremal_vector, log_cosh


def four_box(d, b):
    """Exact enumeration on the four-dimensional integer lattice."""
    if len(d) != 4 or min(d) < 0 or not 0 <= b <= sum(d):
        raise ValueError("Expected four nonnegative capacities and a feasible cutoff")
    tail = np.asarray(list(product(*(range(-x, x+1) for x in d[1:3]))))
    bits = np.asarray(list(product((0, 1), repeat=4)))
    best = -1
    winner = None
    n = 0
    for x in range(-d[0], d[0]+1):
        z = b-x-tail.sum(axis=1)
        keep = np.abs(z) <= d[3]
        w = np.column_stack((np.full(keep.sum(), x), tail[keep], z[keep]))
        n += len(w)
        if len(w):
            risk = ((w@bits.T) < 0).sum(axis=1)
            j = int(np.argmax(risk))
            if risk[j] > best:
                winner = w[j].copy()
                best = int(risk[j])
    return best, n, winner


def direct(d, s, prob):
    """Independent scalar maximization over log tilt, enumerating tier boundaries.

    For a group and fixed tilt the maximum occurs at a cumulative tier endpoint
    or the stationary point in one of the tiers. Take the best objective value.
    """
    caps = np.cumsum(d, axis=0)
    low = np.vstack([np.zeros(d.shape[1]), caps[:-1]])
    constant = np.cumsum(d*s[:, None], axis=0)-s[:, None]*caps

    def objective(t):
        tilt = np.exp(t)
        arg = np.clip(np.arctanh(s)[:, None]/tilt, low, caps)
        f = np.logaddexp(tilt*arg, -tilt*arg)-log(2.)
        vals = constant+arg*s[:, None]-f/tilt
        return np.max(vals, axis=0).sum()+log(prob)/tilt

    sol = minimize_scalar(lambda t: -objective(t), bounds=(-16., 23.), method="bounded",
                          options={"xatol": 1.e-9})
    if not sol.success:
        raise ArithmeticError("Independent scalar optimization failed")
    return max(0., -float(sol.fun))


def examples():
    rng = np.random.default_rng(116)
    for n in (3, 9, 50, 121, 1000):
        for k in (1, 3, 5):
            for j in range(12):
                d = rng.exponential(size=(k, n))**(1+j%3)
                d[rng.random(d.shape) < .32] = 0.
                s = np.sort(rng.uniform(.05, .995, size=k))[::-1]
                p = (.01, .1, .2)[j % 3]
                x = allocate(d, s, p)
                y = direct(d, s, p)
                error = abs(x.margin-y)/d.sum() if d.sum() else 0.
                if error > 1.e-8:
                    raise ArithmeticError("Scalar and threshold solutions disagree")
                yield dict(n=n, k=k, example=j, prob=p, total=d.sum(), tilt=x.tilt,
                           retained=x.allocation.sum(), margin=x.margin, direct=y,
                           relative=error, gap=x.dual-x.margin)


def witness_tail(n, eta):
    """Equal caps. Sum of n-1 signs and one possibly fractional magnitude."""
    b = n*eta
    w = extremal_vector(np.ones(n), b)
    smallest = int(np.argmin(np.abs(w)))
    v = abs(float(w[smallest]))
    if not np.allclose(np.abs(np.delete(w, smallest)), 1.):
        raise ArithmeticError("Unexpected extremal point")
    # Strict tail. Both the cut and the witness are exact for dyadic eta below.
    k = np.floor((b-v*np.array([-1., 1.])+n-1)/2.)
    logtail = float(logsumexp(binom.logsf(k, n-1, .5))-log(2.))
    tilt = float(np.arctanh(eta))
    expo = b*tilt-n*float(log_cosh(tilt))
    return dict(n=n, eta=eta, log_probability=logtail, exponent=expo,
                ratio=np.exp(logtail+expo+.5*log(n)))


def unrestricted_cut(d, b):
    """Chernoff cost, computed by an independent root at an interior cutoff."""
    d = np.asarray(d, dtype=float)
    if not 0. < b < d.sum():
        raise ValueError("Require interior cutoff")
    def residual(t):
        return float((d*np.tanh(d*t)).sum())-b
    hi = 1.
    while residual(hi) < 0.:
        hi *= 2.
    lam = brentq(residual, 0., hi)
    return float(lam*b-log_cosh(lam*d).sum())


def main():
    base = Path("results/balance")
    base.mkdir(parents=True, exist_ok=True)
    boxes = []
    for d in ((30, 30, 30, 30), (42, 42, 18, 18)):
        count, n, w = four_box(d, 57)
        boxes.append(dict(capacity=str(d), cutoff=57, maximizer=str(tuple(w.tolist())),
                          examined=n, negative=count, subsets=16,
                          exponent=unrestricted_cut(d, 57)))
    if [x["negative"] for x in boxes] != [4, 3]:
        raise ArithmeticError("Counterexample did not reproduce")
    tails = [witness_tail(n, eta) for n in (21, 41, 101, 257, 513, 1025, 2049, 4097, 8193)
             for eta in (.125, .25, .375)]
    if not all(0. < r["ratio"] < 10. for r in tails):
        raise ArithmeticError("Unexpected normalized lower witness")
    for path, rows in (("examples", list(examples())), ("boxes", boxes), ("tails", tails)):
        frame = pd.DataFrame(rows)
        frame.to_csv(base/(path+".csv"), index=False, float_format="%.16g")
        print(path, len(frame), flush=True)
        if path == "examples":
            print(frame[["relative", "gap"]].abs().max().to_string())


if __name__ == "__main__":
    main()
