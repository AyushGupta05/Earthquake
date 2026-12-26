"""Numerical checks for the two-station sign experiment. No earthquake inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import binom

PLAN = "185b969ec8f84dace47fff87ef09cd2cf2b4f336921e55c3752e20fcc02739a6"
A, B, WIDTH, P, TILT = 2.5, .25, .1, .01, .20
OFFSET = math.log(P/(1.-P))
N = 200_000
SEED = 261226
BUDGETS = tuple(2**k for k in range(1, 10))
MODES = ("amplitude", "correct", "reversed")
BOUND = 11.
STEPS = 2**18


def logit(x, reference):
    base = OFFSET+A*(x-A/2.)
    if not reference:
        return base+TILT
    return (base + np.logaddexp(B*(x-A), -B*(x-A))
            - np.logaddexp(B*x, -B*x))


def action(z):
    return np.where(z >= 0., 1., WIDTH*.5*np.expm1(np.minimum(z, 0.)))


def loss(log_odds, high):
    """Conditional MAE, for observed labels from one of the two strata."""
    m = action(log_odds)
    if high:
        return 1.+WIDTH/2.-m
    return np.where(m > 0., m+WIDTH/2., ((m+WIDTH)**2 + m**2)/(2.*WIDTH))


def means(mode, high):
    delta = {"amplitude": B, "correct": 0., "reversed": 2.*B}[mode]
    return np.asarray([A*high-delta, A*high+delta])


def integrated(mode, high):
    centers = means(mode, high)
    ref = mode == "amplitude"
    cut = brentq(lambda x: logit(x, ref), -BOUND, BOUND)

    def curve(t):
        z = logit(t, ref)
        u = math.exp(-.5*(t-centers[0])**2)+math.exp(-.5*(t-centers[1])**2)
        return float(loss(z, high))*u/(2.*math.sqrt(2.*math.pi))

    return sum(quad(curve, a, b, epsabs=1.e-13, epsrel=1.e-12)[0]
               for a, b in ((-np.inf, cut), (cut, np.inf)))


def bounds(mode, high, steps=STEPS):
    """Monotone Riemann enclosure in exact arithmetic. Calculated in floating point."""
    grid = np.linspace(-BOUND, BOUND, steps+1)
    values = loss(logit(grid, mode == "amplitude"), high)
    if (np.diff(values)*(-1 if high else 1) < -1.e-14).any():
        raise ArithmeticError("Expected monotone risk at fixed class")
    cdf = np.mean([ndtr(grid-m) for m in means(mode, high)], axis=0)
    mass = np.diff(cdf)
    if (mass < 0).any():
        raise ArithmeticError("Bad interval masses")
    lo = float(np.sum(mass*np.minimum(values[:-1], values[1:])))
    missed = float(cdf[0]+(1.-cdf[-1]))
    hi = float(np.sum(mass*np.maximum(values[:-1], values[1:]))) + (1.+2*WIDTH)*missed
    return lo, hi


def risks():
    table = {}
    for mode in MODES:
        row = {"mode": mode}
        for key, high in (("body", False), ("high", True)):
            row[key] = integrated(mode, high)
            row[key+"_lo"], row[key+"_hi"] = bounds(mode, high)
            if not row[key+"_lo"] <= row[key] <= row[key+"_hi"]:
                raise ArithmeticError("Quadrature disagrees with the risk enclosure")
        for suffix in ("", "_lo", "_hi"):
            row["overall"+suffix] = (1.-P)*row["body"+suffix]+P*row["high"+suffix]
        table[mode] = row
    return table


def sign_error(n):
    """OLS sign probability conditional on the number n of independent high events."""
    if not isinstance(n, int) or n < 0:
        raise ValueError("Expected a nonnegative integer")
    k = np.arange(n+1)
    return float(np.sum(binom.pmf(k, n, .5)*ndtr(-B*np.sqrt(2.*k))))


def draw_signs(n, count=N):
    rng = np.random.default_rng([SEED, 319, n])
    # Conditional sum of D_Z D_A over differing pairs, orientation +1.
    k = rng.binomial(n, .5, size=count)
    score = 4*B*k + np.sqrt(8.*k)*rng.standard_normal(count)
    return int(np.count_nonzero(score < 0.)+rng.binomial(np.count_nonzero(k == 0), .5))


def sign_interval(wrong, draws):
    """Two-sided 99% exact binomial interval, including zero and all successes."""
    from scipy.stats import binomtest
    low, high = binomtest(wrong, draws).proportion_ci(.99, method="exact")
    return float(low), float(high)


def correlation():
    """Squared singular value using two independent integrands."""
    def part(t):
        return math.exp(-t*t/2.)/math.sqrt(2.*math.pi)
    q, other = [quad(lambda x: math.tanh(B*(B+x))**d*part(x),
                     -np.inf, np.inf, epsabs=1.e-13, epsrel=1.e-12)[0] for d in (1, 2)]
    if abs(q-other) > 2.e-12 or not 0. < q <= B*B:
        raise ArithmeticError("Invalid second moment")
    return q


def permutation_moment(n, x):
    """Coefficient of t^n in 1/[(1-t)(1-xt)^2(1-x^2 t)]."""
    if not isinstance(n, int) or n < 0 or not abs(x) < 1.:
        raise ValueError("Invalid moment input")
    return math.fsum((i+1)*x**i*(1.-x**(2*(n-i+1)))/(1.-x*x) for i in range(n+1))


def enumerate_moment(n, x):
    if not isinstance(n, int) or n < 0 or n > 8:
        raise ValueError("Exhaustive enumeration is limited to 8 rows")

    def term(perm):
        left = set(perm)
        product = 1.
        while left:
            start = left.pop()
            j, size = perm[start], 1
            while j != start:
                left.remove(j)
                j, size = perm[j], size+1
            product *= (1.+x**size)**2
        return product

    return math.fsum(term(v) for v in itertools.permutations(range(n)))/math.factorial(n)


def hidden_bound(counts, q):
    if not counts or not 0. <= q < 1.:
        raise ValueError("Need label counts and a squared singular value")
    same, cross = (math.prod(permutation_moment(n, x) for n in counts) for x in (q, -q))
    tv = math.sqrt(max(0., (same-cross)/2.))
    return .5*max(0., 1.-tv)


def uniform_bound():
    # Triangle inequality via the independent product law. Two high label strata.
    q = B**2
    envelope = ((1.-q)**(-2)/(1.-q**2))**2
    return max(0., 1.-math.sqrt(envelope-1.))/2.


def sharper():
    """Uniform sign-error bound by retaining the cross-sign moment."""
    q = B**2
    tv = 2.*math.sqrt(q*(1.+q*q))/(1.-q*q)**3
    return max(0., 1.-tv)/2.


def limiting_error(q):
    """Two diverging repeated-label groups and four sign-bearing coordinates."""
    if not 0. <= q < 1.:
        raise ValueError("Outside the broken-sample limit")
    r = math.sqrt(q)
    return .5-.75*r+.25*r**3


def budgets(table):
    ref, hit, bad = (table[k] for k in MODES)
    q = correlation()
    for n in range(1, 8):
        for s in (q, -q):
            if abs(permutation_moment(n, s)-enumerate_moment(n, s)) > 2.e-13:
                raise ArithmeticError("Cycle enumeration disagrees")
    for n in BUDGETS:
        err, count = sign_error(n), draw_signs(n)
        lo, hi = sign_interval(count, N)
        row = dict(rare_events=n, rare_views=2*n, paired_error=err, trials=N,
                   wrong=count, raw_error=count/N, mc_99lo=lo, mc_99hi=hi,
                   squared_correlation=q, hidden_lower=hidden_bound([n//2, n//2], q),
                   uniform_lower=uniform_bound())
        for endpoint in ("high", "overall"):
            for suffix in ("", "_lo", "_hi"):
                name = endpoint+suffix
                row["mean_"+name] = (1.-err)*hit[name]+err*bad[name]
        row["mean_protected"] = int(row["mean_overall_hi"] <= ref["overall_lo"])
        row["mean_material"] = int(row["mean_high_hi"] <= .95*ref["high_lo"])
        yield row


def write(dest, name, data):
    rows = list(data)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        if not all(isinstance(v, str) or np.isfinite(v) for v in row.values()):
            raise ArithmeticError("Nonfinite result")
        w.writerow(row)
    text = buf.getvalue().encode()
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/("match_"+name+".csv")
    if path.exists():
        if path.read_bytes() != text:
            raise ValueError("Existing synthetic output differs")
    else:
        with path.open("xb") as f:
            f.write(text)
    print(path, len(rows), hashlib.sha256(text).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/wave"))
    args = parser.parse_args()
    if hashlib.sha256(Path("docs/wave-match-plan.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    table = risks()
    write(args.out, "risk", table.values())
    write(args.out, "sign", budgets(table))


if __name__ == "__main__":
    main()
