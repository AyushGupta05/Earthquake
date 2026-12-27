"""Deterministic certificates for the finite linked-mask experiments.

Floating-point optimization only proposes dual weights. The population bounds
and sign decisions use integers and fractions. See the accompanying proof.
"""

import argparse
import csv
from fractions import Fraction as F
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

# Exact specifications, duplicated independently of the float-valued simulator.
SETTINGS = {"Selective": (F(18, 1000), F(7, 10)),
            "Broad": (F(25, 10000), F(24, 100))}
SIZES = (31, 127, 509, 2039)
MASKS = {"Global": ((0, F(1, 2)), (4, F(1, 2))),
         "Split": ((0, F(1, 4)), (2, F(1, 2)), (4, F(1, 4)))}
P, W, GAIN = F(1, 100), F(1, 10), F(1, 20)
SCALE, BINS, OUT = 10**26, 10**60, 10**19
# This dominates both changing the deployment law by 1/SCALE and the
# binomial approximation (see the numerical proof).
SLACK = F(1, 10**16)


def specifications(point, m, which):
    if m not in SIZES:
        raise ValueError("size outside protocol")
    D, a = SETTINGS[point]
    # epsilon = 1 / (4 sqrt(m)).
    digit = math.isqrt(SCALE*SCALE // (16*m))
    eps = F(digit, SCALE)
    hi = eps + F(1, SCALE)
    if not F(1, 200) < eps < hi < F(1, 20):
        raise ArithmeticError("deployment law outside the bound")
    if which == "weak":
        return D, a, eps, eps
    if which == "strong":
        return D, a, eps, hi / (1-a*hi)
    raise ValueError("which must be weak or strong")


@lru_cache(maxsize=48)
def binomial(n, reliability):
    """Integer relative masses grown outwards from a mode.

    The absolute error in any unnormalized mass is at most n. The mode
    has mass BINS, so TV of the normalized law is at most n*(n+1)/BINS.
    """
    if n < 0 or not 0 <= reliability < 1:
        raise ValueError("invalid experiment")
    p = (1 + F(reliability)) / 2
    u, v = p.numerator, p.denominator - p.numerator
    k = (n+1)*u // (u+v)
    counts = [0]*(n+1)
    counts[k] = BINS
    for j in range(k, n):
        counts[j+1] = counts[j] * ((n-j)*u) // ((j+1)*v)
    for j in range(k, 0, -1):
        counts[j-1] = counts[j] * (j*v) // ((n-j+1)*u)
    if max(counts) != BINS:
        raise ArithmeticError("mode not maximal")
    return tuple(counts)


def distribution(m, design, reliability):
    """Folded posterior under the sign-neutral prior as a float array."""
    z, mass = [], []
    for j, prob in MASKS[design]:
        counts = binomial(j*m, reliability)
        x = np.array(counts, dtype=float)
        mix = x + x[::-1]
        keep = mix > 0
        z.append(np.abs(x - x[::-1])[keep] / mix[keep])
        mass.append(float(prob) * mix[keep] / mix.sum())
    w = np.concatenate(mass)
    return np.concatenate(z), w/w.sum()


def reference(q):
    if not 0 < q < F(1, 2):
        raise ValueError("reference outside the lower band")
    return W / (2*(1-q))


def tail0(D, a, eps):
    inside = (1-a*eps)/2
    outside = (P - D*inside)/(1-D)
    return 1-W/2-(D*inside*reference(inside)+(1-D)*outside*reference(outside))/P


def components(q, ref, t, norm_a, norm_b):
    """Excess risk of a minimizing action at one observed input."""
    lo = (1-t)*norm_a*(1-q)
    hi = ((1-t)*norm_a+t*norm_b)*q
    action = (W*(lo+hi)/(2*lo) if hi <= lo
              else 1-W*(lo+hi)/(2*hi))
    d0 = action-ref + (max(W-action, 0)**2-(W-ref)**2)/W
    d1 = ref-action + max(action-1+W, 0)**2/W
    return (norm_a*((1-q)*d0+q*d1), norm_b*q*d1)


def down(x):
    return x.numerator * OUT // x.denominator

def certificate_point(point, m, design, which, t):
    """Enclose a pair of achieved risks by downward component rounding.

    Conditional on the fair prior, a fresh input sign times the posterior
    sign mean has the same distribution as the posterior sign mean itself.
    """
    if not 0 <= t <= 1:
        raise ValueError("invalid dual weight")
    D, a, eps, r = specifications(point, m, which)
    base = (1-a*eps)/2
    ref = reference(base)
    outside = (P-D*base)/(1-D)
    vo, vt = components(outside, reference(outside), t, (1-D)/(D*eps), (1-D)/P)
    aa = down(vo)
    bb = down(vt + GAIN*tail0(D, a, eps))
    total = 1
    for j, prob in MASKS[design]:
        counts = binomial(j*m, r)
        weight = prob/(2*sum(counts))
        for x, y in zip(counts, reversed(counts)):
            if x+y == 0:
                continue
            q = base + eps*F(x-y, 2*(x+y))
            ma, mb = components(q, ref, t, 1/eps, D/P)
            mass = (x+y)*weight
            aa += down(mass*ma)
            bb += down(mass*mb)
            total += 1
    lower = (F(aa, OUT), F(bb, OUT))
    upper = (F(aa+total, OUT), F(bb+total, OUT))
    return lower, upper


def propose(D, a, eps, z, w):
    """Locate two scalarizations with opposite slopes. Never certifies a sign."""
    D, a, e = float(D), float(a), float(eps)
    base = (1-a*e)/2
    outside = (.01-D*base)/(1-D)
    qr = np.array([base, outside])
    refs = .05/(1-qr)
    t0 = .95 - (D*base*refs[0]+(1-D)*outside*refs[1])/.01
    q = np.r_[base+e*z/2, base-e*z/2, outside]
    weight = np.r_[D*w/2, D*w/2, 1-D]
    f0 = np.full(q.shape, refs[0])
    f0[-1] = refs[1]

    def slope(t):
        wl, wh = (1-t)/(D*e), t/.01
        qt = (wl+wh)*q/(wl+wh*q)
        f = np.where(qt <= .5, .05/np.maximum(1-qt, .5), 1-.05/np.maximum(qt, .5))
        v0 = f-f0 + 10*(np.maximum(.1-f, 0)**2-(.1-f0)**2)
        v1 = f0-f + 10*np.maximum(f-.9, 0)**2
        low = np.sum(weight*(1-q)*v0)
        high = np.sum(weight*q*v1)
        return .05*t0 + high/.01 - (low+high)/(D*e)

    left, right, denom = 0, 1, 1
    for _ in range(35):
        mid = left+right
        left, right, denom = 2*left, 2*right, 2*denom
        if slope(mid/denom) > 0:
            left = mid
        else:
            right = mid
    return F(left, denom), F(right, denom)


def mix_upper(first, second):
    """Choose a lottery between two rules using only upper bounds on risks."""
    x, y = first
    u, v = second
    options = [(max(x, y), F(1)), (max(u, v), F(0))]
    if (x-y) != (u-v):
        p = (v-u) / (x-y-u+v)
        if 0 < p < 1:
            options.append((max(p*x+(1-p)*u, p*y+(1-p)*v), p))
    return min(options)


def render_bound(x, direction, digits=11):
    scale = 10**digits
    value = (x.numerator*scale)//x.denominator
    if direction == "up":
        value += 1
    elif direction != "down":
        raise ValueError(direction)
    sign = "-" if value < 0 else ""
    return f"{sign}{abs(value)//scale}.{abs(value)%scale:0{digits}d}"


def certify(point, m, design):
    D, a, eps, weak = specifications(point, m, "weak")
    strong = specifications(point, m, "strong")[-1]
    t, _ = propose(D, a, eps, *distribution(m, design, strong))
    (aa, bb), _ = certificate_point(point, m, design, "strong", t)
    lower = (1-t)*aa + t*bb - SLACK
    s, u = propose(D, a, eps, *distribution(m, design, weak))
    _, low = certificate_point(point, m, design, "weak", s)
    _, high = certificate_point(point, m, design, "weak", u)
    upper, w = mix_upper(low, high)
    upper += SLACK
    if lower > upper:
        raise ArithmeticError("dual exceeds achieved cost")
    lo = render_bound(lower, "down")
    hi = render_bound(upper, "up")
    status = "feasible" if F(hi) < 0 else ("infeasible" if F(lo) > 0 else "unresolved")
    return dict(point=point, m=m, design=design, lower=lo, upper=hi, status=status,
                dual=str(t), left=str(s), right=str(u), weight_left=str(w))


def run(output):
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    for m in SIZES:
        for point in SETTINGS:
            for design in MASKS:
                row = certify(point, m, design)
                rows.append(row)
                print(point, m, design, row["lower"], row["upper"], row["status"], flush=True)
    with (output/"replacement.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
