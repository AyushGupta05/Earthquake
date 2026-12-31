"""Read-only cross-check. No imports from the paper or release code.
Use all 16 fixed cells. Decimal arithmetic is an independent numerical check,
not an interval certificate. Also integrates the exact linked observations
at 31 rows per delivered block, with no binary-channel approximation.
"""
import argparse
import csv
from decimal import Decimal as Q, getcontext
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import numpy as np

F = Fraction
W = Q('.1')
P = Q('.01')
HALF = Q('.5')
ONE = Q(1)
G = Q('.05')
SET = {'Selective': (Q('.018'), Q('.7')), 'Broad': (Q('.0025'), Q('.24'))}


def decimal(s):
    f = F(s)
    return Q(f.numerator) / f.denominator


def branch(design):
    if design == 'Global':
        return [(0, HALF), (4, HALF)]
    if design == 'Split':
        return [(0, HALF / 2), (2, HALF), (4, HALF / 2)]
    raise ValueError(design)


@lru_cache(maxsize=60)
def direct(n, r):
    """Evaluate every binomial mass using integer coefficients and powers."""
    p = (1 + r) / 2
    b = ONE - p
    out = []
    choose = 1
    for j in range(n + 1):
        out.append(Q(choose) * p ** j * b ** (n - j))
        choose = choose * (n - j) // (j + 1)
    assert abs(sum(out) - 1) < Q('1e-64')
    return out


def risks(q, f):
    if f <= W:
        low = (f * f + (W - f) * (W - f)) / (2 * W)
        high = 1 - HALF * W - f
    elif f >= 1 - W:
        r = 1 - f
        low = f - HALF * W
        high = (r * r + (W - r) * (W - r)) / (2 * W)
    else:
        low = f - HALF * W
        high = 1 - HALF * W - f
    return ((1 - q) * low + q * high, q * high / P)


def weighted(q, u, v):
    """Check the minimum weighted loss against explicit integration at its minimizer."""
    (a, b) = (u * (1 - q), (u + v) * q)
    (mx, mn) = (max(a, b), min(a, b))
    value = mn * (1 - W / 2) + mx * W / 2 - W * (a + b) ** 2 / (4 * mx)
    loc = W * (a + b) / (2 * mx)
    if b > a:
        loc = 1 - loc
    (r, s) = risks(q, loc)
    assert abs(u * r + v * P * s - value) < Q('1e-63')
    return (value, r, s)


def audit(row):
    (d, a) = SET[row['point']]
    m = int(row['m'])
    e = 1 / (4 * Q(m).sqrt())
    inside = (1 - a * e) / 2
    outside = (P - d * inside) / (1 - d)
    refs = [risks(q, W / (2 * (1 - q))) for q in (inside, outside)]
    (r0, s0) = [d * refs[0][i] + (1 - d) * refs[1][i] for i in range(2)]

    def at(t, rel):
        (u, v) = ((1 - t) / (d * e), t / P)
        (j0, r, s) = weighted(outside, u, v)
        (aj, ar, az) = [(1 - d) * x for x in (j0, r, s)]
        for (groups, prob) in branch(row['design']):
            pmf = direct(groups * m, rel)
            for (x, y) in zip(pmf, reversed(pmf)):
                post = (x - y) / (x + y)
                for z in (post, -post):
                    q = inside + e * z / 2
                    (j1, rt, st) = weighted(q, u, v)
                    mass = d * prob * x / 2
                    aj += mass * j1
                    ar += mass * rt
                    az += mass * st
        return (aj - u * r0 - t * (1 - G) * s0, (ar - r0) / (d * e), az - (1 - G) * s0)
    lo = at(decimal(row['dual']), e / (1 - a * e))[0]
    left = at(decimal(row['left']), e)[1:]
    right = at(decimal(row['right']), e)[1:]
    p = decimal(row['weight_left'])
    assert 0 <= p <= 1
    hi = max((p * l + (1 - p) * r for (l, r) in zip(left, right)))
    errs = (lo - Q(row['lower']), Q(row['upper']) - hi)
    assert lo <= hi and all((0 < b < Q('1.01e-11') for b in errs)), (row, lo, hi)
    print(row['point'], m, row['design'], 'decimal', f'{lo:.14f}', f'{hi:.14f}', flush=True)
    return errs


def target(n, e, a):
    """Count H=1, then count positive products separately within each category."""
    p = direct(n, -e * a)
    (zs, ws) = ([], [])
    (plus, minus) = (e / (1 - e * a), e / (1 + e * a))

    def vec(k, r):
        return np.array([float(z) for z in direct(k, r)])
    for (j, marginal) in enumerate(p):
        b = np.outer(vec(j, plus), vec(n - j, minus))
        c = b[::-1, ::-1]
        joint = b + c
        zs.append(((b - c) / joint).ravel())
        ws.append((joint * (float(marginal) / 2)).ravel())
    return (np.concatenate(zs), np.concatenate(ws))


def linked(rows):
    """Enumerate the complete three-count statistic and maximize by ternary search."""
    m = 31
    e = 1 / (4 * Q(m).sqrt())
    for (point, (d, a)) in SET.items():
        initial = {g: target(g * m, e, a) for g in (0, 2, 4)}
        assert initial[4][0].size == 125 * 126 * 127 // 6
        for design in ['Global', 'Split']:
            z = np.concatenate([initial[g][0] for (g, _) in branch(design)])
            mass = np.concatenate([initial[g][1] * float(prob * d) for (g, prob) in branch(design)])
            inside = (1 - a * e) / 2
            outside = (P - d * inside) / (1 - d)
            q = np.r_[float(inside) + float(e / 2) * z, float(outside)]
            mass = np.r_[mass, float(1 - d)]
            assert abs(mass.sum() - 1) < 1e-14
            assert abs((mass * q).sum() - 0.01) < 1e-15
            refs = [risks(y, W / (2 * (1 - y))) for y in (inside, outside)]
            (r0, s0) = [float(d * refs[0][i] + (1 - d) * refs[1][i]) for i in range(2)]
            k = 1 / float(d * e)

            def value(t):
                u = k * (1 - t)
                (w0, w1) = (u * (1 - q), (u + t * 100) * q)
                y = np.maximum(w0, w1)
                costs = 0.05 * y + 0.95 * np.minimum(w0, w1) - 0.025 * (w0 + w1) ** 2 / y
                return (mass * costs).sum() - u * r0 - 0.95 * t * s0
            (x, y) = (0.0, 1.0)
            for i in range(64):
                s = (2 * x + y) / 3
                t = (x + 2 * y) / 3
                if value(s) < value(t):
                    x = s
                else:
                    y = t
            val = value((x + y) / 2)
            row = next((j for j in rows if j['point'] == point and j['design'] == design and (int(j['m']) == m)))
            assert float(row['lower']) < val < float(row['upper'])
            print(point, m, design, 'linked joint', f'{val:.11f}', 'states', len(z), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("run without optimization to enable all checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    with parser.parse_args().certificate.open() as csv_file:
        rows = list(csv.DictReader(csv_file))
    getcontext().prec = 73
    assert len(rows) == 16
    margins = [u for row in rows for u in audit(row)]
    print('Envelope rounding checks', f'{min(margins):.6E}', f'{max(margins):.6E}', flush=True)
    linked(rows)
