"""Exact finite checks for the hidden-permutation information proof."""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, exp, log, prod, sqrt, tanh
import unittest

import mpmath as mp
from scipy.integrate import quad

from experiments import wave_uniform as wu


def mask_weight(m, mask):
    e = wu.ERASURE_REVEAL
    return e**mask.bit_count() * (1-e)**(m-mask.bit_count())


def bits(indices):
    return sum(1 << j for j in indices)


@lru_cache(None)
def eigenvalue(m, weight, j):
    """Average the conditional projections of a degree-j harmonic vector."""
    states = [bits(u) for u in combinations(range(m), weight)]
    def f(x):
        return prod(((x >> (2*k)) & 1) - ((x >> (2*k+1)) & 1) for k in range(j))

    image = Counter()
    for mask in range(1 << m):
        count, sums = Counter(), Counter()
        for x in states:
            count[x & mask] += 1
            sums[x & mask] += f(x)
        prob = mask_weight(m, mask)
        for x in states:
            image[x] += prob * Q(sums[x & mask], count[x & mask])
    eigen = next(image[x]/f(x) for x in states if f(x))
    if not all(image[x] == eigen*f(x) for x in states):
        raise ArithmeticError("Projection was not scalar")
    return eigen


def dependence(m, x, y):
    """Compute Pearson divergence by enumerating all matchings and masks."""
    pairs = []
    # Plus contexts are the first x or y positions, respectively.
    for pi in permutations(range(m)):
        u = bits(i for i in range(m) if pi[i] < y)
        v = bits(pi[i] for i in range(x))
        pairs.append((u, v))
    total = Q(0)
    for left, right in product(range(1 << m), repeat=2):
        joint = Counter((u & left, v & right) for u, v in pairs)
        a = Counter(u & left for u, _ in pairs)
        b = Counter(v & right for _, v in pairs)
        chi = sum(Q(n*n, a[i]*b[j]) for (i, j), n in joint.items())-1
        total += chi*mask_weight(m, left)*mask_weight(m, right)
    return total


def entropy(n):
    return -sum(x*log(x) for x in (comb(n, i)/2**n for i in range(n+1)))


class Uniform(unittest.TestCase):
    def test_scalar_layers(self):
        for m in range(2, 8):
            for y in range(m+1):
                for j in range(1, min(y, m-y)+1):
                    self.assertLessEqual(eigenvalue(m, y, j), wu.layer(m, j))
        with self.assertRaises(ValueError):
            wu.layer(3, 2)

    def test_shared_count_decomposition(self):
        for m in range(2, 5):
            for x in range(m//2+1):
                for y in range(x, m//2+1):
                    d = min(x, m-x, y, m-y)
                    expected = sum(eigenvalue(m, x, j)*eigenvalue(m, y, j)
                                   for j in range(1, d+1))
                    self.assertEqual(expected, dependence(m, x, y))

    def test_positive_logs(self):
        with mp.workdps(80):
            for j in range(51):
                x = Q(50+j, 50)
                y = mp.log(mp.mpf(x.numerator)/x.denominator)
                lo, hi = wu.positive_log(x)
                self.assertLessEqual(mp.mpf(lo.numerator)/lo.denominator, y)
                self.assertGreaterEqual(mp.mpf(hi.numerator)/hi.denominator, y)

    def test_entropy_bounds(self):
        for n in range(1, 90):
            actual = n*(entropy(n)-entropy(n-1))
            if n <= 19:
                self.assertAlmostEqual(float(wu.entropy_step(n)), actual, places=11)
            else:
                self.assertLess(actual, wu.tail_cap(n))
            self.assertLess(actual, wu.cap(n))
        e = float(wu.ERASURE_REVEAL)
        for n in (16, 24, 40, 80):
            gain = entropy(n)-sum(comb(n, k)*(1-e)**k*e**(n-k)*entropy(k) for k in range(n+1))
            self.assertLess(gain, wu.constants()["entropy_increment_upper"])

    def test_uniform_bound(self):
        report = wu.constants()
        q = quad(lambda x: tanh(x/4+1/16)*exp(-x*x/2)/sqrt(2*3.141592653589793),
                 -13, 13, epsabs=1e-13)[0]
        self.assertLess(q, report["channel_upper"])
        self.assertGreater(report["dual_gap_lower"], Q(42, 10**8))
        self.assertLess(report["transform_upper"], Q(194688, 10**6))
