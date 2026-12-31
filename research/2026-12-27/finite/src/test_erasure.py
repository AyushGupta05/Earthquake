"""Exact comparisons with direct hidden-set and completion enumeration."""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, prod
import unittest
from unittest.mock import patch

import numpy as np

from erasure import erasure_file, erasure_vote, sign_likelihoods
from flagged import FlaggedFile
import exact_flags


def direct(file, k, eta, pmf, theta):
    """Average over every protected subset, completion and truth mask."""
    n, m = file.count, len(file.left)
    primary = [i for i in range(n) if not file.secondary[i]]
    x, y = file.left, file.right
    total, count = Q(0), 0
    for fixed in combinations(primary, k):
        for suffix in permutations(range(n, m)):
            route = tuple(range(n))+suffix
            other = [i for i in range(m) if i not in fixed]
            for r, mass in enumerate(pmf):
                if mass:
                    for subset in combinations(other, r):
                        total += mass/comb(m-k, r)*prod(
                            1+theta*eta*int(x[i])*int(y[route[i]]) for i in fixed+subset)
            count += 1
    return total/count


class Erasure(unittest.TestCase):
    def test_small_all_arrays(self):
        m = 3
        for k in range(m+1):
            # This law permits any subset size and has dependence within a draw.
            law = [Q(1, m-k+1)]*(m-k+1)
            for n in range(k, m+1):
                for primary in range(k, n+1):
                    flags = np.array([False]*primary+[True]*(n-primary), dtype=bool)
                    for signs in product((-1, 1), repeat=2*m):
                        file = FlaggedFile(n, signs[:m], signs[m:], flags)
                        p = sign_likelihoods(file, k, Q(1, 4), law)
                        self.assertEqual(p, tuple(direct(file, k, Q(1, 4), law, theta)
                                                  for theta in (-1, 1)))

    def test_base_permutation(self):
        s = [[1, 3, -1, -1, -1], [1, -1, 2, -1, -1], [1, 3, 2, -1, -1]]
        out = erasure_file(range(5), range(5), s, np.random.default_rng(18))
        self.assertEqual(out.count, 3)
        self.assertEqual(sorted(zip(out.left[:3], out.right[:3], out.secondary)),
                         [(0, 1, False), (1, 3, True), (2, 2, True)])
        self.assertEqual(sorted(out.left[3:]), [3, 4])
        self.assertEqual(sorted(out.right[3:]), [0, 4])
        for invalid in ([[0, -1], [1, -1]], [[-1, 0], [0, -1]]):
            with self.assertRaises(ValueError):
                erasure_file([1]*2, [1]*2, invalid, np.random.default_rng(3))

    def test_votes_and_boundaries(self):
        rng = np.random.default_rng(16)
        x = [1, 1, -1, -1, 1, -1]
        f = FlaggedFile(6, x, x, [False]*3+[True]*3)
        law = [Q(1, 8), Q(3, 8), Q(3, 8), Q(1, 8)]
        self.assertEqual(erasure_vote(f, 3, Q(1, 4), law, rng), 1)
        for theta in (-1, 1):
            with patch("erasure._below", return_value=int(theta > 0)):
                self.assertEqual(erasure_vote(f, 3, 0, law, rng), theta)
        for law2 in ([1, 2], [1, 0, 1, 0], [-1, 0, 2, 0]):
            with self.assertRaises(ValueError):
                sign_likelihoods(f, 3, Q(1, 4), law2)
        for k in (True, -1, 4, 7):
            with self.assertRaises(ValueError):
                sign_likelihoods(f, k, Q(1, 4), law)
        full = FlaggedFile(2, [1, 1], [-1, -1], [False, False])
        self.assertEqual(sign_likelihoods(full, 2, 1, [1]), (4, 0))

    def test_optimal_comparison(self):
        best, clean, risk, count, influence = exact_flags.enumerate_risks()
        self.assertEqual(sum(count), 13327)
        self.assertEqual((best, clean), (Q(80289, 262144), Q(81, 256)))
        self.assertEqual(min(risk), Q(329121, 1048576))
        self.assertEqual(influence, (Q(7, 16),)*3+(Q(3, 16),)*3)
        for optimal, first, value in ((True, 2, Q(21058337, 67108864)),
                                      (False, 3, Q(41953595, 134217728))):
            poly = exact_flags.risk_polynomial(optimal=optimal)
            def evaluate(t):
                return sum(v*Q(1, 2)**(t*i) for i, v in enumerate(poly))
            self.assertEqual(evaluate(first), value)
            self.assertLess(value, min(risk))
            self.assertGreater(evaluate(first-1), min(risk))


if __name__ == "__main__":
    unittest.main()
