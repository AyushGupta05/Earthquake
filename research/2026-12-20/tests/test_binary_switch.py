"""P195. Compare exact flows, limiting choices and small mixtures."""
from fractions import Fraction as F
from itertools import product
from math import comb
import unittest

import numpy as np

from experiments import binary_switch as b


class BinarySwitch(unittest.TestCase):
    def test_counts(self):
        for n in (1, 5, 9, 32):
            self.assertEqual(sum(b.binomial(n)), 2**n)
            self.assertEqual(b.count_solution(n, [])[0], 0)
            self.assertEqual(b.count_solution(n, range(n))[0], 1)
            for j in range(n):
                ratio, totals, weights = b.count_solution(n, [j])
                q = F(sum(b.binomial(n)[j+1:]), 2**n)
                pt = F(comb(n-1, j), 2**(n-1))
                self.assertEqual(ratio, n*pt*pt/(4*q*(1-q)))
                self.assertEqual(weights[j], 1)
                self.assertEqual(len(set(totals)), 2)
                self.assertEqual(totals, sorted(totals))

    def test_general(self):
        for flags in product((False, True), repeat=4):
            forced = np.array(flags)
            exact, values = b.exact_flux(2, forced)
            score, z, w = b.qp(2, forced)
            self.assertAlmostEqual(float(exact), score)
            self.assertTrue(np.all(w[forced] == 1))
            np.testing.assert_allclose(np.sort(z)[::-1], np.array(values, float), atol=1.e-8)

    def test_mixture(self):
        for m, j, gate in ((1, 0, 3), (2, 1, 3), (3, 1, 2), (3, 2, 1), (4, 2, 1)):
            mask, level, bound = b.common(4, m, j, gate)
            self.assertTrue(mask.any())
            self.assertEqual(level, F(8, gate*comb(m, j+1)))
            self.assertLessEqual(mask.reshape(4, -1).sum(1).max()/8., float(1/level))
            self.assertGreaterEqual(b.qp(4, mask)[0]+1.e-9, float(bound))

    def test_thresholds(self):
        for n in range(2, 16):
            result = b.thresholds(n)
            a = result["upper_a"]
            val = result["sufficient"]
            e = sum(c*max(0, (2*r-n)**2-a*abs(2*r-n)) for r, c in
                    enumerate(b.binomial(n)))/(n*2**n)
            self.assertAlmostEqual(a/val+e, .25)
            self.assertLess(result["mixture_obstruction"], val)
            ratio = b.count_solution(n, [result["cut"]])[0]
            self.assertGreater(ratio, F(1, 4))
            self.assertAlmostEqual(float(ratio), result["ratio"])
        self.assertIsNone(b.thresholds(4, F(99, 100))["mixture_obstruction"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            b.edges(10)
        with self.assertRaises(ValueError):
            b.count_solution(3, [-1])
        with self.assertRaises(ValueError):
            b.qp(3, np.array([1, 2]))
        with self.assertRaises(ValueError):
            b.common(2, 2, 0, 2)
        with self.assertRaises(ValueError):
            b.thresholds(3, 1)
        with self.assertRaises(ValueError):
            b.exact_flux(5, np.ones(80, bool))
