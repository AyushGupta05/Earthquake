from fractions import Fraction as Rat
import unittest

from experiments.sparse_risk import (binomial_peak, binomial_sum, coefficient, fourier,
                                     hypergeom, identification, multiset_lp)


class SparseRiskTests(unittest.TestCase):
    def test_constants(self):
        for k, exact in enumerate((Rat(1, 2), Rat(8, 27), Rat(1, 4)), 1):
            u, c = binomial_peak(k)
            self.assertEqual(c, exact)
            self.assertEqual(binomial_sum(k, u), c)
        for h in (1, 2, 3, 5, 8, 20):
            self.assertEqual(fourier(h), coefficient(h))
        with self.assertRaises(ValueError):
            binomial_peak(0)

    def test_finite(self):
        for m, j, k in ((3, 1, 1), (4, 2, 2), (5, 2, 3), (5, 0, 4), (6, 3, 6)):
            c = hypergeom(m, j, k)
            self.assertAlmostEqual(multiset_lp(m, j, k), float(c))
            self.assertLessEqual(c, binomial_peak(k)[1])

    def test_sign_class(self):
        for k, v in enumerate((1., .25, .25, 0.), 1):
            self.assertAlmostEqual(identification(4, k)["width"], v)
        self.assertAlmostEqual(identification(8, 8)["width"], 0.)
        with self.assertRaises(ValueError):
            identification(3, 4)
