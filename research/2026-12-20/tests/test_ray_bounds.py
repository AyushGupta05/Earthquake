import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from experiments.ray_bounds import anchor, normal_cubic, thresholds
from experiments.ray_enumeration import check_bounds, lattice


class TestTransferBound(unittest.TestCase):
    def test_witness_with_jumps(self):
        d = [2., 5., 3., 1.]
        x = np.array([[2., 4., 3., 1.], [1., -4., 3., 0.], [-1., -5., 1., -1.]])
        for b in (0., .1, 4., 10., 11.):
            w = anchor(x, d, b)
            self.assertAlmostEqual(sum(w), b)
            for row in x:
                self.assertTrue(np.all(row <= w+1.e-12) or np.all(row >= w-1.e-12))
        with self.assertRaises(ValueError):
            anchor(x[::-1], d, 3.)

    def test_integer_paths(self):
        rows = list(lattice([1, 2, 0]))
        self.assertTrue(all(r["static_failures"] == r["worst_failures"] for r in rows))
        self.assertTrue(any(r["worst_failures"] > 0 for r in rows))
        self.assertEqual(len(list(check_bounds((1, 1, 2, 5)))), 7)

    def test_cubic_moment(self):
        for z in (-4., -2., 0., 1., 2., 3., 4.9, 5., 6., 10.):
            exact = quad(lambda x: norm.pdf(x)*(x-z)**3, z, np.inf,
                         epsabs=1.e-40, epsrel=1.e-10)[0]
            y = float(normal_cubic(z))
            self.assertGreaterEqual(y, exact*(1.-1.e-9))
            if z <= 5.:
                self.assertAlmostEqual(y/exact, 1., places=6)

    def test_cutoffs(self):
        for k in (0, 1, 2, 5, 60, 300):
            d = np.random.default_rng(k).exponential(size=k)
            g = thresholds(d, .025)
            h = thresholds(100.*d[::-1], .025)
            self.assertAlmostEqual(h.threshold/100., g.threshold, places=6)
            self.assertLessEqual(g.necessary, g.threshold+1.e-10)
            self.assertLessEqual(g.threshold, g.total)
            self.assertLessEqual(g.threshold, g.subgaussian)
        self.assertAlmostEqual(thresholds([1., 0., 100.], .05).threshold, 100., places=6)
        self.assertEqual(thresholds([0., 2.], .05).threshold, 0.)
        self.assertLess(thresholds(np.ones(100), .05).cubic, 25.)
        with self.assertRaises(ValueError):
            thresholds([1., -1.], .05)
        with self.assertRaises(ValueError):
            thresholds([1.], 0.)
