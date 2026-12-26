import math
import unittest

import numpy as np
from scipy.stats import binom

from experiments.paired_learning import contrast, fixed_interval, fixed_margin, path, uniform_margin
from experiments.paired_shortfall import Tail
from experiments import paired_learning_checks as checks


class TestPairedIncrements(unittest.TestCase):
    def test_exact_binomial(self):
        for n, p, q in ((10, .7, .1), (13, .45, .3), (32, 1., .25), (32, .1, 0.)):
            k = np.arange(n+1)
            d = 2.*(np.minimum((k/n)/p, 1.)-min(q/p, 1.))
            for bound in (0., .25, .5, 2.):
                expected = binom.pmf(k, n, q)[abs(d) > bound].sum()
                self.assertAlmostEqual(checks.binomial_failure(n, p, q, bound), expected)

    def test_analytic_pareto(self):
        # Midpoints of equal probability intervals, paired once per sign.
        n = 400000
        b = np.repeat((n/(np.arange(n)+.5))**2, 2)
        a = b+np.tile([-.25, .25], n)
        for p in (.1, .25, .5):
            self.assertAlmostEqual(contrast(a, b, p), checks.pareto_truth(p), places=7)
            self.assertEqual(checks.pareto_truth(p, 0.), 0.)

    def test_path_ties_and_fractions(self):
        self.assertEqual(path([1, 2], [2, 1], .5), 0.)
        self.assertAlmostEqual(path([1, 1], [1, 2], .75), -2./3)
        rng = np.random.default_rng(5812)
        for _ in range(180):
            n = int(rng.integers(2, 14))
            x, y = rng.integers(0, 5, size=(2, n)).astype(float)
            w = rng.integers(0, 4, size=n).astype(float)
            w[0] = 1.
            a, b = Tail.fit(x, w), Tail.fit(y, w)
            for p in (1., .01, .4, rng.random()):
                actual = a.mean(p)-b.mean(p)
                self.assertAlmostEqual(contrast(x, y, p, w), actual, places=11)
                self.assertAlmostEqual(path(x, y, p, w), actual, places=11)
                self.assertAlmostEqual(contrast(y, x, p, w), -actual, places=11)

    def test_common_outlier(self):
        a, b = [1.e120, 2., 0.], [1.e120, 1., 0.]
        self.assertEqual(contrast(a, b, .1), 0.)
        self.assertAlmostEqual(contrast(a, b, 2./3), .5)
        self.assertAlmostEqual(contrast(a, b, 1.), 1./3)
        self.assertAlmostEqual(contrast(a, b, .6, [0, 1, 1]), 5./6)

    def test_constants(self):
        w, p, e = 1.e-6, .05, .1
        for t in (True, False):
            x = w*math.log((4 if t else 2)/e)/p
            self.assertAlmostEqual(fixed_margin(.5, w, p, e, two_sided=t),
                                   math.sqrt(2*x)+x/3.)
        z = math.log(8*9*5/e)*w/p
        self.assertAlmostEqual(uniform_margin(.5, w, p, 9, 5, e),
                               8.*(math.sqrt(2*z/(1.+p))+z/3.))
        self.assertEqual(fixed_margin(2., 1., .05), 4.)
        self.assertEqual(uniform_margin(2., 1., .05, 4, 6), 4.)
        self.assertEqual(fixed_margin(0., .5, .1), 0.)

    def test_group_weight(self):
        x = np.zeros(2000)
        y = x+.1
        ids = np.arange(len(x))
        a = fixed_interval(x, y, .5, 1., ids)
        b = fixed_interval(x, y, .5, 1., ids//4)
        self.assertAlmostEqual(a.estimate, -.1)
        self.assertAlmostEqual(b.upper, -.1+fixed_margin(1., 4./len(x), .5))
        self.assertGreater(b.upper, a.upper)
        c = fixed_interval(x, x, .5, 0., ids, ids)
        self.assertEqual((c.estimate, c.lower, c.upper), (0., 0., 0.))
        with self.assertRaises(ValueError):
            fixed_interval(x, y, .5, .05, ids)
        with self.assertRaises(ValueError):
            fixed_interval(x, y, .5, 1., ids[1:])

    def test_invalid(self):
        for x, y, w, p in (([1], [1], [0], .5), ([], [], [], .3), ([-1], [2], [1], .1),
                           ([1], [1], [-1], .5), ([1], [2, 3], [1], .9),
                           ([1], [1], [1], 0.), ([np.inf], [1], [1], .3)):
            with self.assertRaises(ValueError):
                contrast(x, y, p, w)
        with self.assertRaises(ValueError):
            uniform_margin(2., .1, .5, 0, 1)
        with self.assertRaises(ValueError):
            fixed_margin(-1., 1., .5)
        with self.assertRaises(ValueError):
            path(np.ones(70), np.ones(70), .8)


if __name__ == "__main__":
    unittest.main()
