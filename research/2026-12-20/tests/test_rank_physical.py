import unittest

import numpy as np

from experiments.interval_transfer import scan
from experiments.physical_checks import compare
from experiments.rank_physical import gain, solve


class TestPhysical(unittest.TestCase):
    def test_singleton(self):
        a, b, c = [1.], [1.], [0.]
        z = solve(a, b, c, 0., 0., 1.)
        self.assertAlmostEqual(z.point[0], 1.)
        self.assertAlmostEqual(z.value, 0.)
        x = scan(a, b, c, 0., 0., 1.).curve.issue(a, c, 0.)
        self.assertAlmostEqual(gain(x, a, b, c, 0.), -.5)

    def test_strict_loss(self):
        a, b, c = [1., .1], [1., .1], [.3, .1]
        z = solve(a, b, c, 0., 0., 1.)
        np.testing.assert_allclose(z.point, [.91, 1.])
        self.assertAlmostEqual(z.value, .018)
        x = scan(a, b, c, 0., 0., 1.).curve.issue(a, c, 0.)
        self.assertAlmostEqual(gain(x, a, b, c, 0.), -.269)

    def test_continuous_tie(self):
        z = solve([1., 0.], [1., 3.], [.5, -.5], 0., 0., 1.)
        np.testing.assert_allclose(z.point, [0., 1./3.])
        q = z.rule.predict([0., .2, .8, 1.], [-.5]*4)
        np.testing.assert_allclose(q, [1./3.]*4)
        self.assertAlmostEqual(z.value, 1.)

    def test_private(self):
        z = solve([-.5, 1., .5, .75], [1., 1., 1., 1.], [-1., 1., .7, -.7], 1., 0., 1.)
        np.testing.assert_allclose(z.point, [1., 0., .5, .75])
        self.assertAlmostEqual(z.value, 0.)

    def test_nonunit_domain(self):
        rng = np.random.default_rng(7)
        for _ in range(4):
            a = rng.uniform(-.55, 9.55, 10)
            c = rng.uniform(-1., 1., 10)
            b = rng.random(10)
            z = solve(a, b, c, .1, -.55, 9.55)
            self.assertLess(z.error, 1.e-10)

    def test_comparisons(self):
        for seed in range(4):
            for mode in range(8):
                z = compare(seed, mode)
                self.assertLess(z["gap"], 1.e-8)
                self.assertLess(z["permuted"], 1.e-8)

    def test_bad_input(self):
        z = solve([.5], [1.], [.5], 0., 0., 1.)
        with self.assertRaises(ValueError):
            z.rule.predict([.2], [.1, .3])
        with self.assertRaises(ValueError):
            z.rule.predict([.2], [.3], 1.1)
        with self.assertRaises(ValueError):
            solve([.2], [-1.], [.3], .2, 0., 1.)
