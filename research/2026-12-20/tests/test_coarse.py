import unittest

import numpy as np

from experiments.coarse import Problem, allocate, solve, two_bounds, upper_bound
from experiments.coarse_checks import benchmark, check, dependence, frontier


class CoarseTest(unittest.TestCase):
    def test_atom_split(self):
        a = allocate([1., 3.], [2., 1.], [2., 1.], [2., 1.])
        np.testing.assert_allclose(a.means, [2., 1.])
        np.testing.assert_allclose(a.cut, [1.])
        a = allocate([1., 2.], [2., 1.], [3., 3.], [1., 4.])
        np.testing.assert_allclose(a.means, 4./3.)

    def test_invalid(self):
        for e, p, a in (([0., 2.], [[1., 1.]], [1.]),
                        ([1., 0.], [[1.]], [1.]),
                        ([0., 2.], [[0.]], [1.]),
                        ([0., 2.], [[1.]], [3.])):
            with self.assertRaises(ValueError):
                Problem(e, p, a)
        with self.assertRaises(ValueError):
            allocate([1.], [0.], [1.], [1.])

    def test_boundary(self):
        p = Problem([0., .2, .7, 1.], [[.5, 0., .5]], [.4])
        z = solve(p, [1.]*3)
        self.assertAlmostEqual(z.point[0], .2)
        np.testing.assert_allclose(z.local, [[1., 0., 0.]])
        self.assertAlmostEqual(sum(p.gains(z.point)), 0.)
        self.assertAlmostEqual(upper_bound(p, [1.]*3, z.laws), 0.)
        with self.assertRaises(ValueError):
            two_bounds(p)

    def test_singletons_project_median(self):
        p = Problem([0., 1., 2.], [[4., 1.], [1., 2.], [1., 4.]],
                    [1.3, .7, 1.4], groups=np.repeat(np.arange(3)[:, None], 2, axis=1))
        np.testing.assert_allclose(solve(p, [1., 1.]).point, [1., 1., 1.4])

    def test_lottery_and_prices(self):
        for k, kind in [(2, 0), (2, 1), (4, 2), (5, 3), (6, 1)]:
            with self.subTest(k=k, kind=kind):
                check(2038, k, kind)

    def test_common_gain(self):
        p = Problem([0., 1., 2.], [[.4, .1], [.1, .4]], [1., 1.])
        x, gains = frontier(p)
        np.testing.assert_allclose(x, [1., 1.])
        self.assertAlmostEqual(gains.min(), 0.)
        p = Problem([0., 1., 2.], [[.4, .1], [.1, .4]], [2., 0.])
        x, gains = frontier(p)
        self.assertGreater(gains.min(), .3)
        self.assertAlmostEqual(gains.min(), benchmark(p)[0])
        np.testing.assert_allclose(gains, p.gains(x))

    def test_dependence(self):
        _, g, actual = dependence()
        self.assertGreater(g.sum(), 0.)
        self.assertLess(actual[0], g[0]-.05)
