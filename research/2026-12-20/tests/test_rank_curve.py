import unittest

import numpy as np

from experiments.curve_check import audit, breakpoints, observations
from experiments.rank_curve import Curve, empirical, fit, ideals


class OrderedTest(unittest.TestCase):
    def test_two_groups(self):
        a = np.array([0., .2, .5, .6, 1.])
        good = empirical([0, 1], [1., 1.], [1., 0.])
        z = good.solve(a)
        wanted = np.column_stack([np.minimum(1., 2*a), np.maximum(0., 2*a-1.)])
        np.testing.assert_allclose(z.fraction, wanted)
        np.testing.assert_allclose(z.flat, 0., atol=1.e-12)
        np.testing.assert_allclose(z.loss, -2.*np.minimum(a, 1.-a))
        self.assertAlmostEqual(good.projection()[-1], .5)
        np.testing.assert_array_equal(breakpoints(good), [0., .5, 1.])
        bad = empirical([0, 1], [1., 1.], [0., 1.])
        np.testing.assert_allclose(bad.solve(a).fraction, np.tile(a[:, None], (1, 2)))
        self.assertEqual(bad.projection()[-1], 0.)

    def test_irregular_observations(self):
        observations(707, 18)
        # With no comparable groups there is no admissible transfer.
        model = fit([0., 1., 2.], [2., 2., 3.], [1., 1., 4.],
                    [1., 1., 2.], [0, 0, 1], edges=[])
        a = np.linspace(0., 1., 29)
        np.testing.assert_allclose(model.solve(a).fraction, np.tile(a[:, None], (1, 2)))

    def test_partial_orders_and_lp(self):
        cases = list(audit(1158, 12))
        self.assertEqual(len(cases), 12)
        self.assertTrue(max(r["max_transfer"] for r in cases) > .2)

    def test_ties_and_equivalent_order(self):
        g = [2, 0, 2, 0, 1, 1]
        m = [1., 3., 2., .4, .6, .2]
        c = [-1., -1., 0., 0., 0., .7]
        levels = [0., .2, .2, .7, 1.]
        chain = Curve(g, m, c)
        ref = Curve(g, m, c, [(0, 1), (1, 2)])
        np.testing.assert_allclose(chain.solve(levels).fraction, ref.solve(levels).fraction, atol=1.e-12)
        self.assertEqual(len(ideals(4, [(0, 1), (0, 2), (1, 3), (2, 3)])), 6)

    def test_invalid_data(self):
        for bad in ([(1, 0), (0, 1)], [(1, 1)], [(-1, 0)], [(0, 2)]):
            with self.assertRaises(ValueError):
                ideals(2, bad)
        for g in ([0, 2], [1, 1], [0., 0.], [0, -1]):
            with self.assertRaises(ValueError):
                empirical(g, [1., 1.], [1., 0.])
        with self.assertRaises(ValueError):
            empirical([0], [0.], [.5])
        with self.assertRaises(ValueError):
            fit([1.], [1.], [0.], [1.], [0])
        model = Curve([0], [1.], [2.])
        for bad in ([], [.2, .1], [-1.], [1.1], [np.nan]):
            with self.assertRaises(ValueError):
                model.solve(bad)
