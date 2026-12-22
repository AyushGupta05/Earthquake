import unittest

import numpy as np

from experiments.common_mixture import Menu, _simplex
from experiments.common_mixture_audit import batch, positions
from experiments.mixture_checks import block_case, scale_case, trial
from experiments.regret_repair import top


class TestCommonMixture(unittest.TestCase):
    def test_incompatible_signed_rows(self):
        # A nonnegative combination of constraints is strictly positive.
        # None of the rows is strictly positive on its own.
        a = np.array([[-1., 1., .5], [1., -.99, -.45], [.5, -.9, 1.]])
        self.assertIsNone(_simplex(a, 3))
        b = np.vstack([a[0], -a[0], a[2]])
        p = _simplex(b, 3)
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertLessEqual(np.max(b@p), 1.e-9)

    def test_single_price_with_required_tie(self):
        menu = Menu([0., 1.], np.eye(2), [[1., 4.]], np.eye(2))
        sol = menu.solve()
        np.testing.assert_allclose(sol.mixture, [.8, .2])
        self.assertEqual(sol.optimal.factor, 1.)
        self.assertAlmostEqual(sol.optimal.report[0], .8)
        self.assertAlmostEqual(sol.equal.factor, 1.25)

    def test_two_point_obstruction(self):
        for eps in (.75, .1, .001):
            w = [[1., 1.-eps], [1., 1.+eps]]
            menu = Menu([0., 1.], np.eye(2), w, np.eye(2))
            s = menu.solve()
            self.assertAlmostEqual(s.optimal.factor, 2.-eps)
            self.assertAlmostEqual(s.independent_mix, 2.-eps)
            self.assertAlmostEqual(s.order, 1.)
            self.assertIsNone(menu.feasible(2.-eps-.00001))

    def test_tiny_high_probability_is_not_a_repeated_tie(self):
        # Relative prices differ by 1/4. For a mixed law with even tiny high
        # mass the same cell cannot be flat at both prices.
        p = np.array([[.3, .7-1.e-12, 1.e-12], [.7, .3, 0.]])
        menu = Menu([0., 1., 2.], p, [[1., 1., 1.], [1., 1., 1.25]], np.eye(2))
        np.testing.assert_array_equal(menu.support(np.array([0, 0]), np.array([0, 0])),
                                      [False, True])
        self.assertIsNone(menu.feasible(1.))
        self.assertAlmostEqual(menu.solve().optimal.factor, 2., places=8)
        self.assertAlmostEqual(menu.fixed([.5, .5]).factor, 2., places=8)
        # With both high probabilities exactly zero, a common tie is possible.
        p[:, 2] = 0.
        r = Menu([0., 1., 2.], p, [[1., 1., 1.], [1., 1., 1.25]], np.eye(2))
        self.assertIsNotNone(r.feasible(1.))

    def test_zero_minimum_and_median_interval(self):
        p = np.array([[.5, 0., .5], [0., 1., 0.]])
        menu = Menu([0., 2., 5.], p, [[1., 1., 1.], [1., 1., 2.]], np.eye(2))
        s = menu.solve()
        self.assertEqual(s.optimal.report[0], 2.)
        self.assertEqual(menu.free.minimum[0], 0.)
        self.assertAlmostEqual(s.optimal.factor, 1.)

    def test_helly_witness(self):
        args, lo, hi = block_case(5, 5, 1, .5)
        y, p, w, g, t = args
        actual = Menu(*args).solve()
        self.assertGreaterEqual(actual.optimal.factor, lo-1.e-8)
        self.assertLessEqual(actual.optimal.factor, hi+1.e-8)
        for j in range(5):
            m = Menu(y, p, np.delete(w, j, axis=0), g, t)
            self.assertAlmostEqual(m.solve().optimal.factor, 1., places=7)

    def test_normalization(self):
        for a in (-1., -.5, .5, 1.):
            s = Menu(*scale_case(.5, a, .025)).solve()
            self.assertGreaterEqual(s.optimal.factor, 20.-1.e-6)
            self.assertAlmostEqual(s.order, 1.)

    def test_exhaustive(self):
        rng = np.random.default_rng(162)
        for i in range(45):
            self.assertLess(trial(rng, i)["error"], 1.e-6)

    def test_sample_and_synthetic_audit(self):
        self.assertEqual(len(positions("cwa", "pilot", 1, 3, 80)), 80)
        ix = positions("chile", "full", 4, 5, 8000)
        self.assertEqual(len(np.unique(ix)), 128)
        rng = np.random.default_rng(42)
        data = rng.random((3, 5, 101))
        for k in (1, 2, 5):
            z = batch(data, 5., k, 0.)
            self.assertLessEqual(z["mixture_max"], 5./k+1.e-7)
            self.assertLessEqual(z["mixture_max"], z["uniform_max"]+1.e-7)
        self.assertEqual(z["uniform_affected"], 0)

    def test_invalid_menu(self):
        for price in ([[1., 1.], [1., .99]], [[1., 0.]], [[1., 1., 1.]]):
            with self.assertRaises(ValueError):
                Menu([0., 1.], np.eye(2), price, top(2, 1))
        with self.assertRaises(ValueError):
            Menu([0., 1.], np.eye(2), [[1., 1.]], [[0., 1.]])
        with self.assertRaises(ValueError):
            Menu([0., 1.], np.eye(2), [[1., 1.]], np.eye(2)).fixed([1., 1.])
