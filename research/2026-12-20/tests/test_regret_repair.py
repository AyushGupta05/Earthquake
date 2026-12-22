import unittest

import numpy as np

from experiments.ordered_regret import scan
from experiments.regret_repair import factor, solve, solve_envelope, top
from experiments.regret_repair_audit import INDICES, K, PRICES, audit
from experiments.regret_repair_checks import compare, example, random_test


class OrderedRepair(unittest.TestCase):
    def test_knots_and_internal_crossings(self):
        # First objective 1+|x-2| and last 1+|x| around their minima.
        s = solve_envelope([0., 1., 2.], [[[3., 2., 1.]], [[1., 1., 1.]], [[1., 2., 3.]]])
        np.testing.assert_allclose(s.ordered, 1.)
        self.assertAlmostEqual(s.ratio, 2.)
        z = solve_envelope([0., 1.], [[[0., 2.], [1., 0.]]])
        self.assertAlmostEqual(z.independent[0], 1./3.)
        self.assertAlmostEqual(z.ratio, 1.)

    def test_zero_on_either_side(self):
        a = [[[2., 1., 0.]], [[1., 2., 3.]]]
        b = [[[3., 2., 1.]], [[0., 0., 1.]]]
        self.assertEqual(solve_envelope([0., 1., 2.], a).ratio, 3.)
        self.assertEqual(solve_envelope([0., 1., 2.], b).ratio, 2.)
        c = [[[1., 0., 0.]], [[0., 0., 1.]]]
        self.assertEqual(solve_envelope([0., 1., 2.], c).ratio, 1.)
        with self.assertRaises(ValueError):
            solve_envelope([0., 1.], [[[1., 0.]], [[0., 1.]]])

    def test_multiple_inversions(self):
        for seed in range(8):
            rng = np.random.default_rng(seed)
            knots = np.arange(10, dtype=float)
            opt = rng.integers(0, 10, size=14)
            w = rng.uniform(.1, .5, size=len(opt))
            c = 1.+abs(opt[:, None]-knots)*w[:, None]
            p = solve_envelope(knots, c[:, None])
            f = 1.+max((x-y)/(1./w[i]+1./w[j]) for i, x in enumerate(opt)
                       for j, y in enumerate(opt) if i <= j)
            self.assertAlmostEqual(p.ratio, f)
            self.assertTrue(np.all(np.diff(p.ordered) >= 0.))

    def test_factor(self):
        for k in range(2, 11):
            self.assertEqual(factor(k, k), 1.)
            self.assertEqual(factor(k, 1), 1.)
            self.assertAlmostEqual(factor(2*k, k), 1.+(k-1)/(3*k+1))
        self.assertAlmostEqual(factor(3, 2), 8./7.)
        self.assertAlmostEqual(factor(9, 2), 8./7.)

    def test_sharp_top(self):
        for n, k in ((3, 2), (5, 2), (4, 3), (5, 3), (7, 5)):
            r = compare(*example(n, k, .25, -.33, 1.e-6))
            self.assertLess(r["gap"], 1.e-7)
            self.assertAlmostEqual(r["factor"], factor(n, k), places=4)

    def test_sharp_groups(self):
        for a in (-1., 0., 1.):
            r = compare(*example(4, 0, .5, a, 1.e-6))
            self.assertAlmostEqual(r["factor"], 1.5, places=4)

    def test_independent_lp(self):
        rng = np.random.default_rng(237)
        for j in range(24):
            t = random_test(rng, j)
            self.assertLess(t["gap"], 1.e-7)

    def test_zero_at_all_prices(self):
        p = np.full((5, 2), .5)
        s = solve([-1., 1.], p, [[1., 1.], [1., 2.]], top(5, 2))
        np.testing.assert_array_equal(s.ordered, [-1., 1.])
        self.assertEqual(s.ratio, 1.)
        with self.assertRaises(ValueError):
            s.price([0., 1.1])

    def test_actual_audit(self):
        p = np.zeros((5, 101))
        p[:, 30] = [.425, .60, 0., .5, .5]
        p[2, 10] = .55
        p[:, 40] = 1.-p.sum(axis=1)
        j = np.flatnonzero(INDICES == 25)[0]
        self.assertEqual(PRICES[j, -1, 25], K[-1])
        a = scan(p[None], [INDICES[j]], K)
        r = audit(p, j, False, a[0, 0, :, 0, 2])
        self.assertGreater(r["drop"], 0.)
        self.assertGreater(r["ratio"], 1.)
        self.assertLess(r["ratio"], r["running_ratio"])

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            solve_envelope([0., 1., 2.], [[[0., 1., 0.]]])
        with self.assertRaises(ValueError):
            solve_envelope([0., 0.], [[[1., 1.]]])
        with self.assertRaises(ValueError):
            solve([0., 1.], [[.5, .5]], [[1., 1.]], [[0.]])
        with self.assertRaises(ValueError):
            top(2, 3)
        with self.assertRaises(ValueError):
            top(50, 22)
