import unittest
from fractions import Fraction

import numpy as np

from experiments.design_checks import action_optimum, coordinate_trial, menu_trial
from experiments.price_design import Coordinates, cost_rows, design, interval, equally_spaced


class PriceChecks(unittest.TestCase):
    def test_interval(self):
        c, weights = interval(.5, 1.)
        self.assertEqual(c, 2.5)
        np.testing.assert_allclose(weights, [.2, .8, .4])
        self.assertEqual(interval(0., 1.)[0], 4.)
        for x in ([], [.2, .2], [-1., 0.], [np.nan], [.2, .1], [[.3]]):
            with self.assertRaises(ValueError):
                design(x)
        with self.assertRaises(ValueError):
            equally_spaced(0)

    def test_cost_rational(self):
        for n in range(1, 15):
            w = [Fraction(1)]+[Fraction(2*(n-1), n*n)]*(n-1)+[Fraction(1)]
            t = [Fraction(i, n) for i in range(n+1)]
            for j, tj in enumerate(t):
                for k, tk in enumerate(t):
                    self.assertGreaterEqual(sum(w[i]*abs(tk-t[i]) for i in range(
                        min(j, k), max(j, k)+1)), (tj-tk)**2)
            self.assertEqual(sum(w), 2+2*Fraction(n-1, n)**2)
            phi = design(t)
            self.assertAlmostEqual(phi.cost, float(sum(w)), places=9)
            self.assertAlmostEqual(phi.lower, float(sum(w)), places=9)
            self.assertAlmostEqual(phi.cost, action_optimum(np.array(t, float)), places=9)
            np.testing.assert_allclose(equally_spaced(n), np.array(w, float))

    def test_nonuniform(self):
        self.assertAlmostEqual(design([.75]).cost, .75)
        t = [.07, .42, .8, .99]
        r, c = cost_rows(t)
        phi = design(t)
        self.assertGreaterEqual((r@phi.masses-c).min(), -1.e-12)
        self.assertLessEqual((r.T@phi.dual).max(), 1.+1.e-12)
        for i in (0, -1):
            without = phi.masses.copy()
            without[i] = 0.
            self.assertGreater(np.max(c-r@without), .5)
        self.assertAlmostEqual(action_optimum(np.array(t)), phi.cost, places=9)

    def test_bad_order(self):
        for w in ([[1., 2.], [2., 1.]], [[.5, -.1]], [[0., 0.]], [[1., 0., 1.]],
                  [[1., 0., 1.], [1., 1., 1.]], [1.]):
            with self.assertRaises(ValueError):
                Coordinates(w)
        p = Coordinates([[2., 1.], [1., 2.]])
        with self.assertRaises(ValueError):
            p.encode([[.2, .1], [.6, .2]], [0, 1])
        with self.assertRaises(ValueError):
            p.decode([.9, .1], [0, 1])
        with self.assertRaises(ValueError):
            p.decode([.5, .3], [1, 0])
        with self.assertRaises(ValueError):
            p.decode([.6, 1.3], [0, 1])
        with self.assertRaises(ValueError):
            p.actions([.6, .7], [0, 1], [0., .4])

    def test_zero_ties(self):
        w = Coordinates([[1., 0., 0.], [0., .3, .7]])
        # At a null region, the canonical representative can change a policy.
        p = w.decode([.5, 0.], [0, 1])
        np.testing.assert_allclose(p, [[.5, 1.], [0., 0.], [0., 0.]])
        w = Coordinates([[2., 1.], [2., 1.]])
        u = w.encode([[0., 0.], [1., 1.]], [0, 1])
        np.testing.assert_allclose(w.decode(u, [0, 1]), [[.5, .5], [0., 0.]])
        np.testing.assert_allclose(w.actions(u, [0, 1], [0., .4, 1.]), [.5, 1.])

    def test_regret_limits(self):
        # Y is either 0 or 1 with probability 1/2. Being late on (.5, .5+h]
        # gives a linear excess at the right endpoint and a triangular integral.
        c, z = interval(.5, 1.)
        for h in (.2, .1, .01, .0001):
            average = z[1]*h*h/2.
            self.assertAlmostEqual(h*h/average, c)
            # Replacing the two joint risks by conditional means doubles them.
            self.assertGreater((2.*h)**2, c*(2.*average))
        # A crossed policy has no uniform bound. A non-atomic single price may
        # be changed without altering the average under the candidate design.
        self.assertGreater((.8-.5)**2, c*0.)

    def test_independent_examples(self):
        rng = np.random.default_rng(74)
        for i in range(8):
            coordinate_trial(rng, i)
            menu_trial(rng, 21+i, 6)
