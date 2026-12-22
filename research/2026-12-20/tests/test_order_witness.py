"""Independent checks of P208 examples and witnesses."""
import unittest

import numpy as np
from scipy.spatial import ConvexHull

from experiments import order_witness as ow
from experiments.conditional_cuts import Game, solve


class TestOrderWitness(unittest.TestCase):
    def test_distance(self):
        p = [[1., -1.], [-1., 1.], [-.7, -.7]]
        d, a = ow.normal(p, [1., 1.])
        self.assertAlmostEqual(d, 1.)
        np.testing.assert_allclose(a, [.5, .5])
        self.assertLess(ow.normal(p, [0., 0.])[0], 1.e-10)
        with self.assertRaises(ValueError):
            ow.witness(p, p)

    def test_ordered_boxes(self):
        f, s = [[-1.], [0.]], [[-1.], [1.]]
        self.assertEqual(ow.values(f, s, [1.], [1.], [2.]), (.5, 1.))
        self.assertEqual(ow.values(s, f, [1.], [1.], [2.]), (.5, .5))
        self.assertAlmostEqual(ow.witness(f, s, 1, 1)["gap"], .5)

    def test_link_required(self):
        with self.assertRaises(ArithmeticError):
            ow.values([[-1.]], [[1.]], [1.], [1.], [1.])
        with self.assertRaises(ValueError):
            ow.values([[0.]], [[1.]], [1.], [1.], [1.5])
        with self.assertRaises(ValueError):
            ow.values([[0.]], [[1.]], [0.], [1.], [1.])
        with self.assertRaises(ValueError):
            ow.normal([[2.]], [1.])

    def test_h_representation(self):
        v = np.array([[1., -1., 0.], [-1., 1., .5], [0., 0., 1.], [.2, -.5, -.5],
                      [-.2, .5, -.3], [0., 0., 0.]])
        h = ConvexHull(v).equations
        for reflect in (False, True):
            w = ow.witness(v, v, 0, 1, reflect)
            problem = Game([0., .5, 1.], w["anchor"] <= np.arange(2)[:, None],
                           w["weights"], w["score"], h[:, :-1], -h[:, -1])
            for linked in (False, True):
                got, x, _ = solve(problem, linked)
                self.assertAlmostEqual(got, w["linked" if linked else "separate"])
                self.assertGreaterEqual(solve(problem, evaluate=x), got-1.e-7)
            self.assertGreater(w["gap"], w["bound"])

    def test_discontinuity(self):
        self.assertAlmostEqual(ow.thin(0.)["gap"], 0.)
        for e in (.5, .1, .01):
            a = ow.thin(e)
            self.assertAlmostEqual(a["gap"], (1.-e)**2/3.)

    def test_grid(self):
        for i in range(3):
            for v in (False, True):
                for m in (False, True):
                    row = ow.random_trial(i, v, m)
                    self.assertGreaterEqual(row["gap"], row["bound"])
