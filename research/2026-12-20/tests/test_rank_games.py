import unittest

import numpy as np

from experiments import rank_checks as proof
from experiments.rank_games import Problem, Rule, Band, solve


class TestRankGames(unittest.TestCase):
    def test_order_loss(self):
        p = proof.obstruction()
        z = solve(p)
        self.assertEqual(z.independent, 0.)
        self.assertAlmostEqual(z.value, 1.)
        self.assertAlmostEqual(proof.direct(p)[0], 1.)
        np.testing.assert_allclose(z.point, [1., 0.])

    def test_balancing_ties(self):
        p = Problem([[0, 1], [0, 1]], [1, 0], [1, 3], [.5, -.5], 0., Band.unrestricted(1))
        z = solve(p)
        np.testing.assert_allclose(z.point, [0., 1./3.])
        self.assertAlmostEqual(z.value, 1.)
        self.assertAlmostEqual(z.rule.mix[0], 1./3.)
        x = z.rule.predict(p.knots[1:], [0.], [-.5])
        self.assertAlmostEqual(x[0], 1./3.)
        self.assertAlmostEqual(p.worst(z.point), z.value)

    def test_fully_private(self):
        q = np.tile([-1., -.75, -.7, 1.], (5, 1))
        p = Problem(q, np.zeros(5), np.ones(5), [-2., -1., .9, 1., 2.], 1.,
                    Band.unrestricted(3))
        z = solve(p)
        self.assertEqual(z.value, 2.)
        np.testing.assert_allclose(z.point, [1., 1., 0., -1., -1.])

    def test_known_cdf(self):
        p = Problem([[0, 1, 2], [1, 2, 4]], [2., 1.], [1., 1.], [0., -.75], 0.,
                    Band([.3, .7], [.3, .7]))
        z = solve(p)
        np.testing.assert_allclose(z.point, [1., 4.])
        np.testing.assert_allclose(z.rule.law, [.3, .4, .3])
        self.assertAlmostEqual(z.value, proof.direct(p)[0])

    def test_band(self):
        a = Band([.3, .3, .6], [.3, .8, .9])
        mass, l, r = a.intervals()
        np.testing.assert_allclose(mass, [.3, .3, .2, .1, .1])
        np.testing.assert_equal(l, [0, 1, 1, 2, 3])
        np.testing.assert_equal(r, [0, 2, 3, 3, 3])

    def test_band_against_full_scan(self):
        for seed in range(5):
            p = proof.scenario(seed, 3, 8, 60)
            x = p.anchor[::-1]
            g = p.gains(x)
            l, u = p.band.lower, p.band.upper
            knots = np.unique(np.r_[0., l, u, 1.])
            value = 0.
            for a, b in zip(knots[:-1], knots[1:]):
                v = (a+b)/2.
                value += (b-a)*np.min(g[np.sum(u < v):np.sum(l < v)+1])
            self.assertAlmostEqual(value, p.worst(x))

    def test_direct(self):
        for i in range(4):
            for mode in range(8):
                r = proof.test_case(i, mode)
                self.assertLess(r["gap"], 1.e-8)
                self.assertLess(r["point"], 1.e-12)
            self.assertLess(proof.derivative(i)["error"], 1.e-7)

    def test_tied_anchors_and_knots(self):
        p = Problem([[0., 0., 1.], [0., 1., 1.], [0., .2, 1.]],
                    [0., 1., .2], [1., 2., 3.], [-.5, .5, 0.], [0., .1, .2],
                    Band.unrestricted(2))
        z = solve(p)
        x = z.rule.predict(p.knots, p.anchor, p.score, p.private)
        np.testing.assert_allclose(x, z.point)
        self.assertAlmostEqual(z.value, proof.direct(p)[0])

    def test_broken_inputs(self):
        with self.assertRaises(ValueError):
            Band([.2, .1], [.5, .6])
        with self.assertRaises(ValueError):
            Band([.2], [.1])
        with self.assertRaises(ValueError):
            Rule([-1., 1.], [0., 0.])
        with self.assertRaises(ValueError):
            Problem([[0, 1]], [0], [0], [0], 0., Band.unrestricted(1))
        with self.assertRaises(ValueError):
            Problem([[0, 1]], [0], [1], [0], 0., Band.unrestricted(2))
        z = solve(proof.obstruction())
        with self.assertRaises(ValueError):
            z.rule.predict([[0., 1.]], [0.], [1.])
        with self.assertRaises(ValueError):
            z.rule.predict([[0., 2., 1.]], [0.], [1.])
        with self.assertRaises(ValueError):
            z.rule.predict([[0., 1., 2.]], [0.], [1.], 1.1)
