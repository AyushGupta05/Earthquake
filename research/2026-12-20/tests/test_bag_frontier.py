import unittest

import numpy as np

from experiments.bag_checks import defect, graph, trial
from experiments.bag_frontier import Frontier, Order, sample


class Groups(unittest.TestCase):
    def setUp(self):
        self.cells = np.arange(3)
        self.groups = np.array([0, 0, 1])
        self.weights = np.ones(3)
        self.b = np.r_[0., 1., 1.]
        self.high = self.b == 1.
        self.sample = self.cells, self.groups, self.weights, self.b, self.high

    def test_permutation(self):
        f = Frontier(Order(3), *self.sample, 1.)
        for g in (np.r_[1., .5, .5], np.r_[.5, 1., .5]):
            point = f.value(g)
            self.assertAlmostEqual(point.ordinary, 0.)
            self.assertAlmostEqual(point.high, 1./3.)
        self.assertGreater(defect(f), .1)
        restricted = Frontier(Order(3, [(0, 1)]), *self.sample, 1.)
        self.assertLess(defect(restricted), 1.e-10)

    def test_linear_programs(self):
        for seed in (5, 7, 10, 14, 37, 64):
            self.assertLessEqual(trial(seed)["error"], 1.e-9)
            result = graph(seed)
            self.assertAlmostEqual(result["cut"]*.5, result["discrepancy"])

    def test_ratio(self):
        # One cell has a unit high benefit but loses two units for each unit earned.
        f = Frontier(Order(2), [0, 1, 1], [0, 1, 2], [1., 1., 3.],
                     [1., 1., 0.], [False, True, False], 0.)
        fit = f.fit()
        self.assertEqual(fit.status, "fit")
        np.testing.assert_allclose(fit.point.g, [1., 1./3.])
        self.assertAlmostEqual(fit.lower, 1./3.)
        self.assertAlmostEqual(fit.upper, fit.lower)

    def test_weighted_equivalence(self):
        rng = np.random.default_rng(4729)
        r = rng.normal(size=500)
        u = np.maximum(r, np.minimum(r+rng.normal(size=500), 1.))
        y = rng.normal(size=500)
        y[0] = 2.
        w = rng.random(500)
        seen, m, b, h = sample(r, u, y, 1., w)
        poset = Order(4, [(0, 1), (2, 3)])
        cell = rng.integers(0, 4, len(y))
        group = rng.integers(0, 7, len(y))
        f = Frontier(poset, cell[seen], group[seen], m, b, h, 0.)
        g = np.r_[0., .7, .2, 1.]
        q = r+(u-r)*g[cell]
        gain = w*(abs(y-r)-abs(y-q))
        self.assertAlmostEqual(gain.sum(), m.sum()*f.value(g).ordinary)
        self.assertAlmostEqual(gain[y >= 1.].sum(), m.sum()*f.value(g).high)

    def test_degenerate(self):
        f = Frontier(Order(1), [0], [0], [2.], [0.], [False], .5)
        self.assertEqual(f.fit().status, "no_ordinary")
        e = Frontier(Order(1), [0], [0], [2.], [.5], [False], .5)
        self.assertEqual(e.fit().status, "no_high")
        self.assertEqual(e.fit().point.g[0], .5)

    def test_ties(self):
        f = Frontier(Order(2), [0, 0], [1, 1], [1., 1.], [0., 1.], [False, True], 1.)
        np.testing.assert_array_equal(f.support(1., 0.)[0].g, [1., 1.])
        np.testing.assert_array_equal(f.support(1., 0., False)[0].g, [0., 0.])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Frontier(Order(1), [0], [0], [1.], [.5], [True], .1)
        with self.assertRaises(ValueError):
            Order(3, [(0, 1)]).check([1., .9, .8])
        with self.assertRaises(ValueError):
            Order(15)
        with self.assertRaises(ValueError):
            sample([1.], [3.5], [1.], 2., [1.])
        with self.assertRaises(ValueError):
            Frontier(Order(3), *self.sample, 1.1)
