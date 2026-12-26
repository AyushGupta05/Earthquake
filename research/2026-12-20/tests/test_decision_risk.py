import unittest

import numpy as np

from experiments import decision_risk as r
from experiments.projection import UniformBins


class RiskComparisons(unittest.TestCase):
    def test_block_bound(self):
        v = np.array([[2., 1.], [3., 1.], [2., 1.]])
        y, w, g = np.array([2., 3., 0.]), np.array([1., 2., 1.]), np.array([1, 1, 7])
        a = r.losses(v, y, w, g, 3.)
        np.testing.assert_allclose(a.ordinary, [.5, 1.5])
        np.testing.assert_allclose(a.high, [0., 2.])
        np.testing.assert_allclose(a.p, [np.exp(-16./(2*26.)), 1.])
        b = r.losses(v, y, w*15, np.arange(3), 3.)
        np.testing.assert_allclose(b.p, [np.exp(-16./(2*18.)), 1.])
        np.testing.assert_allclose(r.losses(v, 0.*y, w, g, 0.).p, 1.)

    def test_fixed_split_and_order(self):
        group = np.repeat(np.arange(7), 3)
        u = r.halves(group)
        self.assertEqual(u.sum(), 9)
        self.assertTrue((u == r.halves(group[::-1])[::-1]).all())
        self.assertFalse(set(group[u]) & set(group[~u]))
        z = r.Loss(np.array([1., 2., 3., 4., 3.]), np.array([4., 2., 1., 4., 1.]),
                   np.zeros(5), np.array([.01, .03, .02, .001, 1.]))
        v = r.Loss(z.ordinary, z.high, z.delta, np.array([.01, .01, .05, .001, 1.]))
        self.assertEqual(r.sequence(z, v), ([0], [0, 2, 1]))

    def test_stop_and_fallback(self):
        y = np.ones(120)
        g = np.arange(120)
        cal = {k:np.zeros(120) for k in r.MENU}
        cal["mix"] = y
        for count, expected in [(4, ("mix", "pool", "pool")), (120, ("mix",)*3)]:
            picks, _ = r.choose({k:a[:count] for k, a in cal.items()}, y[:count],
                                y[:count], g[:count], 1.)
            self.assertEqual(tuple(picks.values()), expected)
        picks, log = r.choose(cal, y, y, g, 2.)
        self.assertEqual(set(picks.values()), {"pool"})
        self.assertTrue(all(row["missing_high"] for row in log))
        picks, _ = r.choose(cal, y, y, np.zeros_like(g), 1.)
        self.assertEqual(picks["pareto"], "pool")
        self.assertEqual(picks["bonferroni"], "pool")

    def test_incumbent_and_ties(self):
        y = np.r_[np.zeros(12), 2., 2.]
        cal = {k:np.zeros(14) for k in r.MENU}
        cal["mix"] = np.ones(14)
        cal["LDS"] = cal["plain"] = y.copy()
        plans, _ = r.choose(cal, y, np.ones(14), np.arange(14), 1.)
        self.assertEqual(plans["empirical"], "plain")
        cal["plain"] = cal["LDS"] = np.ones(14)
        plans, _ = r.choose(cal, y, np.ones(14), np.arange(14), 1.)
        self.assertNotEqual(plans["empirical"], "mix")
        with self.assertRaises(ValueError):
            r.choose(cal, y, -np.ones(14), np.arange(14), 1.)

    def test_tilt(self):
        f = UniformBins(np.array([[.8, .2]]), lower=0., width=1.)
        points = r.tilts(f, 1.)
        self.assertEqual(len(points), 16)
        self.assertAlmostEqual(points["tilt_04"][0], 1.)
        self.assertTrue(np.all(np.diff(np.vstack(list(points.values())), axis=0) > 0.))
