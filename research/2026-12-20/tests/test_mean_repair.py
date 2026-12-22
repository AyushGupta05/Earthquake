import unittest

import numpy as np

from experiments import mean_repair as mr, repair_checks as checks
from experiments.mean_intervals import grid


class TestCoherent(unittest.TestCase):
    def test_lp(self):
        rng = np.random.default_rng(9)
        x = np.array([-2., -.35, -.1, 0., .45, 1., 2.])
        for m in (-1., 0., 1.):
            for p in (0., .23, .79, 1.):
                row = checks.trial(x, 3, m, rng.normal(size=7), p)
                self.assertLess(row["high_error"], 1.e-8)
                self.assertLess(row["low_error"], 1.e-8)
                self.assertLess(row["radius_error"], 1.e-8)

    def test_identity(self):
        x = np.array([[-1., 0., 1.]]*4)
        p = np.array([[1., 0., 0.], [0., 1., 0.], [.3, .2, .5], [0., 0., 1.]])
        m = (x*p).sum(axis=1)
        c = (np.maximum(x[:, None, :]-x[:, :, None], 0.)*p[:, None, :]).sum(axis=2)
        for s in (p[:, 2], p[:, 2]+p[:, 1]):
            obj = mr.repair(x, np.ones(len(p), dtype=int), m, c, s)
            np.testing.assert_allclose(obj.survival, s, rtol=0., atol=1.e-14)
            for y in (obj.shaped, obj.lower, obj.upper):
                np.testing.assert_allclose(y, c, rtol=0., atol=1.e-14)

    def test_discount(self):
        x = np.array([[-1., 0., 1.]])
        obj = mr.repair(x, [1], [.2], [[1.2, .4, 0.]], [.1])
        # H=0.6. Upper endpoint condition forces .4-delta <= .1+delta/.6.
        self.assertAlmostEqual(obj.radius[0], .1125)
        self.assertAlmostEqual(obj.survival[0], .2875)
        self.assertAlmostEqual(obj.lower[0, 1], .2875)

    def test_batch(self):
        rng = np.random.default_rng(88)
        anchor = rng.uniform(2., 7., 124)
        anchor[:5] = (5., 5.5, 4.75, 4., 3.)
        x, i = grid(anchor, 5.)
        s = rng.uniform(size=len(i))
        obj = mr.repair(x, i, rng.normal(size=len(i)), rng.normal(size=x.shape), s)
        self.assertLess(mr.violations(obj, s), 1.e-10)
        for blend in (0., .5, 1.):
            d = obj.decision(anchor, blend)
            self.assertTrue(all(np.min(v) > -1.e-10 for v in d.losses()))
            self.assertTrue(np.all(np.isfinite(d.menu())))

    def test_invalid(self):
        x = np.array([[-1., 0., 1.]])
        for t, j, m, a, p in ((x, [1], [.1], x, [-.1]), (x, [0], [0.], x, [1.]),
                              (x, [1], [1.1], x, [.5]), (x, [1], [0.], x, [np.nan]),
                              (x, [1.], [0.], x, [.5]), (x[:, ::-1], [1], [0.], x, [.1]),
                              (x, [1], [0.], x[:, :2], [.1]), (x, [1], [0.], x, [.1, .2]),
                              (np.array([[-1., -1., 1.]]), [1], [.1], x, [.5])):
            with self.assertRaises(ValueError):
                mr.repair(t, j, m, a, p)
