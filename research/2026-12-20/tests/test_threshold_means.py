import unittest

import numpy as np

from experiments import threshold_examples as ex
from experiments import threshold_means as tm


class TestThresholdMeans(unittest.TestCase):
    def test_population(self):
        rng = np.random.default_rng(13)
        for n in (2, 4, 23, 54):
            x = np.cumsum(rng.uniform(.01, .2, n))
            p = np.vstack([np.eye(n), rng.dirichlet(np.ones(n), 35)])
            for t in (x[n//2], x[-1]):
                for k in (1.25, 3., 16.):
                    m = tm.profile(x, p, t, k)
                    dec = tm.decode(x, *m, t, k)
                    np.testing.assert_allclose(dec.call, ex.expected(p, np.maximum(x[:, None]-x, 0.)),
                                               atol=5.e-13, rtol=0.)
                    # At Y=T almost surely the recovered probability is immaterial.
                    real = p[:, x >= t].sum(axis=1)
                    keep = p[:, dec.cut] != 1.
                    np.testing.assert_allclose(dec.survival[keep], real[keep], rtol=0., atol=1.e-10)
                    ordinary, high = dec.losses()
                    err = abs(x[:, None]-x)
                    np.testing.assert_allclose(ordinary, ex.expected(p, err), atol=1.e-10)
                    np.testing.assert_allclose(high[keep], ex.expected(p[keep]*(x >= t), err),
                                               atol=1.e-10)
                    prices = rng.uniform(0., 30., len(p))
                    a = dec.choose(prices)
                    truth = ex.expected(p*(1.+prices[:, None]*(x >= t)), err)
                    np.testing.assert_allclose(truth[np.arange(len(p)), np.searchsorted(x, a)],
                                               truth.min(axis=1), atol=1.e-11)

    def test_noisy_reports(self):
        rng = np.random.default_rng(91)
        x = np.array([-2., -1., -.8, -.001, 0., .1, 1.])
        for delta in (1.e-6, .001, .01, .3, 15.):
            for k in (2., 4., 10.):
                report = ex.evaluate("test", x, rng.dirichlet(np.full(len(x), .2), 64),
                                     0., k, delta, rng)
                self.assertLessEqual(report["excess"], 2.e-10)

    def test_singular(self):
        for n in (2, 7, 21, 40):
            a = ex.ambiguity(2.**-n)
            self.assertGreater(a["reverse"], .05)
            self.assertGreaterEqual(a["lower"], .04-1.e-13)
            b = ex.shells(n)
            self.assertAlmostEqual(b["w1"]/b["scale"], n/2.)
            self.assertLessEqual(b["reverse"], 1.e-15)

    def test_conflicting_profiles(self):
        x = np.arange(-2., 3.)
        m = np.array([[2., -1., 2., -1.], [1., 0., 0., -1.], [2., -1., .5, .5]])
        r = tm.decode(x, [0., 0., 0.], m, [-1., 0., .5], 0.)
        self.assertTrue(np.all((r.survival >= 0.) & (r.survival <= 1.)))
        self.assertEqual(r.survival[1], .5)
        self.assertTrue(np.isfinite(r.choose([1., 10., 1.])).all())

    def test_symmetry_at_cut(self):
        x = np.array([-1., 0., 1.])
        p = np.array([[.6, .25, .15]])
        a = tm.profile(x, p, 0.)
        self.assertAlmostEqual(a[1][0, 0], 0.)
        self.assertLess(a[2][0], -.5)
        self.assertAlmostEqual(tm.decode(x, *a, 0.).survival[0], .4)

    def test_inputs(self):
        x = np.array([0., 1., 2.])
        valid = tm.profile(x, [[.25, .25, .5]], 1.)
        for t in (0., .25, 3., np.nan):
            with self.assertRaises(ValueError):
                tm.decode(x, *valid, t)
        for p in ([.25, .25, .25], [-.1, .6, .5], [.5, np.nan, .5]):
            with self.assertRaises(ValueError):
                tm.profile(x, [p], 1.)
        for xx in ([0., 1., .5], [0., 1., 1.], [0., 1.], [0., np.inf, 2.]):
            with self.assertRaises(ValueError):
                tm.decode(xx, *valid, 1.)
        for k in (1., .5, np.inf):
            with self.assertRaises(ValueError):
                tm.decode(x, *valid, 1., k)
        with self.assertRaises(ValueError):
            tm.decode(x, *valid, 1.).choose(-1.)
        with self.assertRaises(ValueError):
            tm.decode(x, [1.], [[1., 2.]], [np.nan], 1.)
