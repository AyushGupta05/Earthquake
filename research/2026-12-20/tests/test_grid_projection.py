from types import SimpleNamespace
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import budget_replay, grid_projection as policy, pool_projection as prev
from experiments.local_direction import scale_grid
from experiments.spectral import NAMES
from experiments.shortfall_projection import TOL


class TestGridProjection(unittest.TestCase):
    def test_resolution(self):
        for v, k in [([.1, .3], 10.), ([.1, .21], 100.), ([.345], 1000.),
                     ([.3451], 0.)]:
            self.assertEqual(scale_grid(np.array(v)), k)
        x = np.arange(3, dtype=float)
        a, m, h = policy.points(x, x+.23, x+.34, .25, 10.)
        for z, b in zip((a, m, h), (.1, .2, .3), strict=True):
            np.testing.assert_allclose(z, x+b)
        with self.assertRaises(ValueError):
            policy.points(x, x, x, .25, 3.)
        with self.assertRaises(ValueError):
            policy.points(x, x, x[:1], .25, 0.)

    def test_anchor_and_order(self):
        n = 180
        ix = np.arange(n)
        a = np.zeros(n)
        b = np.ones(n)
        for y, expected in ((a, .2), (b, 1.)):
            rules, checks = policy.project(a, .5*b, b, y, b, ix % 3, .6, ix, 10.)
            q = policy.evaluate(a, .5*b, b, 10., rules)
            self.assertLessEqual(max(c["achieved"] for c in checks), TOL)
            np.testing.assert_allclose(q[policy.PRIMARY], expected, atol=TOL)
            np.testing.assert_allclose(q[policy.CHECK], .2)
            np.testing.assert_allclose(q["P248_quarter_raw"], .25)

    def test_continuous_identity(self):
        rng = np.random.default_rng(648)
        g = np.arange(170)
        p, m, h, y = rng.random((4, len(g)))
        rules, _ = policy.project(p, m, h, y, np.ones(len(g)), g % 3, .8, g, 0.)
        q = policy.evaluate(p, m, h, 0., rules)
        np.testing.assert_allclose(q["P248"], q["P248_continuous"], atol=TOL)
        np.testing.assert_allclose(q["P248_zero"], q["P248_old"], atol=TOL)
        np.testing.assert_array_equal(q["P248_pool"], p)
        self.assertTrue(np.all(abs(q["P248"]-h) <= .75*abs(p-h)+TOL))

    def test_forecast(self):
        rng = np.random.default_rng(5430)
        n, m = 358, 17
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:],
                               weights=rng.uniform(.2, 2., n))
        signals = [rng.normal(size=u) for u in [(n+m, 4), (n+m, 3, len(NAMES)), (n+m, 3, 7)]]
        def bank(size):
            a = rng.uniform(2., 6., (size, 3))
            return rng.uniform(size=(size, 3, 101)), a, a+.01
        args = ("geofon", role, bank(n), bank(m), signals, np.round(rng.uniform(2., 8., n), 1),
                np.arange(n)//3, 1)
        with threadpool_limits(1):
            q, logs, checks, err = budget_replay.predict(*args, batch=7, recipe=policy)
            baseline = budget_replay.predict(*args, batch=m, recipe=prev)[0]
        self.assertEqual(set(q), set(policy.METHODS))
        self.assertEqual(len(logs), len(policy.METHODS))
        self.assertEqual({r["grid"] for r in logs}, {10.})
        self.assertEqual(len(checks), len(policy.CONFIG))
        self.assertLessEqual(max(u["achieved"] for u in checks), TOL)
        self.assertLessEqual(err, 1.e-9)
        for new, old in policy.MATCH.items():
            np.testing.assert_allclose(q[new], baseline[old], atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(q["P248_quarter_raw"], baseline["P246_quarter"])


if __name__ == "__main__":
    unittest.main()
