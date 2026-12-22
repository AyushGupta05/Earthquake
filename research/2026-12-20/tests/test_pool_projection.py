from types import SimpleNamespace
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import budget_replay, class_projection as old, pool_projection as policy
from experiments.spectral import NAMES
from experiments.shortfall_projection import TOL


class TestPoolAnchor(unittest.TestCase):
    def test_both_references(self):
        z = np.arange(40.).reshape(10, 4)
        np.testing.assert_array_equal(policy.swap(policy.swap(z)), z)
        r, h = policy.endpoints(z, {"mix": (-1, 1, .25), "pool": (-1, 1, .25)})
        np.testing.assert_array_equal(r["mix"], z[:, 0])
        np.testing.assert_array_equal(r["pool"], z[:, 1])
        np.testing.assert_array_equal(h["mix"], z[:, 0]+.25)
        np.testing.assert_array_equal(h["pool"], z[:, 1]-.25)

    def test_no_change_and_projection_order(self):
        n = 150
        s = np.arange(n)
        z = np.broadcast_to([1., 0., .5, .25], (n, 4))
        plans = {"mix": (3, 3, 0.), "pool": (1, 1, 0.)}
        rules, checks = policy.project(z, plans, np.zeros(n), np.ones(n),
                                        s % 3, .5, s)
        p = policy.report(z, plans, rules)
        self.assertLessEqual(max(c["achieved"] for c in checks), TOL)
        np.testing.assert_allclose(p[policy.PRIMARY], 0., atol=TOL)
        np.testing.assert_allclose(p[policy.CHECK], .25)
        np.testing.assert_allclose(p["P246_twice"], 0., atol=TOL)
        np.testing.assert_allclose(p["P246_average"], .125, atol=TOL)
        np.testing.assert_allclose(p["P246_plain"], 1.)
        np.testing.assert_allclose(p["P246_quarter"], .25)

    def test_same_anchor(self):
        rng = np.random.default_rng(133)
        z = rng.random((180, 5))
        z[:, 0] = z[:, 1]
        plans = dict.fromkeys(("mix", "pool"), (3, 4, .4))
        g = np.arange(len(z))
        rules, _ = policy.project(z, plans, rng.random(len(z)), rng.random(len(z)),
                                  g % 3, .7, g)
        out = policy.report(z, plans, rules)
        for k in ("P246_old", "P246_price", "P246_protect", "P246_average"):
            np.testing.assert_allclose(out[k], out[policy.PRIMARY], atol=TOL, rtol=0.)

    def test_forecast_identity(self):
        rng = np.random.default_rng(1230)
        n, m = 343, 13
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:],
                               weights=rng.uniform(.2, 2., n))
        signals = [rng.normal(size=u) for u in [(n+m, 4), (n+m, 3, len(NAMES)), (n+m, 3, 7)]]
        def bank(size):
            a = rng.uniform(2., 6., (size, 3))
            return rng.uniform(size=(size, 3, 101)), a, a+.01
        args = ("geofon", role, bank(n), bank(m), signals, rng.uniform(2., 8., n),
                np.arange(n)//3, 2)
        with threadpool_limits(1):
            q, logs, checks, err = budget_replay.predict(*args, batch=6, recipe=policy)
            baseline = budget_replay.predict(*args, batch=m, recipe=old)[0]
        self.assertEqual(set(q), set(policy.METHODS))
        self.assertEqual(len(logs), len(policy.METHODS))
        self.assertEqual(len(checks), len(policy.CONFIG))
        self.assertLessEqual(max(u["achieved"] for u in checks), TOL)
        self.assertLessEqual(err, 1.e-9)
        np.testing.assert_allclose(q[policy.CHECK], baseline["P245"], atol=1.e-10, rtol=0.)
