from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import budget_replay, class_projection as cp, projection_replay as prior
from experiments.shortfall_projection import TOL
from experiments.spectral import NAMES


class TestClassProjection(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9745)
        self.limit = threadpool_limits(1)

    def tearDown(self):
        self.limit.restore_original_limits()

    def test_exhaustive_shifts(self):
        n = 8
        for j in range(65):
            groups = self.rng.integers(4, size=n)
            high = self.rng.random(n) > .3
            ratio = (1., 1.25, 2.)[j % 3]
            w = self.rng.random(n)
            c = cp.Classes(high, w, groups)
            d = self.rng.normal(size=n)
            for key in c.names("both"):
                base = c.mass[key]
                for unit, g in [("record", np.arange(n)), ("sequence", c.group)]:
                    factors = np.array(list(product([1., ratio], repeat=g.max()+1)))[:, g]
                    gains = (factors*(d*base)).sum(axis=1)
                    witness = c.adverse(key, d, ratio, unit)
                    self.assertAlmostEqual(witness.sum(), 1.)
                    self.assertEqual(np.dot(witness, d) > 0., gains.max() > 0.)
                    active = base > 0.
                    s = witness[active]/base[active]
                    self.assertLessEqual(s.max()/s.min(), ratio+1.e-12)

    def test_split_sequence(self):
        c = cp.Classes(np.array([1, 0, 1, 1, 0, 0], bool), np.arange(1., 7.),
                       np.array([2, 2, 2, 5, 5, 2]))
        np.testing.assert_allclose(c.mass["equal_high"], [.125, 0., .375, .5, 0., 0.])
        np.testing.assert_allclose(c.mass["equal_low"], [0., .125, 0., 0., .5, .375])

    def test_no_high_or_low(self):
        n = 45
        for flag in (False, True):
            y = np.ones(n) if flag else np.zeros(n)
            c = cp.Classes(y > .5, np.ones(n), np.arange(n))
            self.assertEqual(len(c.names("both")), 2)
            self.assertEqual(len(c.names("low")), int(not flag))
            scale, rules, checks = cp.project(1.-y, y, 3.*y, y, np.ones(n),
                                              np.arange(n) % 3, .5, np.arange(n))
            self.assertGreater(scale, 0.)
            self.assertEqual(len(rules), len(cp.METHODS))
            self.assertLessEqual(max(a["achieved"] for a in checks), TOL)

    def test_nested_constraints_and_costs(self):
        rng = self.rng
        n = 360
        y = rng.uniform(1., 6., n)
        groups = np.arange(n)//5
        r, w = y+rng.normal(size=n), rng.random(n)
        m = r+.4*(y-r)+rng.normal(size=n)*.4
        h = m+rng.random(n)*1.1
        _, _, checks = cp.project(r, m, h, y, w, groups % 3, 4., groups)
        z = {c["method"]: c for c in checks}
        u = z[cp.PRIMARY]
        self.assertLessEqual(max(u[k] for k in ("band", "adverse", "low", "high",
                                                   "pooled", "equal_low", "equal_high")), TOL)
        for other in ["P245_fixed", "P245_band", "P245_noband", "P245_equal", "P245_usual"]:
            self.assertLessEqual(u["objective"], z[other]["upper"]+1.e-7)
        for other in ["P245_double", "P245_record"]:
            self.assertLessEqual(z[other]["objective"], u["upper"]+1.e-7)

    def test_identity_checks(self):
        rng = self.rng
        n, m = 311, 18
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:],
                               weights=rng.uniform(.2, 2., n))
        signals = [rng.normal(size=u) for u in [(n+m, 4), (n+m, 3, len(NAMES)), (n+m, 3, 7)]]
        def bank(size):
            a = rng.uniform(2., 6., (size, 3))
            return rng.uniform(size=(size, 3, 101)), a, a+.01
        args = ("geofon", role, bank(n), bank(m), signals, rng.uniform(2., 8., n),
                np.arange(n)//3, 2)
        q, logs, checks, err = budget_replay.predict(*args, batch=7, recipe=cp)
        old = budget_replay.predict(*args, batch=m, recipe=prior)[0]
        self.assertEqual(set(q), set(cp.METHODS))
        self.assertEqual(len(logs), len(cp.METHODS))
        self.assertLessEqual(max(u["achieved"] for u in checks), TOL)
        self.assertLessEqual(err, 1.e-9)
        for a, b in {**cp.MATCH, cp.CHECK: "P243_record"}.items():
            np.testing.assert_allclose(q[a], old[b], atol=1.e-10, rtol=0.)

    def test_invalid_shift(self):
        v = np.ones(4)
        with self.assertRaises(ValueError):
            cp.Classes(v, v, v)
        c = cp.Classes(v > 0., v, v)
        with self.assertRaises(ValueError):
            c.adverse("high", v, .5, "sequence")
        with self.assertRaises(ValueError):
            c.names("any")
