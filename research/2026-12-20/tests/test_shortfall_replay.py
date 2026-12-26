import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import budget_replay, regret_replay as older, shortfall_replay as replay
from experiments.landmark import block_split
from experiments.projection import UniformBins
from experiments.spectral import NAMES


class TestShortfallDeployment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1044)
        self.limits = threadpool_limits(1)

    def tearDown(self):
        self.limits.restore_original_limits()

    def test_feasible_fraction(self):
        n = 150
        y, ref = np.zeros(n), np.ones(n)
        w, groups = np.ones(n), np.arange(n)
        split = block_split(groups)
        plans, logs = replay.constrain(ref, y, 4.*ref, y, w, groups, split)
        for name, (fallback, s) in plans.items():
            if name == "P241_reference":
                self.assertTrue(fallback)
                self.assertEqual(s, 0.)
            else:
                self.assertFalse(fallback)
                self.assertEqual(s, .25)
        self.assertLessEqual(max(r["achieved"] for r in logs), 1.e-10)

    def test_fallback_reference(self):
        groups = np.arange(120)
        ref = np.ones(120)
        y = np.zeros_like(ref)
        w = np.ones_like(ref)
        q, _ = replay.constrain(ref, 1.1*ref, .5*ref, y, w, groups, block_split(groups))
        self.assertTrue(all(a and b == 1. for a, b in q.values()))

    def test_sequence_weights(self):
        groups = np.repeat(np.arange(15), np.arange(1, 16))
        w = self.rng.uniform(.1, .5, len(groups))
        y = self.rng.random(size=len(groups))
        a = replay.Population(y, y, w, groups, block_split(groups), "sequence")
        np.testing.assert_allclose(np.bincount(groups, weights=a.mass), 1.)
        self.assertEqual(a(y).value, 0.)

    def test_split_independence(self):
        x = self.rng.normal(size=(401, 4))
        y = self.rng.uniform(.5, 7., len(x))
        w = self.rng.uniform(.4, .9, len(x))
        f = UniformBins(self.rng.random((len(x), 101)))
        split = block_split(np.arange(len(x))//4)
        h = replay.calibration(f, x, y, 5., w, split)[1]
        for j in (0, 1, 2):
            mask = split == j
            z = replay.calibration(f, x, y+mask*1.2, 5., w, split)[1]
            np.testing.assert_array_equal(z[mask], h[mask])

    def test_complete_issuance_and_plain_identity(self):
        rng = self.rng
        n, m = 361, 12
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:],
                               weights=rng.uniform(.2, 2., n))
        signals = [rng.normal(size=u) for u in [(n+m, 4), (n+m, 3, len(NAMES)), (n+m, 3, 7)]]
        def bank(size):
            a = rng.uniform(2., 6., (size, 3))
            return rng.uniform(size=(size, 3, 101)), a, a+.01
        args = ("geofon", role, bank(n), bank(m), signals, rng.uniform(2., 8., n),
                np.arange(n)//3, 2)
        q, logs, checks, err = budget_replay.predict(*args, batch=7, recipe=replay)
        old = budget_replay.predict(*args, batch=m, recipe=older)[0]
        self.assertEqual(set(q), set(replay.METHODS))
        self.assertEqual(len(logs), len(replay.METHODS))
        self.assertEqual(len(checks), len(replay.MODES))
        self.assertLessEqual(checks[0]["main"], replay.TOL)
        self.assertLessEqual(err, 1.e-9)
        np.testing.assert_allclose(q[replay.CHECK], old["P235_center"], atol=1.e-10, rtol=0.)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            replay.interpolate(1., 2., -1.)
        with self.assertRaises(ValueError):
            replay.edge(lambda v: SimpleNamespace(value=v), 1., 0.)
        with self.assertRaises(ValueError):
            replay.Population(*(np.ones(7) for _ in range(5)), "single")
