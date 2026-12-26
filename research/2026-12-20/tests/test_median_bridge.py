import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments import bridge_replay
from experiments import median_bridge as mb
from experiments.projection import UniformBins
from experiments.spectral import NAMES


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(219)
        self.f = UniformBins(self.rng.uniform(size=(57, 16))**3)
        self.w = self.rng.uniform(.1, 1., self.f.n)
        self.t = .66
        self.a = self.rng.uniform(-.5, .85, self.f.n)
        self.y = self.rng.uniform(-.5, .95, self.f.n)
        self.seq = np.arange(self.f.n)//3

    def test_nominal_offset(self):
        law = UniformBins([[1., 1.]], lower=0., width=1.)
        actual, model = mb.offsets(law, 1., np.array([.5]), np.ones(1), np.zeros(1), np.ones(1))
        np.testing.assert_allclose(actual, 0.)
        np.testing.assert_allclose(model, [0., .5])

    def test_calibration_and_price(self):
        obj = mb.fit(self.f, self.t, self.a, self.w, self.y, self.seq)
        stats = {r["method"]:r for r in obj.logs}
        self.assertEqual(set(stats), set(mb.VERSIONS))
        for name in stats:
            self.assertLess(stats[name]["violation"], 1.e-9)
        for metric in ("low", "high"):
            key = "offset_"+metric
            self.assertAlmostEqual(stats[mb.PRIMARY][key],
                                   .5*(stats[mb.OBSERVED][key]+stats[mb.MODEL][key]))
            self.assertAlmostEqual(stats[mb.WORST][key], stats[mb.PRIMARY]["min_"+metric])
            self.assertEqual(stats[mb.PLAIN][key], 0.)
        def value(name):
            z = stats[name]
            return z["lower"]**2*z["lower_high"]
        self.assertGreaterEqual(value(mb.PRIMARY)+1.e-10, value(mb.GRID))
        self.assertGreaterEqual(stats[mb.WORST]["direct"]+1.e-10, stats[mb.WORST]["lower"])
        self.assertAlmostEqual(stats[mb.PLAIN]["direct"], stats[mb.PLAIN]["lower"])
        self.assertAlmostEqual(stats[mb.PLAIN]["direct_high"], stats[mb.PLAIN]["lower_high"])

    def test_issue(self):
        obj = mb.fit(self.f, self.t, self.a, self.w, self.y, self.seq)
        full = obj.apply(self.f, self.a)
        self.assertEqual(set(full), set(mb.METHODS))
        for i in (0, 1, 40):
            single = obj.apply(UniformBins(self.f.p[[i]]), self.a[[i]])
            for method in full:
                self.assertAlmostEqual(full[method][i], single[method][0], places=11)

    def test_conflict_and_empty_high(self):
        law = UniformBins([[1., 0.], [1., 0.]], lower=0., width=1.)
        z = mb.fit(law, 1., [0., 0.], [1., 2.], [2., 2.], [1, 2])
        info = {v["method"]:v for v in z.logs}
        self.assertTrue(info[mb.PRIMARY]["conflict_high"])
        self.assertFalse(info[mb.WORST]["conflict_high"])
        rule = mb.fit(law, 1., [0., 0.], [1., 2.], [.5, .5], [1, 2])
        out = rule.apply(law, np.zeros(2))
        self.assertTrue(np.isfinite(list(out.values())).all())
        self.assertTrue(np.all(out[mb.PRIMARY] > 0.))

    def test_overlap_and_invalid(self):
        with self.assertRaises(ValueError):
            mb.fit(self.f, self.t, self.a, -self.w, self.y, self.seq)
        with self.assertRaises(ValueError):
            mb.fit(self.f, self.t, self.a, self.w, self.y[:-1], self.seq)
        role = SimpleNamespace(panel=np.arange(2), test=np.array([1]))
        with self.assertRaises(ValueError):
            bridge_replay.predict("geofon", role, None, None, None, np.ones(2), np.arange(2), 0)

    def test_real_interface(self):
        n, m = 102, 11
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:], weights=np.ones(n))
        local = (self.rng.normal(size=(n+m, 4)),
                 self.rng.normal(size=(n+m, 3, len(NAMES))),
                 self.rng.normal(size=(n+m, 3, 4)))
        def bank(s):
            z = self.rng.random((s, 3, 101))
            a = self.rng.uniform(2., 6., (s, 3))
            return z, a, a+.01
        before = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with threadpool_limits(1):
                q, rows, checks, err = bridge_replay.predict(
                    "geofon", role, bank(n), bank(m), local, self.rng.uniform(1., 8., n),
                    np.arange(n), 2, batch=4)
        finally:
            torch.set_num_threads(before)
        self.assertEqual(len(rows), len(mb.VERSIONS))
        self.assertGreaterEqual(len(checks), len(mb.PRICES)-1)
        self.assertEqual(q[mb.PRIMARY].shape, (m,))
        self.assertLess(err, 1.e-9)
