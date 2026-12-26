import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.compact import write
from experiments.cut_residual import calibrate, covariates, evaluate, halves, residuals
from experiments.mixture_audit import load_model, verify_split


class ResidualTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(91)
        self.z = rng.normal(size=(600, 7))
        self.a = 4.9+.3*self.z[:, 2]
        self.y = self.a + .25 * np.sign(self.z[:, 1]) + .03*self.z[:, 0]
        self.w = rng.uniform(.5, 2., size=len(self.y))
        self.seq = np.arange(len(self.y)) // 5

    def test_outer_folds_and_no_self_label_for_tree(self):
        ctx = dict(fold=np.array([0, 0, 1, 1]), seq=np.array([1, 1, 3, 3]))
        role = SimpleNamespace(panel=np.array([0, 1]), test=np.array([2, 3]), testfold=1)
        verify_split(ctx, role)
        ctx["seq"][-1] = 1
        with self.assertRaises(ValueError):
            verify_split(ctx, role)
        side = halves(self.seq)
        self.assertTrue((np.ptp(side.reshape(-1, 5), axis=1) == 0).all())
        values = []
        with threadpool_limits(1):
            for y in (self.y, self.y + (side == 1)*3.):
                p, _ = residuals(self.a, self.z, y, self.w, side, y>=5., .02)
                values.append(p)
        np.testing.assert_array_equal(values[0][side == 1], values[1][side == 1])

    def test_round_trip_known_and_unseen(self):
        with threadpool_limits(1):
            frozen, plain, models, report, stats = calibrate(self.a, self.z, self.y,
                                                            self.w, self.seq, 5.)
        self.assertFalse(stats["fallback"])
        self.assertLess(report["P90"]["upper"], 0.)
        self.assertLess(report["P90"]["d_all"], 0.)
        self.assertLess(report["P90"]["d_high"], 0.)
        a = self.a+.03
        z = self.z+.2
        out, checks = evaluate(a, z, frozen, plain, models)
        for m in (1, 4, 16):
            self.assertLessEqual(checks[f"max_fraction_{m}"], .5/m + 1.e-10)
        self.assertTrue((abs(out["P90"]-a) <= .35000000001).all())
        with TemporaryDirectory() as folder:
            file = Path(folder)/"calibrator.json.gz"
            write(file, dict(catalogue="test", stage="prefix", fold=3, seconds=1,
                             owner="primary", decision=frozen))
            replay = load_model(file, "test", "prefix", 3, 1, "primary")
            np.testing.assert_array_equal(replay.predict(a, z), out["P90"])
            self.assertEqual(replay.predict(a[5:6], z[5:6])[0], out["P90"][5])
            with self.assertRaises(ValueError):
                load_model(file, "test", "prefix", 3, 5, "primary")

    def test_fallback_and_invalid_inputs(self):
        for seq, t in ((np.zeros_like(self.seq), 5.), (self.seq, 100.)):
            f, p, m, _, info = calibrate(self.a, self.z, self.y, self.w, seq, t)
            self.assertTrue(info["fallback"])
            vals, _ = evaluate(self.a, self.z, f, p, m)
            for v in vals.values():
                np.testing.assert_array_equal(v, self.a)
        with self.assertRaises(ValueError):
            calibrate(self.a, self.z, self.y, -self.w, self.seq, 5.)

    def test_features_are_row_local(self):
        a, z = self.a, self.z
        p = np.ones((len(a), 101))
        def features(a, p, z):
            return covariates(a, a, a, a, a, p, 5., z, z, z)
        wide = features(a, p, z)
        np.testing.assert_array_equal(wide[:1], features(a[:1], p[:1], z[:1]))
        with self.assertRaises(ValueError):
            features(a, p[:1], z)
