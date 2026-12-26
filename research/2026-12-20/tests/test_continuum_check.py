from itertools import product
import unittest

import numpy as np

from experiments.continuum import LIB, SOURCE, build
from experiments.continuum_audit import SETTINGS, check_order, fit
from experiments.continuum_check import diagnose, threshold_costs


def setUpModule():
    if not LIB.is_file() or LIB.stat().st_mtime < SOURCE.stat().st_mtime:
        build()


class Inspect(unittest.TestCase):
    def test_every_threshold(self):
        rng = np.random.default_rng(33)
        for _ in range(35):
            r = rng.integers(0, 12, 25)/4
            f = r+rng.integers(0, 6, 25)/4
            y = rng.integers(-4, 24, 25)/4
            size = rng.choice([1, 3, 4], 25)
            w = rng.random(25)
            for kind in ("row", "endpoints", "all"):
                l, h, raw, risk = threshold_costs(r, f, y, w, size, .125, kind, batch=3)
                rows = np.where((r[:, None] < h) & (f[:, None] >= h),
                                np.where(y[:, None] >= h, -.75, 1.), 0.)
                costs = (w/w.sum())[:, None]*rows
                np.testing.assert_allclose(raw, costs.sum(0), atol=1.e-14)
                sizes, indices = np.unique(size, return_inverse=True)
                choices = [(a/b, 1.) for a, b in zip(sizes, sizes[1:])]
                probes = [costs.sum(0)]
                if kind != "row":
                    probes.append(((sizes[0]/size)[:, None]*costs).sum(0))
                if kind == "all":
                    for multipliers in product(*choices):
                        q = np.cumprod((1., *multipliers))
                        probes.append((q[indices, None]*costs).sum(0))
                np.testing.assert_allclose(risk, np.max(probes, axis=0), atol=1.e-14)
                np.testing.assert_allclose(h[:-1], l[1:])

    def test_strict_threshold_charge_and_integration(self):
        # Exact ordinary tie with damage isolated in the upper half.
        v = diagnose([0., .5], [.5, 1.], [.5, .5], [1., 1.], [2, 1])
        self.assertEqual(v["adverse_width"], .5)
        self.assertEqual(v["visible"], 1)
        self.assertEqual(v["loss"], 0.)
        self.assertEqual(v["ratio"], 1.)
        self.assertEqual(v["double"], .25)
        self.assertEqual(v["five"], 1.)
        v = diagnose([0.], [np.nextafter(1., 2.)], [1.], [1.], [1])
        self.assertEqual(v["visible"], 0)
        self.assertEqual(v["microscopic"], 1)
        self.assertGreater(v["losses"], 0.)
        v = diagnose([0.], [0.], [0.], [1.], [1])
        self.assertEqual(v["adverse_peak"], 0.)
        self.assertEqual(v["ratio"], float("inf"))

    def test_independent_measurement_and_hierarchy(self):
        rng = np.random.default_rng(162)
        for n in (20, 700, 11023):
            r = rng.uniform(-.5, 6., n)
            y = r+rng.normal(.1, .5, n)
            v = np.clip(r+.3*(y-r)+rng.normal(.15, .33, n), -1., 10.)
            sizes = rng.integers(1, 45, n)
            w = rng.uniform(.2, 2., n)
            values = {}
            for key in SETTINGS:
                op, values[key], log = fit(r, v, y, w, sizes, 5., key)
                self.assertEqual(log["visible"], 0)
                self.assertTrue((values[key] >= r).all())
                self.assertTrue((values[key] <= np.maximum(5., r)).all())
                self.assertLessEqual(log["loss"], 1.e-10)
                self.assertEqual(len(op.at), log["resets"])
            check_order(values)
            for z in (3.95, 4., 4.95, 5.):
                np.testing.assert_array_equal(values["locked"] >= z, r >= z)
            values["P101"] += .02
            with self.assertRaises(ArithmeticError):
                check_order(values)
