import unittest

import numpy as np

from experiments.scale_numeric import RANGE, cvar, decisions, metrics, restrict


class TestNumeric(unittest.TestCase):
    def test_known_cvar(self):
        self.assertEqual(cvar(np.arange(10.), 5), 9.)
        self.assertEqual(cvar(np.arange(200.), 1), 198.5)
        self.assertAlmostEqual(cvar(np.arange(30.), 5), (29.+.5*28.)/1.5)

    def test_generic_cutoff_and_outliers(self):
        g = np.random.default_rng(96)
        a, b = g.uniform(0., 10., (2, 300))
        y = g.uniform(-2., 12., 300)
        for t in (.09, 2.14, 9.51):
            r = np.r_[a[:14], t, np.nextafter(t, 0.)]
            v = np.r_[b[:14], 10., 10.]
            group = np.arange(len(y))//2
            points = decisions(a, b, y, group, t, r, v)
            u = restrict(r, v, t)
            for x in points.values():
                self.assertTrue((x >= r).all())
                self.assertTrue((x <= u).all())
                line = metrics(r, x, y[:len(x)], np.full(len(x), t))
                self.assertEqual(line["harmful"], 0)
                self.assertEqual(line["removed"], 0)
            np.testing.assert_array_equal(points["locked"] >= t, r >= t)

    def test_scores(self):
        r = np.array([1., 4., 5.])
        x = np.array([1., 5., 5.])
        y = np.array([.5, 5., 7.])
        line = metrics(r, x, y, np.full(3, 5.))
        self.assertTrue(line["passed"] and line["material"])
        self.assertEqual(line["added_true"], 1)
        self.assertAlmostEqual(line["d_tail"], -.5/RANGE)
        self.assertAlmostEqual(line["d_MAE"], -1./(3.*RANGE))
        missing = metrics(r, x, y, np.full(3, 8.))
        self.assertFalse(missing["passed"])
        self.assertTrue(np.isnan(missing["d_tail"]))
