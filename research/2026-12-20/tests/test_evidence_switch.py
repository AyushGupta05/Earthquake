import math
from itertools import product
import unittest

import numpy as np

from experiments import evidence_switch as sw
from experiments import switch_checks as checks


class SwitchTest(unittest.TestCase):
    def test_floor_and_price(self):
        # At k=1 the optimized bound is 2q/(1+q).
        rule = sw.calibrate(1, .25)
        self.assertAlmostEqual(math.exp(rule.threshold), 7.)
        self.assertAlmostEqual(rule.floor, 1./8.)
        self.assertAlmostEqual(float(rule(-np.inf)), rule.floor)
        self.assertEqual(float(rule(rule.threshold)), 1.)
        self.assertAlmostEqual(math.exp(sw.calibrate(31).threshold), 11.7704311, places=6)
        self.assertAlmostEqual(math.exp(sw.calibrate(31, zero=True).threshold),
                               14.1615128, places=6)
        np.testing.assert_allclose(sw.calibrate(4, 1., True)([-np.inf, -100., 30.]), [0, 1, 1])

    def test_inversion_and_extremes(self):
        for k in (1, 2, 25, 10**4, 10**12):
            for zero in (False, True):
                for eta in (1.e-280, 1.e-5, .25, .95, 1.-1.e-12, 1.):
                    r = sw.calibrate(k, eta, zero)
                    self.assertAlmostEqual(sw.log_price(r.threshold, k, zero),
                                           math.log(eta), delta=5.e-12)
                    vals = r([-np.inf, -1.e6, -2., 0., r.threshold, 1.e6])
                    self.assertTrue(np.all(np.diff(vals) >= 0.))
                    self.assertEqual(vals[-2], 1.)
                if zero:
                    self.assertLess(sw.calibrate(k, .99, True).power, .5)
                    self.assertEqual(sw.calibrate(k, .25, True).power, .5)

    def test_exact_null_and_critical_fraction(self):
        rows = list(checks.sharp())
        self.assertEqual(len(rows), 112)
        for r in rows:
            self.assertAlmostEqual(r["variance_ratio"], r["eta"], delta=1.e-10)
            if r["zero"]:
                self.assertGreater(r["half_critical_ratio"], r["eta"])

    def test_nonidentical_and_mixture(self):
        for r in checks.finite():
            self.assertLessEqual(r["ratio"], 1.+1.e-10)
        rows = list(checks.union())
        self.assertTrue(all(r["ratio"] <= r["bound"]+1.e-12 for r in rows))
        for shared in (True, False):
            self.assertTrue(any(r["shared"] == shared and r["floor_ratio"] > r["floor_single"]
                                for r in rows))
        # Enumerate a shared, fixed bank independently of the count formula.
        n = 6
        bits = np.array(list(product((0, 1), repeat=n)))
        words = bits[bits.sum(1) % 4 == 0]
        self.assertEqual(len(words), 2**(n-2))
        for x in bits:
            actual = np.exp(sw.other_products(2.*(x[:, None] == words.T))).mean(1)
            expected = 2.*np.isin((x.sum()-x) % 4, [0, 3])
            np.testing.assert_allclose(actual, expected, atol=1.e-14)

    def test_each_group_is_excluded(self):
        v = np.array([[4., 0., .5], [0., 0., 3.], [1., 9., 1.]])
        logs = sw.other_products(v)
        for i in range(len(v)):
            np.testing.assert_allclose(np.exp(logs[i]), np.delete(v, i, 0).prod(0))
        y = np.array([[1., 2.], [-2., 3.], [0., 5.]])
        h = y*.5
        pri = np.array([.2, .6, .2])
        mean, w = sw.estimate(y, h, v, prior=pri)
        np.testing.assert_allclose(mean, (h+w[:, None]*(y-h)).mean(0))
        for f in (sw.combined, sw.averaged):
            a = f(logs, prior=pri)
            for i in range(len(v)):
                now = v.copy()
                now[i] = [0., 1.e100, 2.]
                self.assertAlmostEqual(f(sw.other_products(now), prior=pri)[i], a[i])
        for f in (sw.combined, sw.averaged):
            self.assertEqual(f(sw.other_products([[7.]]))[0], .5)
        self.assertEqual(sw.averaged(np.full((3, 4), -np.inf)).sum(), 0.)

    def test_inputs(self):
        for k in (0, -1, True, 3.5):
            with self.assertRaises(ValueError):
                sw.calibrate(k)
        for eta in (0., -1., 1.001, np.nan):
            with self.assertRaises(ValueError):
                sw.calibrate(3, eta)
        for x in ([[np.nan]], [[np.inf]], [[-1.]], [[]], [4, 2]):
            with self.assertRaises(ValueError):
                sw.other_products(x)
        with self.assertRaises(ValueError):
            sw.combined(np.zeros((2, 2)), prior=[.2, .7])
        with self.assertRaises(ValueError):
            sw.estimate([[2]], [[1], [2]], [[1], [10]])


if __name__ == "__main__":
    unittest.main()
