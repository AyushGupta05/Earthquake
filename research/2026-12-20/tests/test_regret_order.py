import unittest

import numpy as np

from experiments.regret_order import Curve, proxy
from experiments.regret_checks import slope_test, failures, special, proxy_test, table


class TestRegretOrder(unittest.TestCase):
    def test_balanced_power(self):
        a = Curve.build([0., 1.], np.eye(2), [1., 4.])
        for p, expected in [(1., 1.), (2., 16./17.), (3., 8./9.), (np.inf, .8)]:
            np.testing.assert_allclose(a.optimal(p), [expected]*2)
        a = Curve.build([0., 1.], np.eye(2), [1., 4.], alpha=1.)
        np.testing.assert_allclose(a.optimal(1.), [0., 1.])
        np.testing.assert_allclose(a.optimal(2.), [.5, .5])
        np.testing.assert_allclose(a.worst(), [.5, .5])

    def test_multiple_minimizers(self):
        y = [-2., 0., 2., 4.]
        lhs = [.5, 0., .5, 0.]
        rhs = [0., .5, 0., .5]
        for p in (1., 1.5, 2., 3., np.inf):
            a = Curve.build(y, [lhs, rhs], np.ones(4))
            np.testing.assert_allclose(a.optimal(p), [0., 2.])
            np.testing.assert_allclose(a.costs(1.5), np.zeros(2))
            for j in range(4):
                one = Curve.build(y, np.eye(4)[[j]], np.ones(4))
                np.testing.assert_allclose(one.optimal(p), [y[j], y[j]])

    def test_finite_prices(self):
        x = np.array([.1, .1, .5, .6, 2.3, 5.])
        y = np.unique(x)
        w = np.exp(np.linspace(-.8, .8, len(x))[:, None]*y)
        m = proxy(x, w, .36)
        self.assertGreater(m.min(), 0.)
        for i, row in enumerate(w):
            risk = table(y, m[None, :], row, .36, 0., np.ones(1))
            self.assertEqual(y[risk.argmin()], x[i])
            self.assertEqual((risk == 0.).sum(), 1)
        tie = proxy(x, np.ones_like(w), .21)
        np.testing.assert_allclose(tie, [.21, 0., 0., 0., .79], atol=1.e-13)
        self.assertEqual(proxy([0., 0.], [[1.], [2.]])[0], 1.)

    def test_favoring_lower_labels(self):
        y, p = [0., 1.], np.array([[.4, .6]]*3)
        old = Curve.build(y, p, [1., 1.])
        new = Curve.build(y, p, [3., 1.])
        for v in (1., 2., np.inf):
            self.assertEqual(old.optimal(v), (1., 1.))
            self.assertEqual(new.optimal(v), (0., 0.))
        with self.assertRaises(ValueError):
            proxy(y, [[1., 1.], [3., 1.]])

    def test_checks(self):
        rng = np.random.default_rng(9541)
        for i in range(24):
            t = slope_test(rng, i)
            for name in ("risk_error", "discrepancy", "reversal", "inequality"):
                self.assertLess(t[name], 1.e-8)
            self.assertLess(special(rng, i)["reversal"], 1.e-8)
            self.assertLess(proxy_test(rng, i)["regret"], 1.e-9)
        f = failures()
        self.assertTrue((f.reversal > 0.).all())
        top = f.query("example=='top_two' and alpha==0.").iloc[0]
        self.assertAlmostEqual(top.initial_min, 2./3.)
        self.assertAlmostEqual(top.final_max, -22./15.)

    def test_inputs(self):
        for y, p, w in [([1., 1.], np.eye(2), [1., 1.]), ([1., 2.], [[0., 0.]], [1., 1.]),
                        ([1., 2.], np.eye(2), [0., 1.])]:
            with self.assertRaises(ValueError):
                Curve.build(y, p, w)
        v = Curve.build([0., 1.], np.eye(2), [1., 1.])
        with self.assertRaises(ValueError):
            v.optimal(.5)
        with self.assertRaises(ValueError):
            v.costs(-.1)
