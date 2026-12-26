import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from experiments.retained import Curve, Design
from experiments.retained_checks import check, direct, example, path, reversal


class RetainTests(unittest.TestCase):
    def test_counterexample(self):
        rows = list(reversal())
        for i in range(0, len(rows), 2):
            a, b = rows[i:i+2]
            self.assertGreater(a["left"], b["left"])
            self.assertLess(a["right"], b["right"])
            self.assertLess(a["floor"], b["floor"])

    def test_small(self):
        for seed in range(18):
            check(seed)
        for i in (0, 1, 9):
            self.assertEqual(len(list(path(i, i % 2 == 1))), 5)

    def test_flat(self):
        for seed in range(24):
            a = example(seed)
            best, level, gain = a.flat()
            v = minimize_scalar(lambda t: a.risk(t*a.x), bounds=(0., 1.),
                                method="bounded", options={"xatol": 1.e-12})
            self.assertLessEqual(-gain, v.fun+1.e-9)
            self.assertAlmostEqual(a.risk(a.x*best), -gain)
            self.assertLessEqual(a.risk(a.x*level)+level*gain, 1.e-9)
            self.assertGreaterEqual(level, best)
            if gain > 1.e-9 and level < 1.-1.e-8:
                self.assertGreater(a.risk(a.x*(level+1.e-8))+(level+1.e-8)*gain, -1.e-12)

    def test_rounding_and_bounds(self):
        r = np.random.default_rng(5731)
        for count in (3, 5, 10):
            x = np.linspace(0., 1., count)
            lo = r.random(17)
            hi = np.minimum(1., lo+.15*r.random(17))
            t, w = r.normal(.4, .7, 17), r.uniform(size=17)
            a = Design(x, lo, hi, t, w)
            b = Design(np.unique(np.r_[x, lo, hi]), lo, hi, t, w)
            z = a.fit()
            self.assertGreaterEqual(z.balanced.floor, z.fraction_low-1.e-9)
            g = float(-direct(b)[0])
            self.assertGreaterEqual(g+1.e-8, z.gain_low)
            self.assertLessEqual(g, z.gain_high+a.rounding+1.e-8)
            d = np.linspace(0., 1., 4097)
            move = z.balanced(d)
            self.assertTrue((move >= z.fraction_low*d-1.e-10).all())
            self.assertTrue((move <= d).all())
            self.assertTrue((np.diff(move) >= -1.e-12).all())
            self.assertTrue((np.diff(move-d) <= 1.e-12).all())
            saved = z.balanced.export()
            np.testing.assert_array_equal(Curve(**saved)(d), move)

    def test_same_design_twice(self):
        a = example(67)
        z = a.fit()
        v = a.fit()
        self.assertLessEqual(v.fraction_low, z.fraction_high+1.e-9)
        self.assertGreaterEqual(v.fraction_high, z.fraction_low-1.e-9)
        with self.assertRaises(ValueError):
            a.minimum(1.1)

    def test_empty_safe_movement(self):
        for target in ([-1., -1.], [0., 0.]):
            p = Design([0., .5, 1.], [0., .5], [.25, 1.], target, [1., 0.])
            self.assertTrue(p.fit().degenerate)
            self.assertEqual(p.fit().fraction_low, 0.)
            self.assertEqual(p.flat(), (0., 0., 0.))
        d = Design([0., 1.], [1.], [1.], [1.], [1.]).fit()
        self.assertAlmostEqual(d.fraction_low, 1.)
        self.assertAlmostEqual(d.risk, -1.)

    def test_validation(self):
        for x, y in [([0., 1.], [1., 2.]), ([0., 1., 2.], [0., 0., 2.]),
                     ([0., .5, 1.], [0., .5, .3]), ([1.], [0.])]:
            with self.assertRaises(ValueError):
                Curve(x, y)
        with self.assertRaises(ValueError):
            Design([0., 1.], [.5], [.25], [0.], [1.])
        with self.assertRaises(ValueError):
            Design([0., 1.], [.5], [.75], [0.], [0.])
        with self.assertRaises(ValueError):
            Curve([0., 1.], [0., .3])([1.1])
