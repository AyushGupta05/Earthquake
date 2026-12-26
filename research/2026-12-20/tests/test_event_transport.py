import unittest

import numpy as np

from experiments import event_transport as et, event_transport_checks as checks
from experiments.event_interval import Curves


class TransportTest(unittest.TestCase):
    def test_safety_reversal(self):
        args = ([2., 2.], [.5, 3.5], [1., 1.], 1., 3.)
        p = et.project(*args)
        self.assertEqual(p.excess, -.5)
        self.assertEqual(p.clipping, .5)
        self.assertEqual(p.distance, 0.)
        self.assertEqual(et.match(*args), (.5, .5))
        self.assertEqual(checks.direct(*args), -.5)
        self.assertEqual(checks.coupling(*args), -.5)
        np.testing.assert_array_equal(p.targets, [2., 2.])

    def test_common_label_order(self):
        self.assertEqual(et.match([1, 1], [0, 2], [1, 1], 0, 2), (1., .5))
        self.assertEqual(et.match([0, 2], [1, 1], [1, 1], 0, 2), (1., 0.))
        self.assertEqual(et.match([3, 4], [2, 1], [1, 1], 0, 5), (2., 0.))
        self.assertEqual(checks.flow([1, 1], [0, 2], [1, 1], 0, 2), .5)

    def test_partial_mass(self):
        args = ([3, 1], [0, 5], [2, 7], 0, 5)
        self.assertAlmostEqual(et.match(*args)[1], 6/9)
        self.assertAlmostEqual(checks.flow(*args), 6/9)
        self.assertAlmostEqual(et.project(*args).excess, checks.direct(*args))

    def test_ties_and_zeros(self):
        args = ([1, 1, 4, 0], [4, 2, 300, -2], [4, 2, 0, 5], -1, 3)
        p = et.project(*args)
        self.assertEqual(len(p.targets), 3)
        self.assertEqual(p.targets[0], p.targets[1])
        self.assertLess(checks.order_error(*args, p.targets), 1.e-10)
        for tau in [0., .05, .49, .5, .99, 1.]:
            self.assertAlmostEqual(checks.coupling(*args, tau), checks.direct(*args, tau))
        self.assertAlmostEqual(p.excess, checks.direct(*args))

    def test_one_row_and_point(self):
        for args in (([1], [5], [3], -1, 2), ([1, 3], [5, 9], [2, 3], 1, 1)):
            self.assertAlmostEqual(et.project(*args).excess, et.match(*args)[0])
            self.assertAlmostEqual(et.match(*args)[1], 0.)
            self.assertAlmostEqual(et.project(*args).excess, checks.direct(*args))

    def test_unrestricted(self):
        b = [[0., 0.], [4., 4.], [1., 3.]]
        # Each extreme has one unit of credit, the middle has none.
        self.assertEqual(et.common(b, [1, 1], 1, 3), (0., 2.))
        self.assertEqual(et.common(b[:2], [1, 1], 0, 4), (2., 2.))
        self.assertEqual(et.common(b[:2], [1, 1], 2, 2), (-2., 2.))
        self.assertEqual(checks.unrestricted(b[:2], [1, 1], 2, 2), -2.)

    def test_many_stations(self):
        rng = np.random.default_rng(9200)
        for _ in range(12):
            a, b, w = rng.normal(size=(3, 250))
            w = abs(w)
            ev = np.zeros(len(w), int)
            y = ev.astype(float)
            p = et.project(a, b, w, -1., 1.)
            result = Curves(a, b, y, ev, 0., w).worst(1., "all")
            self.assertAlmostEqual(p.excess, result.delta)
            self.assertLess(checks.order_error(a, b, w, -1., 1., p.targets), 1.e-10)
            q = rng.permutation(len(w))
            shuffled = et.project(a[q], b[q], w[q], -1., 1.)
            np.testing.assert_allclose(p.targets[q], shuffled.targets, rtol=0., atol=1.e-10)

    def test_invalid(self):
        good = ([1], [2], [1], 1, 2)
        for key, value in enumerate(([np.nan], [np.inf], [-1], 3, np.nan)):
            bad = list(good)
            bad[key] = value
            for f in (et.project, et.match):
                with self.assertRaises(ValueError):
                    f(*bad)
        with self.assertRaises(ValueError):
            et.project([1], [2], [0], 0., 1.)
        with self.assertRaises(ValueError):
            et.common([], [1], 1, 2)
        with self.assertRaises(ValueError):
            et.pinball(1., 1.2)

    def test_checks(self):
        rng = np.random.default_rng(97)
        for k in (0, 1, 2, 3, 42, 90, 211, 335, 711):
            checks.check(rng, k)
