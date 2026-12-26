import unittest

import numpy as np

from experiments.ray_policy import (
    act, direction, high_count, largest, log_capital, sequential, slope, transfer,
)


class TestRay(unittest.TestCase):
    def test_signed_gain(self):
        rng = np.random.default_rng(876)
        r, v, y = rng.normal(size=(3, 1024))
        d = direction(r, v, .5, 1.)
        prev = slope(d, y-r, 0.)
        for s in np.arange(1, 129)/128:
            x = act(r, d, s, .5)
            g = slope(d, y-r, s)
            self.assertTrue((g <= prev+1.e-14).all())
            prev = g
            np.testing.assert_allclose((abs(r-y)-abs(x-y))/s, g, atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(g[y >= .5], d[y >= .5], atol=1.e-13)
        np.testing.assert_array_equal(slope([.5, .5], [0., .1], 0.), [-.5, .5])

    def test_locks(self):
        r = np.array([-1., 3.94, 4., 4.2, 4.96, 5.1])
        cuts = (3.95, 4., 4.95, 5.)
        d = direction(r, np.full(len(r), 6.), 5., 5., cuts)
        q = act(r, d, 1., 5., cuts)
        for c in cuts:
            np.testing.assert_array_equal(r >= c, q >= c)

    def test_selection(self):
        d, gap = np.array([1., 1.]), np.array([.25, .25])
        self.assertEqual(transfer(d, gap, 0., 16), 7/16)
        self.assertEqual(transfer(d, gap, 1., 12), 3/12)
        self.assertEqual(transfer(d, gap, 2.), 0.)
        self.assertEqual(transfer([], [], 0.), 0.)
        self.assertEqual(largest(lambda x: x < .6, 10), .5)
        with self.assertRaises(ValueError):
            transfer(d, gap, -1.)

    def test_sequential(self):
        g = np.arange(50)
        d = np.ones(len(g))
        self.assertEqual(sequential(d, d, g, 1., .05), 1.)
        self.assertEqual(sequential(d, -d, g, 1., .05), 0.)
        self.assertEqual(sequential(d, d, 0*g, 1., .05), 0.)
        self.assertEqual(sequential(d[:4], d[:4], g[:4], 1., .05), 0.)
        self.assertEqual(sequential([], [], g[:0], 1., .05), 0.)
        self.assertEqual(high_count(.05), 5)
        self.assertEqual(high_count(.125), 3)
        self.assertAlmostEqual(log_capital(np.zeros(10)), 0.)
        z = np.random.default_rng(32).uniform(-1., 1., 100)
        self.assertLess(log_capital(z), log_capital(np.maximum(z, 0.)))
        with self.assertRaises(ValueError):
            log_capital([1.1])
