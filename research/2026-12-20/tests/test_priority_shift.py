"""P110. Examples, endpoint cases and evaluation under mass shift."""
import unittest

import numpy as np

from experiments.priority_shift import cluster_band, envelope, paired_cdfs
from experiments.shift_check import trials


class TransferTests(unittest.TestCase):
    def test_two_points(self):
        levels = np.arange(33)/32.
        bound = envelope([1., 1.], [0., 1.], levels)
        np.testing.assert_array_equal(bound.worst, np.minimum(levels, 1.-levels))
        self.assertAlmostEqual(bound.area, .25)
        self.assertAlmostEqual(bound.norm[16], .5)
        np.testing.assert_array_equal(bound.witness[16], [1., 0.])
        mass = envelope([1., 1.], [2., 3.], levels)
        np.testing.assert_array_equal(bound.worst, mass.worst)
        np.testing.assert_array_equal(bound.witness, mass.witness)

    def test_flat_and_ordered(self):
        for h in ([0., 0., 0.], [3., 2., 1.], [4., 1., 0.]):
            bound = envelope([3., 2., 1.], h, [.01, .9])
            np.testing.assert_allclose(bound.worst, 0., atol=1.e-12)
            self.assertEqual(bound.area, 0.)
        with self.assertRaises(ValueError):
            envelope([0., 1.], [2., 1.], [.2])
        with self.assertRaises(ValueError):
            envelope([1., 1.], [-.2, 1.], [.2])

    def test_cdfs(self):
        rng = np.random.default_rng(325)
        y = rng.uniform(-1., 2., (13, 1))
        a = np.linspace(0., 1., 51)[None, :]
        t = a**rng.uniform(.05, 5., (13, 1))
        left, right = paired_cdfs(t, a, np.clip(y, 0., 1.))
        np.testing.assert_allclose(left-right, abs(t-y)-abs(a-y), atol=1.e-14)
        for x in (left, right):
            self.assertGreaterEqual(np.diff(x, axis=1).min(), -1.e-14)
            np.testing.assert_array_equal(x[:, 0], 0.)
            np.testing.assert_array_equal(x[:, -1], 1.)
        width = cluster_band(100, 1., .05)
        self.assertAlmostEqual(width["all_records"], width["high"]*2.)
        self.assertGreater(cluster_band(100, 1., .05, 2)["high"], width["high"])
        with self.assertRaises(ValueError):
            cluster_band(0, 1., .05)

    def test_random_orders(self):
        rows = list(trials(123, 20))
        self.assertEqual(len(rows), 20)
        self.assertLess(max(row["area_gap"] for row in rows), 1.e-10)
