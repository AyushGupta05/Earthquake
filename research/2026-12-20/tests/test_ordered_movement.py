"""Check P108 grouping, optimization and application independently."""
import copy
import json
import unittest

import numpy as np

from experiments.ordered_movement import GRID, Table, calibrate, ordering, partition


class MovementTests(unittest.TestCase):
    def test_equal_mass_with_ties(self):
        stamp = np.array([1., 2., 1., 2., 3., 4., 9.])
        cut = partition(stamp, np.array([2., 1., 2., 1., 1., 1., 1.]), 3)
        np.testing.assert_array_equal(cut, [1., 2.])
        np.testing.assert_array_equal(np.searchsorted(cut, stamp), [0, 1, 0, 1, 2, 2, 2])

    def test_two_priorities(self):
        r = np.zeros(2)
        u, v = np.ones(2), np.array([5., 3.])
        y, w = np.array([7., -1.]), np.ones(2)
        table, facts = calibrate(r, u, v, y, w, 5., bins=2)
        np.testing.assert_array_equal(table.predict(r, u, v), [1., 0.])
        np.testing.assert_array_equal(table.predict(r, u, v, kind="halfway"), [.75, .25])
        self.assertEqual(facts["area"], .5)
        self.assertEqual(table.adaptive, 30)
        saved = json.loads(json.dumps(table.export()))
        self.assertEqual(Table.restore(saved).export(), saved)
        alt, aux = calibrate(r, u, v, y, w, 5., "reverse", 2)
        np.testing.assert_allclose(alt.fractions, np.repeat(GRID[:, None], 2, axis=1))
        self.assertEqual(aux["area"], 0.)
        self.assertEqual(alt.adaptive, 0)
        np.testing.assert_array_equal(alt.predict(r, u, v, kind="unrestricted"), [1., 0.])
        diag = ordering(table, r, u, v, y[::-1], w)
        self.assertEqual(diag["inversions"], 1)
        self.assertEqual(diag["worst_rise"], 1.)
        self.assertEqual(diag["distance"], .5)
        self.assertEqual(diag["half_extra"], -.5)
        self.assertEqual(diag["reversed_levels"], 31)

    def test_shifted_mass(self):
        r = np.zeros(2)
        u, v = np.ones(2), np.array([5., 3.])
        y, w = np.array([7., 0.]), np.ones(2)
        table = calibrate(r, u, v, y, w, 5.)[0]
        d = ordering(table, r, u, v, [7., 7.], [1., 2.])
        self.assertEqual(d["inversions"], 0)
        self.assertEqual(d["half_extra"], -.5)
        self.assertEqual(d["min_prefix"], -.5)

    def test_no_movement(self):
        r = np.arange(10.)
        fit, report = calibrate(r, r, r, r, r, 5.)
        self.assertEqual(report["area"], 0.)
        self.assertEqual(fit.adaptive, 32)
        self.assertEqual(ordering(fit, r, r, r, r, r)["groups"], 0)
        np.testing.assert_array_equal(fit.predict(r, r, r), r)
        np.testing.assert_array_equal(fit.predict([1.], [2.], [3.]), [1.5])

    def test_random_samples(self):
        rng = np.random.default_rng(108)
        for _ in range(5):
            n = 411
            r = rng.uniform(.1, 6., n)
            v = np.round(r+rng.normal(.15, .4, n), 1)
            u = np.maximum(r, np.minimum(5., v))
            w = rng.integers(0, 14, n)
            y = r+rng.normal(.2, .4, n)
            for order in ("proposal", "reverse", "relative"):
                table, info = calibrate(r, u, v, y, w, 5., order, 12)
                h, point = table.adaptive, table.predict(r, u, v, table.adaptive)
                cost = np.sum(w*(.95*(abs(point-y)-abs(r-y))+.05*(point-r)))
                self.assertLessEqual(cost, 0.)
                self.assertAlmostEqual(info["cost"], cost)
                self.assertEqual(point[10], table.predict(r[10:11], u[10:11], v[10:11], h)[0])
                self.assertAlmostEqual(np.sum(w*(point-r)), GRID[h]*info["mass"])
                index = table.groups(r, u, v)
                self.assertLessEqual(info["error"], 1.e-10)
                for j in range(len(GRID)):
                    x = table.predict(r, u, v, j)
                    base = table.predict(r, u, v, j, "flat")
                    self.assertLessEqual(np.sum(w*(abs(x-y)-abs(base-y))), 1.e-9)
                    self.assertGreaterEqual(np.min(np.cumsum(np.bincount(index, weights=w*(x-base)))), -1.e-9)

    def test_invalid_decisions(self):
        r, u = np.zeros(2), np.ones(2)
        good = calibrate(r, u, u, r, u, 5.)[0]
        for key, value in (("fractions", [[0.]]), ("order", "label"), ("threshold", np.nan),
                           ("adaptive", -1), ("ends", [3., 1.]), ("unrestricted", [-.2])):
            bad = copy.deepcopy(good.export())
            bad[key] = value
            with self.assertRaises(ValueError):
                Table.restore(bad)
        with self.assertRaises(ValueError):
            good.predict([2.], [6.], [4.])
        with self.assertRaises(ValueError):
            good.predict(r, u, u, -1)
        with self.assertRaises(ValueError):
            good.predict(r, u, u, 3, "unrestricted")
        with self.assertRaises(ValueError):
            calibrate(u, r, u, u, u, 5.)
        with self.assertRaises(ValueError):
            calibrate(r, u, u, u, r, 5.)
