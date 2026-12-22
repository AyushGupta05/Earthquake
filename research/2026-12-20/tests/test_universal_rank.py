import unittest

import numpy as np

from experiments import universal_checks as check
from experiments.rank_games import Band
from experiments.universal_path import Decision, path
from experiments.universal_rank import Design, build_window, fit, lower


class Simultaneous(unittest.TestCase):
    def test_fractional_crossings(self):
        # The three lines exchange the minimum at 1/4 and 3/4.
        cost = np.array([[4., 1., 0.], [0., 1., 4.]])
        win = build_window(cost, np.array([5.]), 0, 2)
        np.testing.assert_equal(win.ranks, [2, 1, 0])
        np.testing.assert_allclose(win.fractions, [.25, .75])
        q = np.tile([1., 2., 5.], (3, 1))
        np.testing.assert_allclose(win.issue([3., 5., 7.], q), [5., 2.5, 1.])

    def test_boundary_switches(self):
        win = build_window(np.array([[1., 0.], [0., 0.], [0., 4.]]),
                           np.array([1., 2.]), 0, 1)
        np.testing.assert_allclose(win.issue([.5, 1., 1.5, 2., 3.],
                                            np.tile([2., 3.], (5, 1))), [3., 3., 2., 2., 2.])
        win = build_window(np.zeros((2, 3)), np.array([1.]), 0, 2)
        np.testing.assert_equal(win.ranks, [0])

    def test_direct(self):
        for seed in range(6):
            for d, e in ((2, 0.), (2, .5), (2, .75), (2, 1.), (3, 0.), (5, 0.)):
                note = check.basic(seed, d, e)
                for key in ("direct", "previous", "violation", "equality", "scalar", "permutation"):
                    self.assertLess(note[key], 1.e-8)

    def test_exact_path(self):
        for seed in range(7):
            for e in (0., .5, .75, 1.):
                row = check.curve(seed, e)
                self.assertLess(row["gap"], 1.e-8)
                self.assertGreaterEqual(row["advantage"], -1.e-10)

    def test_price_tie(self):
        design = Design([1., 0.], [[.75, .25], [.75, .25]],
                        (np.tile([0., 1.], (2, 1)), np.tile([1., 2.], (2, 1))))
        # A single known label in each class, tied prices on both rows.
        bands = (Band([1.], [1.]), Band([0.], [0.]))
        model = fit(design, bands)
        dist = model.issue(design)
        np.testing.assert_equal(dist.atoms[0], [[0.], [0.]])
        np.testing.assert_equal(dist.atoms[1], [[2.], [2.]])
        np.testing.assert_equal(Decision(3., .375).apply(dist), [.75, .75])
        frontier = path(model, design)
        np.testing.assert_equal(frontier.prices, [3.])
        np.testing.assert_allclose(frontier.overall, [.5, -1.5])
        np.testing.assert_allclose(frontier.high, [-.25, .75])
        self.assertEqual(frontier.choose()[0].price, 0.)
        for k in (2.99, 3., 3.01):
            price = np.array([1., k])
            optimum, _ = check.direct(design, bands, price, 0.)
            for share in (0., .5, 1.):
                point = Decision(k, share).apply(dist)
                self.assertAlmostEqual(optimum, np.sum(price*design.gains(bands, point)))

    def test_row_replication(self):
        d, b = check.scenario(3, 2, 10, 8)
        z = fit(d, b)
        repeat = d.part(np.repeat(np.arange(len(d.key)), 2))
        u = fit(repeat, b)
        for x, y in zip(z.issue(d).atoms, u.issue(d).atoms):
            np.testing.assert_allclose(x, y)
        self.assertLessEqual(u.changes, 2*8*(2*8+1))

    def test_loose_lower_bound(self):
        q = np.tile([0., 1.], (2, 1))
        d = Design([.5, .5], [[.4, .6], [.8, .2]], (q, q+1.))
        bands = (Band.unrestricted(1),)*2
        model = fit(d, bands)
        self.assertGreater(np.max(d.gains(bands, d.anchor)-lower(
            model.constant, d.mass, model.issue(d), d.anchor)), .1)

    def test_subsets(self):
        for seed in range(12):
            z = check.setcheck(seed, True)
            self.assertLess(z["greedy"], 1.e-12)
            self.assertLess(z["submodular_violation"], 1.e-12)
        self.assertEqual(check.setcheck(0, False)["submodular_violation"], 1.)

    def test_boundaries(self):
        for item in check.counterexamples():
            self.assertGreater(item["deficit"], .4)
            self.assertLess(item["error"], 1.e-7)
        d, b = check.scenario(2, 2)
        with self.assertRaises(ValueError):
            fit(d, b, .125)
        with self.assertRaises(ValueError):
            fit(d, b[:1])
        with self.assertRaises(ValueError):
            Design([1., 1.], [[1., .5, 1.], [.5, .5, .5]],
                   tuple(np.tile([j, j+1.], (2, 1)) for j in range(3)))
        with self.assertRaises(ValueError):
            Design([1., 1.], [[1., 0.], [.5, .5]],
                   (np.tile([0., 1.], (2, 1)), np.tile([1.5, 2.], (2, 1))))
        with self.assertRaises(ValueError):
            Decision(.25).apply(fit(d, b).issue(d))
