from unittest import TestCase

import numpy as np

from experiments.origin import adjust
from experiments.origin_signs import exact, project, samples, null_fraction, swap_step, simulate


class PathTest(TestCase):
    def test_scalar_solver(self):
        rng = np.random.default_rng(101)
        x = rng.integers(-3, 3, size=(20, 12)).astype(float)
        r = rng.uniform(0., 3., x.shape)
        r[::3, ::3] = 0.
        for radius in (r, np.ones_like(x), np.zeros_like(x)):
            y = project(x, radius)
            for a, b, z in zip(x, radius, y):
                np.testing.assert_allclose(adjust(a[:, None], b).values[:, 0], z, atol=2.e-10)

    def test_complete_count_orbits(self):
        for used in (0., .6):
            z = list(exact(3, 4, .25, used, (0., .6)))
            self.assertGreater(len(z), 12)
            for row in z:
                if row["rule"] != "naive":
                    self.assertLess(row["drift"], 2.e-13)
                    if row["actual"] == used:
                        self.assertAlmostEqual(row["bias"], 0., places=11)

    def test_sign_transition_and_random_position(self):
        # Four inputs ++-- with labels ++--. A uniform matching is entirely
        # within sign with probability 1/3, otherwise it has two mixed pairs.
        n = 60000
        two = np.full(n, 2)
        zero = np.zeros(n, dtype=int)
        a, b = swap_step(np.random.default_rng(43), 4, two, two, two, two, zero)
        np.testing.assert_array_equal(a+b, two)
        np.testing.assert_allclose(np.bincount(a)/n, [1./6., 1./3., 1./2.], atol=.007)
        x, k, j = samples(4, 5, .5, .6, n, 123)
        np.testing.assert_allclose(np.bincount(j)/n, .2, atol=.007)
        np.testing.assert_allclose(k.mean()/4., .5, atol=.005)
        self.assertTrue(np.all(4*abs(x) <= k[:, None]))
        # Every position has a known lag from the marked origin. Verify both
        # branches, including a change of direction in the middle of a path.
        for lag in range(-4, 5):
            valid = np.where((j+lag >= 0) & (j+lag < 5))[0]
            estimate = x[valid, j[valid]+lag].mean()
            truth = .3*(.25+.75*(1./3.)**abs(lag))
            self.assertLess(abs(estimate-truth), .012)

    def test_stationary_risk(self):
        self.assertEqual(null_fraction(2, 1), 1.)
        self.assertAlmostEqual(null_fraction(2, 2), .75)
        stats = list(simulate(32, 6, 8, 0., 1500, [11, 5]))
        for line in stats:
            self.assertLess(abs(line["bias"]), 5.*line["bias_se"])
        with self.assertRaises(ValueError):
            samples(3, 5, .8, .1, 100, [2])
