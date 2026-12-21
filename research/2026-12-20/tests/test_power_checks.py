from collections import Counter
import unittest

import numpy as np

from experiments import power_checks as power
from experiments.leave_checks import binary_price, enumerate_laws


class PowerTests(unittest.TestCase):
    def test_ridges_and_domains(self):
        self.assertEqual(power.ridges(.5, 2.), (2., 17./8.))
        self.assertEqual(power.ridges(1., 1.), (4., 17./4.))
        self.assertEqual(power.ridges(1., 2.), (4.5, 19./4.))
        for a, u in ((.125, 2.), (.75, .125), (2., -1.), (np.nan, 1.), (1., np.inf)):
            with self.assertRaises(ValueError):
                power.ridges(a, u)

    def test_exact_certificate(self):
        rows = list(power.certificate())
        count = Counter((d["j"], d["small"]) for d in rows if d["part"] == "top")
        self.assertEqual(count, {(1, True): 180, (1, False): 130,
                                 (2, False): 208, (3, False): 304})
        self.assertTrue(all(d["numerator"] > 0 and d["denominator"] > 0 for d in rows))

    def test_orthogonal_signs(self):
        x = np.array([[[-1., 0.], [1., 0.]], [[0., -.5], [0., .5]]])
        p = np.full((2, 2), .5)
        for a in (.5, .75, 1., 1.5625, 2., 3.5):
            c = power.ridges(a, 1.)[1]
            second, scalar, vector, deleted = power.discrete(x, p, a, c)
            exact = 1.25/(c+1.25)**(2.*a)
            np.testing.assert_allclose([second, vector, scalar], [exact, exact, 0.], atol=1.e-15)
            self.assertGreater(deleted, vector)
            if a == .5:
                np.testing.assert_allclose([second, vector, deleted], enumerate_laws(x, p, c))

    def test_finite_failure_at_the_smaller_ridge(self):
        # All 250001 outcomes are used in the energy calculation.
        for a in (.5, .75, 1.):
            c0, c1 = power.ridges(a, 1.)
            m, d, risk = power.bernoulli(250000, 128, a, 1., c0)
            self.assertLess(m, 1.)
            self.assertGreater(risk, 2.)
            self.assertAlmostEqual(m+d, risk, places=9)
            self.assertLess(power.bernoulli(250000, 128, a, 1., c1)[2], 2.)
        np.testing.assert_allclose(power.bernoulli(80, 3, .5, 1., 2.), binary_price(80, 3, 2.))

    def test_poisson_expansions(self):
        for a in (.5, .87, 1., 1.5, 2.):
            u, mu = 1., 32768
            c0, c1 = power.ridges(a, u)
            c = c0-.125
            m, d, _ = power.bernoulli(None, mu, a, u, c)
            self.assertAlmostEqual(mu*(m-1.), 2.*a*(c0-c), delta=.02)
            self.assertAlmostEqual(mu*(m+d-2.), 4.*a*(c1-c), delta=.025)
