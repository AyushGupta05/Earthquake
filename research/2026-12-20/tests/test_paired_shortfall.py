import unittest

import numpy as np

from experiments.guard_audit import cvar_band
from experiments.paired_shortfall import Tail, worst
from experiments.shortfall_checks import program, random, sharp


def law(x, w=None):
    return Tail.fit(x, np.ones(len(x)) if w is None else w)


class PairedShortfallChecks(unittest.TestCase):
    def test_quantile_with_ties(self):
        f = law([0., 1., 1., 3.], [6., 1., 1., 2.])
        self.assertAlmostEqual(f.mean(.25), 2.6)
        self.assertAlmostEqual(f.mean(1.), .8)
        self.assertEqual(f.quantile(.25), 1.)
        z, slopes = f.at(np.array([0., 1., 2.]), .25)
        np.testing.assert_allclose(z, [3.2, 2.6, 2.8])
        np.testing.assert_allclose(slopes, [-.6, .2, .2])

    def test_pure_is_not_enough(self):
        a = [law([0.]), law([1.])]
        b = [law([0., 1.], [1.-q, q]) for q in (.01, .05)]
        self.assertAlmostEqual(worst(a, b, mixed=False).value, 0.)
        result = worst(a, b)
        self.assertAlmostEqual(result.value, .76)
        self.assertAlmostEqual(result.fraction, .05)
        np.testing.assert_allclose(result.weights(2), [.95, .05])

    def test_interior_is_necessary(self):
        a = [law([0., 2.], [.975, .025])]
        b = [law([0., .6, 3.], [.95, .04, .01])]
        self.assertLess(worst(a, b, .01, .01).value, 0.)
        self.assertLess(worst(a, b, .05, .05).value, 0.)
        u = worst(a, b)
        self.assertAlmostEqual(u.fraction, .025)
        self.assertAlmostEqual(u.value, .44)

    def test_common_strike_insufficient(self):
        a = [law([0., 10.], [.999, .001])]
        b = [law([1.])]
        self.assertGreater(a[0].at(np.array([1.]), .01)[0][0], 1.)
        self.assertAlmostEqual(worst(a, b).value, 0.)

    def test_repeated_populations(self):
        a = [law([0., 2.], [.86, .14])]*6
        b = [law([0., 1.], [.93, .07])]*6
        self.assertAlmostEqual(worst(a, b, .1, .8).value, 1.5)

    def test_same_losses(self):
        rng = np.random.default_rng(294)
        h = [law(rng.exponential(size=100)) for _ in range(3)]
        self.assertAlmostEqual(worst(h, h).value, 0.)

    def test_ordinary_average(self):
        a = [law([0., 1.]), law([1., 2.])]
        b = [law([1., 1.]), law([0., 1.])]
        self.assertAlmostEqual(worst(a, b, 1., 1.).value, 1.)

    def test_old_empirical_comparison(self):
        rng = np.random.default_rng(2401)
        for n in (8, 131, 400, 1000, 24000):
            a, b = rng.normal(size=(2, n))**2
            r = worst([law(a)], [law(b)])
            self.assertAlmostEqual(cvar_band(a, b)["worst_d_CVaR"], r.value, places=10)

    def test_random_direct_programs(self):
        rng = np.random.default_rng(307)
        for j in range(48):
            r = random(rng, j)
            self.assertLess(r["error"], 1.e-8)
            self.assertLess(min(r["mixed"], r["interior"]), 1.e-8)

    def test_general_spectral_bound(self):
        for d in (1, 2, 4):
            for interior in (False, True):
                v = sharp(d, interior, .25)
                self.assertLess(v["error"], 1.e-8)
                self.assertEqual(v["support"], d+1-int(interior))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            law([-1.])
        with self.assertRaises(ValueError):
            law([1.], [0.])
        with self.assertRaises(ValueError):
            worst([], [])
        with self.assertRaises(ValueError):
            worst([law([1.])], [law([.5])], .4, .3)
        with self.assertRaises(ValueError):
            program(([[1.]], [[1.]]), ([[1.]], [[0.]]), .01, .05)
