import unittest

import numpy as np

from experiments import constrained_examples as ex, constrained_checks as c


class Counterexamples(unittest.TestCase):
    def test_prevalence(self):
        for pi in (.125, 1./64):
            for mode in c.cr.SCORES:
                for margin in (None, (4., 1.), (2., .5)):
                    z = 1.e-7
                    w = ex.rare(pi, z, mode) if margin is None else ex.interior(pi, z, mode, margin)
                    out = c.check(w, pi, mode, margin, budget=z)
                    self.assertAlmostEqual(out["lp"], out["exact"])
                    self.assertGreater(out["lp"], 0.)
                    self.assertGreaterEqual(out["g_min"], .25)

    def test_slack_obstruction(self):
        for g in (.0625, .015625):
            for interior in (True, False):
                w = ex.nearly_optimal(.01, 1.e-8, g, interior)
                out = c.check(w, .01, "kl", (4., 1.) if interior else None, budget=1.e-8)
                self.assertAlmostEqual(out["g_min"], g)
                self.assertAlmostEqual(out["lp"], np.sqrt(1.e-8/22)/(2*g))

    def test_boundary(self):
        for with_margin in (True, False):
            w = ex.zero(.02, .001, with_margin)
            out = c.check(w, .02, "kl")
            self.assertAlmostEqual(out["g_min"], 0.)
            self.assertAlmostEqual(out["lp"], 1. if with_margin else .5)
        w = ex.improvement(.01, .0001)
        out = c.check(w, .01, "distance")
        self.assertAlmostEqual(out["lp"], 0.)
        self.assertTrue(out["deployment"] < 1.e-7)
        np.testing.assert_allclose([p.risk(w.b)[1] for p in w.truth], [1., 0.])

    def test_different_powers(self):
        z, pi = 1.e-12, 1./16
        for mode, power in zip(c.cr.SCORES, (1./3, .4, .5, .5), strict=True):
            def size(v):
                return c.check(ex.interior(pi, v, mode, (4., 1.)), pi, mode, (4., 1.),
                               budget=v)["lp"]
            self.assertAlmostEqual(np.log10(size(100*z)/size(z))/2., power, places=3)
        with self.assertRaises(ArithmeticError):
            c.check(ex.rare(pi, z, "distance"), pi, "distance", (4., 1.))
        with self.assertRaises(ValueError):
            ex.interior(pi, z, "distance", (1., 1.))
