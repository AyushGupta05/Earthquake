import unittest

import numpy as np

from experiments import constrained_certificate as c


class Certificate(unittest.TestCase):
    def test_zero_and_positive(self):
        for score in c.cr.SCORES:
            out = c.positive(.03125, 1.e-12, score)
            self.assertGreater(out["certified"], .5)
            self.assertLessEqual(out["certified"], out["achieved"])
            p = c.positive(.125, 0., score)
            self.assertAlmostEqual(p["certified"], 1.)
            for margin in (None, (4., 1.), (2., .5)):
                for case, w, expected in c.cases(.125, 1.e-7, score, margin):
                    result = c.validate(.125, 1.e-7, score, margin, case, w, expected)
                    self.assertGreater(result["high"], 0.)
                    self.assertAlmostEqual(result["low"], 0.)
                    self.assertEqual(result["certified"], 0.)
                    self.assertAlmostEqual(c.cr.minimax(w.truth, w.b)[2], w.regret)

    def test_distance_limits(self):
        pi = 1./16
        for margin in [(4., 1.), (10000., .8), (1.e9, .5)]:
            for z in [1.e-10, .01]:
                w = c.interior(pi, z, margin)
                target = min(pi, *c.scales(z/4., margin))*(1.+w.b[1])/(8*pi)
                result = c.validate(pi, z, "distance", margin, "prevalence", w, target)
                self.assertLessEqual(result["deployment"], z)
                self.assertEqual(result["certified"], 0.)
        self.assertTrue(np.isinf(c.uniform("distance", pi, 1.e-10)))
        with self.assertRaises(ValueError):
            c.uniform("kl", pi, -1.e-10)
        with self.assertRaises(ValueError):
            c.uniform("distance", pi, 1.e-10, (1., 1.))

    def test_known_bound_reaches_both_worlds(self):
        x, y = np.array([.1, .9]), np.array([-1., 1.])
        b = np.array([0., 0.])
        q = c.cr.Law(x, y, np.array([[.9, .1], [.999, .001]]))
        p = c.cr.Law(x, y, q.p+np.array([[-9.e-7, 9.e-7], [1.e-7, -1.e-7]]))
        np.testing.assert_allclose(p.prevalence(), q.prevalence(), rtol=1.e-12)
        for score in ["kl", "brier"]:
            z = c.cr.divergence(p, q)[score]
            report, amount = c.certify(q, b, p.prevalence(), score, z)
            for truth in (p, q):
                a, h = truth.risk(report)
                self.assertLessEqual(a, truth.risk(b)[0]+1.e-10)
                self.assertLessEqual(h, truth.risk(b)[1]-amount+1.e-10)
