import unittest

import numpy as np

from experiments import constrained_regret as cr


class Population(unittest.TestCase):
    def test_divergences(self):
        x = np.array([.2, .8])
        y = np.array([-1., -.8, 0., .3, 1.])
        rng = np.random.default_rng(1031)
        for _ in range(12):
            p, q = [cr.Law(x, y, rng.dirichlet(np.ones(len(y)), len(x))) for _ in range(2)]
            d = cr.divergence(p, q)
            np.testing.assert_allclose(list(d.values())[:3], cr.objective(p, q),
                                       atol=1.e-14, rtol=0.)
            self.assertTrue(np.isinf(q.margin(.75)))
            z = cr.divergence(p.augment(20.), q.augment(20.))
            for k in d:
                self.assertAlmostEqual(d[k], 20.*z[k])
            np.testing.assert_allclose(list(cr.divergence(p, p).values()), 0., atol=1.e-15)

    def test_one_input(self):
        p = cr.Law(np.ones(1), np.array([-1., 0., 1.]), np.array([[.8, .1, .1]]))
        b = np.array([-.4])
        a, val = cr.oracle(p, b)
        np.testing.assert_allclose(a, b)
        self.assertAlmostEqual(p.slack(b), .36)
        self.assertAlmostEqual(val, .9)
        report, fail = cr.tightened(p, b, 0., "distance")
        self.assertFalse(fail)
        np.testing.assert_allclose(report, a)
        report, fail = cr.tightened(p, b, 1., "distance")
        self.assertTrue(fail)
        np.testing.assert_array_equal(report, b)

    def test_minimax_uses_intermediate_action(self):
        x = np.array([.25, .75])
        y = np.array([-1., 0., 1.])
        # One world wants 0, the other 1. Moving the second action down pays either cost.
        laws = [cr.Law(x, y, np.array([[.5, u, .5-u], [1., 0., 0.]])) for u in [.1, .4]]
        a, v, regret = cr.minimax(laws, np.zeros(2))
        self.assertAlmostEqual(a[0], .5)
        np.testing.assert_allclose(v, .2)
        self.assertAlmostEqual(regret, .3)
        for p in laws:
            self.assertLessEqual(p.risk(a)[0], p.risk(np.zeros(2))[0]+1.e-10)

    def test_random_safe_reports(self):
        rng = np.random.default_rng(772)
        for _ in range(8):
            x = rng.dirichlet(np.ones(4))
            y = np.array([-1., -.2, .1, .5, 1.])
            p = cr.Law(x, y, rng.dirichlet(np.ones(len(y)), len(x)))
            q = cr.Law(x, y, .99*p.p+.01*rng.dirichlet(np.ones(len(y)), len(x)))
            b = np.ones(4)
            for score, z in cr.divergence(p, q).items():
                report, _ = cr.tightened(q, b, z, score)
                self.assertLessEqual(p.risk(report)[0], p.risk(b)[0]+1.e-9)
            self.assertAlmostEqual(p.margin(1.), max(p.marginal()[2]*10,
                                                     p.marginal()[1:3].sum()*5,
                                                     p.marginal()[1:4].sum()*2))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            cr.Law(np.ones(1), np.array([0., 0.]), np.array([[.3, .7]]))
        p = cr.Law(np.ones(1), np.array([-1.]), np.ones((1, 1)))
        with self.assertRaises(ValueError):
            cr.oracle(p, np.zeros(1))
        with self.assertRaises(ValueError):
            p.augment(.01)
