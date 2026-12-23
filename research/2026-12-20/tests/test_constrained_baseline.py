import unittest

import numpy as np

from experiments import constrained_baseline as cb


class BaselineResult(unittest.TestCase):
    def test_common_feasible_action_and_incompatible_gains(self):
        for args in cb.cases(1./32, 1.e-8):
            row = cb.verify(1./32, 1.e-8, *args)
            self.assertGreater(row["high"], row["low"])
            self.assertLessEqual(row["certified"], row["low"]+1.e-12)
            if row["example"] in ("interval", "envelope"):
                self.assertAlmostEqual(row["common_regret"], 0.)
            if row["example"] == "interval":
                self.assertGreater(row["certified"], 0.)
            else:
                self.assertEqual(row["certified"], 0.)

    def test_direction_and_kinks(self):
        q = cb.cr.Law(np.array([.1, .4, .5]), np.array([-1., 0., 1.]),
                      np.array([[0., 1., 0.], [.8, .1, .1], [.98, .02, 0.]]))
        a, b = np.array([0., .1, -.4]), np.array([-.4, 0., .5])
        self.assertEqual(cb.jump_bound(q, a, -a, 1.e-9), 0.)
        self.assertGreaterEqual(cb.jump_bound(q, b, a, 1.e-10), .04)
        self.assertLess(cb.jump_bound(q, a, b, 1.e-10), .04)
        for z in [1.e-10, (.4*.8*.9/11.)**2, .01]:
            for first, second in [(a, b), (b, a), (a, -a)]:
                self.assertAlmostEqual(cb.jump_bound(q, first, second, z),
                                       cb.primal(q, first, second, z))
        with self.assertRaises(ValueError):
            cb.certify(q, b, 0., 1.e-9)
        with self.assertRaises(ValueError):
            cb.jump_bound(q, a, b, 0.)

    def test_small_absolute_support_and_budget(self):
        q = cb.cr.Law(np.array([.125, .875]), np.array([-1., 5.e-10]),
                      np.array([[0., 1.], [1., 0.]]))
        b, a = np.array([1., 0.]), np.zeros(2)
        for z in (1.e-24, 1.e-48, 1.e-200):
            expected = 11.*np.sqrt(z)/5.e-10
            self.assertAlmostEqual(cb.primal(q, b, a, z)/expected, 1.)
            self.assertAlmostEqual(cb.jump_bound(q, b, a, z)/expected, 1.)

    def test_many_negligible_coefficients(self):
        x = np.r_[.1, np.full(500, .00005), .875]
        y = np.array([-1., 1.76e-7, .11])
        q = cb.cr.Law(x, y, np.eye(3)[[2]+[1]*500+[0]])
        b, a = np.r_[-np.ones(501), 0.], np.zeros(502)
        for method in (cb.jump_bound, cb.primal):
            self.assertAlmostEqual(method(q, b, a, 1.e-6), .12499996, places=14)

    def test_float32_kink(self):
        def single(a):
            return np.array(a, dtype="f4")
        q = cb.cr.Law(single([1.]), single([41./64]), single([[1.]]))
        b, a = single([1.]), single([0.])
        for method in (cb.primal, cb.jump_bound):
            self.assertAlmostEqual(method(q, b, a, 1.e-48)/(11.e-24*64./41.), 1.)
            with self.assertRaises(ValueError):
                method(q, b, np.zeros(2), 1.e-4)

    def test_random_points_and_population_bounds(self):
        rng = np.random.default_rng(33841)
        y = np.array([-1., -.2, -1.e-6, 0., 1.e-6, .4, .9])
        for _ in range(32):
            x = rng.dirichlet(np.ones(5))
            masses = rng.dirichlet([4., 9., 8., .3, .1, .1, .1], size=5)
            q = cb.cr.Law(x, y, masses)
            w = 10.**rng.uniform(-5., -1.)
            p = cb.cr.Law(x, y, (1.-w)*masses+w*rng.dirichlet(np.ones(7), size=5))
            z = cb.cr.divergence(p, q)["distance"]
            a, b = rng.uniform(-1., 1., size=(2, 5))
            low, penalty = cb.numerator(q, b, a, z)
            self.assertAlmostEqual(penalty, cb.primal(q, b, a, z), places=8)
            self.assertLessEqual(low, p.prevalence()*(p.risk(b)[1]-p.risk(a)[1])+1.e-12)
            if p.prevalence() <= .125:
                report, gain = cb.certify(q, b, .125, z)
                self.assertLessEqual(p.risk(report)[0], p.risk(b)[0]+1.e-12)
                self.assertLessEqual(p.risk(report)[1]+gain, p.risk(b)[1]+1.e-12)
