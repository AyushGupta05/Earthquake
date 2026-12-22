import unittest

import numpy as np

from experiments.class_checks import action_solution, boundary_trial, compete, menu_checks
from experiments.class_design import Menu, Continuous


class ClassDesignTests(unittest.TestCase):
    def test_small_exact(self):
        for t, expected in (([0.], 1.), ([.1], 1.), ([.5], 1.), ([1.], 1.),
                            ([0., 1.], 2.), ([0., .5, 1.], 3.),
                            ([0., 1./3., 2./3., 1.], 3.5)):
            ans = Menu(t).solve()
            self.assertAlmostEqual(ans.cost, expected, places=9)
            self.assertAlmostEqual(ans.lower, expected, places=9)
            self.assertAlmostEqual(action_solution(np.array(t))[0], expected, places=9)

    def test_dual_and_independent_checks(self):
        rng = np.random.default_rng(2270)
        for t in ([0., .6, .9], [.07, .11, .43, .65, .82], [.01, .05, .5]):
            x = np.array(t)
            trial = menu_checks(x, rng, True, 5)
            self.assertLess(trial["direct_gap"], 1.e-8)
            fit = Menu(x).solve()
            mirror = Menu(1.-x[::-1]).solve()
            self.assertAlmostEqual(fit.cost, mirror.cost, places=9)
            self.assertLessEqual(fit.cost, fit.uniform_cost+1.e-9)
            q = Menu(x)
            idx = np.argwhere(q.d > 0.)
            w, d = q.rows(idx)
            np.testing.assert_allclose(w[np.arange(len(idx)), idx[:, 0]], 1.)
            np.testing.assert_allclose(q.integrals(x)[tuple(idx.T)],
                                       np.einsum("ij,j->i", w, x)*d)

    def test_measure(self):
        obj = Continuous()
        self.assertAlmostEqual(obj.cost, 6.66901762841477, places=10)
        self.assertAlmostEqual(obj.support, .02095493116387, places=11)
        self.assertLess(obj.support, .05)
        self.assertGreater(obj.atom, 1.)
        self.assertTrue((np.diff(obj.point(np.linspace(0., 1./3., 400))) < 0.).all())
        for x in np.linspace(0., 1./3., 11):
            self.assertLess(boundary_trial(obj, x)["discrepancy"], 1.e-11)
        for t in (0., 1.e-4, .016, .25):
            for r in (t+.01, .3, .4, .5):
                self.assertLess(compete(obj, t, r), 1.e-10)

    def test_quadrature(self):
        c = Continuous()
        t, p = c.quadrature(24)
        self.assertTrue((np.diff(t) > 0.).all())
        np.testing.assert_allclose(t, 1.-t[::-1], atol=1.e-13)
        np.testing.assert_allclose(p, p[::-1], atol=1.e-13)
        self.assertAlmostEqual(p.sum(), 1., places=13)
        self.assertAlmostEqual((p*t).sum(), .5, places=13)
        self.assertAlmostEqual(p[0], c.atom/c.cost)
        with self.assertRaises(ValueError):
            c.quadrature(0)
        with self.assertRaises(ArithmeticError):
            Menu([.1, .2]).solve(max_steps=0)

    def test_endpoint_only_correction_fails(self):
        # t approaches 0 from above. Half the low mass has a within-class error.
        # The other half meets all the high mass at a signal with switch 1/3.
        self.assertAlmostEqual(.5*1.+1.5*2./9., 5./6.)
        c = Continuous()
        self.assertLess(abs(compete(c, 0., 1./3.)), 1.e-12)
