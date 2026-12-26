import itertools
import unittest

import numpy as np
from scipy.optimize import brentq

from experiments import power_rule as rule, power_trials as trials
from experiments.leave_out import coefficients, radius


class RecoveryTests(unittest.TestCase):
    def test_solve_on_positive_branch(self):
        for a in (.5, .75, 1., 1.5, 2., 12.):
            eta = .1
            beta, _, h0 = rule.parameters(a, eta)
            for s in (0., .1, 1., 33., 1.e6):
                def value(t):
                    return t-s-np.sqrt(2.*t*(h0+(beta+1.)*np.log1p(t)))
                sol = brentq(value, max(s, 2.*h0), 1.e8)
                u, r = rule.upper(s, a, eta)
                self.assertAlmostEqual(sol/u, 1., places=12)
                if a == 1.:
                    np.testing.assert_allclose([u, r], radius(s, eta))
        with self.assertRaises(ValueError):
            rule.upper(-1., 1., .1)

    def test_deletion_and_first_power(self):
        rng = np.random.default_rng(71)
        y = rng.normal(size=(27, 4))*.08
        h = y*.25
        bound = .6
        for a in (.5, 1., 2.):
            ans, w, cap = rule.estimate(y, h, bound, a, .25)
            self.assertLessEqual(np.linalg.norm(y.mean(0)-ans), cap)
            explicit = []
            for i in range(len(y)):
                x = np.delete((y-h)/bound, i, axis=0)
                explicit.append(rule.weights(np.linalg.norm(x.sum(0)), np.sum(x*x),
                                             a, .25)["combined"])
            np.testing.assert_allclose(w, explicit)
            np.testing.assert_allclose(ans, (h+w[:, None]*(y-h)).mean(0))
        env = np.full(len(y), .5)-np.linalg.norm(h, axis=1)
        _, w, _ = rule.estimate(y, h, .5, .5, .5)
        # The guard is inactive on this design. Half the budget reproduces P177.
        expected = coefficients(y, h, env, [1., 2.], np.zeros((len(y), 1)))
        np.testing.assert_allclose(w, expected["main"])

    def test_unequal_means_and_singular_covariance(self):
        values = np.array([[.7, -.3], [.2, .5], [-.8, .1], [0., -.4], [.4, .1]])
        values = np.c_[values, values.sum(1)]*.5
        prob = np.array([.05, .4, .9, .2, .7])
        h = prob[:, None]*values
        v = np.sum(prob*(1.-prob)*np.sum(values**2, axis=1))
        for a in (.5, .75, 1., 1.5):
            direct = np.zeros((3, 3))
            result = np.zeros_like(direct)
            bias = np.zeros(3)
            for s in itertools.product([0, 1], repeat=len(h)):
                z = np.array(s)
                y = values*z[:, None]
                p = np.prod(np.where(z, prob, 1.-prob))
                estimate, _, _ = rule.estimate(y, h, 1., a, .25)
                base = (y-h).mean(0)
                diff = estimate-h.mean(0)
                bias += p*diff
                direct += p*np.outer(base, base)
                result += p*np.outer(diff, diff)
            np.testing.assert_allclose(bias, 0., atol=1.e-14)
            gap = direct*.25/(1.+v)**(2.*a-1.)-result
            self.assertGreaterEqual(np.linalg.eigvalsh(gap).min(), -1.e-14)

    def test_zero_bound_and_bad_domains(self):
        y = np.zeros((2, 2))
        estimate, weight, cap = rule.estimate(y, y, 0.)
        self.assertFalse(estimate.any() or weight.any() or cap)
        self.assertEqual(rule.estimate([[0.]], [[1.]], 1.)[1][0], 0.)
        for bound in (0., .5, -1., np.nan):
            with self.assertRaises(ValueError):
                rule.estimate(y, 1.+y, bound)
        for a, eta in ((.4, .25), (.5, 0.), (1., 1.1), (np.inf, 1.)):
            with self.assertRaises(ValueError):
                rule.estimate(y, y, 1., a, eta)

    def test_count_aggregation(self):
        n, q, p = 7, .26, .125
        y = np.array(list(itertools.product([0., 1.], repeat=n)))
        mass = np.prod(np.where(y, q, 1.-q), axis=1)
        reports = [n*rule.estimate(z[:, None], np.full((n, 1), p), 1.)[0][0] for z in y]
        mse = np.sum(mass*(np.asarray(reports)-n*q)**2)
        rows = trials.binary(n, q, -p, 1.-p, 1., .25)
        v = next(v for v in rows if v["method"] == "combined")
        self.assertAlmostEqual(v["mse"], mse)
        self.assertAlmostEqual(v["bias"], mass@reports-n*q)

    def test_wrong_model_activation_and_cancellation(self):
        y = np.ones((4096, 1))
        z, _, _ = rule.estimate(y, 0.*y, 1.)
        self.assertEqual(z[0], 1.)
        cases = list(trials.cancellation())
        self.assertTrue(all(v["fraction"] <= 1. for v in cases if v["model_energy"]))
        self.assertGreater(max(v["fraction"] for v in cases if not v["model_energy"]), 10.)
        self.assertLess(max(v["combined_fraction"] for v in trials.vectors()), 1.)
