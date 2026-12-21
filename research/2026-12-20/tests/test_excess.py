from itertools import product
from unittest import TestCase

import numpy as np

from experiments.excess import estimates, fraction, limits, protected, squared, stratified, two_forms
from experiments.excess_core import panels, strata
from experiments.origin import adaptive_radius
from experiments.projection import UniformBins


class CorrectionsTest(TestCase):
    def test_unbiasedness_and_covariance(self):
        # A skewed correct law with a 2-dimensional contrast.
        prob = np.array([.08, .23, .69])
        x = np.array([[.6, -3.], [2., 3.], [-1., .3]])
        mu = prob@x
        covariance = (x-mu).T@(prob[:, None]*(x-mu))
        c = np.array([1., .3, 0.])
        for k in (1, 2, 3):
            est, weights = [], []
            for key in product(range(3), repeat=k+1):
                idx = np.array(key)
                first, second = two_forms(x[idx], mu, c[idx])
                np.testing.assert_allclose(first-second, x[idx[1:]].mean(0)-mu, atol=1.e-14)
                est.append([first, second])
                weights.append(prob[idx].prod())
            a = np.array(est)
            for j in range(2):
                np.testing.assert_allclose(np.average(a[:, j], weights=weights, axis=0), mu, atol=1.e-14)
            v = a[:, 0]-mu
            cov = v.T@(np.array(weights)[:, None]*v)
            self.assertGreaterEqual(np.linalg.eigvalsh(covariance-cov).min(), -1.e-13)
            self.assertGreaterEqual(np.linalg.eigvalsh(cov-covariance/(k+1)).min(), -1.e-13)
            delta = (c-k/(k+1))[:, None]*(x-mu)
            d = delta-prob@delta
            np.testing.assert_allclose(cov, covariance/(k+1)+(1.+1./k)*d.T@(prob[:, None]*d))
        self.assertGreater(np.linalg.norm(prob@(c[:, None]*(x-mu))), .05)

    def test_scale_limits(self):
        for n in (1, 4, 65, 32768):
            s = np.linspace(0., n, 41)
            np.testing.assert_allclose(limits(s, n, 1., "raw"),
                                       adaptive_radius(s, n, 1., n), atol=1.e-12)
            for kind in ("raw", "safe", "strata"):
                x = limits(s, n, 1., kind)
                self.assertTrue((np.diff(x) >= 0.).all())
                np.testing.assert_allclose(limits(s*9., n, 3., kind), 3.*x, atol=1.e-12)
            self.assertTrue((limits(s, n, 1., "safe") >= limits(s, n, 1., "raw")).all())
        self.assertEqual(limits(0., 4, 0., "safe"), 0.)
        with self.assertRaises(ValueError):
            fraction(-1., 2.)

    def test_known_menu(self):
        rng = np.random.default_rng(165)
        p = UniformBins(rng.random((12, 11)), -1., .5)
        y = rng.uniform(-1., 7., p.n)
        w = np.ones(p.n)
        q = rng.uniform(-1., 5., (p.n, 8))
        u = rng.random((64, p.n))
        a = panels(p, y, w, q, 3., u)
        ans, diag = estimates(a)
        self.assertEqual(len(ans), 14)
        diff = a.gains-a.mean
        alpha = fraction(a.variance, squared(diff))
        correction = alpha[:, :, None]*diff
        np.testing.assert_allclose(ans["main"], a.gains[0]-correction[0]+correction[1:].mean(0))
        np.testing.assert_allclose(ans["main"]-ans["excess"], diff[1:].mean(0), atol=1.e-14)
        np.testing.assert_allclose(ans["naive"], a.gains[0]-correction[0])
        np.testing.assert_allclose(ans["one"], a.mean+(diff-correction)[0]-(diff-correction)[1])
        self.assertLess(diag["gap"], 1.e-11)
        b = panels(p, y, w, q, 3., strata(p, y, 65, [12]))
        s, _, _ = stratified(b)
        np.testing.assert_allclose(s["latin"], b.gains.mean(0))
        # Relabel the reference as well as the other actions.
        perm = rng.permutation(q.shape[1])
        shifted, _ = estimates(panels(p, y, w, q[:, perm], 3., u))
        for key, z in ans.items():
            np.testing.assert_allclose(shifted[key], z[:, perm]-z[:, [perm[0]]], atol=2.e-10)

    def test_uniform_position_and_no_high_support(self):
        g = np.array([[[0., .1], [0., 0.]], [[0., .2], [0., 0.]], [[0., 9.], [0., 0.]]])
        moved = np.array([protected(g, [.5, 1.], i)[0] for i in range(3)])
        np.testing.assert_allclose(moved.mean(0), g.mean(0), atol=1.e-14)
        self.assertTrue((squared(moved-g)[:, 0] <= .25+1.e-13).all())
        p = UniformBins([[1., 0.], [0., 1.]], 0., .5)
        sample = panels(p, [.1, .2], [1., 1.], np.array([[1., 1.], [4., 4.]]),
                        4., np.full((64, 2), .4))
        ans, _ = estimates(sample)
        for a in ans.values():
            np.testing.assert_allclose(a, 0., atol=1.e-13)
