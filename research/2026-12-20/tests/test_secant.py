import unittest
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments import secant as s, secant_replay
from experiments.probe import warp
from experiments.projection import UniformBins
from experiments.spectral import NAMES


def quadrature(law, a, b, t, ratios):
    """Exact integration of the original piecewise affine contrast on each bin."""
    edges = law.lower+law.width*np.arange(law.k+1)
    intervals = np.unique(np.clip(np.r_[edges, a, b, t], edges[0], edges[-1]))
    mid = (intervals[1:]+intervals[:-1])*.5
    bins = np.searchsorted(edges, mid)-1
    mass = np.diff(intervals)*law.p[0, bins]/law.width
    d = abs(a-mid[:, None])-abs(b-mid[:, None])
    return np.sum(d*mass[:, None]*np.where((mid >= t)[:, None], ratios, 1.), axis=0)


class SecantTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(228)
        self.f = UniformBins(self.rng.uniform(size=(14, 11))**2, lower=-.4, width=.17)

    def test_moments_against_quadrature(self):
        ratios = s.RATIOS
        y = self.rng.normal(size=self.f.n)
        for t in (-.5, .17, .821, 4.):
            slopes = s.contrast(self.f, y, t, ratios)[1]
            for i in (0, 7, 12):
                p = s.subset(self.f, [i])
                a, b = [s.wmed(warp(p, x), t, ratios) for x in (-1., 1.)]
                q = s.moments(p, a, b, ratios, t)
                np.testing.assert_allclose(q[0], quadrature(p, a[0], b[0], t, ratios), atol=1.e-12)
                for theta in (-1., -.45, 0., .4, 1.):
                    base = warp(p, theta)
                    actual = quadrature(base, a[0], b[0], t, ratios)
                    np.testing.assert_allclose(actual-q[0], slopes[i]*theta, atol=1.e-11)
        with self.assertRaises(ValueError):
            s.contrast(self.f, y, .5, [1., np.nan])

    def test_price_convention(self):
        y = self.rng.normal(size=100)
        w = self.rng.uniform(.5, 4., 100)
        for t in (.27, -20., 20.):
            k, mat, stats = s.price_weights(y, w, t)
            p = stats["prevalence"]
            self.assertTrue(0. < p < 1.)
            np.testing.assert_allclose(np.sum(mat*(1.-p+p*k[:, None]), axis=0), 1., atol=1.e-11)
            self.assertAlmostEqual(np.sum(mat[:, 0]), np.sum(mat[:, -1]))
            self.assertAlmostEqual(np.sum(mat[:, 0]*k), np.sum(mat[:, -1]*k))
            np.testing.assert_allclose(mat, s.price_weights(y, w*4., t)[1])
        with self.assertRaises(ValueError):
            s.price_weights(y, -w, 5.)

    def test_inactive_and_efficient(self):
        law = UniformBins([[0., 1., 0.]], 0., 1.)
        x, y = s.contrast(law, [1.2], 1.2, s.RATIOS)
        np.testing.assert_allclose([x, y], 0., atol=1.e-12)
        self.assertIsNone(s.regress(np.ones((1, 1)), np.ones(1), x[:, 0], y[:, 0]))
        law = self.f
        scores = law.cdf[:, :-1]+law.cdf[:, 1:]-1.
        _, load = s.bin_score(law, 0.)
        for theta in (-1., -.1, 0., .6, 1.):
            truth = warp(law, theta)
            np.testing.assert_allclose((truth.p*scores).sum(axis=1), theta*load, atol=1.e-13)

    def test_roles_and_single_rows(self):
        rng = self.rng
        n, m = 123, 13
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:], weights=np.ones(n))
        local = [rng.normal(size=u) for u in [(n+m, 4), (n+m, 3, len(NAMES)), (n+m, 3, 7)]]

        def bank(rows):
            z = rng.uniform(size=(rows, 3, 101))
            a = rng.uniform(2., 6., (rows, 3))
            return z, a, a+.01

        before = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with threadpool_limits(1):
                q, logs, checks, err = secant_replay.predict(
                    "geofon", role, bank(n), bank(m), local, rng.uniform(2., 8., n),
                    np.arange(n)//2, 2, batch=5)
        finally:
            torch.set_num_threads(before)
        self.assertEqual(set(q), set(s.METHODS))
        self.assertEqual(len(logs), len(s.LAWS)+len(s.SCORES))
        self.assertEqual([r["block"] for r in checks], [0, 1, 2, -1])
        self.assertEqual(checks[-1]["n_train"], n)
        self.assertEqual(sum(r["n_train"] for r in checks[:3]), 2*n)
        self.assertTrue(np.isfinite(list(q.values())).all())
        self.assertLess(err, 1.e-9)
        role.test = ix[:1]
        with self.assertRaises(ValueError):
            secant_replay.predict("geofon", role, None, None, None, ix[:n], ix[:n], 0)

    def test_no_high_fallback(self):
        g = np.zeros((2, len(s.CANDIDATES)))
        g[0, 3] = 1.
        self.assertEqual(s.select(g), (3, 3, 0.))
        g[0, 0] = .2
        with self.assertRaises(ValueError):
            s.select(g)
