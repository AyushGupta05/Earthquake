import unittest
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize_scalar
import torch
from threadpoolctl import threadpool_limits

from experiments import budget_replay, regret_replay as replay
from experiments.projection import UniformBins
from experiments.regret_median import Pair, area
from experiments.spectral import NAMES


def risk(p, t, cost, x, normalized):
    """Independent quadrature by splitting every bin at the kink and cutoff."""
    edges = np.unique(np.r_[np.arange(len(p)+1), x, t])
    ends = edges[(edges >= 0.) & (edges <= len(p))]
    mid = .5*(ends[1:]+ends[:-1])
    mass = p[mid.astype(int)]*np.diff(ends)*np.where(mid >= t, cost, 1.)
    return (mass*abs(x-mid)).sum()/(mass.sum() if normalized else 1.)


class RobustForecast(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(235)
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)
        context = threadpool_limits(1)
        self.addCleanup(context.restore_original_limits)

    def test_integral(self):
        f = UniformBins(self.rng.random((25, 20)))
        x = self.rng.normal(size=(25, 10))*4.
        expected = np.column_stack([f.integral(v) for v in x.T])
        np.testing.assert_allclose(area(f, x), expected, atol=1.e-14)

    def test_piecewise_density(self):
        opt = dict(method="bounded", bounds=(0., 6.), options={"xatol": 1.e-12})
        for t in (-1., 2., 3.6, 7.):
            a, b = (UniformBins(self.rng.gamma(.3, size=(2, 6)), 0., 1.) for _ in range(2))
            prices = np.array([.1, 1., 4., 256.])
            z = Pair.fit(a, b, t, prices)
            for normalized in (False, True):
                q = z.balance(normalized)
                np.testing.assert_allclose(q, Pair.fit(b, a, t, prices).balance(normalized),
                                           atol=1.e-9)
                self.assertTrue((np.diff(q, axis=1) >= 0.).all())
                for i, j in np.ndindex(q.shape):
                    def one(k, x):
                        return risk((a, b)[k].p[i], t, prices[j], x, normalized)
                    low = [minimize_scalar(lambda x: one(k, x), **opt).fun for k in range(2)]
                    def loss(v):
                        return max(one(k, v)-low[k] for k in range(2))
                    exact = minimize_scalar(loss, **opt)
                    self.assertLessEqual(loss(q[i, j]), exact.fun+1.e-8)
                    self.assertAlmostEqual(z.worst(q, normalized)[i, j], loss(q[i, j]), places=8)

    def test_flat_regions_and_ties(self):
        a = UniformBins([[1, 0, 0, 1], [1, 0, 0, 0]], 0., 1.)
        b = UniformBins([[1, 0, 0, 1], [0, 0, 0, 1]], 0., 1.)
        z = Pair.fit(a, b, 2., [1., 1., 5., 10.])
        out = z.balance()
        np.testing.assert_array_equal(out[0], z.a.q[0])
        np.testing.assert_allclose(out[1, :2], 2.)
        np.testing.assert_allclose(z.balance(True)[1], 2.)
        self.assertGreater(out[1, -1], 2.)
        with self.assertRaises(ValueError):
            Pair.fit(a, b, 1., [2., 1.])
        with self.assertRaises(ValueError):
            Pair.fit(a, UniformBins([[1.]]), 1., [1.])

    def test_holdout(self):
        n = 276
        x = self.rng.normal(size=(n, 8))
        y = self.rng.uniform(0., 5., n)
        f = UniformBins(self.rng.random((n, 48)))
        args = f, f.quantile(.5), x
        tail = 5., np.ones(n), np.arange(n) % 3
        _, theta, _ = replay.fit_blocks(*args, y, *tail)
        for j in (0, 1, 2):
            mask = tail[-1] == j
            _, change, _ = replay.fit_blocks(*args, y+2.*mask, *tail)
            for key, v in theta.items():
                np.testing.assert_array_equal(v[mask], change[key][mask])

    def test_replay(self):
        rng = self.rng
        n, m = 275, 9
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:],
                               weights=rng.uniform(.2, 2., n))
        local = [rng.normal(size=u) for u in [(n+m, 4), (n+m, 3, len(NAMES)), (n+m, 3, 7)]]
        def bank(size):
            a = rng.uniform(2., 6., (size, 3))
            return rng.uniform(size=(size, 3, 101)), a, a+.01
        args = ("geofon", role, bank(n), bank(m), local, rng.uniform(2., 8., n),
                np.arange(n)//3, 2)
        q, logs, cert, err = budget_replay.predict(*args, batch=5, recipe=replay)
        old = budget_replay.predict(*args, batch=m)[0]
        self.assertEqual(set(q), set(replay.METHODS))
        self.assertEqual(len(logs), len(replay.RECIPES)+2)
        self.assertEqual([s["block"] for s in cert], [0, 1, 2, -1])
        self.assertEqual(cert[-1]["count"], n*len(replay.K))
        self.assertLessEqual(err, 1.e-9)
        np.testing.assert_allclose(q[replay.CHECK], old["P233_old"], atol=1.e-9, rtol=0.)

    def test_no_high_gain(self):
        z = np.zeros((2, 2+len(replay.K)))
        z[0, 13] = .03
        self.assertEqual(replay.select(z), (13, 13, 0.))
        with self.assertRaises(ValueError):
            replay.select(z[:, :3])
