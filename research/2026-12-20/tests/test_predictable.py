import itertools
import unittest

import numpy as np

from experiments.predictable import (NAMES, boundary, estimate, norms, paths,
                                     permutations, plugin, predictable)
from experiments.predictable_gains import Design, ODDS, auxiliary
from experiments.projection import UniformBins


class Predictable(unittest.TestCase):
    def test_enumeration(self):
        # Rank two in R^3, repeated nonlinear measurements per group.
        n = 5
        support = np.array([[2., 1., 3.], [-1., 1., 0.], [0., -2., -2.]])
        p = np.array([2., 4., 3.])/9.
        multiplier = np.array([3., .375, .5])
        self.assertAlmostEqual(multiplier @ p, 1.)
        sequences = np.array(list(itertools.product(range(3), repeat=n)))
        mass = p[sequences].prod(1)
        x = support[sequences]/n
        v = (p @ (norms(support)**2)) / n**2
        state = paths(x, np.full(x.shape[:2], v), np.sqrt(14.)/n,
                      np.log(multiplier[sequences])[..., None], 1./n)
        a = x.sum(1)
        k = (a.T*mass)@a
        for key, level in dict(main=.2, norm=.2, switch=.2, root=np.sqrt(.2), quarter=.25).items():
            correction = np.einsum("ij,ijk->ik", state.steps[key], x)
            np.testing.assert_allclose(mass@correction, 0., atol=1.e-14)
            self.assertGreaterEqual(np.linalg.eigvalsh(
                level*k-(correction.T*mass)@correction).min(), -1.e-12)
        self.assertTrue(np.any(state.steps["main"] == 1.))
        self.assertGreater(norms((mass*state.terminal)@a), .01)
        # No observation can decide its own weight.
        for i in range(n):
            same = np.all(sequences[:, :i] == 0, axis=1)
            self.assertEqual(np.ptp(state.steps["main"][same, i]), 0.)

    def test_direct_update(self):
        rng = np.random.default_rng(90)
        n, p = 23, 6
        x = rng.normal(size=(4, n, p))
        v = np.broadcast_to(np.arange(n)+1., (4, n))
        bound = 6.
        tau = .14
        logs = rng.uniform(-.2, .4, size=(4, n, 3))
        state = paths(x, v, bound, logs, tau)
        rate = 1./(np.sqrt(v[0].sum()/(2.*np.log(8./tau)))+bound/3.)
        for a, y, z in zip(state.steps["main"], x, logs):
            peak = 1.
            for i in range(n):
                self.assertAlmostEqual(a[i], min(1., .5*tau*peak))
                c = np.cosh(rate*norms(y[:i+1].sum(0)))
                penalty = rate**2*v[0, :i+1].sum()/(2.*(1.-bound*rate/3.))
                peak = max(peak, .5*(c*np.exp(-penalty)+np.exp(z[:i+1].sum(0)).mean()))
        m = np.ones((5, 8))
        w, _ = predictable(m, .4)
        np.testing.assert_allclose(w, .2*np.exp(1.))

    def test_shift_and_average(self):
        n = 2048
        rng = np.random.default_rng(10)
        y = np.column_stack([rng.normal(size=n), rng.uniform(.8, 1.2, n)])/n
        h = np.zeros_like(y)
        ix = permutations(n, 131, 7)
        variance = np.full(n, 1./n**2)
        b = norms(y).max()
        est, stats = estimate(y, h, variance, b, None, ix)
        self.assertEqual(set(est), set(NAMES))
        self.assertGreater(stats["main_weight"], .75)
        self.assertEqual(stats["excess"], 0.)
        self.assertLess(norms(est["main"]-y.sum(0)), boundary(1./n, b, 1./n))
        values = [estimate(y, h, variance, b, None, [j])[0]["main"] for j in ix]
        np.testing.assert_allclose(est["main"], np.mean(values, axis=0), atol=1.e-13)
        np.testing.assert_allclose(est["first"], values[0])
        extreme = np.full((n, 4), 20.)
        stressed, info = estimate(y, h, variance, b, extreme, ix)
        self.assertGreater(info["log_peak"], 1000.)
        self.assertGreater(info["main_weight"], .999)
        np.testing.assert_allclose(stressed["direct"], y.sum(0))

    def test_corner(self):
        x = np.array([[1., 3.]])
        y = np.zeros_like(x)
        z, _ = estimate(x, y, [0.], 4., None, [[0]])
        np.testing.assert_allclose(z["main"], x[0])
        self.assertEqual(plugin(x, y), 0.)
        self.assertEqual(plugin(np.eye(2), np.eye(2)), 1.)
        for args in ((x, y, [0.], 1., None, [[0]]), (x, y, [0.], 4., None, [[1]]),
                     (x, x, [0.], 0., [[np.inf]], [[0]]), (x, y, [-1.], 4., None, [[0]])):
            with self.assertRaises(ValueError):
                estimate(*args)


class Gains(unittest.TestCase):
    def test_clustered(self):
        rng = np.random.default_rng(123)
        n = 50
        w = np.square(rng.uniform(.2, 1., n))
        group = np.arange(n)%9
        f = UniformBins(rng.uniform(size=(n, 5)), lower=0., width=1.)
        q = rng.uniform(-1., 7., (n, 8))
        y = rng.uniform(-2., 7., n)
        y[0] = 3.5
        d = Design.from_bins(f, q, y, 3.5)
        results, rows = d.apply(q, y, 3.5, group, w, 8)
        self.assertEqual(len(rows), 2)
        for i, r in enumerate(rows):
            self.assertEqual(r["groups"], 9)
            loss = np.abs(y[:, None]-q)
            g = loss[:, [0]]-loss
            if i:
                g[y < 3.5] = 0.
            np.testing.assert_allclose(results["direct"][i], np.average(g, axis=0, weights=w))
            np.testing.assert_allclose(results["model"][i], np.average(
                d.expected[:, i], axis=0, weights=w))
        bets = np.exp(auxiliary(d.cdf, d.tail, y>=3.5, True, group, w))
        for i in range(9):
            take = group == i
            z = (ODDS**(y[take, None] >= 3.5))/(1.+d.tail[take, None]*(ODDS-1.))
            np.testing.assert_allclose(np.average(z, axis=0, weights=w[take]), bets[i, -6:])
        a, _ = d.apply(q, y, 3.5, np.repeat(group, 2)[::2], w*12., 8)
        np.testing.assert_allclose(a["main"], results["main"], atol=1.e-13)

    def test_outside(self):
        f = UniformBins(np.ones((3, 2)), lower=0., width=1.)
        y = np.array([1., 3., 10.])
        actions = np.tile([1., 2., 3.], (3, 1))
        d = Design.from_bins(f, actions, y, 3.)
        out, stat = d.apply(actions, y, 3., np.arange(3), np.ones(3), 2)
        self.assertEqual(stat[1]["variance"], 0.)
        np.testing.assert_allclose(out["main"][1], [0., 2./3., 4./3.])
        with self.assertRaises(ValueError):
            d.part([0]).apply(actions, y, 3., np.arange(3), np.ones(3), 2)
