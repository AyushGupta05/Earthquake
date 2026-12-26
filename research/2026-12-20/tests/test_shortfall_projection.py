import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import budget_replay, projection_replay as policy, shortfall_replay as previous
from experiments.landmark import block_split
from experiments.projection_checks import trial
from experiments.shortfall_projection import (
    Band, SHAPES, TOL, allocate, design, movement, objective, solve,
)
from experiments.spectral import NAMES


class TestShortfallProjection(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(130)
        self.limit = threadpool_limits(1)

    def tearDown(self):
        self.limit.restore_original_limits()

    def test_monotone_layers(self):
        for sign in (1., -1.):
            delta = sign*np.arange(201)*.02
            for kind in SHAPES:
                r = np.zeros(len(delta))
                x = design(r, .25*delta, delta, .4, kind)
                np.testing.assert_allclose(x.sum(axis=1), delta, atol=1.e-14)
                coef = self.rng.random(x.shape[1])
                change = np.diff(sign*movement(x, coef))
                self.assertTrue((change >= -1.e-12).all() and (change <= .02+1.e-12).all())

    def test_no_move(self):
        z = np.arange(30)
        basis = design(z, -z, z, .3)
        cost = objective(basis, np.ones_like(z))
        sol = solve(Band(z, [np.ones_like(z)]), basis, cost)
        self.assertEqual(sol.cuts, 0)
        self.assertTrue(np.all(sol.coef == 1.))
        self.assertAlmostEqual(sol.value, 1.)

    def test_only_scalar_cannot_move(self):
        r, h = np.ones(12), np.tile([2., 0.], 6)
        y, w = np.zeros_like(r), np.ones_like(r)
        s, rules, checks, _ = policy.project(r, r, h, y, w, np.arange(12) % 3)
        q = policy.render(r, r, h, s, rules)
        np.testing.assert_allclose(q[policy.PRIMARY], np.minimum(h, r))
        np.testing.assert_allclose(q["P243_one"], r)
        self.assertLessEqual(max(u["achieved"] for u in checks), TOL)

    def test_one_dimensional_bisection(self):
        n = 500
        w, g = self.rng.random(n), np.arange(n)
        y = np.zeros(n)
        r = self.rng.uniform(.5, 1., n)
        h = -2.*r
        a = policy.bands(r, y, w, block_split(g))["mixed"]
        b = previous.Population(y, r, w, g, block_split(g), "mixed")
        x = design(r, y, h, .5, "all")
        s = solve(a, x, np.ones(1))
        self.assertAlmostEqual(s.coef[0], 2./3., places=8)
        self.assertLess(abs(s.coef[0]-previous.edge(b, r, h)), 1.e-6)
        z = solve(a, x, np.ones(1), limit=0)
        self.assertTrue(z.fallback)
        self.assertLessEqual(z.gap, TOL)
        self.assertAlmostEqual(z.value, 2./3., places=7)
        self.assertEqual(z.upper, 1.)

    def test_cut_ties(self):
        loss = np.array([.7, 2., 2., 0.])
        w = np.array([.5, .25, .15, .1])
        np.testing.assert_allclose(allocate(loss, w, .5), [.2, .5, .3, 0.])
        a = Band(loss, [w], lo=.5, hi=.5)
        witness = a.check(np.ones(len(w)))
        row, b = a.cut(np.ones(len(w)), np.eye(len(w)), witness)
        self.assertAlmostEqual(b, 0.)
        self.assertAlmostEqual(row.sum(), 1.)

    def test_dense(self):
        for j in range(40):
            result = trial(self.rng, j)
            self.assertLess(result["error"], 1.e-7)
            self.assertFalse(result["fallback"])

    def test_frozen_issuance(self):
        rng = self.rng
        n, m = 311, 18
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:],
                               weights=rng.uniform(.2, 2., n))
        signals = [rng.normal(size=u) for u in [(n+m, 4), (n+m, 3, len(NAMES)), (n+m, 3, 7)]]
        def bank(size):
            a = rng.uniform(2., 6., (size, 3))
            return rng.uniform(size=(size, 3, 101)), a, a+.01
        args = ("geofon", role, bank(n), bank(m), signals, rng.uniform(2., 8., n),
                np.arange(n)//3, 2)
        q, logs, checks, err = budget_replay.predict(*args, batch=7, recipe=policy)
        old = budget_replay.predict(*args, batch=m, recipe=previous)[0]
        self.assertEqual(set(q), set(policy.METHODS))
        self.assertEqual(len(logs), len(policy.METHODS))
        self.assertEqual(len(checks), len(policy.SETTINGS))
        self.assertLessEqual(max(u["achieved"] for u in checks), TOL)
        self.assertLessEqual(err, 1.e-9)
        for a, b in policy.MATCH.items():
            np.testing.assert_allclose(q[a], old[b], atol=1.e-10, rtol=0.)

    def test_reject(self):
        v = np.zeros(5)
        with self.assertRaises(ValueError):
            design(v, v, v, -1.)
        with self.assertRaises(ValueError):
            Band(v, v[None, :])
        with self.assertRaises(ValueError):
            objective(np.eye(5), np.ones(5))
        with self.assertRaises(ValueError):
            policy.bands(v, v, v+1., np.arange(5))
