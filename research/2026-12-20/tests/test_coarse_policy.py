import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments import coarse_audit
from experiments import coarse_policy as cp
from experiments.coarse import Problem
from experiments.interval_transfer import attained, solve
from experiments.projection import UniformBins
from experiments.spectral import NAMES


class CoarsePolicyTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(206)
        self.f = UniformBins(self.rng.random((16, 13))**3)
        self.w = self.rng.uniform(.01, 2., 16)
        self.ref = self.rng.uniform(-.54, .74, 16)
        self.t = .3

    def test_support(self):
        table = cp.Table.make(self.f, self.t, .3)
        p = np.diff(table.cdf, axis=1)*(self.w/self.w.sum())[:, None]
        problem = Problem(table.edges, p, self.ref)
        for k in (1., 2., 8., 1024.):
            price = np.where(table.edges[:-1] >= self.t, k, 1.)
            for eps in (0., .125, .5, 1.):
                rule, point = table.support(k, self.ref, self.w, eps)
                _, optimum = solve(problem, price, eps)
                self.assertAlmostEqual(optimum, rule.gain+(k-1.)*rule.high)
                test = attained(problem, point, eps)
                np.testing.assert_allclose([rule.gain, rule.high],
                        [test.sum(), test[table.split:].sum()], atol=1.e-10)
                self.assertAlmostEqual(optimum, np.sum(test*price))

    def test_inductive_costs(self):
        b = cp.Table.make(self.f, self.t, .3)
        p = np.diff(b.cdf, axis=1)*(self.w/self.w.sum())[:, None]
        problem = Problem(b.edges, p, self.ref)
        x = self.ref[::-1]
        for eps in (0., .125, 1.):
            test = attained(problem, x, eps)
            np.testing.assert_allclose(b.gains(self.ref, x, self.w, eps),
                    [test.sum(), test[b.split:].sum()], atol=1.e-10)

    def test_one_row(self):
        rules = cp.fit(self.f, self.t, self.ref, self.w, self.f.quantile(.5), self.f)
        out = rules.apply(self.f, self.ref, self.f.quantile(.5), self.f)
        single = UniformBins(self.f.p[[5]])
        z = rules.apply(single, self.ref[[5]], single.quantile(.5), single)
        self.assertEqual(set(out), set(coarse_audit.METHODS))
        for k in out:
            self.assertAlmostEqual(out[k][5], z[k][0], places=10)

    def test_sparse(self):
        p = np.array([[1., 0., 0., 1.], [0., 0., 1., 0.], [1., 0., 0., 0.]])
        law = UniformBins(p, lower=0., width=.5)
        a = np.array([1.5, .2, 1.])
        w = np.ones(3)
        table = cp.Table.make(law, 1.)
        rule, v = table.support(1., a, w, .125)
        self.assertAlmostEqual(v[0], .5)
        x = rule.predict(table, a)
        self.assertTrue(np.isfinite(x).all())
        with self.assertRaises(ValueError):
            table.support(1., a, -w, .125)
        with self.assertRaises(ValueError):
            cp.Table.make(law, 1., 0.)

    def test_empty_high(self):
        law = UniformBins([[1., 0.], [1., 0.]], lower=0., width=.5)
        fit = cp.fit(law, .5, [.75, .75], [1., 1.])
        g = fit.rules[cp.PRIMARY].report
        self.assertEqual(g["lower_high"], 0.)
        self.assertGreater(g["lower"], 0.)

    def test_real_interface(self):
        n, m = 102, 11
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:], weights=np.ones(n))
        local = (self.rng.normal(size=(n+m, 4)),
                 self.rng.normal(size=(n+m, 3, len(NAMES))),
                 self.rng.normal(size=(n+m, 3, 4)))
        def bank(s):
            z = self.rng.random((s, 3, 101))
            a = self.rng.uniform(2., 6., (s, 3))
            return z, a, a+.01
        before = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with threadpool_limits(1):
                q, rows, checks, err = coarse_audit.predict(
                    "geofon", role, bank(n), bank(m), local, self.rng.uniform(1., 8., n),
                    np.arange(n), 2, batch=4)
        finally:
            torch.set_num_threads(before)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(checks), 5*(len(cp.PRICES)-1))
        self.assertEqual(q[cp.PRIMARY].shape, (m,))
        self.assertLess(err, 1.e-9)
