import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments import rank_response as rp
from experiments import rank_replay
from experiments.projection import UniformBins
from experiments.spectral import NAMES


class RankResponseTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(214)
        self.f = UniformBins(self.rng.random((16, 13))**3)
        self.w = self.rng.uniform(.01, 2., 16)
        self.ref = self.rng.uniform(-.54, .74, 16)
        self.t = .3
        self.y = self.rng.uniform(-.6, .9, 16)
        self.groups = np.arange(16)//2

    def test_knots(self):
        tab = rp.Map.make(self.f, self.t)
        for j, u in enumerate(rp.U):
            self.assertLess(u, 1.)
            if j == 0:
                continue
            for g, q in zip(tab.knots, (tab.low*j/32., tab.low+(1.-tab.low)*j/32.)):
                np.testing.assert_allclose(g[:, j], self.f.quantile(q), atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(tab.knots[0][:, -1], self.t)
        np.testing.assert_allclose(tab.knots[1][:, 0], self.t)

    def test_center(self):
        tab = rp.Map.make(self.f, self.t)
        weights = self.w/self.w.sum()
        boxes, _ = rp.calibrate(self.f, tab, self.y, self.groups, weights)
        for k in (1., 2., 24., 1024.):
            bands = boxes[rp.CENTER]
            rule, gain, error = rp.support(tab, k, self.ref, weights, bands)
            self.assertLess(error, 1.e-9)
            decisions = rule.predict(tab, self.ref)
            values = np.column_stack(tab.knots)
            masses = np.column_stack([p[:, None]*np.diff(np.r_[0., box.lower, 1.])
                                      for p, box in zip((tab.low, k*(1.-tab.low)), bands)])
            def loss(x):
                return (masses*np.abs(x[:, None]-values)).sum(1)
            optimal = np.min(np.array([loss(x) for x in values.T]), axis=0)
            np.testing.assert_allclose(loss(decisions), optimal, atol=1.e-10)
            self.assertAlmostEqual(gain[0]+(k-1.)*gain[1], np.sum(weights*(loss(self.ref)-optimal)))

    def test_sparse_ties_and_pit(self):
        law = UniformBins([[1., 0.], [0., 1.], [1., 1.], [1., 0.]], lower=0., width=.5)
        tab = rp.Map.make(law, .5)
        y, seq = [.5, 0., 1., .25], [1, 2, 1, 3]
        w = np.array([.1, .2, .3, .4])
        boxes, size = rp.calibrate(law, tab, y, seq, w)
        np.testing.assert_allclose(size, [1.8, 1.])
        z, h = boxes[rp.CENTER]
        np.testing.assert_allclose(z.lower, (1.8*(rp.U >= .5)+64.*rp.U)/65.8)
        np.testing.assert_allclose(h.lower, (.25*(rp.U >= .5)+64.*rp.U)/65.)
        a = np.array([1., .2, .8, .1])
        rule, _, _ = rp.support(tab, 1., a, w, boxes[rp.PRIMARY])
        self.assertEqual(rule.predict(tab, a)[2], .5)
        rules = rp.fit(law, .5, a, w, y, seq)
        self.assertTrue(all(np.isfinite(v).all() for v in rules.apply(law, a).values()))

    def test_vanishing_mass(self):
        f = UniformBins([[1.]*10+[0.]*10, [1.]*10+[1.e-30]*10], lower=0., width=.1)
        self.assertLess(f.prob(1.)[0], 1.)
        tab = rp.Map.make(f, 1.)
        self.assertEqual(tab.high[0], 0.)
        self.assertGreater(tab.high[1], 0.)
        self.assertAlmostEqual(tab.knots[1][1, 16], 1.5)
        boxes, _ = rp.calibrate(f, tab, [1.25, 1.75], [1, 2], np.array([.5, .5]))
        expected = (64.*rp.U+(rp.U >= .5)*1.+(rp.U >= .75)*1.)/66.
        np.testing.assert_allclose(boxes[rp.CENTER][1].lower, expected)

    def test_zero_high(self):
        law = UniformBins([[1., 0.], [1., 0.]], lower=0., width=.5)
        z = rp.fit(law, .5, [.75, .75], [1., 1.], [.2, .1], [1, 2])
        meta = z.rules[rp.PRIMARY].report
        self.assertEqual(meta["effective_high"], 0.)
        self.assertEqual(meta["lower_high"], 0.)
        self.assertGreater(meta["lower"], 0.)
        out = z.apply(UniformBins([[0., 1.]], lower=0., width=.5), [.1])
        self.assertTrue(np.isfinite(list(out.values())).all())

    def test_issuance(self):
        rules = rp.fit(self.f, self.t, self.ref, self.w, self.y, self.groups)
        out = rules.apply(self.f, self.ref)
        one = UniformBins(self.f.p[[5]])
        single = rules.apply(one, self.ref[[5]])
        self.assertEqual(set(out), set(rp.METHODS))
        for name in out:
            self.assertAlmostEqual(out[name][5], single[name][0], places=10)
        self.assertEqual(rules.rules[rp.PHYSICAL].plan, rules.rules[rp.old.PRIMARY].plan)
        for name in rp.VERSIONS:
            check = rules.rules[name].report
            self.assertLess(check["violation"], 1.e-9)
            if name != rp.old.PRIMARY:
                self.assertGreaterEqual(check["inductive"]+1.e-9, check["lower"])
                self.assertGreaterEqual(check["inductive_high"]+1.e-9, check["lower_high"])

    def test_inputs(self):
        with self.assertRaises(ValueError):
            rp.fit(self.f, self.t, self.ref, -self.w, self.y, self.groups)
        with self.assertRaises(ValueError):
            rp.fit(self.f, 2., self.ref, self.w, self.y, self.groups)
        with self.assertRaises(ValueError):
            rp.fit(self.f, self.t, self.ref, self.w, self.y, self.groups[:-1])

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
                q, rows, checks, err = rank_replay.predict(
                    "geofon", role, bank(n), bank(m), local, self.rng.uniform(1., 8., n),
                    np.arange(n), 2, batch=4)
        finally:
            torch.set_num_threads(before)
        self.assertEqual(len(rows), 6)
        self.assertGreaterEqual(len(checks), 4*(len(rp.PRICES)-1))
        self.assertEqual(q[rp.PRIMARY].shape, (m,))
        self.assertLess(err, 1.e-9)
