import unittest

import numpy as np

from experiments.restart_gains import Panel, NAMES
from experiments.restart import RULES, trace
from experiments.predictable import permutations
from experiments.projection import UniformBins


class TestRestartGains(unittest.TestCase):
    def test_literal_weighted_groups(self):
        rng = np.random.default_rng(172)
        f = UniformBins(rng.random((47, 5)), lower=0., width=1.)
        y = rng.normal(size=47)+2.
        q = rng.uniform(size=(47, 8))*3.+1.
        groups = np.arange(len(y))//3
        w = rng.uniform(.5, 1., len(y))
        w /= w.sum()
        panel = Panel.from_bins(f, q, y, 2.)
        out, stats = panel.apply(q, y, 2., groups, w, 172)
        self.assertEqual(set(out), set(NAMES))
        order = permutations(len(np.unique(groups)), 172)
        for j, row in enumerate(stats):
            self.assertLessEqual(row["v_exact"], row["v_menu"]+1.e-10)
            self.assertLessEqual(row["v_menu"], row["v_record"]+1.e-10)
            self.assertLessEqual(row["v_record"], row["v_group"]+1.e-10)
            obs, law, cap, std = [], [], [], []
            for k in np.unique(groups):
                ix = np.flatnonzero(groups == k)
                mass = w[ix, None]
                loss = abs(q[ix]-y[ix, None])
                gain = loss.mean(1, keepdims=True)-loss
                obs.append((mass*gain*(1. if j == 0 else (y[ix, None] >= 2.))).sum(0))
                h = panel.prior.expected[ix, j]
                law.append((mass*(h-h.mean(1, keepdims=True))).sum(0))
                cap.append(np.sum(w[ix]*np.sqrt(q.shape[1]*np.var(q[ix], axis=1))))
                std.append(np.sum(w[ix]*np.sqrt(panel.dispersion[ix, j, 0])))
            a = max(cap)
            self.assertAlmostEqual(row["bound"], a)
            v = np.repeat((np.array(std)[:, None]/a)**2, 4, axis=1)
            self.assertAlmostEqual(row["v_menu"], v[:, 0].sum()*a*a)
            reports = [trace(np.array(obs)[ix]/a, np.array(law)[ix]/a, v[ix]) for ix in order]
            estimate = np.mean([r.total for r in reports], axis=0)*a
            np.testing.assert_allclose(estimate-estimate[0], out["main"][j], atol=1.e-12)
            self.assertAlmostEqual(row["main_measured"], np.mean([r.weights for r in reports]))

    def test_menu_permutation_and_shift(self):
        rng = np.random.default_rng(14)
        y = rng.uniform(size=13)
        q = rng.uniform(size=(len(y), 4))
        g = np.arange(len(y))
        p = rng.uniform(size=(len(y), 10))
        w = np.ones(len(y))

        def get(a, shift):
            f = UniformBins(p, lower=shift, width=.1)
            part = Panel.from_bins(f, a+shift, y+shift, .8+shift)
            return part.apply(a+shift, y+shift, .8+shift, g, w, 17)[0]

        before = get(q, 0.)
        ix = [2, 0, 3, 1]
        after = get(q[:, ix], 3.)
        for k in (*RULES, "first", "model", "direct"):
            z = before[k][:, ix]
            np.testing.assert_allclose(after[k], z-z[:, [0]], atol=1.e-12)

    def test_no_model_tail_and_constant_support(self):
        q = np.ones((9, 3))
        y = np.arange(9)
        f = UniformBins(np.ones((9, 3)), lower=0., width=1.)
        group = y//2
        w = np.ones(len(y))
        panel = Panel.from_bins(f, q, y, 5.)
        zero, logs = panel.apply(q, y, 5., group, w, 1)
        self.assertFalse(np.asarray(list(zero.values())).any())
        self.assertEqual(logs[1]["bound"], 0.)
        q[:, 2] = 7.
        panel = Panel.from_bins(f, q, y, 5.)
        out, info = panel.apply(q, y, 5., group, w, 1)
        self.assertFalse(out["model"][1].any())
        self.assertGreater(out["main"][1, 2], 0.)
        self.assertEqual(info[1]["v_menu"], 0.)
        self.assertGreater(info[1]["main_measured"], 0.)
