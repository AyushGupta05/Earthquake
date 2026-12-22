import unittest
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments import budget_replay, refit_grid as r, secant_replay
from experiments.projection import UniformBins
from experiments.report_grid import values
from experiments.spectral import NAMES


class RefitChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(233)
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)
        context = threadpool_limits(1)
        self.addCleanup(context.restore_original_limits)

    def test_scalar(self):
        rng = self.rng
        h = rng.uniform(-1., 1., 40)
        b = rng.uniform(.03, .2, 40)
        w = rng.random(40)
        for v in (-2., .1, .8, 1., 3.):
            c = r.amount(h, v*b*h, b, w)
            self.assertAlmostEqual(c, np.clip(v, 0., 1.))
        self.assertEqual(r.amount(h, h, np.zeros(40), w), 0.)
        self.assertEqual(r.amount([1., 1.], [.2, 10.], [1., 1.e-8], [1., 2.]), .2)
        with self.assertRaises(ValueError):
            r.amount(h, h, b, -w)

    def test_nested_roles(self):
        rng = self.rng
        x, split = rng.normal(size=(276, 4)), np.arange(276) % 3
        a = .2*x[:, 0]+rng.uniform(-.2, .2, len(x))
        w = rng.uniform(.1, 3., len(x))
        b = rng.uniform(.01, .2, len(x))
        initial = list(r.nested(x, w, a, b, split))
        for j in range(3):
            u = a.copy()
            u[split == j] += 51.
            v = list(r.nested(x, w, u, b, split))[j]
            self.assertEqual(initial[j][3], v[3])
            np.testing.assert_array_equal(initial[j][2].predict(x), v[2].predict(x))
        with self.assertRaises(ValueError):
            list(r.nested(x, w, a, b, split % 2))

    def test_normalized_oracle(self):
        for p in (0., .001, .5, 1.):
            k = r.factor(p, r.DIAG)
            self.assertEqual((k[0], k[-1]), (1., 32.))
            self.assertTrue(np.all(np.diff(k) > 0.))
            q = (1.-r.DIAG)+r.DIAG/(1.+31.*p)
            np.testing.assert_allclose(q*k, 1.-r.DIAG+32.*r.DIAG/(1.+31.*p))
        law = UniformBins(self.rng.exponential(size=(30, 41)))
        w = self.rng.lognormal(size=30)
        for t in (-2., .2, 2.7, 12.):
            grids, d = r.costs(law, t, w, True, True)
            self.assertEqual(set(grids), set(r.GRIDS))
            self.assertLessEqual(d["fitted_adaptive"], d["proposed_bound"]+1.e-7)
            p = d["prevalence"]
            k = r.factor(p, r.DIAG)
            cost = values(r.model_risks(law, t, w, p, k), r.DIAG)
            np.testing.assert_allclose(cost.diagonal(), cost.min(axis=1), atol=1.e-12)

    def test_prediction_alignment(self):
        rng = self.rng
        n, m = 167, 12
        ix = np.arange(n+m)
        role = SimpleNamespace(testfold=0, panel=ix[:n], test=ix[n:],
                               weights=rng.uniform(.2, 2., n))
        local = [rng.normal(size=u) for u in [(n+m, 4), (n+m, 3, len(NAMES)), (n+m, 3, 7)]]

        def bank(size):
            a = rng.uniform(2., 6., (size, 3))
            return rng.uniform(size=(size, 3, 101)), a, a+.01
        args = ("geofon", role, bank(n), bank(m), local, rng.uniform(2., 8., n),
                np.arange(n)//3, 2)
        q, logs, cert, err = budget_replay.predict(*args, batch=5)
        old = secant_replay.predict(*args, batch=m)[0]
        self.assertEqual(set(q), set(r.METHODS))
        self.assertEqual(len(logs), len(r.RECIPES)+2)
        self.assertEqual([s["block"] for s in cert], [0, 1, 2, -1])
        self.assertNotIn("measured_adaptive", cert[-1])
        self.assertTrue(all(0. <= s["coefficient"] <= 1. for s in cert))
        for key, other in r.MATCH.items():
            self.assertIn(other, dict(r.BASELINES)["secant_risk"])
            np.testing.assert_allclose(q[key], old[other], rtol=0., atol=1.e-9)
        self.assertLess(err, 1.e-9)
        role.test = ix[:1]
        with self.assertRaises(ValueError):
            budget_replay.predict(*args)


if __name__ == "__main__":
    unittest.main()
