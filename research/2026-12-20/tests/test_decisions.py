import unittest

import numpy as np

from experiments.confirm import variants
from experiments.dominance import Dominance
from experiments.pricing import choose, price
from experiments.projection import UniformBins, prior_from_train, project
from experiments.replay import median
from experiments.screen import HEADS
from experiments.stress import both_preserved
from experiments.training_panel import stratify


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1211)

    def test_histogram_exact_integral_and_median(self):
        cdf = UniformBins([[0, 2, 0, 2]], lower=0., width=1.)
        for level, point in [(.1, 1.2), (.5, 2.), (.65, 3.3), (1., 4.)]:
            self.assertAlmostEqual(cdf.quantile(level)[0], point)
        for point, val in [(-1,0), (1,0), (2,.25), (3,.75), (4,1.5), (6,3.5)]:
            self.assertAlmostEqual(cdf.integral(point)[0], val)
        p = self.rng.gamma(.1, 1, (41, 101)).astype("f2")
        np.testing.assert_allclose(UniformBins(p).quantile(.5), median(p), atol=1e-6)
        for bad in ([0, 0], [0, -1], [np.inf, 1], [1, np.nan]):
            with self.assertRaises(ValueError):
                UniformBins([bad])

    def test_maximal_interval(self):
        for r in [-.5, 1., 4.8, 5., 6.]:
            limit = max(r, 10-r)
            for a in np.linspace(r, limit, 21):
                y = np.linspace(5, 30, 51)
                self.assertLessEqual(np.max(np.abs(a-y)-np.abs(r-y)), 1.e-12)
            # Above the endpoint the label T (or r when r>T) is a witness.
            y = max(5, r)
            self.assertGreater(abs(limit+.01-y), abs(r-y))
            self.assertGreater(abs(r-.01-30), abs(r-30))

    def test_distributional_extremizer_and_minimizer(self):
        # Compare the formula against direct quadrature on the original density.
        n = 60000
        y = (np.arange(n)+.5)*6/n
        t = 4.
        for r in [1., 3.9, 4., 5.]:
            for rho in [1., 1.25, 2.]:
                p = np.array([[.01,.04,.1,.3,.25,.30]])
                f = UniformBins(p, 0., 1.)
                model = Dominance(f, r, t, rho)
                nominal = np.repeat(p[0], n//6)*(6/n)
                weight = np.where(y < model.switch[0], rho, 1/rho)
                prob = nominal*weight
                prob /= prob.sum()
                self.assertLessEqual(abs(model.cdf(t)[0]-prob[y < t].sum()), 6.e-5)
                for k in [0., .8, 8.]:
                    a = model.action(k)[0]
                    x = np.array([r, a, model.cap[0]])
                    for val in x:
                        c, h = model.costs(val)
                        difference = np.abs(y-val)-np.abs(y-r)
                        self.assertLessEqual(h[0], 1.e-10)
                        self.assertAlmostEqual((prob*difference).sum(), c[0], delta=3.e-4)
                        self.assertAlmostEqual((prob*difference*(y>=t)).sum(), h[0], delta=3.e-4)
                    grid = np.linspace(r, model.cap[0], 101)
                    def loss(x):
                        c, h = model.costs(x)
                        return float(c[0]+k*h[0])
                    self.assertLessEqual(loss(a), min(map(loss, grid))+1.e-9)

    def test_unchanged_forecasts_above_threshold_have_zero_excess(self):
        f = UniformBins(np.ones((3,101)))
        rule = Dominance(f, [5., 5.1, 7.9], 5., 1.2)
        for k in (0., 1., 300.):
            a = rule.action(k)
            np.testing.assert_array_equal(a, rule.r)
            np.testing.assert_allclose(rule.costs(a), 0., atol=1.e-14)

    def test_monotone_price_and_weighted_budget(self):
        f = UniformBins(self.rng.gamma(1., 1., (45, 101)))
        m = Dominance(f, self.rng.uniform(0, 6, size=45), 5., 1.1)
        w = self.rng.uniform(.1, 5, size=45)
        costs = []
        for multiplier in np.linspace(0., 10., 30):
            a = choose(m, multiplier)
            c, h = m.costs(a)
            costs.append([np.average(c, weights=w), np.average(h, weights=w)])
            self.assertTrue(((a >= 3.95) == (m.r >= 3.95)).all())
        change = np.diff(costs, axis=0)
        self.assertGreaterEqual(change[:, 0].min(), -1.e-10)
        self.assertLessEqual(change[:, 1].max(), 1.e-10)
        for s in [0., .25, .7, 1.]:
            k, minimum, final = price(m, w, s)
            self.assertLessEqual(final, minimum*(1-s)+1.e-12)
            self.assertAlmostEqual(final, np.average(m.costs(choose(m, k))[0], weights=w))
            self.assertLessEqual(minimum, 0.)

    def test_p1_cost_bound_and_alert_guards(self):
        f = UniformBins(self.rng.gamma(.25, 1., (250, 101)))
        r = self.rng.uniform(-.3, 8, 250)
        s = self.rng.uniform(0., 1., 250)
        for epsilon in (0., .06, .4):
            a = project(f, r, 6., s, epsilon)
            self.assertTrue((a.point >= r).all())
            self.assertTrue((a.point <= np.maximum(6., r)).all())
            self.assertTrue((a.bound <= (1-s)*a.minimum_bound+1.e-10).all())
            self.assertTrue((a.bound >= a.minimum_bound-1.e-10).all())
        u = both_preserved(r, np.where(r<6.,12.-r,r), 6.)
        for t in [5.95,6.]:
            self.assertTrue(((u>=t)==(r>=t)).all())

    def test_current_deadline_only(self):
        p = {h:self.rng.gamma(.2, 1., (19, 3, 101)) for h in HEADS}
        for v in p.values():
            v /= v.sum(2, keepdims=True)
        k = self.rng.uniform(.1,10,(19,3))
        a, bound = variants(p, 5., k)
        for v in p.values():
            v[:,1:] = v[:,1:,::-1]
        k[:,1:] = 42.
        b, newer = variants(p, 5., k)
        for name in a:
            np.testing.assert_array_equal(a[name][:,0], b[name][:,0])
        np.testing.assert_array_equal(bound[:,0], newer[:,0])

    def test_no_heldout_labels_in_panel_or_prevalence(self):
        y = self.rng.uniform(size=1000)*6
        f = np.arange(1000)%5
        idx = np.flatnonzero(f != 2)
        ix, weight = stratify(idx, y[idx], 5., 225, 17)
        self.assertFalse(np.any(f[ix] == 2))
        self.assertEqual(len(np.unique(ix)), len(ix))
        for j in [0,1,2]:
            self.assertAlmostEqual(weight[np.digitize(y[ix], [4,5])==j].sum(),
                                   np.sum(np.digitize(y[idx], [4,5])==j))
        prior = prior_from_train(y, f, 5)
        y[f==2] = 50.
        np.testing.assert_array_equal(prior[f==2], prior_from_train(y, f, 5)[f==2])
        np.testing.assert_array_equal(ix, stratify(idx, y[idx], 5., 225, 17)[0])


if __name__ == "__main__":
    unittest.main()
