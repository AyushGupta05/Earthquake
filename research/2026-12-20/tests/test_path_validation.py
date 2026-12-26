import unittest

import numpy as np

from experiments import path_population as study
from experiments import path_validation as valid
from experiments import universal_rank as oracle
from experiments.path_learning import defect
from experiments.universal_checks import scenario
from experiments.universal_path import Decision


class FullPrices(unittest.TestCase):
    def test_sweep_matches_original(self):
        for seed in range(12):
            d, bands = scenario(seed, 2, 7, 5)
            z = oracle.fit(d, bands).issue(d)
            for y in (z, valid.anchors(d, bands), valid.center(d, bands)):
                curve = valid.sweep(d, bands, y)
                self.assertEqual(len(curve.gains), len(curve.breaks)+1)
                for j, k in enumerate(curve.breaks):
                    for h in range(2):
                        x = Decision(k, float(h)).apply(y)
                        known = d.gains(bands, x)
                        np.testing.assert_allclose(curve.gains[j+h], known, atol=1.e-12)
                self.assertTrue(np.all(np.isfinite(curve.gains)))

    def test_tie_limit_and_integral(self):
        d = oracle.Design([1., .8], [[.75, .25], [.75, .25]],
                          (np.tile([0., 1.], (2, 1)), np.tile([1., 2.], (2, 1))))
        bands = (oracle.Band([1.], [1.]), oracle.Band([0.], [0.]))
        truth = valid.sweep(d, bands, oracle.fit(d, bands).issue(d))
        y = valid.anchors(d, bands)
        curve = valid.sweep(d, bands, y)
        np.testing.assert_equal(truth.breaks, [3.])
        report = curve.compare(truth)
        prices = 1.+np.arange(1, 1000)/20.
        # Check the normalized price integral on a regular grid, both
        # sides of the break, and the limiting high-only action.
        def at(t):
            k = t/(1.-t)
            optimal = Decision(k).apply(oracle.fit(d, bands).issue(d))
            point = Decision(k).apply(y)
            return np.sum((d.gains(bands, optimal)-d.gains(bands, point))*[1.-t, t])
        vals = np.array([at(t) for t in np.linspace(.5, 1., 120, endpoint=False)+.25/120])
        self.assertAlmostEqual(report["mean"], vals.mean())
        self.assertGreaterEqual(report["worst"], max(at(k/(k+1.)) for k in prices[::20])-1.e-10)

    def test_full_empirical_bound(self):
        for m in (2, 8, 32):
            d, bands, p = study.step(m)
            pop, truth = study.oracle(d, bands, p)
            for seed in range(3):
                rows = study.evaluate(d, bands, p, pop, truth, "step", m, 6*m, seed)
                self.assertEqual(len(rows), 11)
                chosen = [r for r in rows if r["method"] == "selected"][0]
                self.assertTrue(chosen["val_defect"] <= min(r["val_defect"] for r in rows[:7]))
                self.assertTrue(all(r["worst"] <= r["defect"]+1.e-9 for r in rows))

    def test_unknown_and_invalid(self):
        d, bands, p = study.fixed(2)
        model = valid.center(d, bands)
        with self.assertRaises(ValueError):
            valid.frequencies(d, p*0.)
        with self.assertRaises(ValueError):
            valid.mix(d, bands, model, model, -1.)
        with self.assertRaises(ValueError):
            valid.coarse(d, d, bands, 0)
        data, ix = valid.frequencies(d, np.arange(len(p)) > 2)
        y = valid.subset(data, bands, model, ix)
        self.assertTrue(np.max(defect(data, bands, y)) >= 0.)
        with self.assertRaises(ValueError):
            valid.sweep(data, bands, model)
