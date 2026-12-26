import unittest

import numpy as np

from experiments.aggregate_checks import check
from experiments.aggregate_population import library
from experiments.path_aggregate import Discrepancy, Regret, optimize, pool
from experiments.path_population import fixed
from experiments.path_validation import anchors, center
from experiments.universal_checks import scenario
from experiments.universal_path import Decision


class Blending(unittest.TestCase):
    def test_reference_lp(self):
        for seed in [0, 2, 4, 6, 10, 11, 13, 14]:
            row = check(seed)
            self.assertLess(row["independent"], 1.e-8)
            self.assertLess(row["violation"], 1.e-8)

    def test_predict_and_score(self):
        rng = np.random.default_rng(648)
        for key in range(4):
            d, b, p = fixed(key)
            candidates, _, _ = library(d, b, p, key, 48, 4)
            weights = rng.dirichlet(np.ones(len(candidates)))
            combo = pool(d, b, candidates, weights)
            for decision in [Decision(1.), Decision(1., 1.), Decision(3., .4), Decision(100.)]:
                mean = sum(w*decision.apply(y) for w, y in zip(weights, candidates))
                np.testing.assert_allclose(mean, decision.apply(combo), atol=1.e-10)
            for objective in (Regret, Discrepancy):
                loss = objective(d, b, candidates)
                out = optimize(loss)
                self.assertLessEqual(out.gap, 1.e-8)
                self.assertGreaterEqual(out.gap, -1.e-9)
                self.assertAlmostEqual(out.lower, np.einsum("i,ij->j", out.dual, out.planes).min())
                self.assertTrue((out.dual >= 0.).all())
                self.assertAlmostEqual(out.dual.sum(), 1.)
                self.assertTrue((out.weights >= 0.).all())
                self.assertAlmostEqual(out.weights.sum(), 1.)
                self.assertLessEqual(out.value, out.vertices.min()+1.e-10)
                self.assertLessEqual(np.einsum("i,ji->j", weights, out.planes).max(),
                                     loss.evaluate(weights)[0]+1.e-10)

    def test_single_candidate_and_validation(self):
        d, b = scenario(12, 2, 6, 4)
        y = anchors(d, b)
        loss = Regret(d, b, [y])
        out = optimize(loss)
        self.assertAlmostEqual(out.lower, out.value)
        with self.assertRaises(ValueError):
            optimize(loss, steps=0)
        with self.assertRaises(ValueError):
            pool(d, b, [y], [1., 0.])
        with self.assertRaises(ValueError):
            Regret(d, b, [])
        x = center(d, b)
        x.weights[0][0] *= .5
        with self.assertRaises(ValueError):
            Discrepancy(d, b, [x, y])
