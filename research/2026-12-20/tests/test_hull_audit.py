import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import hull_audit as h
from experiments.hull_replay import head_features
from experiments.screen import HEADS


class RangeTests(unittest.TestCase):
    def test_examples(self):
        self.assertAlmostEqual(h.radius([0, 2, 4], 1.), 1.5)
        self.assertAlmostEqual(h.radius([0, 2, 4], 0.), 4.)
        self.assertEqual(h.radius([0, 2, 4], 3.), 0.)
        for error, t in (([], 1.), ([1.], -1.), ([np.nan], 2.), ([-1., 1.], .3)):
            with self.assertRaises(ValueError):
                h.radius(error, t)

    def test_independent_bisection(self):
        rng = np.random.default_rng(255)
        for _ in range(200):
            n = rng.integers(2, 60)
            s = rng.normal(size=(n, 4))
            y = rng.integers(-2, 5, n)
            high = y >= 2
            high[-1] = True
            target = y+.8*rng.normal(size=n)
            report = h.individual(s, y, high, target)
            a, b = 0., 25.
            for _ in range(52):
                m = (a+b)/2.
                pred = np.clip(y, s.min(axis=1)-m, s.max(axis=1)+m)
                gap = abs(y-pred)-abs(y-target)
                if max(gap.mean(), gap[high].mean()) <= 0.:
                    b = m
                else:
                    a = m
            self.assertAlmostEqual(report["required"], b, places=10)

    def test_interval_contains_mixture_median(self):
        rng = np.random.default_rng(255)
        p = rng.integers(0, 4, (5, 1024, 101))
        weights = rng.dirichlet(np.ones(5), size=1024)
        each = np.array([head_features(z, 5)[0] for z in p])
        pooled = head_features(np.einsum("ij,jik->ik", weights, p), 5)[0]
        self.assertTrue(np.all(pooled >= each.min(0)-1.e-12))
        self.assertTrue(np.all(pooled <= each.max(0)+1.e-12))

    def test_certificates(self):
        rng = np.random.default_rng(2550)
        n = 100
        names = (*h.EXTRA,)
        y = rng.uniform(4., 8., n)
        bank = {k:y[:, None]+rng.normal(size=(n, 3)) for k in names}
        target = y[:, None]+.4*rng.normal(size=(n, 3))
        new = {k:bank[k] for k in (*HEADS, "free15")}
        fields = bank, new, y, np.arange(n)%5, target
        with tempfile.TemporaryDirectory() as name, patch.object(h, "data", return_value=fields):
            h.run("geofon", None, Path(name), "pilot")
            folder = Path(name)/"pilot"
            verify = pd.read_csv(folder/"geofon_verification.csv")
            intervals = pd.read_csv(folder/"geofon_interval.csv")
            self.assertEqual(len(verify), 12)
            self.assertEqual(len(intervals), 12)
            self.assertLess(verify.error.max(), 1.e-9)
            self.assertLessEqual(verify[verify.family == "identity"].upper.max(), 1.e-10)


if __name__ == "__main__":
    unittest.main()
