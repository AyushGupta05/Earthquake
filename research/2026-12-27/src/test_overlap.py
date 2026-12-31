"""Independent small-case calibration of the anchor diagnostics."""

import math
import unittest

import numpy as np

import links as L
import overlap
from test_links import support


class TestOverlap(unittest.TestCase):
    def test_marginal_distributions(self):
        rng = np.random.default_rng(92146)
        tool = overlap.Marginals()
        for m in (3, 5, 9, 31):
            n = 7
            scores = 2 * rng.integers(m + 1, size=(n, 4, m), dtype=np.int32) - m
            for design in L.DESIGNS:
                p = tool.posterior(scores, design)
                law = support(m, design)
                shifts = law[rng.integers(len(law), size=n)]
                q = tool.posterior(L.translate(scores, shifts), design)
                np.testing.assert_allclose(q, L.translate(p, shifts), atol=1e-12, rtol=1e-12)
                for i in range(n):
                    r = math.sqrt(math.log(m) / m)
                    s = scores[i][np.arange(4), law]
                    mass = np.prod((1 + r)**((m + s) / 2) * (1 - r)**((m - s) / 2), axis=1)
                    direct = np.stack([np.bincount(t, weights=mass) for t in law.T]) / mass.sum()
                    np.testing.assert_allclose(direct, p[i], rtol=1e-12, atol=1e-13)
                c, gap, low, middle, high, mode = overlap.describe(p).T
                self.assertTrue(np.all(c >= 1/m - 1e-13))
                self.assertTrue(np.all((gap >= -1e-13) & (gap <= .25 + 1e-13)))
                self.assertTrue(np.all(mode >= c - 1e-13))
                np.testing.assert_allclose(low + middle + high, 1)


if __name__ == "__main__":
    unittest.main()
