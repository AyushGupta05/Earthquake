import itertools
import unittest
import numpy as np

from experiments.ledger import deletion_radius, component_p, describe


class LedgerTest(unittest.TestCase):
    def test_posterior_model_counts(self):
        for name in ("P16","P16_rank","P16_posterior","mix"):
            self.assertEqual(describe(name)[0],3)
        for name in ("P15","P15_sign","P11","pool"):
            self.assertEqual(describe(name)[0],15)

    def test_deletion_exact(self):
        rng = np.random.default_rng(30)
        for n in range(2, 8):
            for strict in (True, False):
                for _ in range(10):
                    group = np.repeat(np.arange(n)*3, rng.integers(1, 5, n))
                    delta = rng.integers(-5, 5, len(group))
                    radius = n
                    for k in range(n):
                        for gone in itertools.combinations(np.unique(group), k):
                            change = delta[~np.isin(group, gone)].mean()
                            if change > 0 or (strict and change == 0):
                                radius = min(k, radius)
                    self.assertEqual(deletion_radius(delta, group, strict), radius)
        self.assertEqual(deletion_radius([0.,-1.,0.], [2,3,4], True), 1)
        self.assertEqual(deletion_radius([0.,-1.,0.], [2,3,4], False), 3)

    def test_degenerate_diagnostic(self):
        self.assertEqual(component_p(-1., 0., 2), 0.)
        self.assertEqual(component_p(0., 0., 2), 1.)
        self.assertAlmostEqual(component_p(0., 1., 3), .5)
        self.assertAlmostEqual(component_p(-1., 1., 2), .25)
