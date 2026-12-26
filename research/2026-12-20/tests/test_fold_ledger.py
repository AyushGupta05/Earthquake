import unittest

import numpy as np

from experiments.fold_ledger import evidence
from experiments.fraction_audit import oracle


class Compare(unittest.TestCase):
    def setUp(self):
        self.r = np.zeros(6)
        self.u = np.ones(6)
        self.y = np.r_[3., 3., 0., 0., 0., 2.]
        self.args = self.r, self.u, self.y, 2.
        self.g = np.r_[1, 1, 2, 2, 2, 2]

    def test_saved_fraction(self):
        candidates = dict(flat=np.r_[1., 1., 0., 0., 0., 0.])
        old = {z["method"]: z for z in oracle(*self.args, candidates)}
        a, = evidence(*self.args, self.g, candidates, old)
        self.assertTrue(a["single_adv"])
        self.assertFalse(a["fold_adv"])
        self.assertAlmostEqual(a["fold_upper"], 0.)
        self.assertEqual(a["alpha_1"], 1.)

    def test_wrong_file(self):
        candidates = dict(best=self.u*.7)
        row, = oracle(*self.args, candidates)
        row["signed_gap"] += .01
        with self.assertRaises(AssertionError):
            list(evidence(*self.args, self.g, candidates, dict(best=row)))

    def test_multiple(self):
        candidates = dict(best=np.minimum(self.y, self.u), full=self.u, half=.5*self.u)
        old = {z["method"]: z for z in oracle(*self.args, candidates)}
        a, full, half = evidence(*self.args, self.g, candidates, old)
        self.assertTrue(a["material"])
        self.assertFalse(full["fold_adv"])
        self.assertFalse(half["fold_adv"])
        self.assertAlmostEqual(a["saving"], a["matched"])
