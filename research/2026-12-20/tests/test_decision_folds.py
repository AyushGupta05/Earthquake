import unittest

import numpy as np

from experiments.decision_folds import subsets


class FoldTests(unittest.TestCase):
    def test_preserve_full_and_empty_high(self):
        y = np.arange(10.)
        ids = np.arange(10) % 5
        keep = y < 9
        a, b = y.copy(), y.copy()
        b[9] += 2
        a[8] -= 1
        full, filtered, *parts = subsets(y, ids, keep, 8, a, b)
        self.assertTrue(full["pass_pair"])
        self.assertFalse(filtered["pass_pair"])
        self.assertAlmostEqual(filtered["delta"], 1/9)
        self.assertEqual(filtered["delta_high"], 1)
        self.assertEqual(full["delta_high"], -.5)
        self.assertEqual(sum(k["n_high"] for k in parts), 2)
        self.assertIsNone(parts[0]["pass_pair"])
        self.assertFalse(parts[3]["pass_pair"])
        self.assertTrue(parts[4]["pass_pair"])
        self.assertIsNone(subsets(y, ids, y < 8, 8, a, b)[1]["pass_pair"])

    def test_refuse_bad_input(self):
        y = np.arange(5.)
        for k, ok in [(y*0., y > 0.), (y, y), (y, y[1:] > 0.)]:
            with self.assertRaises(ValueError):
                subsets(y, k, ok, 1., y, y)
