import unittest
from types import SimpleNamespace

import numpy as np

from experiments import wave_diagnostics as diag


class DiagnosticsTests(unittest.TestCase):
    def test_counts_and_normalized_exposure(self):
        data = SimpleNamespace(tag="t", y=np.array([1., 4., 5., 2., 4.5, 5.]), threshold=5)
        data.seq = np.array([9, 11, 11, 13, 15, 19])
        ids = np.arange(6)
        sample = diag.wd.Sample(10, "quarter", ids[:3], ids[3:], np.array([]),
                                np.array([2., .8, .2]), np.arange(3))
        item = diag.mix(data, 1, sample)
        self.assertEqual(item["e_sequences"], 2)
        self.assertEqual(item["p_sequences"], 3)
        self.assertEqual(item["combined_sequences"], 5)
        self.assertEqual(item["combined_high_seq"], 2)
        self.assertEqual(item["p_near"], 1)
        self.assertEqual(item["p_high"], 1)
        self.assertEqual(item["combined_near"], 2)
        self.assertAlmostEqual(item["p_weight_share"], .5)
        self.assertAlmostEqual(item["combined_high_weighted"], .2)
        self.assertAlmostEqual(item["combined_near_weighted"], .3)
        self.assertIsNone(item["full_tilt_factor"])

    def test_permutation_weight_change(self):
        ids = np.arange(8)
        g = diag.wd.Groups(ids, np.array([3, 5]), ids[::-1])
        result = diag.delta_mass(g)
        self.assertAlmostEqual(result["total_variation"], .2)
        self.assertEqual(result["changed"], 6)
        h = diag.wd.Groups(ids, np.array([4, 4]), ids[::-1])
        self.assertEqual(diag.delta_mass(h)["total_variation"], 0.)
        with self.assertRaises(ValueError):
            diag.delta_mass(diag.wd.Groups(ids, g.counts, ids//2))

    def test_fixed_fold(self):
        data = SimpleNamespace(tag="t", y=np.array([4., 5., 6.]), threshold=5, seq=np.array([5, 5, 5]),
                               roles=[SimpleNamespace(test=np.arange(3))], fold=np.zeros(3, int))
        self.assertEqual(diag.fold_support(data, 0)["fixed_high"], 2)
        data.seq[-1] += 1
        self.assertEqual(diag.fold_support(data, 0)["fixed_high"], 0)

    def test_pool_weights_and_constants(self):
        first = dict(events=2, rows=6, amplitude=True, distance=True, before_var=7., after_var=6.,
                     pred_mse=[1., 3.], constant_mse=[2., 4.], pred_signed=4., constant_signed=5.)
        second = dict(first, events=1, rows=9, before_var=1., after_var=0., pred_mse=[1., 0.])
        result = diag.pool([first, second, dict(events=0, rows=0)])
        self.assertEqual(result["events"], 3)
        self.assertEqual(result["parts"], 3)
        self.assertEqual(result["used"], 2)
        self.assertAlmostEqual(result["before_var"], 5.)
        self.assertAlmostEqual(result["variance_gain"], .2)
        self.assertAlmostEqual(result["distance_gain"], .5)
        self.assertAlmostEqual(result["signed_gain"], .2)
        self.assertIsNone(diag.pool([dict(first, before_var=0.)])["variance_gain"])
        with self.assertRaises(ValueError):
            diag.pool([dict(second, distance=False)])
        with self.assertRaises(ValueError):
            diag.pool([dict(first, after_var=float("nan"))])


if __name__ == "__main__":
    unittest.main()
