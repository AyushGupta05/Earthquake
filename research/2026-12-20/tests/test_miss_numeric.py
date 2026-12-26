import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.ird_split import REPEATS
from experiments.miss_numeric import assess, decisions, reconcile
from experiments.scale_numeric import BANKS, restrict


class TestNumericContinuum(unittest.TestCase):
    def test_varied_cutoffs_and_groups(self):
        gen = np.random.default_rng(105)
        a, b = gen.uniform(0., 10., (2, 800))
        size = gen.integers(1, 30, 800)
        for cut in (2.17, 6.5, 9.97):
            r = np.r_[a[:32], cut, np.nextafter(cut, 0.)]
            v = np.r_[b[:32], 10., 10.]
            y = gen.uniform(-1.8, 12., len(a))
            out, info = decisions(a, b, y, size, cut, r, v)
            for col in out.values():
                self.assertTrue((col >= r).all() and (col <= restrict(r, v, cut)).all())
            np.testing.assert_array_equal(out["locked"] >= cut, r >= cut)
            self.assertTrue((out["P103"] >= out["P101"]-1.e-9).all())
            self.assertTrue(all(row["loss"] <= 1.e-11 for row in info))
            same, _ = decisions(a, a, y, size, cut, r, r)
            for z in same.values():
                np.testing.assert_array_equal(z, r)

    def test_centered_oracle_pools_without_fitting_an_alpha_per_test_fold(self):
        z = pd.DataFrame(dict(seed=np.repeat(REPEATS, 4), t=[1.]*4+[8.]*4,
                              r=[0.]*4+[7.]*4, v=[3.]*4+[8.]*4,
                              y=[0., 0., 0., 1., 7., 7., 7., 9.],
                              fitted=[0., 0., 0., .4, 7., 7., 7., 7.8]))
        row, = list(assess(z, ("fitted",)))
        self.assertAlmostEqual(row["chosen"], .6)
        self.assertAlmostEqual(row["signed_gap"], -.45)
        self.assertAlmostEqual(row["high_gap"], 0.)
        self.assertTrue(row["advantage"] and row["both"])
        self.assertEqual(row["harmful"], 0)

    def test_reconciliation_checks_key_and_effect(self):
        from pathlib import Path
        data = pd.DataFrame([dict(dataset="data", method=name, incumbent=key,
                                  direction=side, n=1, high=1, harmful=0, material=False,
                                  passed=True, both=False, d_MAE=0., d_tail=-.01, CVaR99=1.)
                             for name in ("P95", "quarter", "half", "full")
                             for key in BANKS for side in ("high", "low")])
        with patch("experiments.miss_numeric.pd.read_csv", return_value=data.iloc[::6]):
            reconcile(data, Path("."))
            with self.assertRaises(ValueError):
                reconcile(data.iloc[1:], Path("."))
            changed = data.copy()
            changed.at[4, "d_tail"] = -.1
            with self.assertRaises(AssertionError):
                reconcile(changed, Path("."))
