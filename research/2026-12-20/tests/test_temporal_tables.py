from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.temporal_tables import check_frame, checks, configuration
from experiments.replay import DURATIONS


class Temporal(unittest.TestCase):
    def setUp(self):
        out = []
        for population, cut, d in product(("all", "clean"), (4, 5), DURATIONS):
            n = 0 if population == "clean" else 8 if cut == 5 else 20
            counts = 2 if n == 20 else 1 if n else 0
            out.append(dict(region="nc", fold=0, seconds=d, threshold=cut,
                reference="mix", method="P58", population=population,
                high_n=n, all_n=50, high_clusters=counts, all_mae=.3, all_ref_mae=.3, all_d=0.,
                high_mae=.4 if n else np.nan, high_ref_mae=.5 if n else np.nan,
                high_d=-.1 if n else np.nan, all_leave_max=.01,
                high_leave_max=-.01 if counts > 1 else np.nan,
                point_pass=True if n else pd.NA, leave_pass=False if counts > 1 else pd.NA))
        self.frame = pd.DataFrame(out)
        self.params = ["nc", 0, "mix", ["P58"], ["all", "clean"], {0: 50, 4: 20, 5: 8}]

    def test_unavailable_is_not_a_pass_or_a_failure(self):
        x = check_frame(self.frame, *self.params)
        self.assertEqual(x.point_pass.sum(), 6)
        self.assertEqual(x.leave_pass.isna().sum(), 9)
        self.frame.loc[6, "point_pass"] = False
        with self.assertRaises(ValueError):
            check_frame(self.frame, *self.params)

    def test_wrong_size_repeated_case_and_wrong_sign(self):
        with self.assertRaises(ValueError):
            check_frame(pd.concat([self.frame, self.frame]), *self.params)
        with self.assertRaises(ValueError):
            check_frame(self.frame, *self.params[:-1], {0: 50, 4: 3, 5: 8})
        self.frame.loc[0, "point_pass"] = False
        with self.assertRaises(AssertionError):
            check_frame(self.frame, *self.params)

    def test_single_checks_are_aggregated(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            x = pd.DataFrame([dict(fold=2, region="sc", year=2025, seconds=d, row=i,
                                   abs_mix=i/10., abs_P49=i/20.)
                              for d, i in product(DURATIONS, range(3))])
            x.to_csv(path/"s_checks.csv", index=False)
            table = checks(path, "s", 2, "sc", [2025])
            self.assertEqual(len(table), 3)
            self.assertNotIn("row", table)
            self.assertTrue((table.abs_P49 == .1).all())
            x.iloc[:-1].to_csv(path/"s_checks.csv", index=False)
            with self.assertRaises(ValueError):
                checks(path, "s", 2, "sc", [2025])

    def test_versions(self):
        self.assertEqual(configuration("transfer", "verified", True)[0], "P49")
        self.assertEqual(configuration("forward", "verified", False)[0], "P58")
        with self.assertRaises(ValueError):
            configuration("forward", "initial", False)
        with self.assertRaises(ValueError):
            configuration("transfer", "initial", True)
